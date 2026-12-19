"""Tiny I-JEPA from scratch on CIFAR-10.

One file: data, masks, encoder, predictor, EMA teacher, training with checkpoints,
health sensors (effective rank, spread, k-NN), and the final exam (k-NN + linear probe)
against raw pixels and an untrained network of the same shape.

    python tiny_ijepa.py                          # baseline: dim 192, 4 targets, EMA 0.996
    python tiny_ijepa.py --dim 384 --heads 6      # experiment 1: wider encoder
    python tiny_ijepa.py --n-targets 1            # experiment 2: one target block
    python tiny_ijepa.py --ema-start 0.99         # experiment 3: faster teacher
    python tiny_ijepa.py --collapse-demo          # no EMA, no stop-gradient: watch it collapse
"""
import argparse, copy, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
IMG, PATCH = 32, 4
GRID = IMG // PATCH          # 8
N_PATCH = GRID * GRID        # 64 patches per image


# ----------------------------------------------------------------------------- data
def load_cifar(cache_dir):
    """CIFAR-10 as uint8 arrays. Cached as .npz after the first download (Hugging Face, then torchvision)."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, "cifar10.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    try:
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar10")
        conv = lambda s: (np.stack([np.array(im) for im in ds[s]["img"]]), np.array(ds[s]["label"]))
        (a, b), (c, d) = conv("train"), conv("test")
    except Exception as e:
        print("Hugging Face failed:", repr(e)[:100], "- falling back to torchvision")
        import torchvision
        tr = torchvision.datasets.CIFAR10(cache_dir, train=True, download=True)
        te = torchvision.datasets.CIFAR10(cache_dir, train=False, download=True)
        a, b, c, d = tr.data, np.array(tr.targets), te.data, np.array(te.targets)
    np.savez(cache, xtr=a, ytr=b, xte=c, yte=d)
    return a, b, c, d


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def normalize(x_uint8):
    return (x_uint8.float() / 255 - MEAN.to(x_uint8.device)) / STD.to(x_uint8.device)


def augment(x):
    """Random shift up to 4 px (reflect padding) + horizontal flip, per image."""
    B, dev = x.shape[0], x.device
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy, dx = torch.randint(0, 9, (B,), device=dev), torch.randint(0, 9, (B,), device=dev)
    rows = (dy[:, None] + torch.arange(IMG, device=dev))[:, None, :, None]
    cols = (dx[:, None] + torch.arange(IMG, device=dev))[:, None, None, :]
    out = xp[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None], rows, cols]
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# ----------------------------------------------------------------------------- masks
def sample_block(rng, scale, aspect):
    area = rng.uniform(*scale) * N_PATCH
    ar = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
    h, w = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
    h, w = max(1, min(h, GRID)), max(1, min(w, GRID))
    top, left = rng.integers(0, GRID - h + 1), rng.integers(0, GRID - w + 1)
    return {(top + i) * GRID + (left + j) for i in range(h) for j in range(w)}


def sample_masks(rng, n_targets, device, min_context=10):
    """I-JEPA multi-block masking: n target blocks (15-20% each), one big context block with the targets cut out."""
    while True:
        targets = [sample_block(rng, (0.15, 0.2), (0.75, 1.5)) for _ in range(n_targets)]
        context = sample_block(rng, (0.85, 1.0), (1.0, 1.0)) - set().union(*targets)
        if len(context) >= min_context:
            to_t = lambda s: torch.tensor(sorted(s), device=device)
            return to_t(context), [to_t(t) for t in targets]


# ----------------------------------------------------------------------------- model
def sincos_2d(dim):
    """Fixed 2D sin/cos position embeddings, as in the I-JEPA paper."""
    pos = torch.arange(GRID, dtype=torch.float32)
    freq = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    waves = lambda v: torch.cat([(v[:, None] * freq[None]).sin(), (v[:, None] * freq[None]).cos()], dim=1)
    row, col = waves(pos), waves(pos)
    pe = torch.cat([row[:, None, :].expand(GRID, GRID, -1), col[None, :, :].expand(GRID, GRID, -1)], dim=2)
    return pe.reshape(1, N_PATCH, dim)


def blocks(dim, depth, heads):
    return nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu",
                                                     batch_first=True, norm_first=True) for _ in range(depth)])


class Encoder(nn.Module):
    def __init__(self, dim, depth, heads):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)
        self.register_buffer("pos", sincos_2d(dim))
        self.blocks = blocks(dim, depth, heads)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, keep=None):
        t = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos   # [B, 64, dim]
        if keep is not None:
            t = t[:, keep]                                              # the student sees only the context
        for b in self.blocks:
            t = b(t)
        return self.norm(t)


class Predictor(nn.Module):
    """Narrow transformer: context vectors + mask tokens at target positions -> predicted target vectors."""
    def __init__(self, dim, pred_dim, depth, heads):
        super().__init__()
        self.inp = nn.Linear(dim, pred_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.register_buffer("pos", sincos_2d(pred_dim))
        self.blocks = blocks(pred_dim, depth, heads)
        self.norm = nn.LayerNorm(pred_dim)
        self.out = nn.Linear(pred_dim, dim)

    def forward(self, ctx_vectors, ctx_idx, tgt_idx):
        B = ctx_vectors.shape[0]
        c = self.inp(ctx_vectors) + self.pos[:, ctx_idx]
        m = self.mask_token.expand(B, len(tgt_idx), -1) + self.pos[:, tgt_idx]
        t = torch.cat([c, m], dim=1)
        for b in self.blocks:
            t = b(t)
        return self.out(self.norm(t[:, -len(tgt_idx):]))


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def embed(model, X_uint8, amp, bs=1000):
    """Image -> one vector (mean over the 64 patch vectors)."""
    model.eval(); out = []
    for i in range(0, len(X_uint8), bs):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            out.append(model(normalize(X_uint8[i:i + bs])).float().mean(dim=1))
    return torch.cat(out)


def effective_rank(E):
    s = torch.linalg.svdvals((E - E.mean(0)).float()) ** 2
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


@torch.no_grad()
def knn(Etr, ytr, Ete, yte, k=20):
    """k-NN on standardized features, cosine similarity, 20 neighbours vote."""
    ytr_t, yte_t = torch.as_tensor(ytr, device=Etr.device), torch.as_tensor(yte, device=Etr.device)
    mu, sd = Etr.float().mean(0), Etr.float().std(0) + 1e-6
    A = F.normalize((Etr.float() - mu) / sd, dim=1); correct = 0
    for i in range(0, len(Ete), 1000):
        sims = F.normalize((Ete[i:i + 1000].float() - mu) / sd, dim=1) @ A.T
        votes = F.one_hot(ytr_t[sims.topk(k, dim=1).indices], len(CLASSES)).sum(1)
        correct += (votes.argmax(1) == yte_t[i:i + 1000]).sum().item()
    return correct / len(Ete)


def linear_probe(Etr, ytr, Ete, yte, epochs=30):
    """One linear layer on frozen, standardized features, trained with AdamW."""
    mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
    A, B = (Etr - mu) / sd, (Ete - mu) / sd
    ytr_t, yte_t = torch.as_tensor(ytr, device=A.device), torch.as_tensor(yte, device=A.device)
    clf = nn.Linear(A.shape[1], len(CLASSES)).to(A.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(epochs):
        for idx in torch.randperm(len(A), generator=g).split(256):
            idx = idx.to(A.device)
            loss = F.cross_entropy(clf(A[idx]), ytr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = clf(B).argmax(1)
    return (pred == yte_t).float().mean().item(), pred.cpu().numpy()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=1.0)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--pred-dim", type=int, default=96)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--n-targets", type=int, default=4)
    ap.add_argument("--out", default="runs", help="folder for checkpoints, logs and plots")
    ap.add_argument("--data", default="data", help="folder for the cached dataset")
    ap.add_argument("--fast", action="store_true", help="smoke test: 5000/1000 images, 3 epochs")
    ap.add_argument("--collapse-demo", action="store_true", help="teacher = student, no stop-gradient, 3 epochs on 10k images")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.fast:
        a.epochs, a.warmup = 3, 1
    name = f"d{a.dim}_t{a.n_targets}_ema{a.ema_start}_e{a.epochs}" + ("_fast" if a.fast else "") + ("_collapse" if a.collapse_demo else "")
    os.makedirs(a.out, exist_ok=True)
    print(f"device {dev} | run {name}")

    xtr, ytr, xte, yte = load_cifar(a.data)
    if a.fast:
        xtr, ytr, xte, yte = xtr[:5000], ytr[:5000], xte[:1000], yte[:1000]
    X_TRAIN = torch.tensor(xtr).permute(0, 3, 1, 2).contiguous().to(dev)
    X_TEST = torch.tensor(xte).permute(0, 3, 1, 2).contiguous().to(dev)
    n_mon_tr, n_mon_te = min(10000, len(X_TRAIN)), min(2000, len(X_TEST))

    def health(model, with_knn):
        Ete = embed(model, X_TEST[:n_mon_te], amp)
        r = {"rank": effective_rank(Ete), "spread": float(Ete.std(0).mean())}
        if with_knn:
            Etr = embed(model, X_TRAIN[:n_mon_tr], amp)
            r["knn"] = knn(Etr, ytr[:n_mon_tr], Ete, yte[:n_mon_te])
        return r

    if a.collapse_demo:
        collapse_demo(a, dev, amp, X_TRAIN, X_TEST, ytr, yte); return

    student = Encoder(a.dim, a.depth, a.heads).to(dev)
    predictor = Predictor(a.dim, a.pred_dim, a.pred_depth, a.heads).to(dev)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False                      # stop-gradient: the teacher only moves by EMA
    random_encoder = copy.deepcopy(student).eval()   # untrained baseline for the exam
    count = lambda m: sum(p.numel() for p in m.parameters())
    print(f"encoder {count(student)/1e6:.2f}M params, predictor {count(predictor)/1e6:.2f}M")

    opt = torch.optim.AdamW(list(student.parameters()) + list(predictor.parameters()), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps_per_epoch = len(X_TRAIN) // a.batch
    total = a.epochs * steps_per_epoch
    lr_at = lambda s: a.lr * s / (a.warmup * steps_per_epoch) if s < a.warmup * steps_per_epoch else \
        1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * (s - a.warmup * steps_per_epoch) / max(1, total - a.warmup * steps_per_epoch)))
    ema_at = lambda s: a.ema_start + (a.ema_end - a.ema_start) * s / total

    def train_step(xb, step, rng):
        ctx, tgts = sample_masks(rng, a.n_targets, dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            with torch.no_grad():
                h = teacher(xb)                                  # the teacher sees the whole image
                h = F.layer_norm(h.float(), h.shape[-1:])
            z = student(xb, keep=ctx)                            # the student sees the context only
            loss = sum(F.mse_loss(predictor(z, ctx, t).float(), h[:, t]) for t in tgts) / len(tgts)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        m = ema_at(step)
        with torch.no_grad():
            for pt, ps in zip(teacher.parameters(), student.parameters()):
                pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        return loss.item()

    ckpt = os.path.join(a.out, f"ckpt_{name}.pt")
    hist = {"epoch": [], "loss": [], "rank": [], "spread": [], "knn_epoch": [], "knn": []}
    start = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        for m, k in [(student, "student"), (teacher, "teacher"), (predictor, "predictor"), (random_encoder, "random"), (opt, "opt"), (scaler, "scaler")]:
            m.load_state_dict(s[k])
        hist, start = s["history"], s["epoch"]
        print(f"resuming from epoch {start}")
    else:
        h0 = health(teacher, True)
        hist["epoch"].append(0); hist["loss"].append(float("nan")); hist["rank"].append(h0["rank"]); hist["spread"].append(h0["spread"])
        hist["knn_epoch"].append(0); hist["knn"].append(h0["knn"])
        print(f"before training: rank {h0['rank']:.1f}, spread {h0['spread']:.3f}, kNN {h0['knn']*100:.1f}%")
    rng = np.random.default_rng(1000 + start)

    t0 = time.time()
    for epoch in range(start, a.epochs):
        student.train(); predictor.train()
        perm = torch.randperm(len(X_TRAIN), device=dev)
        losses = [train_step(augment(normalize(X_TRAIN[perm[i * a.batch:(i + 1) * a.batch]])), epoch * steps_per_epoch + i, rng)
                  for i in range(steps_per_epoch)]
        ep = epoch + 1
        do_knn = ep % 10 == 0 or ep == a.epochs
        h = health(teacher, do_knn)
        hist["epoch"].append(ep); hist["loss"].append(float(np.mean(losses))); hist["rank"].append(h["rank"]); hist["spread"].append(h["spread"])
        if do_knn:
            hist["knn_epoch"].append(ep); hist["knn"].append(h["knn"])
        print(f"epoch {ep:3d} | loss {np.mean(losses):.4f} | rank {h['rank']:5.1f} | spread {h['spread']:.3f}"
              + (f" | kNN {h['knn']*100:5.1f}%" if do_knn else "") + f" | {(time.time()-t0)/60:5.1f} min")
        if not np.isfinite(np.mean(losses)):
            print("loss is NaN - stopping"); break
        if ep % 5 == 0 or ep == a.epochs:
            torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "predictor": predictor.state_dict(),
                        "random": random_encoder.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "history": hist, "epoch": ep}, ckpt)

    # exam: raw pixels vs untrained network vs trained teacher
    teacher.eval()
    contestants = {"pixels": (normalize(X_TRAIN).flatten(1), normalize(X_TEST).flatten(1)),
                   "random network": (embed(random_encoder, X_TRAIN, amp), embed(random_encoder, X_TEST, amp)),
                   "tiny I-JEPA": (embed(teacher, X_TRAIN, amp), embed(teacher, X_TEST, amp))}
    results = {}
    for n, (Etr, Ete) in contestants.items():
        k = knn(Etr, ytr, Ete, yte); p, _ = linear_probe(Etr, ytr, Ete, yte)
        results[n] = {"dim": Etr.shape[1], "rank": effective_rank(Ete), "knn": k, "probe": p}
        print(f"{n:15s} | dim {Etr.shape[1]:5d} | rank {results[n]['rank']:6.1f} | kNN {k*100:5.1f}% | probe {p*100:5.1f}%")
    with open(os.path.join(a.out, f"results_{name}.json"), "w") as f:
        json.dump({"args": vars(a), "results": results, "history": hist}, f, indent=1)
    plot_history(hist, os.path.join(a.out, f"training_{name}.png"), a.dim)


def collapse_demo(a, dev, amp, X_TRAIN, X_TEST, ytr, yte):
    """Remove the two safeguards (EMA teacher + stop-gradient): the target is the student itself."""
    torch.manual_seed(1)
    st, pr = Encoder(a.dim, a.depth, a.heads).to(dev), Predictor(a.dim, a.pred_dim, a.pred_depth, a.heads).to(dev)
    opt = torch.optim.AdamW(list(st.parameters()) + list(pr.parameters()), lr=a.lr, weight_decay=a.wd)
    X_SMALL, rng = X_TRAIN[:10000], np.random.default_rng(7)
    E0 = embed(st, X_TEST[:2000], amp)
    print(f"before: rank {effective_rank(E0):.1f}, spread {float(E0.std(0).mean()):.4f}")
    for ep in range(1, 4):
        st.train(); pr.train(); losses = []
        for i in range(len(X_SMALL) // a.batch):
            xb = augment(normalize(X_SMALL[i * a.batch:(i + 1) * a.batch]))
            ctx, tgts = sample_masks(rng, a.n_targets, dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                h = F.layer_norm(st(xb).float(), (a.dim,))          # "teacher" = student, gradients flow
                z = st(xb, keep=ctx)
                loss = sum(F.mse_loss(pr(z, ctx, t).float(), h[:, t]) for t in tgts) / len(tgts)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        Ete, Etr = embed(st, X_TEST[:2000], amp), embed(st, X_SMALL, amp)
        print(f"epoch {ep} | loss {np.mean(losses):.5f} | rank {effective_rank(Ete):5.1f} | "
              f"spread {float(Ete.std(0).mean()):.4f} | kNN {knn(Etr, ytr[:10000], Ete, yte[:2000])*100:.1f}%")


def plot_history(h, path, dim):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(h["epoch"][1:], h["loss"][1:], color="#08519c"); ax[0].set_title("Loss (prediction vs teacher, MSE)"); ax[0].set_xlabel("epoch")
    ax[1].plot(h["epoch"], h["rank"], color="#08519c", label="effective rank"); ax[1].set_ylabel(f"effective rank (of {dim})")
    ax[1].set_title("Collapse sensors"); ax[1].set_xlabel("epoch")
    t = ax[1].twinx(); t.plot(h["epoch"], h["spread"], color="#e6550d", label="spread"); t.set_ylabel("spread (mean std)")
    ax[1].legend(loc="upper left"); t.legend(loc="upper right")
    ax[2].plot(h["knn_epoch"], [v * 100 for v in h["knn"]], "o-", color="#08519c")
    ax[2].axhline(10, color="#bbbbbb", ls="--", label="chance 10%"); ax[2].legend(); ax[2].set_title("Quick k-NN, %"); ax[2].set_xlabel("epoch")
    plt.tight_layout(); fig.savefig(path, dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
