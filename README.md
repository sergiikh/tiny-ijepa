# Tiny I-JEPA from scratch on CIFAR-10

I'm learning JEPA (Joint-Embedding Predictive Architecture, Yann LeCun's idea for learning without labels) from zero, in public.
This is step 1: a ~3M-parameter I-JEPA written from scratch, trained on CIFAR-10 on a free Colab T4, and three ablations,
one change at a time.

![results](figures/ablations.png)

## What it does
The model never sees a label. It plays one game: part of the image is hidden, and it must predict the **representation**
(not the pixels) of the hidden blocks, as described by a slowly moving teacher network. Afterwards we freeze it and test
how well its vectors separate the 10 classes: k-NN (20 neighbours, cosine) and a linear probe, against raw pixels and an
untrained network of the same shape.

| | k-NN | linear probe |
|---|---|---|
| raw pixels (3072 numbers) | 43.3% | 38.2% |
| untrained network | 33.5% | 41.0% |
| **tiny I-JEPA, 100 epochs, 36 min** | **61.7%** | **64.6%** |

## Ablations (one change at a time, everything else = baseline)

| run | change | probe | k-NN | time on T4 |
|---|---|---|---|---|
| baseline | dim 192, 4 target blocks, EMA 0.996 | 64.6% | 61.7% | 36 min |
| 1 | wider encoder: dim 384 (heads 6), 10.7M params | **69.7%** (+5.1) | 64.3% | 58 min |
| 2 | 1 target block instead of 4 | **59.6%** (−5.0) | 57.3% | 32 min |
| 3 | faster teacher: EMA 0.99 | 65.4% (+0.8) | 62.2% | 36 min |

## What I learned
1. **Width is the biggest lever** (+5.1). But part of it is just a wider vector: the untrained network also went up
   (41.0 → 44.4%). The real gain over the random baseline grew only from 23.6 to 25.3 points, at 1.6x the training time.
2. **Several large target blocks matter** (−5.0 with one). With only one block hidden, the student sees ~80% of the image and
   can guess the missing part from its neighbours without understanding the object. This matches the I-JEPA paper.
3. **High effective rank ≠ quality.** Run 2 had the *highest* rank (59.6 vs 45.8 baseline) and the *worst* accuracy.
   Rank and spread tell you the model hasn't collapsed. Only the exam tells you whether it learned something useful.
4. **One run is noisy by ~1 point.** Even the probe on raw pixels moved 38.2 ↔ 37.1% between runs. So +0.8 for the faster
   teacher is not a finding.
5. **The loss going up is fine.** After a quick drop, the loss rises while k-NN keeps improving: the teacher is a moving target
   and gets harder to predict as it gets better.
6. **Collapse is easy to see.** Remove the EMA teacher and stop-gradient (`--collapse-demo`): loss → 0.002, spread
   0.43 → 0.02, k-NN stuck at ~32%. A near-zero loss with a useless model.

Honest context: 65% is a normal number for a model this small trained for half an hour. Similar hobby implementations land
in the same place, and strong self-supervised methods reach 90%+ on CIFAR-10 with bigger models and longer training.
The goal here was to understand every moving part, not to beat a benchmark.

## Run it
```bash
pip install -r requirements.txt        # torch with CUDA: follow pytorch.org/get-started first
python tiny_ijepa.py                   # baseline, ~36 min on a T4
python tiny_ijepa.py --dim 384 --heads 6
python tiny_ijepa.py --n-targets 1
python tiny_ijepa.py --ema-start 0.99
python tiny_ijepa.py --collapse-demo
python tiny_ijepa.py --fast            # 2-minute smoke test (works on CPU)
```
In Colab: `!git clone <this repo> && cd tiny-ijepa && python tiny_ijepa.py --out /content/drive/MyDrive/tiny_ijepa`
(mount Drive first, so a dropped session resumes from the last checkpoint).

Each run writes a checkpoint every 5 epochs, a `results_*.json` and a training plot (loss, rank + spread, k-NN) to `--out`.

## Recipe
ViT on 4×4 patches (64 per image), fixed 2D sin/cos positions, 6 layers. Narrow predictor (dim 96, 4 layers) with mask tokens.
Multi-block masking: 4 targets of 15–20% each, context block 85–100% with the targets cut out. Loss: MSE to the teacher's
layer-normed output. AdamW, lr 5e-4, 10 warmup epochs then cosine, weight decay 0.05, batch 256, mixed precision.
EMA 0.996 → 1.0. Augmentation: random shift ±4 px and horizontal flip.

The numbers above come from my Colab notebook runs; `tiny_ijepa.py` is the same code in one file, with English names.

## Next
JEPA on something nobody has tried it on yet: bird flight in video, predicting a turn before it happens.

## References
- Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA), CVPR 2023, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022
