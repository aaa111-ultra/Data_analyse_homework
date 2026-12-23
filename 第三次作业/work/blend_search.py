"""Compare all CNN/ViT blend variants, with nested CV to measure selection bias."""
import os
import sys
import glob
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK, TRAIN_COUNTS, macro_f1, softmax, hungarian_assign
from sklearn.model_selection import StratifiedKFold

PROBS = os.path.join(WORK, "probs")
logn = lambda x: np.log(np.clip(x, 1e-12, None))

d = np.load(os.path.join(WORK, "ids.npz"), allow_pickle=True)
y = d["ytr"]

CNN = np.mean([np.load(f)["tr"] for f in sorted(glob.glob(os.path.join(PROBS, "sharp_*.npz")))], 0)

z = np.load(os.path.join(PROBS, "hf_vit_b16.npz"))
A = softmax(z["tr_logits"])[:, z["order"].astype(int)]          # sharp=0, TTA
z = np.load(os.path.join(PROBS, "hf_vit_b16_s350.npz"))
B = softmax(z["tr_logits"])[:, z["order"].astype(int)]          # sharp=350, no TTA

names = ["CNN", "ViT_A", "ViT_B"]
G = {"CNN": CNN, "ViT_A": A, "ViT_B": B}

print("singles (plain / +quota):")
for n in names:
    print(f"  {n:6s} {macro_f1(y, G[n].argmax(1)):.4f} / "
          f"{macro_f1(y, hungarian_assign(logn(G[n]), TRAIN_COUNTS)):.4f}")


def qf1(P, yy=y):
    return macro_f1(yy, hungarian_assign(logn(P), TRAIN_COUNTS)) if len(yy) == len(y) else None


def scaled_counts(n):
    raw = TRAIN_COUNTS.astype(np.float64) * n / TRAIN_COUNTS.sum()
    base = np.floor(raw).astype(np.int64)
    rem = n - base.sum()
    if rem > 0:
        base[np.argsort(-(raw - base))[:rem]] += 1
    return base


def qf1_sub(P, yy):
    return macro_f1(yy, hungarian_assign(logn(P), scaled_counts(len(yy))))


def search(idx=None, step=0.05):
    """grid over weights of ViT_A, ViT_B; CNN takes the rest"""
    grid = np.arange(0, 1.0001, step)
    best = (-1, None)
    for wa in grid:
        for wb in grid:
            if wa + wb > 1 + 1e-9:
                continue
            wc = 1 - wa - wb
            P = (wc * CNN + wa * A + wb * B) if idx is None else \
                (wc * CNN[idx] + wa * A[idx] + wb * B[idx])
            f = qf1(P) if idx is None else qf1_sub(P, y[idx])
            if f > best[0]:
                best = (f, (wc, wa, wb))
    return best


f_full, w_full = search()
print(f"\nfull-data optimum: CNN={w_full[0]:.2f} ViT_A={w_full[1]:.2f} ViT_B={w_full[2]:.2f} "
      f"-> OOF {f_full:.4f}")

print("\nnested CV (weight chosen inside each fold):")
skf = StratifiedKFold(5, shuffle=True, random_state=0)
outer = []
for ti, vi in skf.split(CNN, y):
    f, w = search(idx=ti)
    P = w[0] * CNN[vi] + w[1] * A[vi] + w[2] * B[vi]
    fv = qf1_sub(P, y[vi])
    outer.append(fv)
    print(f"  picked CNN={w[0]:.2f} A={w[1]:.2f} B={w[2]:.2f} (in-fold {f:.4f}) -> held-out {fv:.4f}")
print(f"nested estimate: {np.mean(outer):.4f} +- {np.std(outer):.4f}")

# simple equal-ish ensemble as a low-variance alternative
for label, w in [("equal 1/3 each", (1/3, 1/3, 1/3)),
                 ("CNN .4 A .3 B .3", (0.4, 0.3, 0.3)),
                 ("CNN .5 A .25 B .25", (0.5, 0.25, 0.25)),
                 ("CNN .3 A .3 B .4", (0.3, 0.3, 0.4))]:
    P = w[0] * CNN + w[1] * A + w[2] * B
    print(f"  {label:22s} OOF={qf1(P):.4f}")
