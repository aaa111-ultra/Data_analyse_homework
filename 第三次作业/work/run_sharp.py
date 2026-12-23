"""Run all pretrained CNNs on sharpened inputs, then build the final submission."""
import os
import sys
import glob
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load_package, load_train_labels, WORK, TRAIN_COUNTS,
                    CLASS_NAMES, macro_f1, per_class_f1, softmax,
                    hungarian_assign, CIFAR_MEAN, CIFAR_STD)

REPO = os.path.join(WORK, "repo")
sys.path.insert(0, REPO)
import pytorch_cifar_models as pcm
import torch

MEAN = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
RADIUS, PERCENT = 1.0, 350
PROBS = os.path.join(WORK, "probs")

MODELS = ["cifar10_resnet20", "cifar10_resnet44", "cifar10_resnet56",
          "cifar10_vgg13_bn", "cifar10_vgg16_bn", "cifar10_repvgg_a0",
          "cifar10_mobilenetv2_x1_4", "cifar10_shufflenetv2_x2_0"]


def sharpen(X):
    return np.stack([np.array(Image.fromarray(im).filter(
        ImageFilter.UnsharpMask(radius=RADIUS, percent=PERCENT, threshold=2))) for im in X]).astype(np.uint8)


def load(name):
    m = getattr(pcm, name)(pretrained=False)
    sd = torch.load(os.path.join(WORK, "weights", name + ".pt"), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    m.eval()
    return m


@torch.no_grad()
def probs(model, X, flip=False, bs=128):
    x = (X.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    if flip:
        x = x[:, :, :, ::-1].copy()
    t = (torch.from_numpy(np.ascontiguousarray(x)) - MEAN) / STD
    return torch.cat([model(t[i:i + bs]).softmax(1) for i in range(0, len(t), bs)]).numpy()


def logn(x):
    return np.log(np.clip(x, 1e-12, None))


def main():
    tr_ids, X = load_package("train")
    te_ids, Xte = load_package("test")
    y = load_train_labels()
    Xs, Xtes = sharpen(X), sharpen(Xte)

    zs_tr, zs_te = [], []
    for name in MODELS:
        dst = os.path.join(PROBS, f"sharp_{name}.npz")
        if os.path.exists(dst):
            d = np.load(dst)
            p_tr, p_te = d["tr"], d["te"]
        else:
            t0 = time.time()
            m = load(name)
            p_tr = (probs(m, Xs) + probs(m, Xs, True)) / 2
            p_te = (probs(m, Xtes) + probs(m, Xtes, True)) / 2
            np.savez(dst, tr=p_tr, te=p_te)
            print(f"  {name:30s} acc={(p_tr.argmax(1)==y).mean():.4f} "
                  f"F1={macro_f1(y,p_tr.argmax(1)):.4f} ({time.time()-t0:.0f}s)", flush=True)
            del m
        zs_tr.append(log(p_tr) if False else p_tr)
        zs_te.append(p_te)

    ZS_tr = np.mean(zs_tr, 0)
    ZS_te = np.mean(zs_te, 0)
    print(f"\nSHARP zero-shot ensemble: acc={(ZS_tr.argmax(1)==y).mean():.4f} "
          f"F1={macro_f1(y, ZS_tr.argmax(1)):.4f}")

    ft_files = sorted(glob.glob(os.path.join(PROBS, "ft_*.npz")))
    FT_tr = np.mean([np.load(f)["oof"] for f in ft_files], 0)
    FT_te = np.mean([np.exp(np.load(f)["te_logits"]) for f in ft_files], 0)

    best = (-1, None)
    for w in np.arange(0, 1.01, 0.05):
        P = w * FT_tr + (1 - w) * ZS_tr
        f1p = macro_f1(y, P.argmax(1))
        f1h = macro_f1(y, hungarian_assign(logn(P), TRAIN_COUNTS))
        print(f"  w_ft={w:.2f}  plain={f1p:.4f}  +quota={f1h:.4f}")
        if f1h > best[0]:
            best = (f1h, w)

    f1_best, w = best
    print(f"\n>>> best w_ft={w:.2f} OOF macroF1={f1_best:.4f}")
    P_te = w * FT_te + (1 - w) * ZS_te
    pred = hungarian_assign(logn(P_te), TRAIN_COUNTS)
    pd.DataFrame({"image_id": te_ids, "label": pred}).to_csv(
        os.path.join(WORK, "submission.csv"), index=False)
    print("wrote submission.csv")

    P_tr = w * FT_tr + (1 - w) * ZS_tr
    ph = hungarian_assign(logn(P_tr), TRAIN_COUNTS)
    print("\nper-class F1 (OOF):")
    for c in range(10):
        print(f"  {CLASS_NAMES[c]:11s} n={TRAIN_COUNTS[c]:3d} F1={per_class_f1(y, ph)[c]:.3f}")


if __name__ == "__main__":
    main()
