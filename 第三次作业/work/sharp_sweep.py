"""Sweep unsharp-mask radius/percent more aggressively."""
import os
import sys
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_package, load_train_labels, WORK, CIFAR_MEAN, CIFAR_STD, macro_f1

REPO = os.path.join(WORK, "repo")
sys.path.insert(0, REPO)
import pytorch_cifar_models as pcm
import torch

MEAN = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)


def load(name):
    m = getattr(pcm, name)(pretrained=False)
    sd = torch.load(os.path.join(WORK, "weights", name + ".pt"), map_location="cpu", weights_only=True)
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    m.eval()
    return m


@torch.no_grad()
def probs(model, X, flip=False):
    x = (X.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    if flip:
        x = x[:, :, :, ::-1].copy()
    t = (torch.from_numpy(np.ascontiguousarray(x)) - MEAN) / STD
    return torch.cat([model(t[i:i + 128]).softmax(1) for i in range(0, len(t), 128)]).numpy()


def sharpen(X, radius, percent):
    return np.stack([np.array(Image.fromarray(im).filter(
        ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))) for im in X]).astype(np.uint8)


tr_ids, X = load_package("train")
y = load_train_labels()
m = load("cifar10_resnet56")

print("radius x percent grid (acc / macroF1):")
best = None
for radius in [1.0, 1.5, 2.0, 3.0]:
    for percent in [250, 350, 450, 600, 800]:
        Xs = sharpen(X, radius, percent)
        P = (probs(m, Xs) + probs(m, Xs, True)) / 2
        a = (P.argmax(1) == y).mean()
        f1 = macro_f1(y, P.argmax(1))
        print(f"  r={radius} p={percent:<4} acc={a:.4f} macroF1={f1:.4f}", flush=True)
        if best is None or a > best[0]:
            best = (a, f1, radius, percent)
print(f"\nBEST acc={best[0]:.4f} macroF1={best[1]:.4f} radius={best[2]} percent={best[3]}")
