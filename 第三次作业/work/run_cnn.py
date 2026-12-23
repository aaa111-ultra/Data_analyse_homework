"""Run CIFAR-10 pretrained CNNs (chenyaofo/pytorch-cifar-models) on the homework data.

Saves raw logits (clean + hflip-averaged) for train and test splits.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_package, load_train_labels, WORK, CIFAR_MEAN, CIFAR_STD

import torch
import torch.nn.functional as F

REPO = os.path.join(WORK, "repo")
WEIGHTS = os.path.join(WORK, "weights")
OUT = os.path.join(WORK, "probs")
sys.path.insert(0, REPO)
import pytorch_cifar_models as pcm

MODELS = [
    "cifar10_repvgg_a2",
    "cifar10_repvgg_a0",
    "cifar10_vgg16_bn",
    "cifar10_vgg13_bn",
    "cifar10_resnet56",
    "cifar10_resnet44",
    "cifar10_mobilenetv2_x1_4",
    "cifar10_shufflenetv2_x2_0",
]


def load_model(name, device):
    model = getattr(pcm, name)(pretrained=False)
    path = os.path.join(WEIGHTS, name + ".pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval().to(device)
    return model


def prep(x_uint8, flip=False):
    x = x_uint8.astype(np.float32) / 255.0
    x = x.transpose(0, 3, 1, 2)
    if flip:
        x = x[:, :, :, ::-1].copy()
    t = torch.from_numpy(np.ascontiguousarray(x))
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def predict(model, x_uint8, device, batch=64, tta=True):
    outs = []
    for flip in ([False, True] if tta else [False]):
        xb_all = prep(x_uint8, flip=flip)
        logits = []
        for i in range(0, len(xb_all), batch):
            xb = xb_all[i:i + batch].to(device)
            logits.append(model(xb).float().cpu())
        outs.append(torch.cat(logits))
    return torch.stack(outs).mean(0).numpy()


def main():
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")

    tr_ids, Xtr = load_package("train")
    te_ids, Xte = load_package("test")
    ytr = load_train_labels()
    np.savez(os.path.join(WORK, "ids.npz"), tr=np.array(tr_ids), te=np.array(te_ids), ytr=ytr)

    only = sys.argv[1:] or MODELS
    for name in only:
        dst = os.path.join(OUT, name + ".npz")
        if os.path.exists(dst):
            print(f"skip {name} (exists)")
            continue
        t0 = time.time()
        model = load_model(name, device)
        p_tr = predict(model, Xtr, device)
        p_te = predict(model, Xte, device)
        np.savez(dst, tr_logits=p_tr, te_logits=p_te)
        acc = (p_tr.argmax(1) == ytr).mean()
        print(f"{name}: train-acc={acc:.4f}  ({time.time()-t0:.1f}s)")
        del model


if __name__ == "__main__":
    main()
