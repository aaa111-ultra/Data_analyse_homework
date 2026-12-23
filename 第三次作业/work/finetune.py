"""Fine-tune a CIFAR-10 pretrained backbone on the 378 homework images.

5-fold stratified CV -> honest OOF Macro-F1 + averaged test predictions.
"""
import os
import sys
import argparse
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (load_package, load_train_labels, WORK, TRAIN_COUNTS,
                    macro_f1, CIFAR_MEAN, CIFAR_STD)

REPO = os.path.join(WORK, "repo")
sys.path.insert(0, REPO)
import pytorch_cifar_models as pcm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold


class DS(Dataset):
    def __init__(self, X, y=None, train=False):
        self.X = X
        self.y = y
        self.train = train

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        im = self.X[i].astype(np.float32) / 255.0
        if self.train:
            # random crop with padding 4
            p = np.pad(im, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            y0, x0 = np.random.randint(0, 9, 2)
            im = p[y0:y0 + 32, x0:x0 + 32]
            if np.random.rand() < 0.5:
                im = im[:, ::-1]
            # light photometric jitter
            if np.random.rand() < 0.5:
                im = im * np.random.uniform(0.85, 1.15)
            if np.random.rand() < 0.3:
                im = im + np.random.uniform(-12, 12) / 255.0
            im = np.clip(im, 0, 1)
        im = (im - CIFAR_MEAN) / CIFAR_STD
        t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float()
        if self.y is None:
            return t
        return t, int(self.y[i])


def build(name):
    m = getattr(pcm, name)(pretrained=False)
    sd = torch.load(os.path.join(WORK, "weights", name + ".pt"), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return m


@torch.no_grad()
def predict(model, X, device, bs=128):
    model.eval()
    ds = DS(X)
    dl = DataLoader(ds, batch_size=bs, shuffle=False)
    out = []
    for xb in dl:
        out.append(model(xb.to(device)).float().cpu())
    return torch.cat(out).numpy()


def run_fold(name, Xtr, ytr, Xva, yva, Xte, epochs, lr, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(name).to(device)
    model.train()

    cls_cnt = np.bincount(ytr, minlength=10).astype(np.float64)
    w = (cls_cnt.sum() / (10 * np.maximum(cls_cnt, 1))) ** 0.5
    w = torch.tensor(w / w.mean(), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    dl = DataLoader(DS(Xtr, ytr, train=True), batch_size=64, shuffle=True, drop_last=False)
    best = (-1, None, -1)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            pv = predict(model, Xva, device)
            f1 = macro_f1(yva, pv.argmax(1))
            if f1 > best[0]:
                best = (f1, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    return best[0], best[2], predict(model, Xva, device), predict(model, Xte, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cifar10_resnet20")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sharp", type=float, default=0.0, help="unsharp percent; 0 = off")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_ids, X = load_package("train")
    y = load_train_labels()
    te_ids, Xte = load_package("test")

    if args.sharp > 0:
        from PIL import Image, ImageFilter
        def _sharp(A):
            return np.stack([np.array(Image.fromarray(im).filter(
                ImageFilter.UnsharpMask(radius=1.0, percent=int(args.sharp), threshold=2)))
                for im in A]).astype(np.uint8)
        X, Xte = _sharp(X), _sharp(Xte)
        print(f"sharpened inputs (percent={args.sharp})", flush=True)

    oof = np.zeros((len(X), 10), dtype=np.float32)
    te_acc = np.zeros((len(Xte), 10), dtype=np.float64)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    t0 = time.time()
    scores = []
    for k, (ti, vi) in enumerate(skf.split(X, y)):
        f1, ep, pv, pt = run_fold(args.model, X[ti], y[ti], X[vi], y[vi], Xte,
                                  args.epochs, args.lr, device, args.seed + k)
        oof[vi] = pv
        te_acc += pt / args.folds
        scores.append(f1)
        print(f"fold {k}: best macroF1={f1:.4f} @ep{ep}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\nOOF macroF1 = {macro_f1(y, oof.argmax(1)):.4f}   acc={(oof.argmax(1)==y).mean():.4f}")
    print(f"fold mean {np.mean(scores):.4f} +- {np.std(scores):.4f}")

    tag = f"{args.model}_e{args.epochs}_lr{args.lr}_s{int(args.sharp)}"
    np.savez(os.path.join(WORK, "probs", f"ft_{tag}.npz"),
             tr_logits=np.log(np.clip(oof, 1e-12, None)),
             te_logits=np.log(np.clip(te_acc, 1e-12, None)), oof=oof)
    print("saved", os.path.join(WORK, "probs", f"ft_{tag}.npz"))


if __name__ == "__main__":
    main()
