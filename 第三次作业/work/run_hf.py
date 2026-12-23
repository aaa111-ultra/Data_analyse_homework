"""Run strong HF CIFAR-10 models (ViT / ConvNeXt) on the homework data.

Usage:
  python run_hf.py --repo aaraki/vit-base-patch16-224-in21k-finetuned-cifar10 --sweep 0,200,350,500
  python run_hf.py --repo ... --sharp 350 --save hf_vit
"""
import os
import sys
import argparse
import time
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_package, load_train_labels, WORK, CLASS_NAMES, macro_f1

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

PROBS = os.path.join(WORK, "probs")


def sharpen_pils(pils, percent):
    if percent <= 0:
        return pils
    return [p.filter(ImageFilter.UnsharpMask(radius=1.0, percent=int(percent), threshold=2))
            for p in pils]


def to_pils(X):
    return [Image.fromarray(x) for x in X]


@torch.no_grad()
def infer(model, proc, X, percent, tta=True, bs=32, device="cpu"):
    pils = sharpen_pils(to_pils(X), percent)
    outs = []
    variants = [False, True] if tta else [False]
    for flip in variants:
        batch_logits = []
        for i in range(0, len(pils), bs):
            chunk = pils[i:i + bs]
            if flip:
                chunk = [p.transpose(Image.FLIP_LEFT_RIGHT) for p in chunk]
            inputs = proc(images=chunk, return_tensors="pt").to(device)
            batch_logits.append(model(**inputs).logits.float().cpu())
        outs.append(torch.cat(batch_logits))
    return torch.stack(outs).mean(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sharp", type=float, default=0)
    ap.add_argument("--sweep", default="")
    ap.add_argument("--n", type=int, default=0, help="subsample train for sweep")
    ap.add_argument("--save", default="")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.repo} ...", flush=True)
    proc = AutoImageProcessor.from_pretrained(args.repo)
    model = AutoModelForImageClassification.from_pretrained(args.repo).eval().to(device)

    # canonical order mapping
    id2label = model.config.id2label
    order = []
    for c in range(10):
        name = CLASS_NAMES[c]
        idx = [k for k, v in id2label.items() if v == name]
        order.append(int(idx[0]) if idx else c)
    print("label order:", order, flush=True)

    tr_ids, X = load_package("train")
    y = load_train_labels()

    if args.sweep:
        idx = np.arange(len(X))
        if args.n and args.n < len(X):
            rng = np.random.default_rng(0)
            idx = rng.choice(len(X), args.n, replace=False)
        Xs, ys = X[idx], y[idx]
        for p in [float(v) for v in args.sweep.split(",")]:
            t0 = time.time()
            L = infer(model, proc, Xs, p, tta=False, device=device)
            pred = np.array(order)[L.argmax(1)]
            print(f"  sharp={p:<5} acc={(pred==ys).mean():.4f} "
                  f"F1={macro_f1(ys, pred):.4f}  ({time.time()-t0:.0f}s)", flush=True)
        return

    te_ids, Xte = load_package("test")
    t0 = time.time()
    L_tr = infer(model, proc, X, args.sharp, tta=not args.no_tta, device=device)
    L_te = infer(model, proc, Xte, args.sharp, tta=not args.no_tta, device=device)
    pred = np.array(order)[L_tr.argmax(1)]
    print(f"train acc={(pred==y).mean():.4f} F1={macro_f1(y, pred):.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    if args.save:
        np.savez(os.path.join(PROBS, args.save + ".npz"), tr_logits=L_tr, te_logits=L_te,
                 order=np.array(order))
        print("saved", args.save)


if __name__ == "__main__":
    main()
