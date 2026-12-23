"""Shared utilities: data loading, CIFAR-10 parsing, metrics, post-processing."""
import os
import pickle
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "student_package")
WORK = os.path.join(ROOT, "work")

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
TRAIN_COUNTS = np.array([56, 100, 42, 10, 24, 13, 18, 8, 75, 32], dtype=np.int64)

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


# ---------------------------------------------------------------- package data
def load_package(split):
    """Return (ids, uint8 array [N,32,32,3]) for 'train' or 'test'."""
    d = os.path.join(PKG, split)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
    ids = [f[:-4] for f in files]
    arr = np.stack([
        np.array(Image.open(os.path.join(d, f)).convert("RGB"), dtype=np.uint8)
        for f in files
    ])
    return ids, arr


def load_train_labels():
    import csv
    with open(os.path.join(PKG, "train.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lab = {r["image_id"]: int(r["label"]) for r in rows}
    ids, _ = load_package("train")
    return np.array([lab[i] for i in ids], dtype=np.int64)


# ---------------------------------------------------------------- CIFAR-10 raw
def _unpickle(path):
    with open(path, "rb") as fo:
        return pickle.load(fo, encoding="bytes")


def load_cifar10(cifar_dir):
    """Parse the python-format CIFAR-10 directory -> (Xtr, ytr, Xte, yte)."""
    X, y = [], []
    for i in range(1, 6):
        d = _unpickle(os.path.join(cifar_dir, f"data_batch_{i}"))
        X.append(d[b"data"])
        y.append(np.array(d[b"labels"]))
    Xtr = np.concatenate(X).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    ytr = np.concatenate(y)
    d = _unpickle(os.path.join(cifar_dir, "test_batch"))
    Xte = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    yte = np.array(d[b"labels"])
    return Xtr, ytr, Xte, yte


# ---------------------------------------------------------------- metrics
def macro_f1(y_true, y_pred, n_class=10):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average="macro", labels=list(range(n_class)), zero_division=0)


def per_class_f1(y_true, y_pred, n_class=10):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, average=None, labels=list(range(n_class)), zero_division=0)


# ---------------------------------------------------------------- post-processing
def prior_logit_adjust(logits, train_counts, tau=1.0):
    """Subtract tau * log(prior) from logits (Menon et al. logit adjustment)."""
    logits = np.asarray(logits, dtype=np.float64)
    prior = np.asarray(train_counts, dtype=np.float64)
    prior = prior / prior.sum()
    return logits - tau * np.log(prior + 1e-12)


def softmax(z, axis=1):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sinkhorn(logp, target_counts, n_iter=200, eps=1e-9):
    """Soft balanced coupling. logp: [N,C] log-probabilities. Returns [N,C] matrix
    with row sums 1 and column sums target_counts/N (approximately)."""
    N, C = logp.shape
    K = np.exp(logp - logp.max())
    r = np.ones(N) / N
    c = np.asarray(target_counts, dtype=np.float64) / float(N)
    u = np.ones(N)
    v = np.ones(C)
    for _ in range(n_iter):
        u = r / (K @ v + eps)
        v = c / (K.T @ u + eps)
    P = (u[:, None] * K) * v[None, :]
    return P


def hungarian_assign(logp, target_counts):
    """Hard assignment maximising total log-prob subject to exact class counts."""
    from scipy.optimize import linear_sum_assignment
    N, C = logp.shape
    counts = np.asarray(target_counts, dtype=np.int64)
    assert counts.sum() == N, (counts.sum(), N)
    cols = np.repeat(np.arange(C), counts)
    cost = -logp[:, cols]
    rows, col_idx = linear_sum_assignment(cost)
    out = np.empty(N, dtype=np.int64)
    out[rows] = cols[col_idx]
    return out


# ---------------------------------------------------------------- tensor helpers
def to_numpy_chw(x):
    """[N,32,32,3] uint8 -> [N,3,32,32] float32 in [0,1]."""
    return (np.asarray(x, dtype=np.float32) / 255.0).transpose(0, 3, 1, 2)
