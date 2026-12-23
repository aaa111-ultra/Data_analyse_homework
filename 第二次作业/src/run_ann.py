# -*- coding: utf-8 -*-
"""
自建神经网络（纯 numpy，不调用任何现成网络）
结构：15 -> 16 (ReLU) -> 8 (ReLU) -> 1 (Sigmoid)
损失：二元交叉熵（均值）
优化：全批量梯度下降
学习率：0.1 / 0.01 / 0.001 / 0.0001，其余设置完全相同，各训练一次
输出 outputs/ann_results.json、outputs/fig_ann_loss.png
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"

SEED = 42
EPOCHS = 5000
HIDDEN = (16, 8)
LR_LIST = [0.1, 0.01, 0.001, 0.0001]
EPS = 1e-12

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
GRID = "#e1e0d9"
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#fcfcfb"

# ---------- 数据 ----------
train = pd.read_csv(OUT / "features_train.csv")
test = pd.read_csv(OUT / "features_test.csv")
y_train = train.pop("Survived").to_numpy(dtype=float).reshape(-1, 1)
X_train = train.to_numpy(dtype=float)
X_test = test.to_numpy(dtype=float)
FEATURES = list(train.columns)

ground_truth = pd.read_csv(BASE / "titanic_teacher_test_ground_truth.csv")["Survived"].to_numpy()
assert len(ground_truth) == len(X_test) == 446
y_test = ground_truth.reshape(-1, 1).astype(float)
print(f"train={X_train.shape}  test={X_test.shape}")


# ---------- 网络 ----------
def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def init_params(seed: int) -> dict[str, np.ndarray]:
    """隐层 He 初始化，输出层 Xavier 初始化；偏置为 0。"""
    rng = np.random.default_rng(seed)
    sizes = [X_train.shape[1], *HIDDEN, 1]
    params = {}
    for i in range(len(sizes) - 1):
        fan_in, fan_out = sizes[i], sizes[i + 1]
        std = np.sqrt(2.0 / fan_in) if i < len(sizes) - 2 else np.sqrt(1.0 / fan_in)
        params[f"W{i + 1}"] = rng.normal(0.0, std, size=(fan_in, fan_out))
        params[f"b{i + 1}"] = np.zeros((1, fan_out))
    return params


def forward(params: dict[str, np.ndarray], X: np.ndarray):
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]
    W3, b3 = params["W3"], params["b3"]

    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ W2 + b2
    a2 = np.maximum(z2, 0.0)
    z3 = a2 @ W3 + b3
    p = sigmoid(z3)
    cache = (X, z1, a1, z2, a2, z3, p)
    return p, cache


def bce(y: np.ndarray, p: np.ndarray) -> float:
    return float(-np.mean(y * np.log(p + EPS) + (1.0 - y) * np.log(1.0 - p + EPS)))


def backward(params: dict[str, np.ndarray], cache, y: np.ndarray) -> dict[str, np.ndarray]:
    X, z1, a1, z2, a2, z3, p = cache
    n = X.shape[0]

    dz3 = (p - y) / n
    dW3 = a2.T @ dz3
    db3 = dz3.sum(axis=0, keepdims=True)

    da2 = dz3 @ params["W3"].T
    dz2 = da2 * (z2 > 0)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


def predict(params: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    p, _ = forward(params, X)
    return (p >= 0.5).astype(int).ravel()


def train_one(lr: float, initial: dict[str, np.ndarray]) -> dict:
    params = copy.deepcopy(initial)
    losses: list[float] = []
    diverged = False
    t0 = time.process_time()  # CPU 时间，避免机器负载造成的墙钟波动

    for epoch in range(EPOCHS):
        p, cache = forward(params, X_train)
        loss = bce(y_train, p)
        losses.append(loss)
        if not np.isfinite(loss):
            diverged = True
            print(f"  lr={lr}: diverged at epoch {epoch}")
            break
        grads = backward(params, cache, y_train)
        for key in params:
            params[key] -= lr * grads[key]

    train_time = time.process_time() - t0
    train_acc = float(accuracy_score(y_train.ravel(), predict(params, X_train)))
    test_pred = predict(params, X_test)
    test_acc = float(accuracy_score(y_test.ravel(), test_pred))

    predict(params, X_test)  # 预热
    predict_times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        predict(params, X_test)
        predict_times.append(time.perf_counter() - t0)

    return {
        "lr": lr,
        "losses": losses,
        "epochs_run": len(losses),
        "final_loss": float(losses[-1]) if losses else float("nan"),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "diverged": diverged,
        "train_time_s": float(train_time),
        "predict_time_mean_s": float(np.mean(predict_times)),
        "predict_time_std_s": float(np.std(predict_times, ddof=0)),
        "predict_time_min_s": float(np.min(predict_times)),
        "predictions": test_pred.tolist(),
    }


# ---------- 实验 ----------
initial_params = init_params(SEED)  # 四组共用同一初始化
runs = []
for lr in LR_LIST:
    print(f"training lr={lr} ...")
    run = train_one(lr, initial_params)
    runs.append(run)
    print(
        f"  epochs={run['epochs_run']:4d}  final_loss={run['final_loss']:.4f}  "
        f"train_acc={run['train_accuracy']:.4f}  test_acc={run['test_accuracy']:.4f}  "
        f"predict={run['predict_time_mean_s'] * 1000:.2f} ms  "
        f"train={run['train_time_s']:.2f}s"
    )

payload = {
    "seed": SEED,
    "architecture": {
        "input": int(X_train.shape[1]),
        "hidden": list(HIDDEN),
        "hidden_activation": "ReLU",
        "output": "Sigmoid",
        "loss": "binary cross-entropy (mean)",
    },
    "optimizer": "full-batch gradient descent",
    "epochs": EPOCHS,
    "initialization": "He (hidden), Xavier (output), zero bias, same seed for all runs",
    "learning_rates": LR_LIST,
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
    "features": FEATURES,
    "runs": runs,
}
with open(OUT / "ann_results.json", "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False)

# ---------- 图 ----------
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "font.size": 9.5,
})

fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=220)
fig.subplots_adjust(left=0.095, right=0.985, top=0.9, bottom=0.27)

colors = [BLUE, ORANGE, AQUA, YELLOW]
for run, color in zip(runs, colors):
    ax.plot(np.arange(1, len(run["losses"]) + 1), run["losses"],
            color=color, linewidth=2.0, label=f"lr = {run['lr']}")

ax.set_xlabel("训练轮次（epoch）")
ax.set_ylabel("训练集交叉熵损失")
ax.set_title("四组学习率的训练集 loss 曲线", fontsize=11, color=INK, pad=10)
ax.grid(axis="y")
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
          ncol=4, fontsize=8.5, labelcolor=INK2, handlelength=1.8,
          columnspacing=2.0)

# 端点直接标注，避免仅靠颜色识别
for run, color in zip(runs, colors):
    y = run["losses"][-1]
    offset = {"0.1": 10, "0.01": -3, "0.001": -14, "0.0001": 10}[str(run["lr"])]
    ax.annotate(f"lr={run['lr']}", xy=(len(run["losses"]), y),
                xytext=(6, offset), textcoords="offset points",
                fontsize=7.8, color=INK2, va="center")

fig.savefig(OUT / "fig_ann_loss.png", bbox_inches="tight")
plt.close(fig)
print("saved", OUT / "fig_ann_loss.png")
