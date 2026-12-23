# -*- coding: utf-8 -*-
"""
KNN 实验：k = 3 / 5 / 7 / 11
- 其余参数完全一致
- 每个 k 在 test 上统计：预测耗时（预热后重复 200 次取均值与标准差）与准确率
输出 outputs/knn_results.json、outputs/fig_knn.png
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"

SEED = 42  # KNN 无随机性；全项目统一记录
K_LIST = [3, 5, 7, 11]
REPEATS = 200

# ---------- 数据 ----------
train = pd.read_csv(OUT / "features_train.csv")
test = pd.read_csv(OUT / "features_test.csv")
y_train = train.pop("Survived").to_numpy()
X_train = train.to_numpy(dtype=float)
X_test = test.to_numpy(dtype=float)
FEATURES = list(train.columns)

ground_truth = pd.read_csv(BASE / "titanic_teacher_test_ground_truth.csv")["Survived"].to_numpy()
assert len(ground_truth) == len(X_test) == 446
y_test = ground_truth
baseline = max(np.mean(y_test == 0), np.mean(y_test == 1))
print(f"train={X_train.shape}  test={X_test.shape}  majority baseline={baseline:.4f}")

# ---------- 实验 ----------
results = []
for k in K_LIST:
    clf = KNeighborsClassifier(
        n_neighbors=k,
        weights="uniform",
        algorithm="brute",
        metric="minkowski",
        p=2,
        n_jobs=1,
    )
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    clf.predict(X_test)  # 预热，丢弃

    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        pred = clf.predict(X_test)
        times.append(time.perf_counter() - t0)

    acc = float(accuracy_score(y_test, pred))
    row = {
        "k": k,
        "accuracy": acc,
        "correct": int(round(acc * len(y_test))),
        "time_mean_s": float(np.mean(times)),
        "time_std_s": float(np.std(times, ddof=0)),
        "time_min_s": float(np.min(times)),
        "fit_time_s": float(fit_time),
        "predictions": pred.tolist(),
    }
    results.append(row)
    print(
        f"k={k:2d}  acc={acc:.4f}  predict={row['time_mean_s'] * 1000:.3f} ms "
        f"(±{row['time_std_s'] * 1000:.3f})  fit={fit_time * 1000:.2f} ms"
    )

best = sorted(results, key=lambda r: (-r["accuracy"], r["time_mean_s"]))[0]
print(f"best k = {best['k']} (accuracy first, then time)")

payload = {
    "seed": SEED,
    "model": "KNeighborsClassifier",
    "params": {
        "weights": "uniform",
        "algorithm": "brute",
        "metric": "minkowski",
        "p": 2,
        "n_jobs": 1,
        "repeats": REPEATS,
    },
    "train_rows": int(X_train.shape[0]),
    "test_rows": int(X_test.shape[0]),
    "features": FEATURES,
    "majority_baseline": float(baseline),
    "best_k": int(best["k"]),
    "results": results,
}
with open(OUT / "knn_results.json", "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)

# ---------- 图 ----------
BLUE = "#2a78d6"
MUTED = "#898781"
GRID = "#e1e0d9"
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#fcfcfb"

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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), dpi=220)
fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.17, wspace=0.33)

ks = [r["k"] for r in results]
accs = [r["accuracy"] for r in results]
tmean = [r["time_mean_s"] * 1000 for r in results]
tstd = [r["time_std_s"] * 1000 for r in results]

# (a) accuracy
ax1.plot(ks, accs, color=BLUE, linewidth=2.0, marker="o", markersize=7,
         markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3)
ax1.axhline(baseline, color=MUTED, linewidth=0.9, zorder=2)
ax1.text(ks[0], baseline, "  多数类基线 61.7%", va="bottom", ha="left",
         fontsize=8, color=INK2)
lo = min(min(accs), baseline) - 0.06
hi = max(accs) + 0.05
ax1.set_ylim(max(0.5, lo), min(1.0, hi))
ax1.set_xticks(ks)
ax1.set_xlabel("k（近邻数）")
ax1.set_ylabel("test 准确率")
ax1.set_title("（a）准确率", fontsize=10.5, color=INK, pad=8)
ax1.grid(axis="y")
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

best_point = next(r for r in results if r["k"] == best["k"])
ax1.annotate(
    f"k={best['k']}，{best['accuracy']:.4f}",
    xy=(best_point["k"], best_point["accuracy"]),
    xytext=(0, 11), textcoords="offset points",
    ha="center", va="bottom", fontsize=8.5, color=INK,
)

# (b) prediction time
ax2.errorbar(ks, tmean, yerr=tstd, fmt="o", color=BLUE, ecolor=INK2,
             elinewidth=1.0, capsize=3, capthick=1.0, markersize=7,
             markeredgecolor=SURFACE, markeredgewidth=2.0, zorder=3)
ax2.set_xticks(ks)
ax2.set_xlabel("k（近邻数）")
ax2.set_ylabel("test 预测耗时 / ms")
ax2.set_ylim(0, max(tmean) * 1.35 + 0.05)
ax2.set_title(f"（b）预测耗时（均值 ± 标准差，{REPEATS} 次）", fontsize=10.5, color=INK, pad=8)
ax2.grid(axis="y")
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

fig.savefig(OUT / "fig_knn.png", bbox_inches="tight")
plt.close(fig)
print("saved", OUT / "fig_knn.png")
