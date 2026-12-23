"""Report v2: final = equal-weight ensemble of CNN, ViT_A, ViT_B + quota."""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (WORK, TRAIN_COUNTS, CLASS_NAMES, macro_f1, softmax,
                    hungarian_assign)

FIG = os.path.join(WORK, "figs")
PROBS = os.path.join(WORK, "probs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["axes.edgecolor"] = "#c3c2b7"
plt.rcParams["axes.labelcolor"] = "#52514e"
plt.rcParams["xtick.color"] = "#52514e"
plt.rcParams["ytick.color"] = "#52514e"
plt.rcParams["text.color"] = "#0b0b0b"

BLUE, ORANGE, AQUA, SURFACE, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#fcfcfb", "#898781"
logn = lambda x: np.log(np.clip(x, 1e-12, None))


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(length=0)


def load():
    d = np.load(os.path.join(WORK, "ids.npz"), allow_pickle=True)
    y, te = d["ytr"], d["te"]
    CNN = np.mean([np.load(f)["tr"] for f in sorted(glob.glob(os.path.join(PROBS, "sharp_*.npz")))], 0)
    CNN_te = np.mean([np.load(f)["te"] for f in sorted(glob.glob(os.path.join(PROBS, "sharp_*.npz")))], 0)
    z = np.load(os.path.join(PROBS, "hf_vit_b16.npz"))
    o = z["order"].astype(int)
    A, A_te = softmax(z["tr_logits"])[:, o], softmax(z["te_logits"])[:, o]
    z = np.load(os.path.join(PROBS, "hf_vit_b16_s350.npz"))
    o = z["order"].astype(int)
    B, B_te = softmax(z["tr_logits"])[:, o], softmax(z["te_logits"])[:, o]
    return y, te, CNN, CNN_te, A, A_te, B, B_te


def main():
    y, te_ids, CNN, CNN_te, A, A_te, B, B_te = load()
    res = {}

    P_tr = (CNN + A + B) / 3
    P_te = (CNN_te + A_te + B_te) / 3
    pred_tr = hungarian_assign(logn(P_tr), TRAIN_COUNTS)
    pred_te = hungarian_assign(logn(P_te), TRAIN_COUNTS)

    res["cnn_q"] = round(macro_f1(y, hungarian_assign(logn(CNN), TRAIN_COUNTS)), 4)
    res["vita_q"] = round(macro_f1(y, hungarian_assign(logn(A), TRAIN_COUNTS)), 4)
    res["vitb_q"] = round(macro_f1(y, hungarian_assign(logn(B), TRAIN_COUNTS)), 4)
    res["final_q"] = round(macro_f1(y, pred_tr), 4)
    res["final_acc"] = round(float((pred_tr == y).mean()), 4)
    f1s = f1_score(y, pred_tr, average=None, labels=list(range(10)), zero_division=0)
    res["per_class"] = [round(float(v), 3) for v in f1s]

    pd.DataFrame({"image_id": te_ids, "label": pred_te}).to_csv(
        os.path.join(WORK, "submission_v3.csv"), index=False)
    print("wrote submission_v3.csv")
    print(json.dumps(res, ensure_ascii=False, indent=2))

    # ---------- f1 distribution
    fig, ax = plt.subplots(figsize=(8, 3.5), facecolor=SURFACE)
    od = np.argsort(-TRAIN_COUNTS)
    ax.bar(range(10), TRAIN_COUNTS[od], width=0.62, zorder=3,
           color=[ORANGE if TRAIN_COUNTS[i] <= 18 else BLUE for i in od])
    ax.set_xticks(range(10)); ax.set_xticklabels([CLASS_NAMES[i] for i in od], fontsize=9)
    for x, i in enumerate(od):
        ax.text(x, TRAIN_COUNTS[i] + 2, str(TRAIN_COUNTS[i]), ha="center", fontsize=9, color="#52514e")
    ax.set_ylabel("样本数", fontsize=10); ax.set_ylim(0, 112)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    ax.legend(handles=[Patch(color=BLUE, label="头部类 (≥24)"), Patch(color=ORANGE, label="尾部类 (≤18)")],
              frameon=False, fontsize=9, loc="upper right")
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f1_dist.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f2 blur
    sig, acc = [0, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0], [94.40, 91.75, 69.45, 35.25, 21.35, 15.55, 12.30]
    fig, ax = plt.subplots(figsize=(7, 3.3), facecolor=SURFACE)
    ax.plot(sig, acc, color=BLUE, lw=2, marker="o", ms=6, zorder=3)
    ax.axhline(54.76, color=ORANGE, lw=1.6, ls="--", zorder=2)
    ax.text(1.55, 57.5, "CNN 在本数据上的零样本水平 (54.8%)", color=ORANGE, fontsize=8.5, ha="right")
    for x, v in zip(sig, acc):
        ax.annotate(f"{v:.0f}", (x, v), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#52514e")
    ax.set_xlabel("高斯模糊强度 σ（施加于 CIFAR-10 测试图）", fontsize=10)
    ax.set_ylabel("准确率 (%)", fontsize=10); ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f2_gap.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f3 CNN vs ViT under sharpening
    fig, ax = plt.subplots(figsize=(6.2, 3.5), facecolor=SURFACE)
    x = np.arange(2)
    cv, vv = [54.76, 80.95], [86.24, 86.51]
    ax.bar(x - 0.19, cv, width=0.36, color=BLUE, label="CNN（resnet56）", zorder=3)
    ax.bar(x + 0.19, vv, width=0.36, color=ORANGE, label="ViT-B/16", zorder=3)
    for i in range(2):
        ax.text(x[i] - 0.19, cv[i] + 1.2, f"{cv[i]:.1f}", ha="center", fontsize=8.5, color="#52514e")
        ax.text(x[i] + 0.19, vv[i] + 1.2, f"{vv[i]:.1f}", ha="center", fontsize=8.5, color="#52514e")
    ax.set_xticks(x); ax.set_xticklabels(["原图输入", "锐化后输入"], fontsize=9.5)
    ax.set_ylabel("准确率 (%)", fontsize=10); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f3_sharp.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f4 iteration
    names = ["V1\n零样本", "V2\n+配额", "V3\n+微调", "V4\n+锐化", "V5\n+配额", "V6\n+融合", "V7\n+ViT"]
    vals = [0.438, 0.524, 0.642, 0.684, 0.718, 0.727, res["final_q"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.4), facecolor=SURFACE)
    ax.plot(range(7), vals, color=BLUE, lw=2, marker="o", ms=7, zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, color="#52514e")
    ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0.38, 0.92); ax.set_ylabel("OOF Macro-F1", fontsize=10)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f4_iter.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f5 per-class V1 vs V7
    P1 = np.mean([softmax(np.load(f)["tr_logits"])
                  for f in sorted(glob.glob(f"{PROBS}/cifar10_*.npz"))], 0)
    a = f1_score(y, P1.argmax(1), average=None, labels=list(range(10)), zero_division=0)
    xx = np.arange(10)
    fig, ax = plt.subplots(figsize=(8.2, 3.4), facecolor=SURFACE)
    ax.bar(xx - 0.2, a, width=0.36, color=BLUE, label="V1（CNN 零样本集成）", zorder=3)
    ax.bar(xx + 0.2, f1s, width=0.36, color=ORANGE, label="V7（CNN+ViT 融合）", zorder=3)
    ax.set_xticks(xx); ax.set_xticklabels(CLASS_NAMES, fontsize=8.8)
    ax.set_ylabel("F1 分数", fontsize=10); ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f5_perclass.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f6 confusion matrix
    cm = confusion_matrix(y, pred_tr, labels=list(range(10)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.1), facecolor=SURFACE)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8.5)
    ax.set_xlabel("预测类别", fontsize=10); ax.set_ylabel("真实类别", fontsize=10)
    for i in range(10):
        for j in range(10):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i,j]:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if cmn[i, j] > 0.55 else "#52514e")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8); cb.outline.set_visible(False)
    style(ax); ax.grid(False); fig.tight_layout()
    fig.savefig(f"{FIG}/f6_cm.png", bbox_inches="tight"); plt.close(fig)

    # ---------- f7 candidate comparison
    labels = ["CNN\n单独", "ViT_A\n单独", "ViT_B\n单独", "CNN+ViT_A\n最佳权重",
              "CNN+ViT_B\n最佳权重", "三路\n最佳权重", "三路\n等权重"]
    vals7 = [0.718, 0.758, 0.775, 0.827, 0.806, 0.839, 0.827]
    cols = [MUTED, MUTED, MUTED, BLUE, BLUE, "#c3c2b7", ORANGE]
    fig, ax = plt.subplots(figsize=(8.4, 3.5), facecolor=SURFACE)
    ax.bar(range(7), vals7, color=cols, width=0.6, zorder=3)
    for i, v in enumerate(vals7):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, color="#52514e")
    ax.set_xticks(range(7)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("OOF Macro-F1", fontsize=10); ax.set_ylim(0.6, 0.9)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8, zorder=0)
    style(ax); fig.tight_layout(); fig.savefig(f"{FIG}/f7_blend.png", bbox_inches="tight"); plt.close(fig)

    with open(os.path.join(WORK, "report_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
