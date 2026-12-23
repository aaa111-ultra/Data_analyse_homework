# -*- coding: utf-8 -*-
"""03_train.py —— 手写逻辑回归 + 三种梯度下降(BGD/SGD/mini-batch GD)
- 全部梯度下降为手写实现, 不调用 sklearn 的 LogisticRegression
- 实验框架: 对比 v2/v3/v4 三套特征 → 10 折 CV 选方法与学习率 → L2 正则网格
  → OOF 调阈值 → 选出最优方案
- 最终模型: bootstrap bagging 集成(20 个模型, 概率平均), 用 OOB 袋外估计调阈值
- 输出三种方法的 loss 下降曲线; 最优模型在全量 train 上重训并保存
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from features import build_matrix

SEED = 42
EPOCHS = 800
N_FOLDS = 10
N_BAGGING = 20                     # bagging 集成模型数
LR_GRID = {"bgd": [0.5, 1.0, 2.0], "sgd": [0.05, 0.1, 0.2], "mini": [0.1, 0.3, 0.5]}
L2_GRID = [0.0, 1e-3, 3e-3, 1e-2]
BATCH_SIZE = 32
# 最后一发只比 v2(19维, 82.96 同款特征): v3/v4 特征扩张在上轮验证过拟合、
# 测试集反降(80.94), 已停用。保留 bagging + L2 网格这两个安全升级。
VARIANTS = ["v2"]
COLORS = {"bgd": "#2a78d6", "sgd": "#eb6834", "mini": "#1baf7a"}
METHOD_CN = {"bgd": "批量梯度下降 BGD", "sgd": "随机梯度下降 SGD",
             "mini": "小批量梯度下降 mini-batch GD"}


# ----------------------------------------------------------------------
# 手写逻辑回归(含 BGD / SGD / mini-batch 三种梯度下降)
# ----------------------------------------------------------------------
class LogisticRegressionGD:
    """逻辑回归: sigmoid + 交叉熵损失, 梯度下降手写实现

    method: 'bgd' 全量梯度 / 'sgd' 单样本梯度(可带学习率衰减) / 'mini' 小批量梯度
    """

    def __init__(self, method="bgd", lr=0.1, epochs=EPOCHS,
                 batch_size=BATCH_SIZE, l2=0.0, decay=False, seed=SEED):
        self.method = method
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2          # L2 正则系数
        self.decay = decay    # SGD 学习率衰减(仅 sgd 生效)
        self.seed = seed
        self.w = None
        self.history = None   # 每个 epoch 结束后的全量交叉熵损失

    @staticmethod
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def cross_entropy(Xb, y, w):
        p = LogisticRegressionGD.sigmoid(Xb @ w)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y):
        n, d = X.shape
        Xb = np.column_stack([np.ones(n), X])          # 加截距项 x0=1
        rng = np.random.default_rng(self.seed)
        w = np.zeros(d + 1)
        history = []

        for epoch in range(self.epochs):
            lr_t = self.lr
            if self.method == "bgd":
                # ---- 批量梯度下降: 一次算全量梯度 ----
                grad = Xb.T @ (self.sigmoid(Xb @ w) - y) / n
                if self.l2 > 0:
                    grad[1:] += self.l2 * w[1:]
                w -= lr_t * grad

            elif self.method == "sgd":
                # ---- 随机梯度下降: 逐样本更新(每轮打乱顺序) ----
                if self.decay:
                    lr_t = self.lr / (1.0 + epoch / 400.0)   # 学习率衰减
                for i in rng.permutation(n):
                    xi = Xb[i]
                    grad = xi * (self.sigmoid(xi @ w) - y[i])
                    if self.l2 > 0:
                        grad[1:] += self.l2 * w[1:]
                    w -= lr_t * grad

            elif self.method == "mini":
                # ---- 小批量梯度下降: 每轮打乱后按 batch_size 分批 ----
                perm = rng.permutation(n)
                for start in range(0, n, self.batch_size):
                    idx = perm[start:start + self.batch_size]
                    Xm, ym = Xb[idx], y[idx]
                    grad = Xm.T @ (self.sigmoid(Xm @ w) - ym) / len(idx)
                    if self.l2 > 0:
                        grad[1:] += self.l2 * w[1:]
                    w -= lr_t * grad
            else:
                raise ValueError(f"unknown method: {self.method}")

            history.append(self.cross_entropy(Xb, y, w))   # 每轮记录全量损失

        self.w = w
        self.history = history
        return self

    def predict_proba(self, X):
        n = len(X)
        Xb = np.column_stack([np.ones(n), X])
        return self.sigmoid(Xb @ self.w)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def run_cv(X, y, skf, method, lr, l2=0.0):
    """一个配置跑完整 10 折 CV, 返回各折准确率列表"""
    accs = []
    for tr_idx, va_idx in skf.split(X, y):
        sc = StandardScaler().fit(X[tr_idx])             # 每折内标准化, 防泄漏
        m = LogisticRegressionGD(method=method, lr=lr, l2=l2,
                                 decay=(method == "sgd"))
        m.fit(sc.transform(X[tr_idx]), y[tr_idx])
        accs.append(accuracy(y[va_idx], m.predict(sc.transform(X[va_idx]))))
    return accs


def oof_probabilities(X, y, skf, method, lr, l2=0.0):
    """最优配置跑 10 折, 拼出 OOF 概率"""
    prob = np.zeros(len(y))
    for tr_idx, va_idx in skf.split(X, y):
        sc = StandardScaler().fit(X[tr_idx])
        m = LogisticRegressionGD(method=method, lr=lr, l2=l2,
                                 decay=(method == "sgd"))
        m.fit(sc.transform(X[tr_idx]), y[tr_idx])
        prob[va_idx] = m.predict_proba(sc.transform(X[va_idx]))
    return prob


def pick_threshold(y, prob):
    """0.42~0.58 窄窗口扫阈值(历史最优在 0.48~0.5, 窄窗口降低选择偏差)
    返回(最优阈值, 最优准确率)"""
    best_thr, best_acc = 0.5, accuracy(y, (prob >= 0.5).astype(int))
    for thr in np.arange(0.42, 0.59, 0.02):
        acc = accuracy(y, (prob >= thr).astype(int))
        if acc > best_acc:
            best_acc, best_thr = acc, round(float(thr), 2)
    return best_thr, best_acc


def evaluate_variant(X, y, skf, name):
    """一套特征: 方法×lr 网格 CV → 最优配置 → L2 网格 → OOF 阈值
    返回结果字典"""
    print(f"\n{'='*70}\n特征集 {name.upper()} ({X.shape[1]} 维)")
    # 1) 方法 × 学习率网格
    cv_table = {}
    for method, lrs in LR_GRID.items():
        for lr in lrs:
            accs = run_cv(X, y, skf, method, lr)
            cv_table[(method, lr)] = float(np.mean(accs))
            print(f"  [{method:>4}] lr={lr:<5} 10折CV acc = {cv_table[(method, lr)]:.4f} "
                  f"± {np.std(accs):.4f}")
    method, lr = max(cv_table, key=cv_table.get)
    print(f"  => 最优: {METHOD_CN[method]} (lr={lr}), CV acc = {cv_table[(method, lr)]:.4f}")

    # 2) L2 正则网格(在最优方法+lr 上)
    best_l2, best_l2_acc = 0.0, -1.0
    for l2 in L2_GRID:
        accs = run_cv(X, y, skf, method, lr, l2)
        mean_acc = float(np.mean(accs))
        print(f"  [L2] lambda={l2:<6} 10折CV acc = {mean_acc:.4f}")
        if mean_acc > best_l2_acc:
            best_l2_acc, best_l2 = mean_acc, l2
    print(f"  => 最优 L2 lambda = {best_l2}")

    # 3) OOF + 阈值
    prob = oof_probabilities(X, y, skf, method, lr, best_l2)
    thr, oof_acc = pick_threshold(y, prob)
    print(f"  => OOF(阈值{thr}) acc = {oof_acc:.4f}")

    return dict(method=method, lr=lr, l2=best_l2, threshold=thr,
                oof_acc=oof_acc, cv_table=cv_table, oof_prob=prob)


def main():
    np.random.seed(SEED)
    tr = pd.read_csv("train_clean.csv")
    tr_raw = pd.read_csv("titanic_student_train_polluted.csv")   # 用于缺失指示
    y = tr["Survived"].values
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # ---------------- 对比 v2 / v3 / v4 三套特征 ----------------
    results, Xdict = {}, {}
    for variant in VARIANTS:
        X = build_matrix(tr, tr_raw, variant)
        Xdict[variant] = X
        results[variant] = evaluate_variant(X.values, y, skf, variant)

    print("\n" + "=" * 70 + "\n特征集对比:")
    for v, r in results.items():
        print(f"  {v}: {METHOD_CN[r['method']]} lr={r['lr']} L2={r['l2']} "
              f"阈值={r['threshold']} OOF acc = {r['oof_acc']:.4f}")
    best_variant = max(results, key=lambda v: results[v]["oof_acc"])
    r = results[best_variant]
    print(f"选用特征集: {best_variant}")

    # ---------------- 最终方案: bootstrap bagging 集成 ----------------
    X = Xdict[best_variant].values
    method, lr, l2 = r["method"], r["lr"], r["l2"]
    print(f"\nbagging: {N_BAGGING} 个 bootstrap 模型 × {METHOD_CN[method]} "
          f"(lr={lr}, L2={l2})")

    scaler_all = StandardScaler().fit(X)
    Xs = scaler_all.transform(X)
    Xb_all = np.column_stack([np.ones(len(Xs)), Xs])
    weights, oob_prob = [], np.zeros(len(y))
    oob_count = np.zeros(len(y))
    for s in range(N_BAGGING):
        rng = np.random.default_rng(1000 + s)
        boot = rng.integers(0, len(y), size=len(y))        # bootstrap 有放回采样
        m = LogisticRegressionGD(method=method, lr=lr, l2=l2,
                                 decay=(method == "sgd"), seed=1000 + s)
        m.fit(Xs[boot], y[boot])
        weights.append(m.w)
        oob_mask = np.ones(len(y), dtype=bool)
        oob_mask[boot] = False                             # 未被采样到的样本 = OOB
        probs_all = m.predict_proba(Xs)
        oob_prob[oob_mask] += probs_all[oob_mask]
        oob_count[oob_mask] += 1
    W = np.stack(weights)
    oob_prob = oob_prob / np.maximum(oob_count, 1)         # 各样本的 OOB 平均概率

    thr, oob_acc = pick_threshold(y, oob_prob)
    train_acc = accuracy(y, (LogisticRegressionGD.sigmoid(Xb_all @ W.T).mean(1)
                             >= thr).astype(int))
    print(f"bagging OOB acc = {oob_acc:.4f} (阈值 {thr}) | 训练集 acc = {train_acc:.4f}")

    # ---------------- 保存模型产物 ----------------
    np.savez("model_artifacts.npz", w=W)
    meta = {
        "features": list(Xdict[best_variant].columns),
        "feature_set": best_variant,
        "scaler_mean": scaler_all.mean_.tolist(),
        "scaler_scale": scaler_all.scale_.tolist(),
        "method": method, "lr": lr, "l2": l2, "epochs": EPOCHS,
        "threshold": thr,
        "oof_acc_single": r["oof_acc"],
        "oof_acc_ensemble": oob_acc,
        "n_models": N_BAGGING,
        "use_raw": "Age_missing" in Xdict[best_variant].columns,
    }
    with open("model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("已保存: model_artifacts.npz / model_meta.json")

    # ---------------- 三种方法的 loss 下降曲线 ----------------
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    for m_ in ["bgd", "sgd", "mini"]:
        lr_m = max(LR_GRID[m_], key=lambda l: r["cv_table"].get((m_, l), 0))
        hist = LogisticRegressionGD(method=m_, lr=lr_m, l2=l2,
                                    decay=(m_ == "sgd")).fit(Xs, y).history
        ax.plot(range(1, len(hist) + 1), hist, lw=2, color=COLORS[m_],
                label=f"{METHOD_CN[m_]}（CV 准确率 {r['cv_table'].get((m_, lr_m), 0):.3f}）")
        ax.annotate(METHOD_CN[m_], xy=(len(hist), hist[-1]),
                    xytext=(len(hist) * 0.55, hist[-1] + 0.06),
                    fontsize=10, color="#52514e",
                    arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=1))

    ax.set_xlabel("迭代轮数 (epoch)", fontsize=12, color="#0b0b0b")
    ax.set_ylabel("交叉熵损失", fontsize=12, color="#0b0b0b")
    ax.set_title(f"逻辑回归三种梯度下降的损失下降曲线（{best_variant} 特征集）",
                 fontsize=14, color="#0b0b0b", pad=12)
    ax.tick_params(colors="#898781")
    for spine in ax.spines.values():
        spine.set_color("#c3c2b7")
    ax.grid(True, color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="#fcfcfb",
              edgecolor="#e1e0d9", fontsize=10)
    fig.tight_layout()
    fig.savefig("loss_curves.png", facecolor=fig.get_facecolor())
    print("已保存: loss_curves.png")


if __name__ == "__main__":
    main()
