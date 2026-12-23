# -*- coding: utf-8 -*-
"""04_predict.py —— 加载 03_train 训练好的(集成)模型, 对 test 预测并生成提交文件
输出: submit.txt (446 行, 每行 0/1, 与 submit_sample.txt 格式一致)
"""
import json
import numpy as np
import pandas as pd

from features import build_matrix

# ---- 加载模型产物 ----
with open("model_meta.json", encoding="utf-8") as f:
    meta = json.load(f)
art = np.load("model_artifacts.npz")
W = art["w"]                       # shape (n_models, d+1)
n_models = W.shape[0]
print(f"模型: {meta['feature_set']} 特征集 | {meta['method']} (lr={meta['lr']}, "
      f"L2={meta['l2']}, epochs={meta['epochs']}, threshold={meta['threshold']}) "
      f"| {n_models} 模型集成")
print(f"训练阶段 OOF: 单模型 {meta['oof_acc_single']:.4f} | "
      f"集成 OOB {meta['oof_acc_ensemble']:.4f}")

# ---- test 特征(与训练完全相同的流程) ----
te = pd.read_csv("test_clean.csv")
te_raw = pd.read_csv("titanic_student_test_polluted.csv") if meta.get("use_raw") else None
X = build_matrix(te, te_raw, meta["feature_set"])[meta["features"]].values
X = (X - np.array(meta["scaler_mean"])) / np.array(meta["scaler_scale"])

# ---- 集成预测: 各模型概率平均 ----
Xb = np.column_stack([np.ones(len(X)), X])
p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ W.T, -500, 500)))
p_avg = p.mean(axis=1)
pred = (p_avg >= meta["threshold"]).astype(int)

# ---- 写提交文件(每行一个类别) ----
with open("submit.txt", "w", encoding="utf-8") as f:
    for v in pred:
        f.write(f"{v}\n")

print(f"submit.txt 已生成: {len(pred)} 行")
print("预测分布:", dict(pd.Series(pred).value_counts().sort_index()),
      "| 生还(1)比例:", round(float(pred.mean()), 4))
