# -*- coding: utf-8 -*-
"""
两模型配对比较：McNemar 检验
同一测试集上，KNN 最优 k 与 ANN 最优学习率的预测逐样本配对。
输出 outputs/comparison.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"

knn = json.loads((OUT / "knn_results.json").read_text(encoding="utf-8"))
ann = json.loads((OUT / "ann_results.json").read_text(encoding="utf-8"))
y = pd.read_csv(BASE / "titanic_teacher_test_ground_truth.csv")["Survived"].to_numpy()

knn_row = next(r for r in knn["results"] if r["k"] == knn["best_k"])
ann_row = max(ann["runs"], key=lambda r: r["test_accuracy"])

kp = np.asarray(knn_row["predictions"], dtype=int)
ap = np.asarray(ann_row["predictions"], dtype=int)
assert len(kp) == len(ap) == len(y) == 446

k_ok = kp == y
a_ok = ap == y
b = int(np.sum(k_ok & ~a_ok))   # KNN 对、ANN 错
c = int(np.sum(~k_ok & a_ok))   # KNN 错、ANN 对
both_ok = int(np.sum(k_ok & a_ok))
both_bad = int(np.sum(~k_ok & ~a_ok))

if b + c > 0:
    exact_p = float(binomtest(min(b, c), b + c, 0.5).pvalue)
    stat = (abs(b - c) - 1) ** 2 / (b + c)  # 连续性校正
    chi2_p = float(chi2.sf(stat, 1))
else:
    exact_p = chi2_p = 1.0

result = {
    "knn_config": {"k": int(knn["best_k"]), "accuracy": float(knn_row["accuracy"])},
    "ann_config": {"lr": float(ann_row["lr"]), "accuracy": float(ann_row["test_accuracy"])},
    "test_rows": len(y),
    "contingency": {
        "both_correct": both_ok,
        "knn_only_correct": b,
        "ann_only_correct": c,
        "both_wrong": both_bad,
    },
    "mcnemar": {
        "statistic_continuity_corrected": float(stat) if b + c > 0 else 0.0,
        "p_value_chi2": chi2_p,
        "p_value_exact_binomial": exact_p,
    },
}
with open(OUT / "comparison.json", "w", encoding="utf-8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=2)

print(json.dumps(result, ensure_ascii=False, indent=2))
