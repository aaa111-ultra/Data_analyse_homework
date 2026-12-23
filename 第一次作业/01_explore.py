# -*- coding: utf-8 -*-
"""01_explore.py —— 数据探查：统计 train/test 的缺失值与污染情况"""
import pandas as pd
import numpy as np

TR = "titanic_student_train_polluted.csv"
TE = "titanic_student_test_polluted.csv"

tr = pd.read_csv(TR)
te = pd.read_csv(TE)

print("=" * 60)
print("shape:  train", tr.shape, " | test", te.shape)
print("train cols:", list(tr.columns))
print("test  cols:", list(te.columns))
print("Survived 分布:", tr["Survived"].value_counts().to_dict())

for df, nm in [(tr, "train"), (te, "test")]:
    print("=" * 60)
    print(nm.upper())
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            n = pd.to_numeric(s, errors="coerce")
            print(f"  [{c}] miss={int(n.isna().sum()):>3}  min={n.min():>8}  max={n.max():>8}  "
                  f"neg={int((n < 0).sum()):>3}  >90={int((n > 90).sum()):>3}")
        else:
            v = s.astype(str).str.strip().str.lower().fillna("<NA>")
            u = sorted(v.unique().tolist())
            print(f"  [{c}] n_unique={len(u):>3}  values={u}")

# 常见污染值统计（train + test 合并看）
print("=" * 60)
print("污染值统计（两个文件合并）:")
all_age = pd.concat([tr["Age"], te["Age"]])
all_fare = pd.concat([tr["Fare"], te["Fare"]])
age = pd.to_numeric(all_age, errors="coerce")
fare = pd.to_numeric(all_fare, errors="coerce")
print("  Age: 999 出现", int((age == 999).sum()), "次 | -5 出现", int((age == -5).sum()),
      "次 | 150 出现", int((age == 150).sum()), "次")
print("  Fare: 9999 出现", int((fare == 9999).sum()), "次 | -1 出现", int((fare == -1).sum()),
      "次 | -10 出现", int((fare == -10).sum()), "次 | 0 出现", int((fare == 0).sum()), "次")

# submit 样例行数
lines = [l.strip() for l in open("submit_sample.txt", encoding="utf-8") if l.strip()]
print("submit_sample.txt 非空行数:", len(lines))
print("test 行数:", len(te))
