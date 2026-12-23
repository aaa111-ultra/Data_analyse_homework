# -*- coding: utf-8 -*-
"""
实验二：泰坦尼克数据清洗与特征工程
================================================
输入
    titanic_student_train_polluted.csv   (445 行，含 Survived)
    titanic_student_test_polluted.csv    (446 行，无标签)
输出
    outputs/clean_train.csv / clean_test.csv    清洗后的原始列（便于核对）
    outputs/features_train.csv / features_test.csv  最终 15 维特征矩阵
    outputs/cleaning_stats.json                 清洗前后统计（报告用）

所有填补、标准化统计量只在 train 上计算，再套用到 test，避免数据泄漏。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

TRAIN_PATH = BASE / "titanic_student_train_polluted.csv"
TEST_PATH = BASE / "titanic_student_test_polluted.csv"

SEED = 42  # 本脚本无随机过程，全项目统一记录该种子

PCLASS_MAP = {"1": 1, "2": 2, "3": 3, "first": 1, "second": 2, "third": 3}
SEX_MAP = {
    "male": "male", "m": "male", "man": "male",
    "female": "female", "f": "female", "woman": "female",
}
EMBARKED_MAP = {
    "s": "S", "southampton": "S",
    "c": "C", "cherbourg": "C",
    "q": "Q", "queenstown": "Q",
}

NUMERIC_SCALED = ["Pclass", "Age", "Fare_log", "FamilySize"]
FEATURES = [
    "Pclass", "Sex", "Age", "Fare_log", "FamilySize", "IsAlone",
    "Embarked_C", "Embarked_Q",
    "Deck_A", "Deck_B", "Deck_C", "Deck_D", "Deck_E", "Deck_F", "Deck_G",
]


def load_raw(path: Path) -> pd.DataFrame:
    """全部按字符串读入，保留空串，稍后逐列自行判定。"""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    return df.map(lambda x: x.strip() if isinstance(x, str) else x)


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def pclass_norm(s: pd.Series) -> pd.Series:
    return s.str.lower().map(PCLASS_MAP)


def sex_norm(s: pd.Series) -> pd.Series:
    return s.str.lower().map(SEX_MAP)


def embarked_norm(s: pd.Series) -> pd.Series:
    return s.str.lower().map(EMBARKED_MAP)


def deck_norm(s: pd.Series) -> pd.Series:
    """取舱位首字母作为甲板；空白/UNKNOWN/非 A-G 的稀有值统一并入 U。"""
    def one(x: str) -> str:
        x = x.strip().upper()
        if x in ("", "UNKNOWN"):
            return "U"
        first = x[0]
        return first if first in "ABCDEFG" else "U"
    return s.map(one)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """把同义写法、非法取值统一成 None/NaN；缺失留给下一步填补。"""
    out = pd.DataFrame(index=df.index)
    out["Pclass"] = pclass_norm(df["Pclass"])
    out["Sex"] = sex_norm(df["Sex"])

    age = to_num(df["Age"])
    out["Age"] = age.where(age.gt(0) & age.le(100))

    sib = to_num(df["SibSp"])
    out["SibSp"] = sib.where(sib.ge(0) & sib.le(8))

    parch = to_num(df["Parch"])
    out["Parch"] = parch.where(parch.ge(0) & parch.le(6))

    fare = to_num(df["Fare"])
    # 0 元票价在原数据中真实存在（赠票/团体票），只剔除负值与明显占位值
    out["Fare"] = fare.where(fare.ge(0) & fare.le(600))

    out["Deck"] = deck_norm(df["Cabin"])
    out["Embarked"] = embarked_norm(df["Embarked"])

    if "Survived" in df.columns:
        out["Survived"] = to_num(df["Survived"]).astype(int)

    return out


def column_stats(raw: pd.DataFrame, norm: pd.DataFrame, *, has_label: bool) -> dict:
    """逐列记录：清洗前缺失/非法值、唯一值数、清洗后（填补前）缺失/唯一值数。"""
    cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    if has_label:
        cols = ["Survived"] + cols

    rec: dict[str, dict] = {}
    for col in cols:
        r = raw[col]
        # Cabin 清洗后变成甲板类别 Deck
        n = norm["Deck"] if col == "Cabin" else norm[col]
        if col == "Survived":
            rec[col] = {
                "missing_before": 0, "invalid_before": 0,
                "missing_after": 0, "unique_before": int(r.nunique()),
                "unique_after": int(n.nunique()), "kind": "label",
            }
            continue
        if col == "Pclass":
            miss_before = int((r == "").sum())
            invalid = int((r != "").sum() - n.notna().sum())
        elif col == "Sex":
            miss_before = int((r == "").sum())
            invalid = int((r != "").sum() - n.notna().sum())
        elif col in ("Age", "SibSp", "Parch", "Fare"):
            raw_num = to_num(r)
            miss_before = int((r == "").sum())
            invalid = int((raw_num.notna() & n.isna()).sum())
        elif col == "Cabin":
            miss_before = int(((r == "") | (r.str.upper() == "UNKNOWN")).sum())
            invalid = 0
        elif col == "Embarked":
            miss_before = int((r == "").sum())
            invalid = int((r != "").sum() - n.notna().sum())
        else:  # pragma: no cover
            raise ValueError(col)

        rec[col] = {
            "missing_before": miss_before,
            "invalid_before": invalid,
            "missing_after": int(n.isna().sum()),
            "unique_before": int(r[r != ""].nunique()),
            "unique_after": int(n.nunique()),
            "kind": "categorical" if col in ("Pclass", "Sex", "Cabin", "Embarked") else "numeric",
        }
    return rec


def main() -> None:
    raw_train = load_raw(TRAIN_PATH)
    raw_test = load_raw(TEST_PATH)

    # ---------- 1. 归一化 ----------
    norm_train = normalize(raw_train)
    norm_test = normalize(raw_test)

    train_col_stats = column_stats(raw_train, norm_train, has_label=True)
    test_col_stats = column_stats(raw_test, norm_test, has_label=False)

    # ---------- 2. 重复行处理（只对 train） ----------
    dup_exact_raw = int(raw_train.duplicated().sum())
    dup_feature_raw = int(raw_train.drop(columns=["Survived"]).duplicated().sum())
    dup_exact_norm = int(norm_train.duplicated().sum())
    dup_feature_norm = int(norm_train.drop(columns=["Survived"]).duplicated().sum())

    rows_raw = len(norm_train)
    norm_train = norm_train.drop_duplicates().reset_index(drop=True)
    rows_after = len(norm_train)

    # test 一行不删：必须与真值逐行对齐
    norm_test = norm_test.reset_index(drop=True)

    # ---------- 3. 缺失填补（统计量仅来自 train） ----------
    pclass_mode = int(norm_train["Pclass"].mode().iloc[0])
    for df in (norm_train, norm_test):
        df["Pclass"] = df["Pclass"].fillna(pclass_mode)

    age_group = norm_train.groupby(["Pclass", "Sex"])["Age"].median()
    age_global = float(norm_train["Age"].median())
    age_lookup = {f"{int(p)}_{s}": float(v) for (p, s), v in age_group.items()}

    for df in (norm_train, norm_test):
        key = df["Pclass"].astype(int).astype(str) + "_" + df["Sex"]
        df["Age"] = df["Age"].fillna(key.map(age_lookup)).fillna(age_global)

    fare_by_pclass = norm_train.groupby("Pclass")["Fare"].median()
    for df in (norm_train, norm_test):
        df["Fare"] = df["Fare"].fillna(df["Pclass"].map(fare_by_pclass))

    sibsp_median = float(norm_train["SibSp"].median())
    parch_median = float(norm_train["Parch"].median())
    embarked_mode = str(norm_train["Embarked"].mode().iloc[0])
    for df in (norm_train, norm_test):
        df["SibSp"] = df["SibSp"].fillna(sibsp_median)
        df["Parch"] = df["Parch"].fillna(parch_median)
        df["Embarked"] = df["Embarked"].fillna(embarked_mode)

    assert norm_train.notna().all().all(), norm_train.isna().sum()
    assert norm_test.notna().all().all(), norm_test.isna().sum()

    for df in (norm_train, norm_test):
        df["Pclass"] = df["Pclass"].astype(int)
        df["SibSp"] = df["SibSp"].astype(int)
        df["Parch"] = df["Parch"].astype(int)
        df["Age"] = df["Age"].astype(float)
        df["Fare"] = df["Fare"].astype(float)

    # ---------- 4. 特征工程 ----------
    def build_features(df: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)
        f["Pclass"] = df["Pclass"].astype(float)           # 序数
        f["Sex"] = (df["Sex"] == "male").astype(float)      # 二值
        f["Age"] = df["Age"]
        f["Fare_log"] = np.log1p(df["Fare"])                # 右偏，先取对数
        f["FamilySize"] = (df["SibSp"] + df["Parch"] + 1).astype(float)
        f["IsAlone"] = ((df["SibSp"] + df["Parch"]) == 0).astype(float)
        f["Embarked_C"] = (df["Embarked"] == "C").astype(float)
        f["Embarked_Q"] = (df["Embarked"] == "Q").astype(float)
        for d in "ABCDEFG":
            f[f"Deck_{d}"] = (df["Deck"] == d).astype(float)
        return f

    feat_train = build_features(norm_train)
    feat_test = build_features(norm_test)

    mu = feat_train[NUMERIC_SCALED].mean()
    sd = feat_train[NUMERIC_SCALED].std(ddof=0)
    assert (sd > 0).all()
    feat_train[NUMERIC_SCALED] = (feat_train[NUMERIC_SCALED] - mu) / sd
    feat_test[NUMERIC_SCALED] = (feat_test[NUMERIC_SCALED] - mu) / sd

    feat_train.insert(0, "Survived", norm_train["Survived"].astype(int))
    feat_train = feat_train[["Survived"] + FEATURES]
    feat_test = feat_test[FEATURES]

    # ---------- 5. 保存 ----------
    clean_train = norm_train[
        ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Deck", "Embarked"]
    ]
    clean_test = norm_test[
        ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Deck", "Embarked"]
    ]
    clean_train.to_csv(OUT / "clean_train.csv", index=False, encoding="utf-8-sig")
    clean_test.to_csv(OUT / "clean_test.csv", index=False, encoding="utf-8-sig")
    feat_train.to_csv(OUT / "features_train.csv", index=False, encoding="utf-8-sig")
    feat_test.to_csv(OUT / "features_test.csv", index=False, encoding="utf-8-sig")

    stats = {
        "seed": SEED,
        "train": {
            "rows_raw": rows_raw,
            "rows_after_dedup": rows_after,
            "duplicates_exact_raw": dup_exact_raw,
            "duplicates_feature_raw": dup_feature_raw,
            "duplicates_exact_normalized": dup_exact_norm,
            "duplicates_feature_normalized": dup_feature_norm,
            "columns": train_col_stats,
        },
        "test": {
            "rows_raw": len(norm_test),
            "rows_after": len(norm_test),
            "duplicates_exact_raw": int(raw_test.duplicated().sum()),
            "duplicates_feature_raw": int(raw_test.duplicated().sum()),
            "columns": test_col_stats,
        },
        "imputation": {
            "Pclass_mode": pclass_mode,
            "Age_median_by_Pclass_Sex": age_lookup,
            "Age_global_median": age_global,
            "Fare_median_by_Pclass": {str(int(k)): float(v) for k, v in fare_by_pclass.items()},
            "SibSp_median": sibsp_median,
            "Parch_median": parch_median,
            "Embarked_mode": embarked_mode,
        },
        "scaling": {
            "mean": {k: float(v) for k, v in mu.items()},
            "std": {k: float(v) for k, v in sd.items()},
        },
        "features": FEATURES,
    }
    with open(OUT / "cleaning_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(f"train: {rows_raw} -> {rows_after} rows (dropped {rows_raw - rows_after} exact duplicates)")
    print(f"test : 446 rows kept")
    print(f"features: {len(FEATURES)} -> {FEATURES}")
    print("missing after imputation:", int(feat_train.isna().sum().sum()), int(feat_test.isna().sum().sum()))
    print("\n--- train column stats ---")
    print(json.dumps(train_col_stats, ensure_ascii=False, indent=1))
    print("\n--- test column stats ---")
    print(json.dumps(test_col_stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
