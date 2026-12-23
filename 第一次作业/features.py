# -*- coding: utf-8 -*-
"""features.py —— 特征工程(03_train / 04_predict 共用, 保证 train/test 特征一致)

v1 = 基础特征(13 维)
v2 = v1 + 交互项/分箱/缺失指示(19 维)
v3 = v2 + 人均票价/性别×年龄/船员/老人(24 维)
v4 = v3 + 核心5特征两两交互(34 维, 需配 L2 正则)
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

DECK_ABC = {"A", "B", "C"}   # 头等舱集中区(高票价甲板)
DECK_DE = {"D", "E"}         # 中段甲板

V1_FEATURES = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare_log",
    "FamilySize", "IsAlone", "Emb_Q", "Emb_S",
    "HasCabin", "Deck_ABC", "Deck_DE",
]
V2_FEATURES = V1_FEATURES + [
    "Sex_Pclass",      # 性别×舱等交互(女性三等舱效应)
    "Age_child",       # 儿童(<16, "妇女儿童优先")
    "Age_missing",     # 年龄缺失指示(无记录者多为三等舱移民)
    "SibSp_1or2",      # 有1~2个兄弟姐妹(倒U形非线性)
    "FamilySize_big",  # 大家庭(>=5人)
    "Fare_high",       # 高票价(>100, 富人独立信号)
]
V3_FEATURES = V2_FEATURES + [
    "Fare_per_person",  # 人均票价 = Fare/FamilySize(消除家庭规模混淆)
    "Sex_Age",          # 性别×年龄("妇女儿童优先"的联合效应)
    "Sex_Fare",         # 性别×对数票价
    "IsCrew",           # 船员(Fare==0)
    "Age_elder",        # 老人(>60)
]
FEATURE_SETS = {"v1": V1_FEATURES, "v2": V2_FEATURES, "v3": V3_FEATURES}

# v4 多项式交互所用的核心特征(交互项由 PolynomialFeatures 生成)
POLY_CORE = ["Pclass", "Sex", "Age", "Fare_log", "FamilySize"]


def build_features(df, raw=None):
    """由清洗后的 DataFrame 构造特征矩阵(每列均数值)

    raw: 原始(未清洗)DataFrame, 用于构造缺失指示特征(缺失本身是信号)
    """
    X = pd.DataFrame(index=df.index)
    X["Pclass"] = df["Pclass"].astype(float)
    X["Sex"] = (df["Sex"] == "female").astype(float)          # 女性=1
    X["Age"] = df["Age"].astype(float)
    X["SibSp"] = df["SibSp"].astype(float)
    X["Parch"] = df["Parch"].astype(float)
    X["Fare_log"] = np.log1p(df["Fare"].astype(float))        # 对数压缩长尾
    X["FamilySize"] = X["SibSp"] + X["Parch"] + 1.0           # 同行人数(含本人)
    X["IsAlone"] = (X["FamilySize"] == 1.0).astype(float)     # 独自出行
    X["Emb_Q"] = (df["Embarked"] == "Q").astype(float)        # 登船港哑变量(基准 C)
    X["Emb_S"] = (df["Embarked"] == "S").astype(float)
    X["HasCabin"] = df["Cabin"].notna().astype(float)         # 是否有舱位记录
    deck = df["Cabin"].fillna("").str[0]
    X["Deck_ABC"] = deck.isin(DECK_ABC).astype(float)         # 甲板分组哑变量
    X["Deck_DE"] = deck.isin(DECK_DE).astype(float)

    # ---- v2 附加特征 ----
    X["Sex_Pclass"] = X["Sex"] * X["Pclass"]                  # 交互项
    X["Age_child"] = (X["Age"] < 16).astype(float)            # 儿童
    if raw is not None:
        # 缺失指示: 与清洗后的 df 行顺序一致(清洗过程不删行)
        age_raw = pd.to_numeric(raw["Age"], errors="coerce")
        X["Age_missing"] = age_raw.isna().astype(float).values
    else:
        X["Age_missing"] = 0.0
    X["SibSp_1or2"] = X["SibSp"].isin([1.0, 2.0]).astype(float)
    X["FamilySize_big"] = (X["FamilySize"] >= 5.0).astype(float)
    X["Fare_high"] = (df["Fare"].astype(float) > 100.0).astype(float)

    # ---- v3 附加特征 ----
    X["Fare_per_person"] = df["Fare"].astype(float) / X["FamilySize"]
    X["Sex_Age"] = X["Sex"] * X["Age"]
    X["Sex_Fare"] = X["Sex"] * X["Fare_log"]
    X["IsCrew"] = (df["Fare"].astype(float) == 0.0).astype(float)
    X["Age_elder"] = (X["Age"] > 60).astype(float)
    return X


def build_matrix(df, raw=None, variant="v3"):
    """构造指定特征集的特征矩阵(train/test 同用, 保证完全一致)"""
    X = build_features(df, raw)
    base = FEATURE_SETS.get(variant, V3_FEATURES)
    X = X[base].copy()
    if variant == "v4":
        # 核心特征两两交互(不含自身平方项), 由 sklearn 生成并记录特征名
        core_idx = [base.index(c) for c in POLY_CORE]
        poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        Xp = poly.fit_transform(X.values[:, core_idx])
        poly_names = poly.get_feature_names_out(POLY_CORE)[len(POLY_CORE):]
        Xp_df = pd.DataFrame(Xp[:, len(POLY_CORE):], index=X.index, columns=poly_names)
        X = pd.concat([X, Xp_df], axis=1)
    return X
