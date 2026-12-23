# -*- coding: utf-8 -*-
"""02_clean.py —— 数据清洗
处理两类问题:
  1) 表示不一致: 大小写/前后空格/同义词(man/First/Southampton 等) -> 统一编码
  2) 数值污染:   非法值(999, -5, 9999, -1, -10, 99, 20 ...) -> 缺失 -> 统计填充
输出: train_clean.csv / test_clean.csv (列结构与原始文件一致)
"""
import pandas as pd
import numpy as np

TR_RAW = "titanic_student_train_polluted.csv"
TE_RAW = "titanic_student_test_polluted.csv"

# ---------------------------------------------------------------
# 1. 字符串列: 去前后空格 + 统一小写
# ---------------------------------------------------------------
def clean_strings(df):
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().str.lower().replace(
                {"nan": np.nan, "none": np.nan, "unknown": np.nan, "<na>": np.nan})
    return df

# ---------------------------------------------------------------
# 2. 同义词映射
# ---------------------------------------------------------------
SEX_MAP = {"male": "male", "man": "male", "m": "male",
           "female": "female", "woman": "female", "f": "female"}
EMBARKED_MAP = {"s": "S", "southampton": "S",
                "c": "C", "cherbourg": "C",
                "q": "Q", "queenstown": "Q"}
PCLASS_MAP = {"first": 1, "third": 3}

def map_categorical(df):
    df["Sex"] = df["Sex"].map(SEX_MAP)
    df["Embarked"] = df["Embarked"].map(EMBARKED_MAP)   # 非法值 X 自动变 NaN
    df["Pclass"] = df["Pclass"].replace(PCLASS_MAP)     # first/third -> 1/3
    df["Pclass"] = pd.to_numeric(df["Pclass"], errors="coerce")
    # Pclass = 0 / 4 属非法(泰坦尼克只有 1/2/3 等舱) -> 缺失, 稍后按票价推断
    df.loc[~df["Pclass"].isin([1, 2, 3]), "Pclass"] = np.nan
    return df

# ---------------------------------------------------------------
# 3. 数值列: 非法值 -> 缺失
# ---------------------------------------------------------------
def clean_numeric(df):
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
    df["SibSp"] = pd.to_numeric(df["SibSp"], errors="coerce")
    df["Parch"] = pd.to_numeric(df["Parch"], errors="coerce")

    # Age: 负数、999 均为污染; 150 远超原数据最大年龄 80, 也视为污染
    df.loc[df["Age"] < 0, "Age"] = np.nan
    df.loc[df["Age"] > 100, "Age"] = np.nan
    # Fare: 负数、9999 为污染; 0 是船员(合法)保留
    df.loc[df["Fare"] < 0, "Fare"] = np.nan
    df.loc[df["Fare"] > 1000, "Fare"] = np.nan
    # SibSp/Parch: 原数据最大分别为 8/9, 20/99 为污染, 负数非法
    df.loc[df["SibSp"] < 0, "SibSp"] = np.nan
    df.loc[df["SibSp"] > 8, "SibSp"] = np.nan
    df.loc[df["Parch"] < 0, "Parch"] = np.nan
    df.loc[df["Parch"] > 9, "Parch"] = np.nan
    return df

# ---------------------------------------------------------------
# 4. Cabin: 统一为大写, 只保留合法舱位号(字母开头), 多舱位取第一个
# ---------------------------------------------------------------
def clean_cabin(df):
    df["Cabin"] = (df["Cabin"].astype(str).str.strip().str.upper()
                   .replace({"NAN": np.nan, "UNKNOWN": np.nan}))
    # "F G73" 这类多舱位/孤立字母如 "T"/"D" 合法; 其余清空
    df["Cabin"] = df["Cabin"].where(df["Cabin"].str.match(r"^[A-T][0-9]*(\s[A-T][0-9]*)*$"), np.nan)
    df["Cabin"] = df["Cabin"].str.split().str[0]        # 多舱位只留第一个
    return df

# ---------------------------------------------------------------
# 5. 缺失填充: 统计量全部来自 train, test 复用, 避免信息泄漏
# ---------------------------------------------------------------
def infer_pclass(df, fare_global):
    """Pclass 缺失(原 0/4): 按票价区间推断 <15 -> 3; 15~50 -> 2; >=50 -> 1"""
    mp = df["Pclass"].isna()
    if mp.any():
        f = df.loc[mp, "Fare"].fillna(fare_global)
        df.loc[mp, "Pclass"] = np.where(f < 15, 3, np.where(f < 50, 2, 1))
    return df

def main():
    tr = pd.read_csv(TR_RAW)
    te = pd.read_csv(TE_RAW)
    print(f"原始: train {tr.shape}, test {te.shape}")

    tr, te = clean_strings(tr), clean_strings(te)
    tr, te = map_categorical(tr), map_categorical(te)
    tr, te = clean_numeric(tr), clean_numeric(te)
    tr, te = clean_cabin(tr), clean_cabin(te)

    # ---- 统计量只从 train 计算 ----
    age_lookup = tr.groupby(["Pclass", "Sex"])["Age"].median()   # Pclass*Sex 分组中位数
    fare_lookup = tr.groupby("Pclass")["Fare"].median()          # Pclass 中位数
    age_global = tr["Age"].median()
    fare_global = tr["Fare"].median()
    embarked_mode = tr["Embarked"].mode()[0]
    sibsp_med = tr["SibSp"].median()
    parch_med = tr["Parch"].median()

    # ---- train 填充(用分组中位数) ----
    tr["Age"] = (tr["Age"].fillna(tr.groupby(["Pclass", "Sex"])["Age"].transform("median"))
                 .fillna(age_global))
    tr["Fare"] = (tr["Fare"].fillna(tr.groupby("Pclass")["Fare"].transform("median"))
                  .fillna(fare_global))
    tr["Embarked"] = tr["Embarked"].fillna(embarked_mode)
    tr["SibSp"] = tr["SibSp"].fillna(sibsp_med)
    tr["Parch"] = tr["Parch"].fillna(parch_med)
    tr = infer_pclass(tr, fare_global)

    # ---- test 复用 train 的统计量 ----
    te = infer_pclass(te, fare_global)      # 先推断 Pclass, 再按分组填 Age
    te_age_fill = te[["Pclass", "Sex"]].apply(
        lambda r: age_lookup.get((r["Pclass"], r["Sex"]), np.nan), axis=1)
    te["Age"] = te["Age"].fillna(te_age_fill).fillna(age_global)
    te["Fare"] = (te["Fare"].fillna(te["Pclass"].map(lambda p: fare_lookup.get(p, np.nan)))
                  .fillna(fare_global))
    te["Embarked"] = te["Embarked"].fillna(embarked_mode)
    te["SibSp"] = te["SibSp"].fillna(sibsp_med)
    te["Parch"] = te["Parch"].fillna(parch_med)

    # 规整输出
    for df in (tr, te):
        df["Age"] = df["Age"].round(1)
        df["Fare"] = df["Fare"].round(4)
        df["Pclass"] = df["Pclass"].astype(int)
        df["SibSp"] = df["SibSp"].astype(int)
        df["Parch"] = df["Parch"].astype(int)

    tr_cols = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    te_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    tr[tr_cols].to_csv("train_clean.csv", index=False)
    te[te_cols].to_csv("test_clean.csv", index=False)

    # ---- 清洗效果自检 ----
    print(f"清洗后: train {tr.shape}, test {te.shape}")
    for nm, df in [("train", tr), ("test", te)]:
        print(f"-- {nm} --")
        print("  缺失数:", int(df.isna().sum().sum()))
        print("  Sex:", sorted(df["Sex"].unique()),
              "| Embarked:", sorted(df["Embarked"].dropna().unique()),
              "| Pclass:", sorted(df["Pclass"].unique()))
        print(f"  Age [{df['Age'].min()}, {df['Age'].max()}] | "
              f"Fare [{df['Fare'].min()}, {df['Fare'].max()}] | "
              f"SibSp [{df['SibSp'].min()},{df['SibSp'].max()}] | "
              f"Parch [{df['Parch'].min()},{df['Parch'].max()}]")

if __name__ == "__main__":
    main()
