import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

BASE = ["Pclass", "Sex", "Age", "SibSp", "Parch"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def load():
    return pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")

def prepare(df):
    X = df[BASE].copy()
    X["Sex"] = X["Sex"].map({"male": 0, "female": 1})
    return X

def add_upper_boy(X, df):
    X = X.copy()
    is_master = df["Name"].str.contains("Master.", regex=False)
    X["UpperBoy"] = (is_master & (df["Pclass"] <= 2)).astype(int)
    return X

def new_xgb():
    return XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
