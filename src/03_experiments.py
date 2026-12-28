import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import load, prepare, add_upper_boy, new_xgb, CV

train, _ = load()
X, y = prepare(train), train["Survived"]
boy = add_upper_boy(X, train)

def report(name, data, model=None):
    s = cross_val_score(model or new_xgb(), data, y, cv=CV)
    print(f"{name:26} mean={s.mean():.4f} std={s.std():.4f}")

title = train["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
titled = X.assign(Title=title.map(
    {"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3}).fillna(4).astype(int))

report("Reference", X)
report("+ Title", titled)

def fill_age(ref, data):
    means = ref.groupby("Title")["Age"].mean()
    age = data["Age"].fillna(data["Title"].map(means)).fillna(ref["Age"].mean())
    return data.assign(Age=age)

scores = []
for tr, va in CV.split(titled, y):
    a, b = titled.iloc[tr], titled.iloc[va]
    m = new_xgb().fit(fill_age(a, a), y.iloc[tr])
    scores.append(m.score(fill_age(a, b), y.iloc[va]))
s = pd.Series(scores)
print(f"{'+ Title + age by title':26} mean={s.mean():.4f} std={s.std(ddof=0):.4f}")

report("+ HasCabin", X.assign(HasCabin=train["Cabin"].notna().astype(int)))
report("+ UpperBoy", boy)
report("+ UpperBoy + LargeFamily", boy.assign(
    LargeFamily=((boy["SibSp"] + boy["Parch"] + 1) >= 5).astype(int)))

def scaled(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

others = [
    ("Logistic", scaled(LogisticRegression(max_iter=1000))),
    ("SVM", scaled(CalibratedClassifierCV(SVC()))),
    ("RandomForest", make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42))),
]
for name, m in others:
    report(name, boy, m)
report("Ensemble", boy, VotingClassifier(others + [("XGB", new_xgb())], voting="soft"))

columns = ColumnTransformer([
    ("numbers", "passthrough", list(boy.columns)),
    ("words", CountVectorizer(binary=True, min_df=2), "Name"),
], sparse_threshold=0)
report("+ UpperBoy + name words", boy.assign(Name=train["Name"]),
       make_pipeline(columns, new_xgb()))
