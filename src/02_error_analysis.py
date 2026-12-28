from sklearn.model_selection import cross_val_predict
from common import load, prepare, new_xgb, CV

train, _ = load()
X, y = prepare(train), train["Survived"]
pred = cross_val_predict(new_xgb(), X, y, cv=CV)

errors = train.assign(wrong=(pred != y), pred=pred)
groups = errors.groupby(["Sex", "Pclass"])
print(groups["wrong"].agg(["mean", "sum", "count"]))
print(groups[["Survived", "pred"]].mean())
