import pandas as pd
from sklearn.model_selection import cross_val_score
from common import load, prepare, add_upper_boy, new_xgb, CV

train, test = load()
X = add_upper_boy(prepare(train), train)
X_submit = add_upper_boy(prepare(test), test)
y = train["Survived"]

s = cross_val_score(new_xgb(), X, y, cv=CV)
print("CV mean", s.mean(), "std", s.std())

model = new_xgb().fit(X, y)
pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": model.predict(X_submit),
}).to_csv("submission.csv", index=False)
