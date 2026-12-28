from scipy.stats import trim_mean
from sklearn.model_selection import train_test_split
from common import load, prepare, new_xgb

train, test = load()
X, y, X_submit = prepare(train), train["Survived"], prepare(test)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp)

age_fill = trim_mean(X_train["Age"].dropna(), 0.1)
for part in (X_train, X_val, X_test, X_submit):
    part["Age"] = part["Age"].fillna(age_fill)

model = new_xgb().fit(X_train, y_train)
print("Always 'died':", (y_val == 0).mean())
for name, a, b in [("Train", X_train, y_train), ("Validation", X_val, y_val),
                   ("Test", X_test, y_test)]:
    print(name, model.score(a, b))
