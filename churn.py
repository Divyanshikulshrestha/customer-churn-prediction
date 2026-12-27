import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Business assumptions: replace with real figures
OFFER_COST = 50      # cost of one retention offer
SAVE_RATE = 0.30     # share of would-be leavers the offer keeps
MONTHS_KEPT = 12     # months of revenue a saved customer brings
MARGIN = 0.50        # profit share of revenue

# 1. Load and clean
df = pd.read_csv("data/telco.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"])
value = df["MonthlyCharges"] * MONTHS_KEPT * MARGIN

# 2. Split before any fitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Explore (training data only)
train = df.loc[X_train.index].assign(churned=y_train)
train["tenure_band"] = pd.cut(train["tenure"], [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
train["charge_band"] = pd.qcut(train["MonthlyCharges"], 4)
for col in ["Contract", "tenure_band", "PaymentMethod", "charge_band"]:
    print(train.groupby(col, observed=True)["churned"].agg(["count", "mean"]).round(3), "\n")

# 4. Compare models
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])
# No class_weight="balanced": it inflates probabilities, which the profit rule needs to be realistic
models = {
    "logistic": LogisticRegression(max_iter=1000),
    "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    s = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    scores[name] = s.mean()
    print(name, round(s.mean(), 3), "+/-", round(s.std(), 3))
winner = max(scores, key=scores.get)
best = Pipeline([("prep", prep), ("model", models[winner])])
print("winner:", winner)

# 5. Choose the threshold on out-of-fold training predictions
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
v_train = value.loc[X_train.index]

# Contact rule: likely enough to leave AND worth more than the offer
def contact(t, p, v):
    return (p >= t) & (p * SAVE_RATE * v > OFFER_COST)

def profit(t, p, actual, v):
    contacted = contact(t, p, v)
    return (contacted * (actual * SAVE_RATE * v - OFFER_COST)).sum()

grid = np.arange(0.05, 0.91, 0.01)
threshold = max(grid, key=lambda t: profit(t, oof, y_train, v_train))
print("threshold:", round(threshold, 2))

# 6. Evaluate once on the test set
best.fit(X_train, y_train)
prob = best.predict_proba(X_test)[:, 1]
pred = contact(threshold, prob, value.loc[X_test.index]).astype(int)
print("test ROC-AUC:", round(roc_auc_score(y_test, prob), 3))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))
print("test profit:", round(profit(threshold, prob, y_test, value.loc[X_test.index])))

# 7. Drivers (associations, not causes)
imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=42)
print(pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(8).round(4))

# 8. Ranked list: current customers only, each scored by a model that did not train on them
p_all = cross_val_predict(best, X, y, cv=cv, method="predict_proba")[:, 1]
out = df[["customerID", "Contract", "tenure", "PaymentMethod", "MonthlyCharges"]].copy()
out["churn_prob"] = p_all.round(3)
out["expected_net_gain"] = (p_all * SAVE_RATE * value - OFFER_COST).round(2)
out = out[(df["Churn"] == "No") & contact(threshold, p_all, value)]
out.sort_values("expected_net_gain", ascending=False).to_csv("at_risk_customers.csv", index=False)
print(len(out), "customers to contact")
print(out.sort_values("expected_net_gain", ascending=False).head())
