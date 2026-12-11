```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score

```

```python
folder = "../../dataset/processed/german_credit/"

X_train_enc = pd.read_csv(folder + "X_train_enc.csv")
X_test_enc = pd.read_csv(folder + "X_test_enc.csv")
X_train_scaled = pd.read_csv(folder + "X_train_scaled.csv")
X_test_scaled = pd.read_csv(folder + "X_test_scaled.csv")
y_train = pd.read_csv(folder + "y_train.csv")["credit_risk"]
y_test = pd.read_csv(folder + "y_test.csv")["credit_risk"]

print(X_train_enc.shape, X_train_scaled.shape, y_train.shape)
```

## Logistic Regression

```python
lr = LogisticRegression(C=np.inf, max_iter=1000)
lr.fit(X_train_scaled, y_train)

pred = lr.predict(X_test_scaled)
print(confusion_matrix(y_test, pred))
print("F1:", round(f1_score(y_test, pred), 3))
```

## Linear Regression

```python
linreg = LinearRegression()
linreg.fit(X_train_scaled, y_train)

pred_lin = linreg.predict(X_test_scaled)

mse = mean_squared_error(y_test, pred_lin)
print("MSE: ", round(mse, 3))
print("RMSE:", round(mse ** 0.5, 3))
print("MAE: ", round(mean_absolute_error(y_test, pred_lin), 3))
print("R2:  ", round(r2_score(y_test, pred_lin), 3))
```

## DecisionTree

```python
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train_enc, y_train)
```

## RandomForest

```python
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_enc, y_train)
```

## SVM

```python
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
```

```python
dt_prob_train = dt.predict_proba(X_train_enc)[:,1]
dt_prob_test = dt.predict_proba(X_test_enc)[:,1]

dt_class_train = (dt_prob_train>=0.5).astype(int)
dt_class_test = (dt_prob_test>=0.5).astype(int)
```

```python
rf_prob_train = rf.predict_proba(X_train_enc)[:,1]
rf_prob_test = rf.predict_proba(X_test_enc)[:,1]

rf_class_train = (rf_prob_train >= 0.5).astype(int)
rf_class_test = (rf_prob_test >= 0.5).astype(int)
```

```python
svm_prob_train = svm.predict_proba(X_train_scaled)[:, 1]
svm_prob_test = svm.predict_proba(X_test_scaled)[:, 1]

svm_class_train = (svm_prob_train >= 0.5).astype(int)
svm_class_test = (svm_prob_test >= 0.5).astype(int)
```

```python
print("Decision Tree--[train]")
print(confusion_matrix(y_train, dt_class_train))
print("F1:", round(f1_score(y_train, dt_class_train), 3))
print("\nDecision Tree--[test]")
print(confusion_matrix(y_test, dt_class_test))
print("F1:", round(f1_score(y_test, dt_class_test), 3))

print("\nRandom Forest--[train]")
print(confusion_matrix(y_train, rf_class_train))
print("F1:", round(f1_score(y_train, rf_class_train), 3))
print("\nRandom Forest--[test]")
print(confusion_matrix(y_test, rf_class_test))
print("F1:", round(f1_score(y_test, rf_class_test), 3))

print("\nSVM--[train]")
print(confusion_matrix(y_train, svm_class_train))
print("F1:", round(f1_score(y_train, svm_class_train), 3))
print("\nSVM--[test]")
print(confusion_matrix(y_test, svm_class_test))
print("F1:", round(f1_score(y_test, svm_class_test), 3))
```

```python
pred_lin_class = (pred_lin >= 0.5).astype(int)

print(confusion_matrix(y_test, pred_lin_class))
print("F1:", round(f1_score(y_test, pred_lin_class), 3))
```

## coefficient

```python
coef = pd.DataFrame({
    "feature": X_train_scaled.columns,
    "logistic": lr.coef_[0],
    "linear": linreg.coef_
})

coef["logistic_abs"] = coef["logistic"].abs()
coef["linear_abs"] = coef["linear"].abs()

print(coef.sort_values("logistic_abs", ascending=False).head(10)[["feature", "logistic"]])
print()
print(coef.sort_values("linear_abs", ascending=False).head(10)[["feature", "linear"]])
```

## feature level importance

```python
cat_cols = ["checking_account_status", "credit_history", "purpose", "savings_account",
            "employment_since", "personal_status_sex", "other_debtors_guarantors",
            "property", "other_installment_plans", "housing", "job", "telephone",
            "foreign_worker"]

original = []
for col in coef["feature"]:
    name = col
    for c in cat_cols:
        if col.startswith(c + "_"):
            name = c
    original.append(name)

coef["original_feature"] = original

importance = coef.groupby("original_feature")[["logistic_abs", "linear_abs"]].sum()

print(importance.sort_values("logistic_abs", ascending=False))
print()
print(importance.sort_values("linear_abs", ascending=False))
print()
print("Spearman between the two rankings:",
      round(importance["logistic_abs"].corr(importance["linear_abs"], method="spearman"), 3))
```

```python
num_cols = ["duration_months", "credit_amount", "installment_rate", "present_residence_since",
            "age_years", "existing_credits", "num_dependents"]

# test MSE with all features
base_lr = mean_squared_error(y_test, lr.predict_proba(X_test_scaled)[:, 1])
base_lin = mean_squared_error(y_test, linreg.predict(X_test_scaled))

results = []
for feature in num_cols + cat_cols:
    cols_to_drop = coef.loc[coef["original_feature"] == feature, "feature"]
    X_tr = X_train_scaled.drop(columns=cols_to_drop)
    X_te = X_test_scaled.drop(columns=cols_to_drop)

    lr2 = LogisticRegression(C=np.inf, max_iter=1000).fit(X_tr, y_train)
    lin2 = LinearRegression().fit(X_tr, y_train)

    mse_lr = mean_squared_error(y_test, lr2.predict_proba(X_te)[:, 1])
    mse_lin = mean_squared_error(y_test, lin2.predict(X_te))

    results.append([feature, mse_lr - base_lr, mse_lin - base_lin])

drop_imp = pd.DataFrame(results, columns=["feature", "logistic_increase", "linear_increase"])
drop_imp = drop_imp.set_index("feature")

print(drop_imp.sort_values("logistic_increase", ascending=False).round(4))
print()
print(drop_imp.sort_values("linear_increase", ascending=False).round(4))
print()
print("Spearman:", round(drop_imp["logistic_increase"].corr(drop_imp["linear_increase"], method="spearman"), 3))
```

```python

lr_prob_train = lr.predict_proba(X_train_scaled)[:, 1]
lr_prob_test = lr.predict_proba(X_test_scaled)[:, 1]
lr_class_train = lr.predict(X_train_scaled)
lr_class_test = lr.predict(X_test_scaled)

lin_score_train = linreg.predict(X_train_scaled)
lin_score_test = linreg.predict(X_test_scaled)
lin_class_train = (lin_score_train >= 0.5).astype(int)
lin_class_test = (lin_score_test >= 0.5).astype(int)
```

```python
print("Logistic Regression [train]")
print(confusion_matrix(y_train, lr_class_train))
print("F1:", round(f1_score(y_train, lr_class_train), 3))

print("\nLogistic Regression [test]")
print(confusion_matrix(y_test, lr_class_test))
print("F1:", round(f1_score(y_test, lr_class_test), 3))

print("\nLinear Regression [train]")
print(confusion_matrix(y_train, lin_class_train))
print("F1:", round(f1_score(y_train, lin_class_train), 3))

print("\nLinear Regression [test]")
print(confusion_matrix(y_test, lin_class_test))
print("F1:", round(f1_score(y_test, lin_class_test), 3))
```

```python
print("Logistic Regression [train]")
mse=mean_squared_error(y_train,lr_prob_train)
print("MSE:",round(mse, 3))
print("RMSE:",round(mse**0.5,3))
print("MAE:",round(mean_absolute_error(y_train, lr_prob_train), 3))
print("R2:",round(r2_score(y_train, lr_prob_train), 3))
print("nMSE:",round(mse/y_train.var(),3))

print("\nLogistic Regression [test]")
mse = mean_squared_error(y_test, lr_prob_test)
print("MSE:", round(mse, 3))
print("RMSE:", round(mse ** 0.5, 3))
print("MAE:", round(mean_absolute_error(y_test, lr_prob_test), 3))
print("R2:", round(r2_score(y_test, lr_prob_test), 3))
print("nMSE:", round(mse/y_test.var(),3))

print("\nLinear Regression [train]")
mse = mean_squared_error(y_train, lin_score_train)
print("MSE:", round(mse,3))
print("RMSE:", round(mse**0.5,3))
print("MAE:", round(mean_absolute_error(y_train, lin_score_train), 3))
print("R2:", round(r2_score(y_train, lin_score_train), 3))
print("nMSE:", round(mse/y_train.var(),3))

print("\nLinear Regression [test]")
mse = mean_squared_error(y_test, lin_score_test)
print("MSE:",round(mse,3))
print("RMSE:",round(mse**0.5,3))
print("MAE:",round(mean_absolute_error(y_test, lin_score_test), 3))
print("R2:",round(r2_score(y_test, lin_score_test), 3))
print("nMSE:",round(mse/y_test.var(),3))
```

```python
print("Decision Tree--[test]")
mse = mean_squared_error(y_test, dt_prob_test)
print("MSE:", round(mse, 3))
print("RMSE:", round(mse**0.5, 3))
print("MAE:", round(mean_absolute_error(y_test, dt_prob_test), 3))
print("R2:", round(r2_score(y_test, dt_prob_test), 3))
print("nMSE:", round(mse/y_test.var(), 3))
print("Accuracy:", round(accuracy_score(y_test, dt_class_test), 3))

print("\nRandom Forest--[test]")
mse = mean_squared_error(y_test, rf_prob_test)
print("MSE:", round(mse,3))
print("RMSE:", round(mse**0.5,3))
print("MAE:", round(mean_absolute_error(y_test, rf_prob_test), 3))
print("R2:", round(r2_score(y_test,rf_prob_test), 3))
print("nMSE:", round(mse/y_test.var(), 3))
print("Accuracy:", round(accuracy_score(y_test, rf_class_test), 3))

print("\nSVM--[test]")
mse = mean_squared_error(y_test, svm_prob_test)
print("MSE:", round(mse,3))
print("RMSE:", round(mse**0.5, 3))
print("MAE:", round(mean_absolute_error(y_test, svm_prob_test), 3))
print("R2:", round(r2_score(y_test, svm_prob_test), 3))
print("nMSE:", round(mse/y_test.var(), 3))
print("Accuracy:", round(accuracy_score(y_test, svm_class_test), 3))
```

```python
sorted_lr = drop_imp.sort_values("logistic_increase", ascending=False)
sorted_lin = drop_imp.sort_values("linear_increase", ascending=False)

top_lr = list(sorted_lr.index[:5])
top_lin = list(sorted_lin.index[:5])

print("Top 5 Logistic:", top_lr)
print("Top 5 Linear:", top_lin)

shared = 0
for feature in top_lr:
    if feature in top_lin:
        shared = shared + 1

combined = 5+5-shared

print("Shared:", shared)
print("Top-5 Jaccard:",shared/combined)
```

```python
X_train_raw = pd.read_csv(folder + "X_train_raw.csv")
features = list(X_train_raw.columns)

base_lr = mean_squared_error(y_test, lr_prob_test)
base_lin = mean_squared_error(y_test, lin_score_test)
base_dt = mean_squared_error(y_test, dt_prob_test)
base_rf = mean_squared_error(y_test, rf_prob_test)
base_svm = mean_squared_error(y_test, svm_prob_test)

names = []
inc_lr = []
inc_lin = []
inc_dt = []
inc_rf = []
inc_svm = []

for feature in features:

    cols_to_drop = []
    for col in X_train_enc.columns:
        if col == feature or col.startswith(feature + "_"):
            cols_to_drop.append(col)

    Xtr_enc = X_train_enc.drop(columns=cols_to_drop)
    Xte_enc = X_test_enc.drop(columns=cols_to_drop)
    Xtr_sc = X_train_scaled.drop(columns=cols_to_drop)
    Xte_sc = X_test_scaled.drop(columns=cols_to_drop)

    model_lr = LogisticRegression(C=np.inf, max_iter=1000)
    model_lr.fit(Xtr_sc, y_train)
    prob = model_lr.predict_proba(Xte_sc)[:, 1]
    inc_lr.append(mean_squared_error(y_test, prob) - base_lr)

    model_lin = LinearRegression()
    model_lin.fit(Xtr_sc, y_train)
    pred = model_lin.predict(Xte_sc)
    inc_lin.append(mean_squared_error(y_test, pred) - base_lin)

    model_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    model_dt.fit(Xtr_enc, y_train)
    prob = model_dt.predict_proba(Xte_enc)[:, 1]
    inc_dt.append(mean_squared_error(y_test, prob) - base_dt)

    model_rf = RandomForestClassifier(n_estimators=200, random_state=42)
    model_rf.fit(Xtr_enc, y_train)
    prob = model_rf.predict_proba(Xte_enc)[:, 1]
    inc_rf.append(mean_squared_error(y_test, prob) - base_rf)

    model_svm = SVC(kernel="rbf", probability=True, random_state=42)
    model_svm.fit(Xtr_sc, y_train)
    prob = model_svm.predict_proba(Xte_sc)[:, 1]
    inc_svm.append(mean_squared_error(y_test, prob) - base_svm)

    names.append(feature)

drop_imp_all = pd.DataFrame({
    "feature": names,
    "logistic": inc_lr,
    "linear": inc_lin,
    "tree": inc_dt,
    "forest": inc_rf,
    "svm": inc_svm
})

print(drop_imp_all.round(4))
```

```python
drop_imp_all = drop_imp_all.set_index("feature")
print(drop_imp_all.round(4))
```

```python
spearman = drop_imp_all.corr(method="spearman")
print(spearman.round(2))
```

```python
models = ["logistic", "linear", "tree", "forest", "svm"]

top5 = {}
for m in models:
    sorted_m = drop_imp_all.sort_values(m, ascending=False)
    top5[m] = list(sorted_m.index[:5])
    print(m, top5[m])

jaccard = pd.DataFrame(index=models, columns=models, dtype=float)

for a in models:
    for b in models:
        shared = 0
        for feature in top5[a]:
            if feature in top5[b]:
                shared = shared+1
        combined = 5+5-shared
        jaccard.loc[a, b] = shared/combined

print(jaccard.round(2))
```

```python
drop_imp_all.to_csv("../../results/german_credit/drop_one_importance.csv")
spearman.to_csv("../../results/german_credit/spearman_all_models.csv")
jaccard.to_csv("../../results/german_credit/jaccard_all_models.csv")

plot_data = drop_imp_all.sort_values("logistic")

plot_data.plot(kind="barh", figsize=(10, 9))
plt.title("Increase in test MSE when a feature is removed")
plt.xlabel("MSE increase")
plt.tight_layout()
plt.savefig("../../results/german_credit/drop_one_importance.png", dpi=200)
plt.show()
```

```python
names = ["logistic", "linear", "tree", "forest", "svm"]

y_prob_test = [lr_prob_test, lin_score_test, dt_prob_test, rf_prob_test, svm_prob_test]
y_class_train = [lr_class_train, lin_class_train, dt_class_train, rf_class_train, svm_class_train]
y_class_test = [lr_class_test, lin_class_test, dt_class_test, rf_class_test, svm_class_test]

rows = []

for i in range(5):
    mse = mean_squared_error(y_test, y_prob_test[i])
    row = {
        "model": names[i],
        "accuracy": round(accuracy_score(y_test, y_class_test[i]), 3),
        "precision": round(precision_score(y_test, y_class_test[i]), 3),
        "recall": round(recall_score(y_test, y_class_test[i]), 3),
        "test_F1": round(f1_score(y_test, y_class_test[i]), 3),
        "train_F1": round(f1_score(y_train, y_class_train[i]), 3),
        "RMSE": round(mse ** 0.5, 4),
        "MAE": round(mean_absolute_error(y_test, y_prob_test[i]), 4),
        "R2": round(r2_score(y_test, y_prob_test[i]), 3),
    }
    rows.append(row)

perf = pd.DataFrame(rows)
print(perf)

perf.to_csv("../../results/german_credit/model_performance.csv", index=False)
```
