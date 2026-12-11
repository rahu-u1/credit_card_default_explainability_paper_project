```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score, confusion_matrix, f1_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
```

```python
folder = "../../dataset/processed/give_me_some_credit/"

X_train_clean = pd.read_csv(folder + "X_train_clean.csv")
X_test_clean = pd.read_csv(folder + "X_test_clean.csv")

X_train_scaled = pd.read_csv(folder + "X_train_scaled.csv")
X_test_scaled = pd.read_csv(folder + "X_test_scaled.csv")
y_train = pd.read_csv(folder + "y_train.csv")["credit_risk"]
y_test = pd.read_csv(folder + "y_test.csv")["credit_risk"]

print(X_train_scaled.shape, X_test_scaled.shape, y_train.shape)
```

```python
lr = LogisticRegression(C=np.inf, max_iter=1000)
lr.fit(X_train_scaled, y_train)
linreg = LinearRegression()
linreg.fit(X_train_scaled, y_train)
```

```python
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train_clean, y_train)

rf=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_clean, y_train)
```

```python
sample_idx = X_train_scaled.sample(n=5000, random_state=42).index
X_svm = X_train_scaled.loc[sample_idx]
y_svm = y_train.loc[sample_idx]

svm = SVC(kernel="rbf", probability=True, random_state=42)
svm.fit(X_svm, y_svm)
```

```python
lr_prob_train = lr.predict_proba(X_train_scaled)[:, 1]
lr_prob_test = lr.predict_proba(X_test_scaled)[:, 1]

lin_score_train = linreg.predict(X_train_scaled)
lin_score_test = linreg.predict(X_test_scaled)
```

```python
dt_prob_train = dt.predict_proba(X_train_clean)[:, 1]
dt_prob_test = dt.predict_proba(X_test_clean)[:, 1]

rf_prob_train = rf.predict_proba(X_train_clean)[:, 1]
rf_prob_test = rf.predict_proba(X_test_clean)[:, 1]

svm_prob_train = svm.predict_proba(X_train_scaled)[:, 1]
svm_prob_test = svm.predict_proba(X_test_scaled)[:, 1]
```

```python
pred_lr=(lr_prob_test >=0.5).astype(int)
pred_lin=(lin_score_test >=0.5).astype(int)

print("Logistic,cutoff 0.5")
print(confusion_matrix(y_test, pred_lr))
print("F1:",round(f1_score(y_test,pred_lr), 3))

print("\nLinear, cutoff 0.5")
print(confusion_matrix(y_test, pred_lin))
print("F1:",round(f1_score(y_test, pred_lin), 3))
```

```python
cutoffs = [0.05,0.08,0.10,0.12,0.15,0.20,0.25,0.30,0.40,0.50]

print("cutoff  logistic_F1  linear_F1")
for cutoff in cutoffs:
    pred_lr_train = (lr_prob_train >= cutoff).astype(int)
    pred_lin_train = (lin_score_train >= cutoff).astype(int)
    f1_lr = round(f1_score(y_train, pred_lr_train), 3)
    f1_lin = round(f1_score(y_train, pred_lin_train), 3)
    print(cutoff,"   ",f1_lr,"   ",f1_lin)
```

```python
cutoffs=[0.05,0.08,0.10,0.12,0.15,0.20,0.25,0.30,0.40,0.50]

print("cutoff  logistic_F1  linear_F1")
for cutoff in cutoffs:
    pred_lr_train=(lr_prob_train >=cutoff).astype(int)
    pred_lin_train=(lin_score_train >=cutoff).astype(int)
    f1_lr=round(f1_score(y_train,pred_lr_train), 3)
    f1_lin=round(f1_score(y_train,pred_lin_train), 3)
    print(cutoff,"   ",f1_lr,"   ",f1_lin)
```

```python
cutoff = 0.20

lr_class_train=(lr_prob_train >=cutoff).astype(int)
lr_class_test=(lr_prob_test>=cutoff).astype(int)
lin_class_train=(lin_score_train>=cutoff).astype(int)
lin_class_test=(lin_score_test>=cutoff).astype(int)

print("Logistic Regression [train]")
print(confusion_matrix(y_train,lr_class_train))
print("F1:", round(f1_score(y_train,lr_class_train),3))

print("\nLogistic Regression [test]")
print(confusion_matrix(y_test,lr_class_test))
print("F1:",round(f1_score(y_test,lr_class_test),3))

print("\nLinear Regression [train]")
print(confusion_matrix(y_train,lin_class_train))
print("F1:", round(f1_score(y_train,lin_class_train),3))

print("\nLinear Regression [test]")
print(confusion_matrix(y_test,lin_class_test))
print("F1:",round(f1_score(y_test,lin_class_test),3))
```

```python
cutoff = 0.20

dt_class_train = (dt_prob_train>=cutoff).astype(int)
dt_class_test = (dt_prob_test>=cutoff).astype(int)
rf_class_train = (rf_prob_train>=cutoff).astype(int)
rf_class_test = (rf_prob_test>=cutoff).astype(int)
svm_class_train = (svm_prob_train>=cutoff).astype(int)
svm_class_test = (svm_prob_test>=cutoff).astype(int)

print("Decision Tree [train]")
print(confusion_matrix(y_train, dt_class_train))
print("F1:", round(f1_score(y_train, dt_class_train), 3))

print("\nDecision Tree [test]")
print(confusion_matrix(y_test, dt_class_test))
print("F1:", round(f1_score(y_test, dt_class_test), 3))

print("\nRandom Forest [train]")
print(confusion_matrix(y_train, rf_class_train))
print("F1:", round(f1_score(y_train, rf_class_train), 3))

print("\nRandom Forest [test]")
print(confusion_matrix(y_test, rf_class_test))
print("F1:", round(f1_score(y_test, rf_class_test), 3))

print("\nSVM [train]")
print(confusion_matrix(y_train, svm_class_train))
print("F1:", round(f1_score(y_train, svm_class_train), 3))

print("\nSVM [test]")
print(confusion_matrix(y_test, svm_class_test))
print("F1:", round(f1_score(y_test, svm_class_test), 3))
```

```python
print("Logistic Regression [train]")
mse = mean_squared_error(y_train,lr_prob_train)
print("MSE:",round(mse,4))
print("RMSE:",round(mse**0.5,4))
print("MAE:",round(mean_absolute_error(y_train,lr_prob_train),4))
print("R2:",round(r2_score(y_train,lr_prob_train),3))
print("nMSE:",round(mse/y_train.var(),3))

print("\nLogistic Regression [test]")
mse=mean_squared_error(y_test,lr_prob_test)
print("MSE:",round(mse,4))
print("RMSE:",round(mse**0.5,4))
print("MAE:",round(mean_absolute_error(y_test,lr_prob_test),4))
print("R2:",round(r2_score(y_test,lr_prob_test),3))
print("nMSE:",round(mse/y_test.var(),3))

print("\nLinear Regression [train]")
mse=mean_squared_error(y_train,lin_score_train)
print("MSE:",round(mse,4))
print("RMSE:",round(mse**0.5,4))
print("MAE:",round(mean_absolute_error(y_train,lin_score_train),4))
print("R2:",round(r2_score(y_train,lin_score_train),3))
print("nMSE:",round(mse/y_train.var(),3))

print("\nLinear Regression [test]")
mse=mean_squared_error(y_test,lin_score_test)
print("MSE:",round(mse,4))
print("RMSE:",round(mse**0.5, 4))
print("MAE:",round(mean_absolute_error(y_test, lin_score_test), 4))
print("R2:", round(r2_score(y_test,lin_score_test), 3))
print("nMSE:", round(mse/y_test.var(), 3))
```

```python
print("Decision Tree [test]")
mse = mean_squared_error(y_test, dt_prob_test)
print("MSE:", round(mse, 4))
print("RMSE:", round(mse ** 0.5, 4))
print("MAE:", round(mean_absolute_error(y_test, dt_prob_test), 4))
print("R2:", round(r2_score(y_test, dt_prob_test), 3))
print("nMSE:", round(mse / y_test.var(), 3))

print("\nRandom Forest [test]")
mse = mean_squared_error(y_test, rf_prob_test)
print("MSE:", round(mse, 4))
print("RMSE:", round(mse ** 0.5, 4))
print("MAE:", round(mean_absolute_error(y_test, rf_prob_test), 4))
print("R2:", round(r2_score(y_test, rf_prob_test), 3))
print("nMSE:", round(mse / y_test.var(), 3))

print("\nSVM [test]")
mse = mean_squared_error(y_test, svm_prob_test)
print("MSE:", round(mse, 4))
print("RMSE:", round(mse ** 0.5, 4))
print("MAE:", round(mean_absolute_error(y_test, svm_prob_test), 4))
print("R2:", round(r2_score(y_test, svm_prob_test), 3))
print("nMSE:", round(mse / y_test.var(), 3))
```

```python
coef =pd.DataFrame({
    "feature":X_train_scaled.columns,
    "logistic":lr.coef_[0],
    "linear":linreg.coef_
})

coef["logistic_abs"]=coef["logistic"].abs()
coef["linear_abs"]=coef["linear"].abs()

print(coef.sort_values("logistic_abs",ascending=False)[["feature","logistic"]])

print(coef.sort_values("linear_abs",ascending=False)[["feature","linear"]])
```

```python
features = list(X_train_scaled.columns)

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

    Xtr_sc = X_train_scaled.drop(columns=[feature])
    Xte_sc = X_test_scaled.drop(columns=[feature])
    Xtr_clean = X_train_clean.drop(columns=[feature])
    Xte_clean = X_test_clean.drop(columns=[feature])

    model_lr = LogisticRegression(C=np.inf, max_iter=1000)
    model_lr.fit(Xtr_sc, y_train)
    prob = model_lr.predict_proba(Xte_sc)[:, 1]
    inc_lr.append(mean_squared_error(y_test, prob) - base_lr)

    model_lin = LinearRegression()
    model_lin.fit(Xtr_sc, y_train)
    pred = model_lin.predict(Xte_sc)
    inc_lin.append(mean_squared_error(y_test, pred) - base_lin)

    model_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    model_dt.fit(Xtr_clean, y_train)
    prob = model_dt.predict_proba(Xte_clean)[:, 1]
    inc_dt.append(mean_squared_error(y_test, prob) - base_dt)

    model_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model_rf.fit(Xtr_clean, y_train)
    prob = model_rf.predict_proba(Xte_clean)[:, 1]
    inc_rf.append(mean_squared_error(y_test, prob) - base_rf)

    model_svm = SVC(kernel="rbf", probability=True, random_state=42)
    model_svm.fit(Xtr_sc.loc[sample_idx], y_train.loc[sample_idx])
    prob = model_svm.predict_proba(Xte_sc)[:, 1]
    inc_svm.append(mean_squared_error(y_test, prob) - base_svm)

    names.append(feature)
    print("done:", feature)

drop_imp_all = pd.DataFrame({
    "feature": names,
    "logistic": inc_lr,
    "linear": inc_lin,
    "tree": inc_dt,
    "forest": inc_rf,
    "svm": inc_svm
})

drop_imp_all = drop_imp_all.set_index("feature")
print(drop_imp_all.round(4))
```

```python
print(drop_imp_all.round(6))
```

```python
spearman = drop_imp_all.corr(method="spearman")
print(spearman.round(2))
```

## top5overlap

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
                shared = shared + 1
        combined = 5 + 5 - shared
        jaccard.loc[a, b] = shared / combined

print(jaccard.round(2))
```

```python
top3 = {}
for m in models:
    sorted_m = drop_imp_all.sort_values(m, ascending=False)
    top3[m] = list(sorted_m.index[:3])
    print(m, top3[m])

jaccard3 = pd.DataFrame(index=models, columns=models, dtype=float)

for a in models:
    for b in models:
        shared = 0
        for feature in top3[a]:
            if feature in top3[b]:
                shared = shared + 1
        combined = 3 + 3 - shared
        jaccard3.loc[a, b] = shared / combined

print(jaccard3.round(2))
```

```python
print("Test MSE of all 5 models:")
print("logistic:", round(mean_squared_error(y_test, lr_prob_test), 4))
print("linear:  ", round(mean_squared_error(y_test, lin_score_test), 4))
print("tree:    ", round(mean_squared_error(y_test, dt_prob_test), 4))
print("forest:  ", round(mean_squared_error(y_test, rf_prob_test), 4))
print("svm:     ", round(mean_squared_error(y_test, svm_prob_test), 4))
```

```python
drop_imp_all.to_csv("../../results/give_me_some_credit/drop_one_importance.csv")
spearman.to_csv("../../results/give_me_some_credit/spearman_all_models.csv")
jaccard.to_csv("../../results/give_me_some_credit/jaccard_all_models.csv")
jaccard3.to_csv("../../results/give_me_some_credit/jaccard_top3.csv")

plot_data = drop_imp_all.sort_values("logistic")

plot_data.plot(kind="barh", figsize=(10, 7))
plt.title("Increase in test MSE when a feature is removed")
plt.xlabel("MSE increase")
plt.tight_layout()
plt.savefig("../../results/give_me_some_credit/drop_one_importance.png", dpi=200)
plt.show()
```

```python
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

perf.to_csv("../../results/give_me_some_credit/model_performance.csv", index=False)
```
