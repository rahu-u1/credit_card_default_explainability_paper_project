```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, mean_squared_error, mean_absolute_error, r2_score
```

```python
folder = "../../dataset/processed/give_me_some_credit/"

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
lr_prob_train = lr.predict_proba(X_train_scaled)[:, 1]
lr_prob_test = lr.predict_proba(X_test_scaled)[:, 1]

lin_score_train = linreg.predict(X_train_scaled)
lin_score_test = linreg.predict(X_test_scaled)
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
features=list(X_train_scaled.columns)

base_lr=mean_squared_error(y_test,lr_prob_test)
base_lin=mean_squared_error(y_test,lin_score_test)

names=[]
lr_increase =[]
lin_increase =[]

for feature in features:

    X_tr=X_train_scaled.drop(columns=[feature])
    X_te=X_test_scaled.drop(columns=[feature])

    model_lr=LogisticRegression(C=np.inf, max_iter=1000)
    model_lr.fit(X_tr, y_train)
    prob =model_lr.predict_proba(X_te)[:, 1]
    mse_lr =mean_squared_error(y_test, prob)

    model_lin= LinearRegression()
    model_lin.fit(X_tr,y_train)
    pred =model_lin.predict(X_te)
    mse_lin= mean_squared_error(y_test, pred)

    names.append(feature)
    lr_increase.append(mse_lr-base_lr)
    lin_increase.append(mse_lin-base_lin)
```

```python
drop_imp =pd.DataFrame({
    "feature": names,
    "logistic":lr_increase,
    "linear":lin_increase
})

print(drop_imp.sort_values("logistic", ascending=False))
print()
print(drop_imp.sort_values("linear", ascending=False))
print()
print("Spearman:", drop_imp["logistic"].corr(drop_imp["linear"], method="spearman"))
```

## top5overlap

```python
sorted_lr = drop_imp.sort_values("logistic", ascending=False)
sorted_lin = drop_imp.sort_values("linear", ascending=False)

top_lr =list(sorted_lr["feature"][:5])
top_lin =list(sorted_lin["feature"][:5])

print("Top 5 Logistic:",top_lr)
print("Top 5 Linear:",top_lin)

shared=0
for feature in top_lr:
    if feature in top_lin:
        shared+=1

combined =5+5-shared

print("Shared:",shared)
print("Top-5 Jaccard:",shared/combined)
```

```python
drop_imp.to_csv("../../results/give_me_some_credit/drop_one_importance.csv", index=False)
coef.to_csv("../../results/give_me_some_credit/coefficients.csv", index=False)

plot_data = drop_imp.set_index("feature")
plot_data = plot_data.sort_values("logistic")

plot_data.plot(kind="barh", figsize=(8, 6))
plt.title("Increase in test MSE when a feature is removed")
plt.xlabel("MSE increase")
plt.tight_layout()
plt.savefig("../../results/give_me_some_credit/drop_one_importance.png", dpi=200)
plt.show()
```