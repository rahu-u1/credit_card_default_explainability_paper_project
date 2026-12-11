```python
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

```python
df = pd.read_csv("../../dataset/processed/give_me_some_credit/give_me_some_credit.csv")
print(df.shape)
```

## train_test_split

```python
X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(X_train.shape, X_test.shape)
print("Default share, train:", round(y_train.mean(), 4))
print("Default share, test:", round(y_test.mean(), 4))
```

```python
past_due_cols = ["past_due_30_59", "past_due_60_89", "late_90"]

for col in past_due_cols:
    X_train[col] = X_train[col].clip(upper=13)
    X_test[col] = X_test[col].clip(upper=13)

print(X_train[past_due_cols].max())
```

```python
age_median = X_train["age"].median()

X_train["age"] = X_train["age"].replace(0, age_median)
X_test["age"] = X_test["age"].replace(0, age_median)

print(X_train["age"].min(), X_test["age"].min())
```

```python
cap_cols = ["revolving_utilization", "debt_ratio", "monthly_income"]

for col in cap_cols:
    upper = X_train[col].quantile(0.99)
    X_train[col] = X_train[col].clip(upper=upper)
    X_test[col] = X_test[col].clip(upper=upper)
    print(col, "cap:", round(upper, 2))
```

```python
for col in ["monthly_income","dependents"]:
    median =X_train[col].median()
    X_train[col]=X_train[col].fillna(median)
    X_test[col]=X_test[col].fillna(median)

print("Missing in train:",X_train.isnull().sum().sum())
print("Missing in test:",X_test.isnull().sum().sum())
```

## Scaling

```python
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[X_train.columns] = scaler.fit_transform(X_train)
X_test_scaled[X_test.columns] = scaler.transform(X_test)

print(X_train_scaled.mean().round(2))
print(X_train_scaled.std().round(2))
```

```python
folder = "../../dataset/processed/give_me_some_credit/"

X_train.to_csv(folder + "X_train_clean.csv", index=False)
X_test.to_csv(folder + "X_test_clean.csv", index=False)
X_train_scaled.to_csv(folder + "X_train_scaled.csv", index=False)
X_test_scaled.to_csv(folder + "X_test_scaled.csv", index=False)
y_train.to_csv(folder + "y_train.csv", index=False)
y_test.to_csv(folder + "y_test.csv", index=False)
```
