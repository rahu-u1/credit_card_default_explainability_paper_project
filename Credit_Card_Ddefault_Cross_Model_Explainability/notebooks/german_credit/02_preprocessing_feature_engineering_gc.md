```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

```python
df = pd.read_csv("../../dataset/processed/german_credit/german_credit.csv")
print(df.shape)
```

```python
X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(X_train.shape, X_test.shape)
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))
```

```python
cat_cols = X_train.select_dtypes(include="object").columns
num_cols = X_train.select_dtypes(include="number").columns

print("Categorical:", list(cat_cols))
print("Numeric:", list(num_cols))
```

## One_hot_encoding

```python
X_train_enc = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=int)
X_test_enc = pd.get_dummies(X_test, columns=cat_cols, dtype=int)

X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

print(X_train_enc.shape, X_test_enc.shape)
print("Same columns:", list(X_train_enc.columns) == list(X_test_enc.columns))
```

```python
print("Missing in train:", X_train_enc.isnull().sum().sum())
print("Missing in test:", X_test_enc.isnull().sum().sum())
X_train_enc.head()
```

## scaling

```python
scaler = StandardScaler()

X_train_scaled = X_train_enc.copy()
X_test_scaled = X_test_enc.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train_enc[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test_enc[num_cols])
```

```python
print(X_train_scaled[num_cols].mean().round(2))
print(X_train_scaled[num_cols].std().round(2))
```

```python
folder = "../../dataset/processed/german_credit/"

X_train.to_csv(folder + "X_train_raw.csv", index=False)
X_test.to_csv(folder + "X_test_raw.csv", index=False)

X_train_enc.to_csv(folder + "X_train_enc.csv", index=False)
X_test_enc.to_csv(folder + "X_test_enc.csv", index=False)

X_train_scaled.to_csv(folder + "X_train_scaled.csv", index=False)
X_test_scaled.to_csv(folder + "X_test_scaled.csv", index=False)

y_train.to_csv(folder + "y_train.csv", index=False)
y_test.to_csv(folder + "y_test.csv", index=False)

print("Saved")
```

```python
check = pd.read_csv(folder + "X_train_scaled.csv")
print(check.shape)
```
