# Credit Default Prediction: Cross-Model Feature-Importance Consistency

This notebook is the **single-file version of our full project pipeline**. It contains, in order:

| Part | Content |
|---|---|
| **Setup** | imports and folder paths |
| **Part 1 - German Credit** | 1.1 Understanding & EDA, 1.2 Preprocessing & Feature Engineering, 1.3 Modeling |
| **Part 2 - Give Me Some Credit** | 2.1 Understanding & EDA, 2.2 Preprocessing & Feature Engineering, 2.3 Modeling |
| **Part 3 - Comparison** | comparison of the two datasets and the final tables/figures used in the report |

**Question studied:** when different models are trained on the same credit-default data, do they agree on which features matter most?

**Models:** Logistic Regression, Linear Regression (used as a scoring model), Decision Tree, Random Forest and SVM (RBF kernel).

**How importance is compared:**
1. *Drop-one importance* - remove one feature, retrain the model and measure how much the test MSE increases.
2. *Spearman correlation* between the importance rankings of every pair of models.
3. *Top-k Jaccard overlap* - how many of the top-k features two models share (shared / union).

**Datasets:** German Credit (UCI Statlog) and Give Me Some Credit (Kaggle).

## How to run this notebook

1. Keep this notebook and the `dataset` folder side by side, with the two raw files in place:

```
submission/
├── final_submission.ipynb
├── requirements.txt
└── dataset/
    └── raw/
        ├── german_credit/german.data
        └── give_me_some_credit/train.csv
```

2. Install the libraries: `pip install -r requirements.txt`
3. Run **Kernel -> Restart & Run All**.

Notes:
- All paths are relative to this notebook and are defined once in the configuration cell below (`DATA_DIR`, `RESULTS_DIR`).
- The notebook creates `dataset/processed/` and `results/` by itself and writes all intermediate files, tables and figures there.
- A fixed random seed (`random_state=42`) is used for every split and every model.
- The Give Me Some Credit part is much larger (about 150,000 rows, and each model is retrained once per feature in the drop-one step), so the full run can take several minutes.

## Setup

### Imports

```python
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, f1_score,
                             mean_squared_error, mean_absolute_error, r2_score)
```

### Paths

`DATA_DIR` holds the raw data (`raw/`) and the prepared data (`processed/`). `RESULTS_DIR` holds the saved tables and figures. If the folders are placed somewhere else, only these two lines need to change.

```python
DATA_DIR = "dataset/"
RESULTS_DIR = "results/"

# create the output folders if they do not exist yet
os.makedirs(DATA_DIR + "processed/german_credit", exist_ok=True)
os.makedirs(DATA_DIR + "processed/give_me_some_credit", exist_ok=True)
os.makedirs(RESULTS_DIR + "german_credit", exist_ok=True)
os.makedirs(RESULTS_DIR + "give_me_some_credit", exist_ok=True)

# quick check that the raw files are in place
print("Working directory:", os.getcwd())
print("German raw file found:", os.path.exists(DATA_DIR + "raw/german_credit/german.data"))
print("GMSC raw file found:  ", os.path.exists(DATA_DIR + "raw/give_me_some_credit/train.csv"))
```

---
## Part 1 - German Credit Dataset

The German Credit data (UCI Statlog) describes 1,000 loan applicants with 20 attributes (account status, credit history, loan purpose, amount, duration, employment, age, ...) and a good/bad credit label.

### 1.1 Understanding & EDA

#### Loading the raw data
The raw file `german.data` is space-separated and has no header. We assign readable column names, recode the target (original `1 = good`, `2 = bad`) to `credit_risk` with `0 = good` and `1 = bad`, and save a CSV copy to `dataset/processed/german_credit/`.

```python
data_path = Path(DATA_DIR + "raw/german_credit/german.data")
csv_path = Path(DATA_DIR + "processed/german_credit/german_credit.csv")
```

```python
COLUMNS = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors_guarantors",
    "present_residence_since",
    "property",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "telephone",
    "foreign_worker",
    "credit_risk",
]
```

```python
csv_path.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_path, sep=r"\s+", header=None, names=COLUMNS)
df["credit_risk"]=df["credit_risk"].map({1:0,2:1})
df.to_csv(csv_path,index=False)

print("Saved:",csv_path.exists())
print("Shape:",df.shape)
print("credit_risk_counts:\n",df["credit_risk"].value_counts())
```

```python
df.sample(10)
```

#### Data quality and class balance
We check for duplicate rows and look at the share of good and bad borrowers. The class balance matters for the metrics used later.

```python
#df.info()
print("Duplicates:", df.duplicated().sum())
print(df["credit_risk"].value_counts(normalize=True)*100)
```

#### Numeric and categorical columns
Numeric columns hold numbers. All other columns are categorical codes (for example `A11`, `A12`) and need encoding before modelling.

```python
num_cols = df.select_dtypes(include="number").columns.drop("credit_risk")
cat_cols = df.select_dtypes(exclude="number").columns
print(list(num_cols))
print(list(cat_cols))
```

#### Univariate analysis
Distribution of the target and of each numeric feature.

```python
df["credit_risk"].value_counts().plot(kind="bar", rot=0)
plt.title("Target distribution (0=good, 1=bad)")
plt.show()
```

Summary statistics, skewness, and the mean of every numeric feature for each class.

```python
print(df[num_cols].describe())
print(df[num_cols].skew())
print(df.groupby("credit_risk")[num_cols].mean())
```

Boxplots of each numeric feature for the two classes (0 = good, 1 = bad). They show spread and outliers.

```python
for col in num_cols:
    sns.boxplot(x="credit_risk", y=col, data=df)
    plt.title(col)
    plt.show()
```

Spearman rank correlation between the numeric features. Spearman is used because it is robust to skewed data and outliers.

```python
corr = df[num_cols].corr(method="spearman")
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()
```

For every categorical feature: how many borrowers fall in each category, and the default rate (mean of `credit_risk`) inside it.

```python
for col in cat_cols:
    print(col)
    print(df.groupby(col)["credit_risk"].agg(["count", "mean"]))
    print()
```

Default rate per category as bar charts.

```python
for col in cat_cols:
    df.groupby(col)["credit_risk"].mean().plot(kind="bar",rot=0)
    plt.title(col + ": default rate")
    plt.show()
```

The category codes are hard to read, so we map them to human-readable labels in a separate copy, `df_labeled`, which is used only for tables and plots. The modelling data `df` keeps the original codes.

```python
labels = {
    "A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "no account",
    "A30": "no credits/all paid", "A31": "all paid at this bank", "A32": "existing paid duly",
    "A33": "past delay", "A34": "critical/other credits",
    "A40": "car (new)", "A41": "car (used)", "A42": "furniture", "A43": "radio/TV",
    "A44": "appliances", "A45": "repairs", "A46": "education", "A48": "retraining",
    "A49": "business", "A410": "others",
    "A61": "< 100", "A62": "100-500", "A63": "500-1000", "A64": ">= 1000", "A65": "unknown/none",
    "A71": "unemployed", "A72": "< 1 yr", "A73": "1-4 yrs", "A74": "4-7 yrs", "A75": ">= 7 yrs",
    "A91": "male div/sep", "A92": "female div/sep/married", "A93": "male single", "A94": "male married/widowed",
    "A101": "none", "A102": "co-applicant", "A103": "guarantor",
    "A121": "real estate", "A122": "savings/insurance", "A123": "car/other", "A124": "unknown/none",
    "A141": "bank", "A142": "stores", "A143": "none",
    "A151": "rent", "A152": "own", "A153": "free",
    "A171": "unemployed/unskilled non-res", "A172": "unskilled resident",
    "A173": "skilled", "A174": "management/highly qualified",
    "A191": "none", "A192": "yes",
    "A201": "yes", "A202": "no",
}

df_labeled = df.replace(labels)
df_labeled.sample(5)
```

Histograms of the numeric features show the shape of their distributions.

```python
df[num_cols].hist(figsize=(12, 8), bins=20)
plt.tight_layout()
plt.show()
```

Outlier check with the IQR rule (values more than 1.5 x IQR outside the quartiles). Outliers are only counted here, not removed.

```python
for col in num_cols:
    q1=df[col].quantile(0.25)
    q3= df[col].quantile(0.75)
    iqr= q3-q1
    low =q1-1.5*iqr
    high=q3 + 1.5 * iqr
    n_out=((df[col]<low)|(df[col]>high)).sum()
    print(col,"->",n_out,"outliers")
```

Frequency of each category, using the readable labels.

```python
for col in cat_cols:
    df_labeled[col].value_counts().plot(kind="bar", rot=45)
    plt.title(col)
    plt.show()
```

#### Bivariate analysis
How each feature relates to the target: class-wise mean and median of the numeric features, and default rates per category.

```python
print(df.groupby("credit_risk")[num_cols].mean())
print(df.groupby("credit_risk")[num_cols].median())
```

```python
for col in num_cols:
    sns.boxplot(x="credit_risk", y=col, data=df)
    plt.title(col + " by credit risk")
    plt.show()
```

Default rate (%) for each category next to the overall default rate.

```python
print("Overall default rate:", round(df["credit_risk"].mean() * 100, 1), "%\n")

for col in cat_cols:
    summary = df_labeled.groupby(col)["credit_risk"].agg(["count", "mean"])
    summary["mean"] = (summary["mean"] * 100).round(1)
    summary.columns = ["count", "default_rate_%"]
    print(col)
    print(summary)
    print()
```

Default rate per category as bar charts. The dashed line is the overall default rate.

```python
overall = df["credit_risk"].mean()*100

for col in cat_cols:
    rate = df_labeled.groupby(col)["credit_risk"].mean() * 100
    rate.plot(kind="bar", rot=45, color="red")
    plt.axhline(overall,color="black",linestyle="--")
    plt.title(col +": default rate (%)  (dashed line = overall)")
    plt.show()
```

#### Multivariate analysis
Relationships between several variables at once: a Spearman heatmap, correlation with the target, scatter and pair plots, a default-rate table for checking account status against credit history, and default rates for age and duration groups.

```python
corr = df[num_cols].corr(method="spearman")
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Spearman correlation")
plt.show()

print("duration_months vs credit_amount:", round(corr.loc["duration_months", "credit_amount"], 2))
```

Spearman correlation of each numeric feature with the target.

```python
corr_target = df[list(num_cols)+["credit_risk"]].corr(method="spearman")["credit_risk"]
print(corr_target.drop("credit_risk").sort_values())
```

Scatter plot of loan duration against credit amount (coloured by risk), and a pair plot of the main numeric features.

```python
sns.scatterplot(x="duration_months",y="credit_amount",hue="credit_risk",data=df,alpha=0.6)
plt.show()
```

```python
sns.pairplot(df[["duration_months","credit_amount","age_years","credit_risk"]], hue="credit_risk")
plt.show()
```

Default rate for each combination of checking account status and credit history.

```python
table = pd.pivot_table(df_labeled, values="credit_risk",
                       index="checking_account_status",
                       columns="credit_history", aggfunc="mean")
plt.figure(figsize=(9, 5))
sns.heatmap(table, annot=True, fmt=".2f", cmap="Reds")
plt.title("Default rate: checking account vs credit history")
plt.show()
```

Age and duration are grouped into bins for this analysis only. The temporary group columns are dropped right after, so they do not enter the modelling data.

```python
df["age_group"]=pd.cut(df["age_years"],bins=[18,25,35,50,80])
df["duration_group"]=pd.cut(df["duration_months"], bins=[0,12,24,36,80])

print(df.groupby("age_group",observed=True)["credit_risk"].mean())
print(df.groupby("duration_group",observed=True)["credit_risk"].mean())
```

```python
df=df.drop(columns=["age_group","duration_group"])
df.shape
```

### 1.2 Preprocessing & Feature Engineering

We load the CSV saved in step 1.1 and prepare it for modelling: a stratified train/test split, one-hot encoding of the categorical features and standardisation of the numeric features. Every transformation is **fitted on the training set only** and then applied to the test set, so no information from the test set leaks into training.

```python
df = pd.read_csv(DATA_DIR + "processed/german_credit/german_credit.csv")
print(df.shape)
```

#### Train/test split
80% training and 20% test data. The split is stratified on `credit_risk` so both sets keep the same good/bad ratio, and `random_state=42` makes it reproducible.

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

The categorical and numeric columns are identified on the training set.

```python
cat_cols = X_train.select_dtypes(exclude="number").columns
num_cols = X_train.select_dtypes(include="number").columns

print("Categorical:", list(cat_cols))
print("Numeric:", list(num_cols))
```

#### One-hot encoding
Categorical columns are converted to 0/1 dummy columns (`drop_first=True` drops one dummy per feature to avoid redundancy). The test set is re-aligned to the training columns with `reindex`, so both sets have exactly the same features, and a category missing from one set becomes an all-zero column.

```python
X_train_enc = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=int)
X_test_enc = pd.get_dummies(X_test, columns=cat_cols, dtype=int)

X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

print(X_train_enc.shape, X_test_enc.shape)
print("Same columns:", list(X_train_enc.columns) == list(X_test_enc.columns))
```

Check that no missing values are left after encoding.

```python
print("Missing in train:", X_train_enc.isnull().sum().sum())
print("Missing in test:", X_test_enc.isnull().sum().sum())
X_train_enc.head()
```

#### Scaling
Numeric features are standardised (mean 0, standard deviation 1) with `StandardScaler`, fitted on the training data only. The dummy columns stay 0/1.

Scaled data is used by Logistic Regression, Linear Regression and SVM. The tree-based models use the unscaled one-hot data, because they do not depend on feature scale.

```python
scaler = StandardScaler()

X_train_scaled = X_train_enc.copy()
X_test_scaled = X_test_enc.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train_enc[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test_enc[num_cols])
```

Check on the training set: the scaled numeric columns should have mean close to 0 and standard deviation close to 1.

```python
print(X_train_scaled[num_cols].mean().round(2))
print(X_train_scaled[num_cols].std().round(2))
```

#### Saving the prepared datasets
The raw, encoded and scaled versions of the train/test sets are saved to `dataset/processed/german_credit/`. The modelling step loads exactly these files.

```python
folder = DATA_DIR + "processed/german_credit/"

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

Sanity check: reload one saved file.

```python
check = pd.read_csv(folder + "X_train_scaled.csv")
print(check.shape)
```

### 1.3 Modeling

Five models are trained on the German Credit data:

| Model | Input data | Settings |
|---|---|---|
| Logistic Regression | scaled | `C=np.inf` (no regularisation) |
| Linear Regression | scaled | used as a risk score, classified with a 0.5 cutoff |
| Decision Tree | one-hot (unscaled) | `max_depth=5` |
| Random Forest | one-hot (unscaled) | 200 trees |
| SVM | scaled | RBF kernel, `probability=True` |

All models use `random_state=42`. We first load the prepared data from step 1.2.

```python
folder = DATA_DIR + "processed/german_credit/"

X_train_enc = pd.read_csv(folder + "X_train_enc.csv")
X_test_enc = pd.read_csv(folder + "X_test_enc.csv")
X_train_scaled = pd.read_csv(folder + "X_train_scaled.csv")
X_test_scaled = pd.read_csv(folder + "X_test_scaled.csv")
y_train = pd.read_csv(folder + "y_train.csv")["credit_risk"]
y_test = pd.read_csv(folder + "y_test.csv")["credit_risk"]

print(X_train_enc.shape, X_train_scaled.shape, y_train.shape)
```

#### Logistic Regression
Fitted on the scaled data. We report the confusion matrix and F1-score on the test set.

```python
lr = LogisticRegression(C=np.inf, max_iter=1000)
lr.fit(X_train_scaled, y_train)

pred = lr.predict(X_test_scaled)
print(confusion_matrix(y_test, pred))
print("F1:", round(f1_score(y_test, pred), 3))
```

#### Linear Regression
Fitted directly on the 0/1 target, so its output is a risk score rather than a probability. It is evaluated with regression metrics (MSE, RMSE, MAE, R2).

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

#### Decision Tree
`max_depth=5` limits the complexity of the tree.

```python
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train_enc, y_train)
```

#### Random Forest
An ensemble of 200 trees.

```python
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_enc, y_train)
```

#### SVM
RBF-kernel SVM on the scaled data. `probability=True` makes it output probabilities, which are needed for the MSE-based importance later.

```python
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
```

#### Predicted probabilities and classes
For the tree, forest and SVM we compute the predicted probability of default and turn it into a class with a 0.5 cutoff.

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

#### Train vs. test performance (confusion matrix and F1)
Comparing train and test F1 shows overfitting: a large gap means the model fits the training data much better than new data.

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

Linear Regression scores are converted to classes with a 0.5 cutoff.

```python
pred_lin_class = (pred_lin >= 0.5).astype(int)

print(confusion_matrix(y_test, pred_lin_class))
print("F1:", round(f1_score(y_test, pred_lin_class), 3))
```

#### Coefficient-based importance
Standardised coefficients of the logistic and linear models. A larger absolute value means a stronger effect on the prediction.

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

#### Feature-level importance (coefficients aggregated)
One-hot columns that belong to the same original feature (for example all `purpose_*` columns) are summed, giving one importance score per original feature. The Spearman correlation compares the two rankings (logistic vs. linear).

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

#### Drop-one-feature importance (Logistic vs. Linear)
For every original feature we remove all its columns, retrain the model and measure the **increase in test MSE** compared with the full model. A larger increase means the feature is more important.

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

#### Full evaluation of Logistic and Linear Regression
Probabilities / scores and class labels (0.5 cutoff) for the train and test sets.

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

Confusion matrices and F1 for the train and test sets.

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

#### Regression-style metrics
MSE, RMSE, MAE and R2 of the predicted probabilities / scores. nMSE is the MSE divided by the variance of the target.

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

The same metrics (plus accuracy) for the Decision Tree, Random Forest and SVM on the test set.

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

#### Top-5 overlap (Logistic vs. Linear)
The Jaccard index is the number of shared features divided by the size of the union of the two top-5 lists (1 = identical, 0 = nothing in common).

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

#### Drop-one importance for all five models
The drop-one procedure is repeated for every model. Tree-based models use the unscaled one-hot data and the other models use the scaled data.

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

#### Agreement between models: Spearman correlation
Spearman correlation between the drop-one importance values of each pair of models.

```python
spearman = drop_imp_all.corr(method="spearman")
print(spearman.round(2))
```

#### Top-5 Jaccard overlap between all model pairs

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

#### Saving results and figure
The importance table, the Spearman and Jaccard matrices and the importance plot are saved to `results/german_credit/`. The comparison in Part 3 reads these files.

```python
drop_imp_all.to_csv(RESULTS_DIR + "german_credit/drop_one_importance.csv")
spearman.to_csv(RESULTS_DIR + "german_credit/spearman_all_models.csv")
jaccard.to_csv(RESULTS_DIR + "german_credit/jaccard_all_models.csv")

plot_data = drop_imp_all.sort_values("logistic")

plot_data.plot(kind="barh", figsize=(10, 9))
plt.title("Increase in test MSE when a feature is removed")
plt.xlabel("MSE increase")
plt.tight_layout()
plt.savefig(RESULTS_DIR + "german_credit/drop_one_importance.png", dpi=200)
plt.show()
```

#### Final performance table (test set)
Accuracy, precision, recall, F1 (test and train), RMSE, MAE and R2 for each model.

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

perf.to_csv(RESULTS_DIR + "german_credit/model_performance.csv", index=False)
```

---
## Part 2 - Give Me Some Credit Dataset

The Give Me Some Credit data (Kaggle) contains financial information of borrowers, such as credit-line utilisation, debt ratio, income, age and past-due history, and records whether the borrower had a serious delinquency within two years. It is much larger than the German Credit data and has fewer features (10).

### 2.1 Understanding & EDA

#### Loading the raw data
The raw file `train.csv` is read directly from `dataset/raw/give_me_some_credit/`.

```python
df = pd.read_csv(DATA_DIR + "raw/give_me_some_credit/train.csv")
df.sample(10)
```

#### Renaming columns
The `Id` column (if present) is dropped and the columns get short, readable names. The target `SeriousDlqin2yrs` becomes `credit_risk` (1 = serious delinquency / default, 0 = no default).

```python
if "Id" in df.columns:
    df = df.drop(columns=["Id"])

df = df.rename(columns={
    "SeriousDlqin2yrs": "credit_risk",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "NumberOfTime30-59DaysPastDueNotWorse": "past_due_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "past_due_60_89",
    "NumberOfDependents": "dependents",
})

print(df.columns)
```

#### Data quality
Shape, duplicate rows, missing values per column and class balance. Defaults are the minority class, which is important for the choice of classification cutoff later.

```python
print(df.shape)
print("Duplicates:", df.duplicated().sum())
print(df.isnull().sum())
print(df["credit_risk"].value_counts())
print(df["credit_risk"].value_counts(normalize=True) * 100)
df.sample(10)
```

List of the feature columns (everything except the target).

```python
features = df.columns.drop('credit_risk')
print(list(features))
```

#### Missing values
Share of missing values per column, and a check whether the default rate differs between borrowers with and without a reported monthly income.

```python
print(df.isnull().mean()*100)
```

```python
missing_income = df[df['monthly_income'].isnull()]
has_income=df[df['monthly_income'].notnull()]

print('Default rate','missing income: ', missing_income['credit_risk'].mean())
print('default rate', 'present income: ', has_income['credit_risk'].mean())
```

#### Summary statistics and suspicious values
Descriptive statistics and skewness of all features, followed by checks for values that look wrong: age equal to 0, revolving utilisation above 1, and very large past-due counts.

```python
print(df.describe().T)
print(df[features].skew())
```

```python
print('Age of 0: ',(df['age']==0).sum())
print('Utilization above 1: ', (df['revolving_utilization']>1).sum())
print(df['past_due_30_59'].value_counts().sort_index())
```

#### Univariate analysis
Target distribution and histograms of all features.

```python
df['credit_risk'].value_counts().plot(kind='bar',rot=0)
plt.title('Target distribution: (0: no default, 1: default)')
plt.show()
```

```python
df[features].hist(figsize=(14,10), bins=30)
plt.tight_layout()
plt.show()
```

#### Bivariate analysis
Mean and median of each feature for each class, and boxplots by class (outliers hidden with `showfliers=False` for readability).

```python
print(df.groupby('credit_risk')[features].mean())

print(df.groupby('credit_risk')[features].median())
```

```python
for col in features:
    sns.boxplot(x='credit_risk',y=col, data=df, showfliers=False)
    plt.title(col+' by credit risk')
    plt.show()
```

Default rate by age group, and by the number of late payments.

```python
age_group = pd.cut(df['age'],bins=[0,25,35,50,65,110])
print(df.groupby(age_group, observed=True)['credit_risk'].agg(['count', 'mean']))
```

```python
print(df.groupby("late_90")["credit_risk"].agg(["count", "mean"]))
print(df.groupby("past_due_30_59")["credit_risk"].agg(["count", "mean"]))
```

#### Multivariate analysis
Spearman correlation matrix of all variables and the correlation of each feature with the target.

```python
corr = df.corr(method='spearman')
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Spearman Correlation')
plt.show()
```

```python
print(corr["credit_risk"].drop("credit_risk").sort_values())
```

#### Saving the renamed dataset
The dataset with the new column names is saved to `dataset/processed/give_me_some_credit/` for the next step.

```python
df.to_csv(DATA_DIR + "processed/give_me_some_credit/give_me_some_credit.csv", index=False)
```

### 2.2 Preprocessing & Feature Engineering

Steps: train/test split, capping extreme values, fixing impossible ages, median imputation of missing values and scaling. All statistics (medians, 99th percentiles, scaling parameters) are computed on the **training set only** and then applied to the test set, to avoid data leakage.

```python
df = pd.read_csv(DATA_DIR + "processed/give_me_some_credit/give_me_some_credit.csv")
print(df.shape)
```

#### Train/test split
80% training and 20% test data, stratified on `credit_risk` (defaults are rare, so both sets must keep the same share), `random_state=42`.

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

#### Capping extreme past-due counts
The three past-due count columns contain a few extremely large values. They are capped at 13.

```python
past_due_cols = ["past_due_30_59", "past_due_60_89", "late_90"]

for col in past_due_cols:
    X_train[col] = X_train[col].clip(upper=13)
    X_test[col] = X_test[col].clip(upper=13)

print(X_train[past_due_cols].max())
```

#### Fixing impossible ages
An age of 0 is not valid, so it is replaced by the median age of the training set.

```python
age_median = X_train["age"].median()

X_train["age"] = X_train["age"].replace(0, age_median)
X_test["age"] = X_test["age"].replace(0, age_median)

print(X_train["age"].min(), X_test["age"].min())
```

#### Capping heavy right tails
Revolving utilisation, debt ratio and monthly income are strongly right-skewed. Values above the 99th percentile of the training set are capped at that percentile.

```python
cap_cols = ["revolving_utilization", "debt_ratio", "monthly_income"]

for col in cap_cols:
    upper = X_train[col].quantile(0.99)
    X_train[col] = X_train[col].clip(upper=upper)
    X_test[col] = X_test[col].clip(upper=upper)
    print(col, "cap:", round(upper, 2))
```

#### Median imputation
Missing `monthly_income` and `dependents` values are filled with the training-set median.

```python
for col in ["monthly_income","dependents"]:
    median =X_train[col].median()
    X_train[col]=X_train[col].fillna(median)
    X_test[col]=X_test[col].fillna(median)

print("Missing in train:",X_train.isnull().sum().sum())
print("Missing in test:",X_test.isnull().sum().sum())
```

#### Scaling
All features are standardised with `StandardScaler` (fitted on the training set). Scaled data is used by Logistic Regression, Linear Regression and SVM; the cleaned unscaled data is used by the Decision Tree and Random Forest.

```python
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[X_train.columns] = scaler.fit_transform(X_train)
X_test_scaled[X_test.columns] = scaler.transform(X_test)

print(X_train_scaled.mean().round(2))
print(X_train_scaled.std().round(2))
```

#### Saving the prepared datasets
Cleaned (unscaled) and scaled train/test sets and the targets are saved to `dataset/processed/give_me_some_credit/`.

```python
folder = DATA_DIR + "processed/give_me_some_credit/"

X_train.to_csv(folder + "X_train_clean.csv", index=False)
X_test.to_csv(folder + "X_test_clean.csv", index=False)
X_train_scaled.to_csv(folder + "X_train_scaled.csv", index=False)
X_test_scaled.to_csv(folder + "X_test_scaled.csv", index=False)
y_train.to_csv(folder + "y_train.csv", index=False)
y_test.to_csv(folder + "y_test.csv", index=False)
```

### 2.3 Modeling

The same five models as in Part 1 are trained, with these differences:
- Random Forest uses 100 trees (`n_jobs=-1` uses all CPU cores).
- The SVM is trained on a random sample of 5,000 training rows, because an RBF-SVM is very slow on the full training set.
- Defaults are rare, so the classification cutoff is not fixed at 0.5. It is chosen from F1 on the training set (final cutoff: 0.20).

First the prepared data from step 2.2 is loaded.

```python
folder = DATA_DIR + "processed/give_me_some_credit/"

X_train_clean = pd.read_csv(folder + "X_train_clean.csv")
X_test_clean = pd.read_csv(folder + "X_test_clean.csv")

X_train_scaled = pd.read_csv(folder + "X_train_scaled.csv")
X_test_scaled = pd.read_csv(folder + "X_test_scaled.csv")
y_train = pd.read_csv(folder + "y_train.csv")["credit_risk"]
y_test = pd.read_csv(folder + "y_test.csv")["credit_risk"]

print(X_train_scaled.shape, X_test_scaled.shape, y_train.shape)
```

#### Logistic and Linear Regression (scaled data)

```python
lr = LogisticRegression(C=np.inf, max_iter=1000)
lr.fit(X_train_scaled, y_train)
linreg = LinearRegression()
linreg.fit(X_train_scaled, y_train)
```

#### Decision Tree and Random Forest (cleaned, unscaled data)

```python
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train_clean, y_train)

rf=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_clean, y_train)
```

#### SVM (scaled data, 5,000-row sample)

```python
sample_idx = X_train_scaled.sample(n=5000, random_state=42).index
X_svm = X_train_scaled.loc[sample_idx]
y_svm = y_train.loc[sample_idx]

svm = SVC(kernel="rbf", probability=True, random_state=42)
svm.fit(X_svm, y_svm)
```

#### Predicted probabilities and scores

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

#### Baseline: cutoff 0.5
With the default 0.5 cutoff as a baseline. Because defaults are the minority class, 0.5 may not be a good threshold for F1.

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

#### Choosing the cutoff
F1 on the **training set** for several cutoffs. We use the training set so the test set is not involved in choosing the threshold.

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

#### Evaluation at the chosen cutoff (0.20)
Logistic and Linear Regression: confusion matrices and F1 on train and test sets.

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

Decision Tree, Random Forest and SVM at the same cutoff.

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

#### Regression-style metrics
MSE, RMSE, MAE, R2 and nMSE (MSE divided by the variance of the target) of the predicted probabilities / scores.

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

The same metrics for the Decision Tree, Random Forest and SVM on the test set.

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

#### Coefficient-based importance
This dataset has only numeric features (no one-hot encoding), so each feature has exactly one coefficient in the logistic and linear models.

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

#### Drop-one-feature importance for all five models
Each feature is removed in turn, each model is retrained and the **increase in test MSE** is recorded. This step retrains 5 models x 10 features on a large dataset, so it is the slowest part of the notebook.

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

#### Agreement between models: Spearman correlation
Spearman correlation between the drop-one importance values of each pair of models.

```python
spearman = drop_imp_all.corr(method="spearman")
print(spearman.round(2))
```

#### Top-5 and top-3 Jaccard overlap
Jaccard overlap of the most important features of each pair of models. Top-3 is also computed because the dataset has only 10 features, so a top-5 list already covers half of them.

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

#### Test MSE of all five models

```python
print("Test MSE of all 5 models:")
print("logistic:", round(mean_squared_error(y_test, lr_prob_test), 4))
print("linear:  ", round(mean_squared_error(y_test, lin_score_test), 4))
print("tree:    ", round(mean_squared_error(y_test, dt_prob_test), 4))
print("forest:  ", round(mean_squared_error(y_test, rf_prob_test), 4))
print("svm:     ", round(mean_squared_error(y_test, svm_prob_test), 4))
```

#### Saving results and figure
Saved to `results/give_me_some_credit/` and used in the comparison in Part 3.

```python
drop_imp_all.to_csv(RESULTS_DIR + "give_me_some_credit/drop_one_importance.csv")
spearman.to_csv(RESULTS_DIR + "give_me_some_credit/spearman_all_models.csv")
jaccard.to_csv(RESULTS_DIR + "give_me_some_credit/jaccard_all_models.csv")
jaccard3.to_csv(RESULTS_DIR + "give_me_some_credit/jaccard_top3.csv")

plot_data = drop_imp_all.sort_values("logistic")

plot_data.plot(kind="barh", figsize=(10, 7))
plt.title("Increase in test MSE when a feature is removed")
plt.xlabel("MSE increase")
plt.tight_layout()
plt.savefig(RESULTS_DIR + "give_me_some_credit/drop_one_importance.png", dpi=200)
plt.show()
```

#### Final performance table (test set)

```python
model_names = ["logistic", "linear", "tree", "forest", "svm"]

y_prob_test = [lr_prob_test, lin_score_test, dt_prob_test, rf_prob_test, svm_prob_test]
y_class_train = [lr_class_train, lin_class_train, dt_class_train, rf_class_train, svm_class_train]
y_class_test = [lr_class_test, lin_class_test, dt_class_test, rf_class_test, svm_class_test]

rows = []

for i in range(5):
    mse = mean_squared_error(y_test, y_prob_test[i])
    row = {
        "model": model_names[i],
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

perf.to_csv(RESULTS_DIR + "give_me_some_credit/model_performance.csv", index=False)
```

---
## Part 3 - Comparison of the Two Datasets

We compare how consistent the five models are in their feature importance on each dataset, using the results saved in Parts 1 and 2: the Spearman correlation matrices and the Jaccard overlap matrices. The results are read back from the `results/` folder.

```python
german_sp = pd.read_csv(RESULTS_DIR + "german_credit/spearman_all_models.csv", index_col=0)
gmsc_sp = pd.read_csv(RESULTS_DIR + "give_me_some_credit/spearman_all_models.csv", index_col=0)

german_jc = pd.read_csv(RESULTS_DIR + "german_credit/jaccard_all_models.csv", index_col=0)
gmsc_jc = pd.read_csv(RESULTS_DIR + "give_me_some_credit/jaccard_all_models.csv", index_col=0)
gmsc_jc3 = pd.read_csv(RESULTS_DIR + "give_me_some_credit/jaccard_top3.csv", index_col=0)

print("German Spearman")
print(german_sp.round(2))
print("\nGMSC Spearman")
print(gmsc_sp.round(2))
print("\nGerman top-5 Jaccard")
print(german_jc.round(2))
print("\nGMSC top-5 Jaccard")
print(gmsc_jc.round(2))
print("\nGMSC top-3 Jaccard")
print(gmsc_jc3.round(2))
```

#### Average agreement
To summarise a matrix in one number, we average its off-diagonal entries (pairs of two different models). The diagonal is skipped because it is always 1.

```python
models = ["logistic", "linear", "tree", "forest", "svm"]

def average_offdiagonal(table):
    total = 0
    count = 0
    for a in models:
        for b in models:
            if a !=b:
                total = total + table.loc[a, b]
                count = count + 1
    return total/count

print("German avg Spearman:", round(average_offdiagonal(german_sp), 3))
print("GMSC avg Spearman:", round(average_offdiagonal(gmsc_sp), 3))
print("German avg top-5 Jaccard:", round(average_offdiagonal(german_jc), 3))
print("GMSC avg top-5 Jaccard:", round(average_offdiagonal(gmsc_jc), 3))
print("GMSC avg top-3 Jaccard:", round(average_offdiagonal(gmsc_jc3), 3))
```

#### German Credit top-3 Jaccard
The top-3 Jaccard matrix is computed for the German data here, so both datasets can be compared with the same k.

```python
german_imp = pd.read_csv(RESULTS_DIR + "german_credit/drop_one_importance.csv", index_col=0)

top3_german = {}
for m in models:
    sorted_m = german_imp.sort_values(m, ascending=False)
    top3_german[m] = list(sorted_m.index[:3])
    print(m, top3_german[m])

german_jc3 = pd.DataFrame(index=models, columns=models, dtype=float)

for a in models:
    for b in models:
        shared=0
        for feature in top3_german[a]:
            if feature in top3_german[b]:
                shared = shared+1
        combined = 3+3-shared
        german_jc3.loc[a,b]=shared/combined

print(german_jc3.round(2))
print("German avg top-3 Jaccard:", round(average_offdiagonal(german_jc3), 3))
```

```python
german_jc3.to_csv(RESULTS_DIR + "german_credit/jaccard_top3.csv")
```

#### Summary table

```python
summary = pd.DataFrame({
    "dataset": ["German Credit", "Give Me Some Credit"],
    "n_features": [20, 10],
    "avg_spearman": [round(average_offdiagonal(german_sp), 3), round(average_offdiagonal(gmsc_sp), 3)],
    "avg_top3_jaccard": [round(average_offdiagonal(german_jc3), 3), round(average_offdiagonal(gmsc_jc3), 3)],
})

print(summary)
summary.to_csv(RESULTS_DIR + "comparison_summary.csv", index=False)
```

#### Heatmap comparison
Spearman correlation (top row) and top-3 Jaccard overlap (bottom row) for German Credit (left) and Give Me Some Credit (right).

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

sns.heatmap(german_sp, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[0, 0])
axes[0, 0].set_title("German: Spearman")

sns.heatmap(gmsc_sp, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[0, 1])
axes[0, 1].set_title("GMSC: Spearman")

sns.heatmap(german_jc3, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, ax=axes[1, 0])
axes[1, 0].set_title("German: top-3 Jaccard")

sns.heatmap(gmsc_jc3, annot=True, fmt=".2f", cmap="Greens", vmin=0, vmax=1, ax=axes[1, 1])
axes[1, 1].set_title("GMSC: top-3 Jaccard")

plt.tight_layout()
plt.savefig(RESULTS_DIR + "comparison_heatmaps.png", dpi=200)
plt.show()
```

#### Performance table for the report
The model performance tables of both datasets are combined into one table.

```python
perf_german = pd.read_csv(RESULTS_DIR + "german_credit/model_performance.csv")
perf_gmsc = pd.read_csv(RESULTS_DIR + "give_me_some_credit/model_performance.csv")

perf_german.insert(0, "dataset", "German Credit")
perf_gmsc.insert(0, "dataset", "Give Me Some Credit")

perf_all = pd.concat([perf_german, perf_gmsc], ignore_index=True)
perf_all.to_csv(RESULTS_DIR + "model_performance_all.csv", index=False)

paper_table = perf_all[["dataset", "model", "accuracy", "precision", "recall", "test_F1", "R2"]]
print(paper_table)
paper_table.to_csv(RESULTS_DIR + "paper_performance_table.csv", index=False)
```

---
## Output files

All files are written to the `results/` folder:

- `results/german_credit/` and `results/give_me_some_credit/`: `drop_one_importance.csv`, `spearman_all_models.csv`, `jaccard_all_models.csv`, `jaccard_top3.csv`, `model_performance.csv`, `drop_one_importance.png`
- `results/comparison_summary.csv`, `results/comparison_heatmaps.png`
- `results/model_performance_all.csv`, `results/paper_performance_table.csv`
