```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
```

```python
data_path = Path("A:\\HogwardsLegacy\\FALL_26\\CSE303_3.1\\credit_card_default_explainability_paper_project\\Credit_Card_Ddefault_Cross_Model_Explainability\\dataset\\raw\\german_credit\\german.data")
csv_path = Path("A:\\HogwardsLegacy\\FALL_26\\CSE303_3.1\\credit_card_default_explainability_paper_project\\Credit_Card_Ddefault_Cross_Model_Explainability\\dataset\\processed\\german_credit\\german_credit.csv")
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

```python
#df.info()
print("Duplicates:", df.duplicated().sum())
print(df["credit_risk"].value_counts(normalize=True)*100)
```

```python
num_cols = df.select_dtypes(include="number").columns.drop("credit_risk")
cat_cols = df.select_dtypes(include="object").columns
print(list(num_cols))
print(list(cat_cols))
```

```python
df["credit_risk"].value_counts().plot(kind="bar", rot=0)
plt.title("Target distribution (0=good, 1=bad)")
plt.show()
```

```python
print(df[num_cols].describe())
print(df[num_cols].skew())
print(df.groupby("credit_risk")[num_cols].mean())
```

```python
for col in num_cols:
    sns.boxplot(x="credit_risk", y=col, data=df)
    plt.title(col)
    plt.show()
```

```python
corr = df[num_cols].corr(method="spearman")
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()
```

```python
for col in cat_cols:
    print(col)
    print(df.groupby(col)["credit_risk"].agg(["count", "mean"]))
    print()
```

```python
for col in cat_cols:
    df.groupby(col)["credit_risk"].mean().plot(kind="bar",rot=0)
    plt.title(col + ": default rate")
    plt.show()
```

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

```python
df[num_cols].hist(figsize=(12, 8), bins=20)
plt.tight_layout()
plt.show()
```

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

```python
for col in cat_cols:
    df_labeled[col].value_counts().plot(kind="bar", rot=45)
    plt.title(col)
    plt.show()
```

## Bivariate_Analysis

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

```python
overall = df["credit_risk"].mean()*100

for col in cat_cols:
    rate = df_labeled.groupby(col)["credit_risk"].mean() * 100
    rate.plot(kind="bar", rot=45, color="red")
    plt.axhline(overall,color="black",linestyle="--")
    plt.title(col +": default rate (%)  (dashed line = overall)")
    plt.show()
```

## Multi_Variate_Analysis

```python
corr = df[num_cols].corr(method="spearman")
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Spearman correlation")
plt.show()

print("duration_months vs credit_amount:", round(corr.loc["duration_months", "credit_amount"], 2))
```

```python
corr_target = df[list(num_cols)+["credit_risk"]].corr(method="spearman")["credit_risk"]
print(corr_target.drop("credit_risk").sort_values())
```

```python
sns.scatterplot(x="duration_months",y="credit_amount",hue="credit_risk",data=df,alpha=0.6)
plt.show()
```

```python
sns.pairplot(df[["duration_months","credit_amount","age_years","credit_risk"]], hue="credit_risk")
plt.show()
```

```python
table = pd.pivot_table(df_labeled, values="credit_risk",
                       index="checking_account_status",
                       columns="credit_history", aggfunc="mean")
plt.figure(figsize=(9, 5))
sns.heatmap(table, annot=True, fmt=".2f", cmap="Reds")
plt.title("Default rate: checking account vs credit history")
plt.show()
```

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
