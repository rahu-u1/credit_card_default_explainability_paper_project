```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
df= pd.read_csv(r"A:\HogwardsLegacy\FALL_26\CSE303_3.1\credit_card_default_explainability_paper_project\Credit_Card_Ddefault_Cross_Model_Explainability\dataset\raw\give_me_some_credit\train.csv")
df.sample(10)
```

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

```python
print(df.shape)
print("Duplicates:", df.duplicated().sum())
print(df.isnull().sum())
print(df["credit_risk"].value_counts())
print(df["credit_risk"].value_counts(normalize=True) * 100)
df.sample(10)
```

```python
features = df.columns.drop('credit_risk')
print(list(features))
```

```python
print(df.isnull().mean()*100)

```

```python
missing_income = df[df['monthly_income'].isnull()]
has_income=df[df['monthly_income'].notnull()]

print('Default rate','missing income: ', missing_income['credit_risk'].mean())
print('default rate', 'present income: ', has_income['credit_risk'].mean())
```

```python
print(df.describe().T)
print(df[features].skew())
```

```python
print('Age of 0: ',(df['age']==0).sum())
print('Utilization above 1: ', (df['revolving_utilization']>1).sum())
print(df['past_due_30_59'].value_counts().sort_index())
```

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

```python
print(df.groupby('credit_risk')[features].mean())

print(df.groupby('credit_risk')[features].median())
```

```python
for col in features:
    sns.boxplot(x='credit_risk',y=col, data=df, showfliers=False)
    plt.title(col+' by credit risk')
    plt.show
```

```python
age_group = pd.cut(df['age'],bins=[0,25,35,50,65,110])
print(df.groupby(age_group, observed=True)['credit_risk'].agg(['count', 'mean']))
```

```python
print(df.groupby("late_90")["credit_risk"].agg(["count", "mean"]))
print(df.groupby("past_due_30_59")["credit_risk"].agg(["count", "mean"]))
```

```python
corr = df.corr(method='spearman')
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=1, vmax=1)
plt.title('Spearman Correlation')
plt.show()
```

```python
print(corr["credit_risk"].drop("credit_risk").sort_values())
```

```python
df.to_csv("../../dataset/processed/give_me_some_credit/give_me_some_credit.csv", index=False)

```
