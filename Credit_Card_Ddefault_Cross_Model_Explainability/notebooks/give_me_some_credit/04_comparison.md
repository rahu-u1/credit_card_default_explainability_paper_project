```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

```python
german_sp = pd.read_csv("../../results/german_credit/spearman_all_models.csv", index_col=0)
gmsc_sp = pd.read_csv("../../results/give_me_some_credit/spearman_all_models.csv", index_col=0)

german_jc = pd.read_csv("../../results/german_credit/jaccard_all_models.csv", index_col=0)
gmsc_jc = pd.read_csv("../../results/give_me_some_credit/jaccard_all_models.csv", index_col=0)
gmsc_jc3 = pd.read_csv("../../results/give_me_some_credit/jaccard_top3.csv", index_col=0)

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

```python
german_imp = pd.read_csv("../../results/german_credit/drop_one_importance.csv", index_col=0)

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
german_jc3.to_csv("../../results/german_credit/jaccard_top3.csv")
```

```python
summary = pd.DataFrame({
    "dataset": ["German Credit", "Give Me Some Credit"],
    "n_features": [20, 10],
    "avg_spearman": [round(average_offdiagonal(german_sp), 3), round(average_offdiagonal(gmsc_sp), 3)],
    "avg_top3_jaccard": [round(average_offdiagonal(german_jc3), 3), round(average_offdiagonal(gmsc_jc3), 3)],
})

print(summary)
summary.to_csv("../../results/comparison_summary.csv", index=False)
```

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
plt.savefig("../../results/comparison_heatmaps.png", dpi=200)
plt.show()
```

```python
perf_german = pd.read_csv("../../results/german_credit/model_performance.csv")
perf_gmsc = pd.read_csv("../../results/give_me_some_credit/model_performance.csv")

perf_german.insert(0, "dataset", "German Credit")
perf_gmsc.insert(0, "dataset", "Give Me Some Credit")

perf_all = pd.concat([perf_german, perf_gmsc], ignore_index=True)
perf_all.to_csv("../../results/model_performance_all.csv", index=False)

paper_table = perf_all[["dataset", "model", "accuracy", "precision", "recall", "test_F1", "R2"]]
print(paper_table)
paper_table.to_csv("../../results/paper_performance_table.csv", index=False)
```
