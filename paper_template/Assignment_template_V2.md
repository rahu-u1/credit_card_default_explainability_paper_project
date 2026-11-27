     Assignment: Data-Driven Comparative
Analysis Using Public Datasets

      Objective

You will conduct a comparative data science study using multiple publicly available
datasets that have been used in prior academic research. Your work should be rigorous
enough to be extended into a publishable paper.

      PAPER TEMPLATE (MANDATORY
STRUCTURE)

1. Title

•  Clear, specific, and informative
•  Should reflect:
o  Domain
o  Type of analysis
o  Comparative nature

     Example:
“Comparative Analysis of Machine Learning Models on Public Healthcare Datasets for
Disease Prediction”

2. Abstract (150–250 words)

Include:

•  Problem statement
•  Datasets used
•  Methods applied
•  Key findings
•  Contribution

3. Keywords (4–6)

Examples:

•  Data Science
•  Machine Learning
•  EDA
•  Classification
•  Public Dataset

4. Introduction

Must include:

Importance of data-driven analysis

•  Background of the problem
•
•  Research gap (very important for publication)
•  Objectives of your study

     Suggested Structure:

•  Paragraph 1: Context
•  Paragraph 2: Challenges
•  Paragraph 3: Gap in existing studies
•  Paragraph 4: Your contribution

5. Related Work

Requirements:

•  Minimum 5–10 research papers
•  Papers must use same or similar datasets
•  Compare:

o  Methods used
o  Results reported
o  Limitations

     Tip:
Focus on how your work differs (e.g., comparative EDA across datasets, unified evaluation
framework, etc.)

6. Dataset Description

For EACH dataset:

•  Name
•  Source (must be public)
•  Link
•  Number of samples
•  Features
•  Target variable
•  Where it was used (cite at least one paper)

     Present in table format:

Dataset Domain Samples Features Task Source

7. Exploratory Data Analysis (EDA)

Perform for EACH dataset:

•  Missing values analysis
•  Data distribution
•  Correlation analysis
•  Outliers
•  Feature importance (basic)

Visualizations:

•  Histogram
•  Boxplot
•  Correlation heatmap

Comparative Analysis:

•  Highlight differences across datasets
Identify patterns and anomalies
•

8. Methodology

Include:

•  Preprocessing steps:

o  Missing value handling
o  Encoding
o  Scaling

•  Models used:

o  Linear Regression (for regression)

o  Logistic Regression
o  Decision Tree
o  Random Forest
o  Support Vector Machine

Explain:

•  Why these models were selected
•  Evaluation metrics:

o  Classification: Accuracy, Precision, Recall, F1-score
o  Regression: RMSE, MAE, R²

9. Experimental Results

Present results clearly:

Table Format (MANDATORY):

Dataset Model Accuracy Precision Recall F1-score

Analysis:

•  Which model performs best and why
•  Dataset-specific observations
•  General patterns across datasets

10. Discussion

Interpret results deeply

•
•  Explain:

o  Why some datasets perform better
o  Role of feature quality
o  Model sensitivity

     This section is critical for publication quality.

11. Conclusion

•  Summary of findings
•  Contributions
•  Limitations
•  Future work

12. References

•  Use IEEE / APA style
•  Must include:

o  Dataset sources
o  Related research papers

     DEMO PAPER (EXAMPLE FOR
STUDENTS)

Title

Comparative Machine Learning Analysis on Public Heart Disease and Diabetes Datasets

Abstract

This study presents a comparative analysis of machine learning models applied to two widely
used public healthcare datasets: the Heart Disease dataset and the Pima Indians Diabetes
dataset. Both datasets have been extensively used in prior research for disease prediction.
Exploratory Data Analysis (EDA) was conducted to understand feature distributions,
correlations, and data quality. Five machine learning models—Logistic Regression, Decision
Tree, Random Forest, Support Vector Machine, and Linear Regression (baseline)—were
applied. Results indicate that Random Forest consistently outperforms other models across
datasets, achieving the highest accuracy and F1-score. This study highlights the importance
of dataset characteristics in influencing model performance and provides insights for future
healthcare data analysis.

Introduction

Healthcare analytics has become a critical application of data science, enabling early disease
detection and improved patient outcomes. Machine learning models have been widely used
for predictive analysis in medical datasets. However, many studies focus on a single dataset,
limiting generalizability.

A key challenge lies in understanding how different datasets affect model performance.
Existing research often lacks cross-dataset comparisons under a unified experimental setup.

This study aims to address this gap by performing a comparative analysis using multiple
public healthcare datasets. The main contributions include:

•  Standardized EDA across datasets
•  Comparative model evaluation
•

Insights into dataset-driven performance variation

Dataset Description

Dataset

Samples Features

Task

Source

Heart Disease 303
768
Diabetes

14
9

Classification UCI Repository
Classification Kaggle

Both datasets have been used in multiple peer-reviewed studies for disease prediction.

EDA Summary

•  Heart dataset shows strong correlation between chest pain and target
•  Diabetes dataset has skewed glucose distribution
•  Missing values observed in BMI feature

     Comparative Insight:

•  Heart dataset has stronger feature-target relationships
•  Diabetes dataset is noisier

Methodology

•  Missing values filled using mean imputation
•  Features scaled using StandardScaler
•  Models applied:

o  Logistic Regression
o  Decision Tree
o  Random Forest
o  SVM

Evaluation metrics: Accuracy, Precision, Recall, F1-score

Results

Model

Dataset
Accuracy Precision Recall F1-score
Heart  Random Forest
0.89
Heart
SVM
0.85
0.82
Diabetes Random Forest
Diabetes Logistic Regression 0.78

0.90  0.89
0.86  0.85
0.83  0.81
0.79  0.77

0.88
0.84
0.80
0.76

Discussion

Random Forest performs best due to its ability to handle feature interactions. The Heart
dataset yields better results due to clearer feature relationships, while the Diabetes dataset
shows lower performance due to noise and imbalance.

Conclusion

This study demonstrates that dataset characteristics significantly impact machine learning
performance. Future work will include deep learning models and additional datasets.

     FINAL INSTRUCTIONS FOR
STUDENTS

•  Use at least 2–3 datasets
•  Ensure datasets are used in published research
•  Maintain reproducibility (code + dataset links)
•  Write clearly and academically
•  Avoid plagiarism (strictly checked)

