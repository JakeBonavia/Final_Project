# Gun Violence Level Classifier — Random Forest

A machine learning project that predicts whether a U.S. county has **high or low gun violence** using a Random Forest classifier, with hyperparameter tuning and SHAP-based model explainability.

---

## Overview

This notebook builds a binary classification model on county-level gun violence data. Counties are labeled as `high` or `low` risk based on their violence level, and the model is trained to predict that label from socioeconomic and demographic features.

---

## What's Inside

- **Data loading & exploration** — class balance check, feature inspection
- **Baseline Random Forest** — 100 trees, default hyperparameters
- **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve
- **Hyperparameter tuning** — GridSearchCV with 5-fold cross-validation, optimizing for recall
- **Before vs. after comparison** — metrics table showing improvement from tuning
- **Feature importance** — top 10 features by mean decrease in Gini impurity
- **SHAP analysis** — TreeExplainer summary bar chart and beeswarm plot for interpretability

---

## Dataset

`gun_violence_with_levels.csv` — county-level dataset with a `violence_level` target column (`high` / `low`).

> Note: the dataset is not included in this repo. You will need to supply your own copy to run the notebook.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
shap
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap
```

---

## How to Run

1. Clone the repo and open `jake_random_forest.ipynb` in Jupyter
2. Place `gun_violence_with_levels.csv` in the same directory
3. Run all cells top to bottom

---

## Author

Jake Bonavia
