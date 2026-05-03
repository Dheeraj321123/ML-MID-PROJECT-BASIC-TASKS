<div align="center">

# 🫀 Heart Disease Prediction
### ML Lab – Midterm Project

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)

![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)
![Task](https://img.shields.io/badge/Task-Classification-blueviolet?style=flat-square)
![Algorithms](https://img.shields.io/badge/Algorithms-2-orange?style=flat-square)
![Accuracy](https://img.shields.io/badge/Best%20Accuracy-85.33%25-blue?style=flat-square)
![Marks](https://img.shields.io/badge/Marks-35-red?style=flat-square)

</div>

---

## 📌 Project Overview

This project applies **Supervised Machine Learning** to predict whether a patient has heart disease based on clinical and physiological features. Two classification algorithms are implemented, compared, and analyzed in detail.

> **Course:** Machine Learning Lab &nbsp;|&nbsp; **Type:** Midterm Project &nbsp;|&nbsp; **Total Marks:** 35

---

## 📋 Project Requirements

| # | Requirement | Status |
|---|---|---|
| 1 | Use a custom dataset | ✅ Done |
| 2 | Perform basic EDA & understand dataset | ✅ Done |
| 3 | Simple visualizations / summaries | ✅ Done |
| 4 | Apply Supervised Learning (Classification) | ✅ Done |
| 5 | Implement at least 2 algorithms | ✅ Done |
| 6 | Perform comparison of results | ✅ Done |
| 7 | Accuracy / error metrics | ✅ Done |
| 8 | Explain performance differences | ✅ Done |

---

## 🗂️ Repository Structure

```
ML-MID-PROJECT-BASIC-TASKS/
│
├── 📓 ML_Project.ipynb      # Main Jupyter Notebook (all code + analysis)
├── 📊 heart.csv             # Dataset (918 patients, 12 columns)
├── 🗜️ archive.zip           # Original dataset archive from Kaggle
└── 📄 README.md             # Project documentation
```

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Name** | Heart Failure Prediction Dataset |
| **Source** | [Kaggle – fedesoriano](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) |
| **Records** | 918 patients |
| **Features** | 11 input features + 1 target variable |
| **Target** | `HeartDisease` → 0 = No Disease, 1 = Disease |
| **Missing Values** | None (clean dataset) |
| **Class Split** | 508 Disease (55.3%) · 410 No Disease (44.7%) |

### Feature Description

| Feature | Description | Type |
|---|---|---|
| `Age` | Patient age in years | Numerical |
| `Sex` | Gender (M/F) | Categorical |
| `ChestPainType` | Type of chest pain (ATA/NAP/ASY/TA) | Categorical |
| `RestingBP` | Resting blood pressure (mm Hg) | Numerical |
| `Cholesterol` | Serum cholesterol (mm/dl) | Numerical |
| `FastingBS` | Fasting blood sugar > 120 mg/dl | Binary |
| `RestingECG` | Resting ECG results | Categorical |
| `MaxHR` | Maximum heart rate achieved | Numerical |
| `ExerciseAngina` | Exercise-induced angina (Y/N) | Categorical |
| `Oldpeak` | ST depression value | Numerical |
| `ST_Slope` | Slope of peak exercise ST segment | Categorical |
| `HeartDisease` | **Target:** 0 = No Disease, 1 = Disease | Target |

---

## ⚙️ Tech Stack & Libraries

```python
import pandas as pd          # Data loading & manipulation
import numpy as np           # Numerical operations
import matplotlib.pyplot as plt  # Visualizations
import seaborn as sns        # Statistical plots

from sklearn.model_selection import train_test_split   # Data splitting
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Preprocessing
from sklearn.linear_model import LogisticRegression    # Algorithm 1
from sklearn.tree import DecisionTreeClassifier        # Algorithm 2
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)    # Evaluation
```

---

## 🔍 Exploratory Data Analysis (EDA)

Key findings from the dataset analysis:

- **Zero missing values** — dataset is clean and complete
- **Age range:** 28–77 years; most patients aged 50–65
- Patients with **Asymptomatic (ASY)** chest pain have significantly higher heart disease rates
- **ExerciseAngina = Yes** is strongly correlated with heart disease
- Higher **Oldpeak** values indicate greater heart disease risk
- **MaxHR** is generally lower in heart disease patients

**Visualizations generated:**
- Heart Disease class distribution (countplot)
- Age distribution by HeartDisease status (histplot)
- Model accuracy comparison (bar chart)
- Confusion matrices for both models (heatmap)
- Precision / Recall / F1 grouped bar chart

---

## 🤖 Algorithms Implemented

### Algorithm 1 — Logistic Regression
- Linear classification using the **sigmoid function**
- Best suited for linearly separable data
- `max_iter=1000` to ensure convergence
- Benefits greatly from **feature scaling** (StandardScaler)

### Algorithm 2 — Decision Tree Classifier
- Non-linear, rule-based classification
- Splits using **Gini Impurity**
- No depth limit (`max_depth=None`) — grows until pure leaves
- Scale-invariant by nature

**Preprocessing pipeline:**
1. One-Hot Encoding for categorical features (`pd.get_dummies`)
2. 80/20 Train-Test Split (`random_state=42`)
3. StandardScaler normalization

---

## 📈 Results & Comparison

### Performance Metrics

| Metric | Logistic Regression | Decision Tree |
|---|---|---|
| **Accuracy** | **85.33%** | 82.61% |
| **Precision** (weighted) | **85.72%** | 82.69% |
| **Recall** (weighted) | **85.33%** | 82.61% |
| **F1-Score** (weighted) | **85.40%** | 82.64% |

### Confusion Matrix Summary

| | Logistic Regression | Decision Tree |
|---|---|---|
| True Negatives | 67 | 62 |
| True Positives | 90 | 90 |
| False Positives | 10 | 15 |
| False Negatives | 17 | 17 |

> ✅ **Winner: Logistic Regression** with **85.33% accuracy**

---

## 💡 Why Logistic Regression Performs Better?

**1. Linear Separability**
The dataset features (Age, RestingBP, Cholesterol, MaxHR, Oldpeak) have approximately linear relationships with the target — favoring a linear model like Logistic Regression.

**2. Decision Tree Overfitting**
Without a `max_depth` constraint, the Decision Tree memorizes training data noise rather than learning general patterns, reducing test performance (classic overfitting).

**3. Effect of Feature Scaling**
StandardScaler significantly benefits Logistic Regression (gradient descent optimization). Decision Tree is inherently scale-invariant, so scaling has no effect on it.

**4. Bias-Variance Tradeoff**
Logistic Regression = lower variance → better generalization on 918-record dataset. Decision Tree = high variance → overfits on moderate-sized data.

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Dheeraj321123/ML-MID-PROJECT-BASIC-TASKS.git
cd ML-MID-PROJECT-BASIC-TASKS

# 2. Install required libraries
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Launch Jupyter Notebook
jupyter notebook ML_Project.ipynb
```

---

## 📊 Evaluation Criteria

| Criteria | Marks |
|---|---|
| Dataset selection & basic EDA | 8 |
| Implementation of 2 algorithms | 10 |
| Results comparison & analysis | 10 |
| Code quality & explanation (viva) | 7 |
| **Total** | **35** |

---

## 📚 References

- Fedesoriano. (2021). [Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction). Kaggle.
- Scikit-learn Developers. (2024). [scikit-learn Documentation](https://scikit-learn.org/stable/).
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

---

<div align="center">

Made with ❤️ for ML Lab Midterm &nbsp;|&nbsp; **Supervised Learning – Classification**

</div>
