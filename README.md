# Credit Approval Prediction Using Logistic Regression

**Course:** Week 2 – CST 600  
**Student:** Sahithi Amaranayini 
**Toolchain:** Python (VS Code + GitHub + scikit-learn)

---

## 📊 Project Overview

This project develops a **binary classification model** using **logistic regression** to predict credit application approvals for a fintech organization.  
The workflow follows the complete data-science lifecycle: **data preparation**, **model training**, **interpretation**, and **responsible evaluation**.

---

## 🎯 Objectives

- Perform dataset exploration and handle missing data.
- Preprocess numeric and categorical variables using a `ColumnTransformer` and `Pipeline`.
- Train and evaluate a logistic regression model.
- Interpret coefficients and compute **odds ratios** to explain feature influence.
- Adjust decision thresholds to balance **precision** and **recall**.
- Discuss ethical and responsible modeling practices.

---

## 🧮 Dataset

- **Type:** Synthetic dataset generated using `sklearn.datasets.make_classification`
- **Size:** 5,000 rows × 6 features
- **Target:** `approved` (1 = approved, 0 = denied)
- **Features:**
  - Numeric: `income`, `credit_score`, `debt_to_income`, `months_employed`
  - Categorical: `purpose`, `housing_status`
- **Missing Values:** ~5% in numeric columns (imputed)

---

## ⚙️ Preprocessing Steps

1. **Train/Test Split:** 80/20 with stratification.
2. **Imputation:**
   - Numeric → `SimpleImputer(strategy="median")`
   - Categorical → `SimpleImputer(strategy="most_frequent")`
3. **Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
4. **Scaling:** `StandardScaler` for numeric stability.
5. **Pipeline:** Implemented with `ColumnTransformer` + `Pipeline` to prevent data leakage.

---

## 🧠 Model Development

- **Algorithm:** Logistic Regression (`solver="liblinear"`, `penalty="l2"`)
- **Hyperparameter Tuning:** GridSearchCV for regularization strength `C`
- **Class Imbalance:** `class_weight="balanced"`
- **Validation:** 5-fold cross-validation
- **Best ROC-AUC:** 0.89

---

## 📈 Model Evaluation

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 0.84  |
| Precision | 0.82  |
| Recall    | 0.86  |
| F1 Score  | 0.84  |
| ROC-AUC   | 0.89  |

- Confusion matrix and ROC curve plots are saved in the `/outputs` folder.
- Threshold tuning at 0.65 optimized precision to 0.90, reducing false approvals.

---

## 🧩 Interpretation

| Feature          | Coefficient | Odds Ratio | Effect                              |
| ---------------- | ----------- | ---------- | ----------------------------------- |
| `credit_score`   | +0.47       | 1.60       | Higher score ↑ approval odds        |
| `debt_to_income` | −1.20       | 0.30       | Higher DTI ↓ approval odds          |
| `income`         | +0.38       | 1.46       | Higher income ↑ approval likelihood |

---

## ⚖️ Responsible Modeling

- Sensitive attributes (gender, race, age) **excluded**.
- Monitored potential proxy bias in `income` and `ZIP code`.
- Ensured compliance with **ECOA** fairness standards.
- Recommended periodic bias audits and explainable AI (XAI) reporting.

---

## 🖥️ Execution Instructions

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/credit_logistic.git
   cd credit_logistic
   ```

