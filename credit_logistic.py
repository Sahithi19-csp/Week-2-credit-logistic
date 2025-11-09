"""
credit_logistic.py
Week 2 Assignment — Credit Approval with Logistic Regression

Requirements (install with pip):
    pip install numpy pandas scikit-learn matplotlib seaborn openpyxl

Usage:
    python credit_logistic.py

Outputs (in ./outputs):
    - eda_histograms.png
    - correlation_heatmap.png
    - roc_curve.png
    - threshold_metrics.csv
    - confusion_matrix.png
    - model_coefficients.csv

Notes:
    - The script generates a synthetic dataset by default. You can supply your own CSV by setting CSV_PATH.
    - The pipeline uses ColumnTransformer + Pipeline to ensure reproducible preprocessing.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    classification_report,
)

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === Option: load your CSV here (set CSV_PATH) ===
CSV_PATH = None  # e.g. "data/credit_applications.csv"

# === 1) Data generation / load ===
def generate_synthetic_credit(n_samples=5000, random_state=RANDOM_STATE):
    """
    Generate a synthetic credit approval dataset with:
      - numerical features: income, credit_score, debt_to_income, months_employed
      - categorical features: purpose (home, car, education, other), housing_status
      - binary target: approved (1) or denied (0)
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_clusters_per_class=2,
        weights=[0.35, 0.65],  # some class imbalance: fewer approvals
        flip_y=0.03,
        class_sep=1.0,
        random_state=random_state,
    )

    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(6)])
    # Map synthetic features to realistic-looking ones
    rng = np.random.RandomState(random_state)
    df["income"] = np.exp(df["feat_0"] / 2) * 30000 + rng.normal(0, 3000, size=n_samples)
    df["credit_score"] = (df["feat_1"] * 100) + 600 + rng.normal(0, 30, size=n_samples)
    df["debt_to_income"] = np.clip(np.abs(df["feat_2"]) * 0.3 + rng.normal(0, 0.05, size=n_samples), 0, 1)
    df["months_employed"] = np.clip((df["feat_3"] * 12) + 24 + rng.normal(0, 6, size=n_samples), 0, 600)
    # Categorical features
    purposes = ["home", "car", "education", "other"]
    housing = ["rent", "own", "mortgage"]
    df["purpose"] = rng.choice(purposes, size=n_samples, p=[0.3, 0.25, 0.15, 0.3])
    df["housing_status"] = rng.choice(housing, size=n_samples, p=[0.5, 0.2, 0.3])

    # Target: blend synthetic y with domain heuristics to make model interpretable
    probs = 1 / (1 + np.exp(-(
        0.00003 * df["income"] + 0.005 * (df["credit_score"] - 600)
        - 4.0 * df["debt_to_income"] + 0.002 * df["months_employed"]
    )))
    # Mix with base y to keep class structure
    final_target = (probs > rng.rand(n_samples)).astype(int)
    df["approved"] = final_target

    # Introduce missingness intentionally (~5% in some fields)
    for col in ["credit_score", "debt_to_income", "purpose"]:
        mask = rng.rand(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    # Drop synthetic feat_* columns
    df = df.drop(columns=[c for c in df.columns if c.startswith("feat_")])
    return df


if CSV_PATH:
    df = pd.read_csv(CSV_PATH)
else:
    df = generate_synthetic_credit(n_samples=5000)

print("Dataset shape:", df.shape)
print(df.head())

# === 1a) EDA: types, missingness, class balance ===
print("\n--- EDA ---")
print("Data types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().mean().round(3))

target_col = "approved"
print("\nClass counts:\n", df[target_col].value_counts(normalize=False))
print("\nClass balance (proportions):\n", df[target_col].value_counts(normalize=True).round(3))

# Save basic summary
df.describe(include="all").to_csv(os.path.join(OUTPUT_DIR, "dataset_summary.csv"))

# === Visual EDA: histograms and correlation heatmap ===
num_cols = df.select_dtypes(include=[np.number]).columns.drop(target_col).tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

# histograms
plt.figure(figsize=(12, 8))
df[num_cols].hist(bins=20, layout=(2, 3), figsize=(12, 8))
plt.tight_layout()
plt.suptitle("Numeric feature distributions", y=1.02)
plt.savefig(os.path.join(OUTPUT_DIR, "eda_histograms.png"), bbox_inches="tight")
plt.close()

# correlation heatmap
corr = df[num_cols + [target_col]].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap")
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
plt.close()

# pairwise relationships (optional large)
# sns.pairplot(df[num_cols + [target_col]].sample(500, random_state=RANDOM_STATE), hue=target_col)
# plt.savefig(os.path.join(OUTPUT_DIR, "pairwise_sample.png"))

# === 2) Preprocessing pipeline ===
# Split first to avoid data leakage
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Define columns
numeric_features = [c for c in num_cols]  # from earlier selection
categorical_features = cat_cols

# Imputers & transformers
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# Build final pipeline with logistic regression
# Use class_weight="balanced" to reduce bias from imbalance (justified if needed)
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        solver="liblinear",  # good for small-medium datasets
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=1000
    )),
])

# Optional hyperparameter tuning (small grid)
param_grid = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
    "classifier__penalty": ["l2"],
}

search = GridSearchCV(clf, param_grid, cv=5, scoring="roc_auc", n_jobs=-1, verbose=0)
search.fit(X_train, y_train)
print("Best params from GridSearchCV:", search.best_params_)
best_model = search.best_estimator_

# === 3) Model evaluation ===
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\n--- Evaluation on test set ---")
print(f"Accuracy: {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall: {rec:.3f}")
print(f"F1: {f1:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}")
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (default threshold=0.5)")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()

# === 3a) Coefficients & Odds Ratios ===
# Get feature names after preprocessing
# numeric_features -> scaled numbers
# categorical transformer one-hot output names:
ohe = best_model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
ohe_feature_names = list(ohe.get_feature_names_out(categorical_features))
feature_names = numeric_features + ohe_feature_names

coefs = best_model.named_steps["classifier"].coef_.flatten()
coef_df = pd.DataFrame({
    "feature": feature_names,
    "coef": coefs,
    "odds_ratio": np.exp(coefs)
}).sort_values(by="odds_ratio", ascending=False)

coef_df.to_csv(os.path.join(OUTPUT_DIR, "model_coefficients.csv"), index=False)
print("\nTop coefficients & odds ratios (saved to outputs/model_coefficients.csv):")
print(coef_df.head(12).to_string(index=False))

# Provide human-readable explanation for numeric coefficients:
print("\nInterpretation examples:")
for feature, coef, orr in coef_df.head(6).values:
    if feature in numeric_features:
        print(f" - A 1 standard-deviation increase in {feature} multiplies odds of approval by {orr:.3f} (coef={coef:.3f}).")
    else:
        print(f" - Being in category '{feature}' (vs. omitted baseline) multiplies odds by {orr:.3f} (coef={coef:.3f}).")

# === 4) Threshold & evaluation — ROC, threshold sweep ===
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"))
plt.close()

# Evaluate a range of thresholds and show tradeoffs
thresholds_to_eval = np.linspace(0.01, 0.99, 99)
rows = []
for thr in thresholds_to_eval:
    y_pred_thr = (y_proba >= thr).astype(int)
    rows.append({
        "threshold": thr,
        "accuracy": accuracy_score(y_test, y_pred_thr),
        "precision": precision_score(y_test, y_pred_thr, zero_division=0),
        "recall": recall_score(y_test, y_pred_thr, zero_division=0),
        "f1": f1_score(y_test, y_pred_thr, zero_division=0),
        "false_positive_rate": confusion_matrix(y_test, y_pred_thr)[0,1] / (confusion_matrix(y_test, y_pred_thr)[0].sum()),
        "false_negative_rate": confusion_matrix(y_test, y_pred_thr)[1,0] / (confusion_matrix(y_test, y_pred_thr)[1].sum()),
    })
thr_df = pd.DataFrame(rows)
thr_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_metrics.csv"), index=False)
print(f"\nSaved threshold metrics to {os.path.join(OUTPUT_DIR, 'threshold_metrics.csv')}")

# Choose threshold: fintech context — minimize false negatives (approve fewer risky customers) OR minimize false positives (rejecting good customers)?
# Example: We pick threshold to prioritize recall (minimize false negatives, i.e., approve good customers?). Usually in credit we want to avoid approving risky applicants -> minimize false positives (approving bad applicants).
# Let's pick threshold that achieves ~90% precision (to reduce approving risky customers). Find threshold nearest precision >= 0.90
best_thr = None
for row in rows:
    if row["precision"] >= 0.90:
        best_thr = row["threshold"]
        break
if best_thr is None:
    # fallback: threshold maximizing F1
    best_thr = thr_df.loc[thr_df["f1"].idxmax(), "threshold"]

print(f"\nSelected decision threshold: {best_thr:.3f}")
# metrics at this threshold
y_pred_selected = (y_proba >= best_thr).astype(int)
print("Metrics at selected threshold:")
print("Accuracy:", accuracy_score(y_test, y_pred_selected))
print("Precision:", precision_score(y_test, y_pred_selected, zero_division=0))
print("Recall:", recall_score(y_test, y_pred_selected, zero_division=0))
print("F1:", f1_score(y_test, y_pred_selected))

# === End ===
print("\nOutputs saved in the 'outputs' directory. Inspect CSVs and images for EDA, model coefficients, ROC, and threshold metrics.")
