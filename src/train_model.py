
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# CUSTOMER CHURN PREDICTION MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "European_Bank.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("\nCUSTOMER CHURN PREDICTION")
print("=" * 55)

# 1. Load data
print("\n[1/6] Loading customer data...")

df = pd.read_csv(DATA_FILE)

# Remove columns that do not provide useful predictive information
drop_columns = ["CustomerId", "Surname", "Year"]
df = df.drop(columns=drop_columns, errors="ignore")

# Target variable
X = df.drop(columns=["Exited"])
y = df["Exited"]

print(f"Customers loaded: {len(df):,}")
print(f"Features selected: {X.shape[1]}")

# 2. Identify feature types
print("\n[2/6] Preparing features...")

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 3. Split data
print("\n[3/6] Splitting training and testing data...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

# 4. Train models
print("\n[4/6] Training machine-learning models...")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4)
    })

    trained_models[name] = pipeline

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    # Save confusion matrix
    cm = confusion_matrix(y_test, predictions)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Retained", "Actual Exited"],
        columns=["Predicted Retained", "Predicted Exited"]
    )

    safe_name = name.lower().replace(" ", "_")

    cm_df.to_csv(
        OUTPUT_DIR / f"confusion_matrix_{safe_name}.csv"
    )

    # Save classification report
    report = classification_report(
        y_test,
        predictions,
        target_names=["Retained", "Exited"],
        zero_division=0
    )

    (OUTPUT_DIR / f"classification_report_{safe_name}.txt").write_text(
        report,
        encoding="utf-8"
    )

# 5. Compare models
print("\n[5/6] Comparing model performance...")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

# 6. Save best model
print("\n[6/6] Saving best model...")

model_path = MODEL_DIR / "best_churn_model.joblib"

joblib.dump(best_model, model_path)

# Save model information
model_info = f"""
CUSTOMER CHURN MODEL SUMMARY
============================

Best Model: {best_model_name}

Training customers: {len(X_train)}
Testing customers: {len(X_test)}

Performance:
{results_df.to_string(index=False)}

Target:
Exited = 1 means customer left.
Exited = 0 means customer stayed.

Model file:
models/best_churn_model.joblib

Note:
Performance is measured on a held-out test set.
The model predicts patterns in this dataset and
does not guarantee future customer behaviour.
"""

(OUTPUT_DIR / "model_summary.txt").write_text(
    model_info,
    encoding="utf-8"
)

print("\n" + "=" * 55)
print("MODEL TRAINING COMPLETED!")
print(f"Best model: {best_model_name}")
print(f"Model saved: {model_path}")
print(f"Reports saved in: {OUTPUT_DIR}")
print("=" * 55)
