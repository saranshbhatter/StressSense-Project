
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------
DATA_PATH = Path("data/stresssense_synthetic_dataset.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "stresssense_model.pkl"
RESULTS_PATH = MODEL_DIR / "model_results.json"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}\n"
        "Run generate_dataset.py first."
    )

# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------
df = pd.read_csv(DATA_PATH)

target = "stress_level"

required_columns = {
    "user_type", "age", "gender", "sleep_hours",
    "exercise_sessions_per_week", "screen_time_hours",
    "social_media_hours", "anxiety_rating", "social_support",
    "peer_pressure", "financial_stress", "health_concern",
    "study_work_hours", "deadlines_or_exams_next_week",
    "responsibility_load", target
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

if df.empty:
    raise ValueError("Dataset is empty.")

if df[target].isna().any():
    raise ValueError("The target column contains missing values.")

expected_labels = {"Low", "Moderate", "High"}
if set(df[target].unique()) != expected_labels:
    raise ValueError(
        f"Expected labels {expected_labels}, "
        f"found {set(df[target].unique())}"
    )

X = df.drop(columns=[target])
y = df[target]

# --------------------------------------------------
# 3. Stratified train/test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 4. Compare models using the same training split
# --------------------------------------------------
models = {
    "Dummy Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=250,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
fitted_models = {}

print("\nStressSense model comparison")
print("=" * 60)
print(f"Total records: {len(df)}")
print(f"Training records: {len(X_train)}")
print(f"Testing records: {len(X_test)}")
print("\nTraining and evaluating models...\n")

for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator)
    ])

    # Cross-validation uses only the training set.
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro"
        },
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results.append({
        "model": name,
        "test_accuracy": round(accuracy, 4),
        "test_macro_f1": round(macro_f1, 4),
        "cv_accuracy_mean": round(
            cv_scores["test_accuracy"].mean(), 4
        ),
        "cv_macro_f1_mean": round(
            cv_scores["test_macro_f1"].mean(), 4
        )
    })

    fitted_models[name] = pipeline

    print(f"{name}")
    print(f"  Test accuracy: {accuracy:.4f}")
    print(f"  Test macro-F1: {macro_f1:.4f}")
    print(
        "  5-fold CV accuracy: "
        f"{cv_scores['test_accuracy'].mean():.4f}"
    )
    print(
        "  5-fold CV macro-F1: "
        f"{cv_scores['test_macro_f1'].mean():.4f}\n"
    )

# --------------------------------------------------
# 5. Select the best non-baseline model by CV macro-F1
# --------------------------------------------------
candidate_results = [
    item for item in results
    if item["model"] != "Dummy Baseline"
]

best_result = max(
    candidate_results,
    key=lambda item: item["cv_macro_f1_mean"]
)

best_name = best_result["model"]
best_model = fitted_models[best_name]

# Save the fitted model and its feature/class metadata.
artifact = {
    "model": best_model,
    "model_name": best_name,
    "feature_columns": X.columns.tolist(),
    "class_labels": ["Low", "Moderate", "High"],
    "synthetic_data": True,
    "warning": (
        "Trained on synthetic labels. Metrics demonstrate pipeline "
        "behavior only and do not establish real-world stress prediction."
    )
}

joblib.dump(artifact, MODEL_PATH)

# --------------------------------------------------
# 6. Save and display test results
# --------------------------------------------------
results = sorted(
    results,
    key=lambda item: item["cv_macro_f1_mean"],
    reverse=True
)

with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

test_predictions = best_model.predict(X_test)

print("\n" + "=" * 60)
print("FINAL MODEL")
print("=" * 60)
print("Selected model:", best_name)
print("Selection basis: highest 5-fold CV macro-F1")
print("\nClassification report on held-out test data:")
print(classification_report(
    y_test,
    test_predictions,
    labels=["Low", "Moderate", "High"],
    zero_division=0
))

print("Confusion matrix (rows=true, columns=predicted)")
print("Label order: Low, Moderate, High")
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=["Low", "Moderate", "High"]
))

print("\nModel comparison:")
print(pd.DataFrame(results).to_string(index=False))

print("\nSaved model:", MODEL_PATH.resolve())
print("Saved results:", RESULTS_PATH.resolve())

print(
    "\nIMPORTANT: These records and labels are synthetic. "
    "Do not report these metrics as validated real-world performance."
)
