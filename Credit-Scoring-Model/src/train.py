from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "credit_demo.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "annual_income", "monthly_debt", "payment_history_score",
    "credit_utilization", "account_age_years",
    "recent_late_payments", "debt_to_income_ratio"
]
TARGET = "creditworthy_demo_label"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run: python src\\generate_data.py")

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, FEATURES)
    ])

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
    }

    results = []
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }
        results.append(metrics)
        fitted[name] = pipeline

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(ROOT / "model_results.csv", index=False)

    best_name = str(results_df.iloc[0]["model"])
    joblib.dump(fitted[best_name], MODEL_DIR / "credit_scoring_demo.joblib")
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({"selected_model": best_name, "features": FEATURES}, f, indent=2)

    print("\nModel comparison:")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved best demo model: {best_name}")
    print("Results saved to model_results.csv")
    print("This is a synthetic educational demonstration only.")

if __name__ == "__main__":
    main()
