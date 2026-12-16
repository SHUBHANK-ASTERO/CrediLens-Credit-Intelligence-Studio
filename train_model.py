from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

# These six inputs are the same fields shown in the CrediLens user interface.
FEATURES = [
    "annual_income",
    "existing_debt",
    "missed_payments",
    "loan_amount",
    "previous_defaults",
    "credit_history_years",
]
TARGET = "creditworthy"

def main():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), FEATURES)
    ])

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )
    }

    results = {}
    best_name, best_pipeline, best_auc = None, None, -1

    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessing", preprocess),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)

        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, pred, zero_division=0), 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, zero_division=0, output_dict=True
            )
        }
        if auc > best_auc:
            best_name, best_pipeline, best_auc = name, pipeline, auc

    joblib.dump(best_pipeline, MODEL_DIR / "credit_scoring_model.joblib")
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"selected_model": best_name, "results": results}, f, indent=2)

    print(f"Selected model: {best_name}")
    print(f"Test accuracy: {results[best_name]['accuracy']:.1%}")
    print(f"Test ROC-AUC: {results[best_name]['roc_auc']:.3f}")
    print("Model saved to models/credit_scoring_model.joblib")

if __name__ == "__main__":
    main()
