"""
Train and evaluate the Scikit-learn Machine Learning classification model
for simulated emergency patient severity prediction.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split

from model.generate_dataset import (
    DATASET_PATH,
    MODEL_DIR,
    PRIORITY_CLASSES,
    save_dataset,
)

MODEL_PATH = MODEL_DIR / "triage_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

FEATURE_COLUMNS = [
    "age",
    "temperature",
    "heart_rate",
    "spo2",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "symptom_severity_score",
    "has_critical_symptom",
    "has_high_symptom",
]

FEATURE_LABELS = {
    "age": "Patient Age",
    "temperature": "Body Temperature (°C)",
    "heart_rate": "Heart Rate (bpm)",
    "spo2": "Oxygen Saturation (SpO2 %)",
    "systolic_bp": "Systolic Blood Pressure (mmHg)",
    "diastolic_bp": "Diastolic Blood Pressure (mmHg)",
    "respiratory_rate": "Respiratory Rate (breaths/min)",
    "symptom_severity_score": "Symptom Severity Score",
    "has_critical_symptom": "Critical Symptom Flag",
    "has_high_symptom": "High-Risk Symptom Flag",
}


def train_and_save_model(regenerate_data: bool = False) -> dict:
    """Train RandomForestClassifier on synthetic triage dataset and persist model + metrics."""
    if regenerate_data or not DATASET_PATH.exists():
        save_dataset(DATASET_PATH, n_per_class=600)

    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["severity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    report = classification_report(y_test, y_pred, labels=PRIORITY_CLASSES, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=PRIORITY_CLASSES)

    importances = [
        {
            "feature": col,
            "label": FEATURE_LABELS[col],
            "importance": round(float(imp) * 100, 2),
        }
        for col, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)
    ]
    importances.sort(key=lambda item: item["importance"], reverse=True)

    per_class_metrics = {}
    for cls in PRIORITY_CLASSES:
        per_class_metrics[cls] = {
            "precision": round(float(report[cls]["precision"]) * 100, 2),
            "recall": round(float(report[cls]["recall"]) * 100, 2),
            "f1_score": round(float(report[cls]["f1-score"]) * 100, 2),
            "support": int(report[cls]["support"]),
        }

    metrics = {
        "model_name": "Random Forest Classifier (Scikit-learn)",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(accuracy * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "cv_accuracy_mean": round(float(np.mean(cv_scores)) * 100, 2),
        "cv_accuracy_std": round(float(np.std(cv_scores)) * 100, 2),
        "classes": PRIORITY_CLASSES,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "feature_importances": importances,
        "disclaimer": (
            "Trained exclusively on a synthetic educational dataset. "
            "Predictions are academic simulations and NOT medically validated diagnoses."
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_columns": FEATURE_COLUMNS,
            "classes": list(clf.classes_),
        },
        MODEL_PATH,
    )
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = train_and_save_model(regenerate_data=True)
    print(f"Model trained successfully: {results['model_name']}")
    print(f"Test Accuracy: {results['accuracy']}% | Macro F1: {results['macro_f1']}% | 5-Fold CV: {results['cv_accuracy_mean']}%")
