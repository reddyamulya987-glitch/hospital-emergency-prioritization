"""
================================================================================
MediQueue AI — Intelligent Hospital Emergency Patient Prioritization System
ALL-IN-ONE STANDALONE SINGLE-FILE EDITION (Ready to run directly in VS Code!)
================================================================================

HOW TO RUN IN VS CODE:
1. Open this file (mediqueue_single_file.py) in VS Code.
2. Install dependencies once in VS Code Terminal:
       pip install flask scikit-learn pandas numpy joblib werkzeug
3. Click the "Run Python File" (▶) button in the top-right corner of VS Code
   (or run: python mediqueue_single_file.py).
4. Open http://127.0.0.1:5000 in your browser (opens automatically!).
   Demo Login: admin / admin123  (or click "Chief Administrator" autofill)

ACADEMIC DISCLAIMER:
This is an academic simulation prototype using 100% synthetic data and an
educational Scikit-learn classifier. Do NOT use for real-world medical triage.
"""

from datetime import datetime, timedelta, timezone
from functools import wraps
import csv
import heapq
import io
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import webbrowser

from flask import Flask, Response, jsonify, request, send_file, session
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from werkzeug.security import check_password_hash, generate_password_hash

# ==============================================================================
# 1. CONFIGURATION & PATHS (AUTO-CREATED BESIDE THIS FILE)
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "mediqueue_standalone_data"
DB_PATH = DATA_DIR / "hospital_triage.db"
DATASET_PATH = DATA_DIR / "synthetic_triage_dataset.csv"
MODEL_PATH = DATA_DIR / "triage_model.joblib"
METRICS_PATH = DATA_DIR / "model_metrics.json"
LOCAL_AURA_IMAGE = BASE_DIR / "frontend" / "static" / "img" / "biometric-aura.jpg"

PRIORITY_CLASSES = ["Critical", "High", "Moderate", "Low"]
PRIORITY_RANK = {"Critical": 1, "High": 2, "Moderate": 3, "Low": 4}
VALID_STATUSES = ("Waiting", "Under Treatment", "Attended")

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

SYMPTOM_CATALOG = {
    "Chest Pain": {"score": 9.5, "tier": "critical", "keywords": ["chest pain", "angina", "heart attack", "cardiac"]},
    "Severe Shortness of Breath": {"score": 9.5, "tier": "critical", "keywords": ["shortness of breath", "difficulty breathing", "dyspnea", "can't breathe", "respiratory distress", "gasping"]},
    "Unconsciousness / Syncope": {"score": 10.0, "tier": "critical", "keywords": ["unconscious", "fainted", "syncope", "unresponsive", "collapse", "coma"]},
    "Severe Bleeding": {"score": 9.5, "tier": "critical", "keywords": ["severe bleeding", "hemorrhage", "heavy bleeding", "profuse bleeding"]},
    "Seizures": {"score": 9.0, "tier": "critical", "keywords": ["seizure", "convulsion", "epileptic"]},
    "Stroke Symptoms (Slurred Speech / Weakness)": {"score": 9.5, "tier": "critical", "keywords": ["stroke", "slurred speech", "facial droop", "paralysis", "one-sided weakness"]},
    "Severe Allergic Reaction": {"score": 9.0, "tier": "critical", "keywords": ["anaphylaxis", "throat swelling", "severe allergic"]},
    "Head Injury / Trauma": {"score": 7.5, "tier": "high", "keywords": ["head injury", "trauma", "concussion", "accident"]},
    "Severe Abdominal Pain": {"score": 7.0, "tier": "high", "keywords": ["abdominal pain", "severe stomach", "appendicitis"]},
    "Persistent High Fever": {"score": 6.5, "tier": "high", "keywords": ["high fever", "chills", "rigors"]},
    "Suspected Fracture / Dislocation": {"score": 6.5, "tier": "high", "keywords": ["fracture", "broken bone", "dislocation"]},
    "Severe Dehydration / Vomiting": {"score": 6.5, "tier": "high", "keywords": ["persistent vomiting", "dehydration", "blood in vomit"]},
    "Moderate Fever": {"score": 4.5, "tier": "moderate", "keywords": ["fever", "febrile", "body ache"]},
    "Dizziness / Weakness": {"score": 4.8, "tier": "moderate", "keywords": ["dizziness", "dizzy", "lightheaded", "weakness", "vertigo"]},
    "Persistent Cough / Wheezing": {"score": 4.5, "tier": "moderate", "keywords": ["wheezing", "persistent cough", "asthma", "bronchitis"]},
    "Moderate Pain / Migraine": {"score": 4.2, "tier": "moderate", "keywords": ["migraine", "severe headache", "kidney stone", "back pain"]},
    "Laceration / Wound": {"score": 4.0, "tier": "moderate", "keywords": ["laceration", "deep cut", "wound", "burn"]},
    "Mild Cough / Cold": {"score": 1.8, "tier": "low", "keywords": ["mild cough", "cold", "runny nose", "sore throat", "congestion"]},
    "Minor Cut / Sprain": {"score": 2.0, "tier": "low", "keywords": ["minor cut", "sprain", "bruise", "scrape", "twisted ankle"]},
    "Mild Headache": {"score": 1.5, "tier": "low", "keywords": ["mild headache", "headache", "fatigue", "tired"]},
    "Skin Rash / Mild Allergy": {"score": 2.2, "tier": "low", "keywords": ["rash", "itching", "mild allergy", "hives"]},
    "Routine Follow-up / Prescription": {"score": 1.0, "tier": "low", "keywords": ["follow-up", "routine", "checkup", "refill"]},
}


# ==============================================================================
# 2. SYNTHETIC DATASET & SCIKIT-LEARN MACHINE LEARNING MODEL
# ==============================================================================

def extract_symptom_features(symptoms_text: str) -> dict:
    text = (symptoms_text or "").strip().lower()
    if not text:
        return {"symptom_severity_score": 1.5, "has_critical_symptom": 0, "has_high_symptom": 0, "matched_symptoms": []}

    matched = []
    max_score = 0.0
    has_critical = 0
    has_high = 0
    for label, meta in SYMPTOM_CATALOG.items():
        if label.lower() in text or any(kw in text for kw in meta["keywords"]):
            matched.append((label, meta["score"], meta["tier"]))
            if meta["score"] > max_score:
                max_score = meta["score"]
            if meta["tier"] == "critical":
                has_critical = 1
            elif meta["tier"] == "high":
                has_high = 1

    if matched:
        bonus = min(1.2, max(0, len(matched) - 1) * 0.35)
        score = min(10.0, round(max_score + bonus, 2))
    else:
        if any(w in text for w in ["severe", "intense", "extreme", "acute", "emergency"]):
            score, has_high = 6.5, 1
        elif any(w in text for w in ["moderate", "pain", "nausea", "swelling"]):
            score = 4.0
        else:
            score = 2.0

    return {
        "symptom_severity_score": float(score),
        "has_critical_symptom": int(has_critical),
        "has_high_symptom": int(has_high),
        "matched_symptoms": [m[0] for m in matched],
    }


def generate_synthetic_dataset(n_per_class: int = 600, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    rows = []

    for i in range(n_per_class):
        a = i % 5
        age = int(rng.integers(18, 92))
        if a == 0:
            temp, hr, spo2, sys_bp, dia_bp, rr = rng.normal(38.1, 0.9), rng.normal(128, 14), rng.uniform(76, 88.5), rng.normal(105, 18), rng.normal(66, 12), rng.uniform(28, 40)
            sym_score, hc, hh = rng.uniform(8.5, 10.0), 1, 0
        elif a == 1:
            temp, hr, spo2, sys_bp, dia_bp, rr = rng.normal(36.7, 0.7), rng.uniform(130, 175), rng.uniform(84, 93), rng.uniform(68, 88), rng.uniform(40, 58), rng.uniform(24, 34)
            sym_score, hc, hh = rng.uniform(8.8, 10.0), 1, 0
        elif a == 2:
            temp, hr, spo2, sys_bp, dia_bp, rr = rng.normal(37.1, 0.5), rng.normal(112, 16), rng.uniform(88, 95), rng.uniform(186, 225), rng.uniform(112, 136), rng.uniform(22, 32)
            sym_score, hc, hh = rng.uniform(8.5, 10.0), 1, 0
        elif a == 3:
            temp = rng.choice([rng.uniform(40.1, 41.8), rng.uniform(34.2, 35.1)])
            hr, spo2, sys_bp, dia_bp, rr = rng.uniform(125, 165), rng.uniform(82, 91), rng.uniform(74, 92), rng.uniform(45, 60), rng.uniform(26, 38)
            sym_score, hc, hh = rng.uniform(7.5, 10.0), int(rng.choice([0, 1], p=[0.25, 0.75])), 1
        else:
            temp = rng.normal(36.3, 0.8)
            hr = rng.choice([rng.uniform(36, 46), rng.uniform(140, 180)])
            spo2, sys_bp, dia_bp = rng.uniform(78, 89), rng.uniform(72, 95), rng.uniform(44, 62)
            rr = rng.choice([rng.uniform(7, 10), rng.uniform(29, 39)])
            sym_score, hc, hh = rng.uniform(8.5, 10.0), 1, int(rng.choice([0, 1]))
        rows.append((age, temp, hr, spo2, sys_bp, dia_bp, rr, sym_score, hc, hh, "Critical"))

    for i in range(n_per_class):
        a = i % 4
        age = int(rng.integers(10, 88))
        if a == 0:
            temp, hr, spo2, sys_bp, dia_bp, rr, sym_score = rng.uniform(39.0, 40.1), rng.uniform(110, 132), rng.uniform(90, 93.5), rng.normal(128, 16), rng.normal(80, 10), rng.uniform(22, 28), rng.uniform(6.0, 8.2)
        elif a == 1:
            temp, hr, spo2, sys_bp, dia_bp, rr, sym_score = rng.normal(37.2, 0.5), rng.uniform(98, 124), rng.uniform(92, 96), rng.uniform(162, 185), rng.uniform(98, 114), rng.uniform(20, 26), rng.uniform(6.2, 8.0)
        elif a == 2:
            temp, hr, spo2, sys_bp, dia_bp, rr, sym_score = rng.normal(37.4, 0.6), rng.uniform(106, 130), rng.uniform(91, 95.5), rng.uniform(92, 148), rng.uniform(60, 92), rng.uniform(21, 27), rng.uniform(6.5, 8.3)
        else:
            temp, hr, spo2, sys_bp, dia_bp, rr, sym_score = rng.uniform(38.4, 39.6), rng.uniform(112, 134), rng.uniform(90.5, 94.5), rng.uniform(89, 102), rng.uniform(55, 68), rng.uniform(22, 27), rng.uniform(5.8, 7.8)
        rows.append((age, temp, hr, spo2, sys_bp, dia_bp, rr, sym_score, 0, 1, "High"))

    for i in range(n_per_class):
        age = int(rng.integers(5, 82))
        temp = rng.uniform(37.6, 38.9) if i % 2 == 0 else rng.normal(37.1, 0.4)
        hr, spo2 = rng.uniform(92, 112), rng.uniform(94.0, 97.2)
        sys_bp = rng.uniform(132, 158) if i % 3 == 0 else rng.uniform(108, 138)
        dia_bp = rng.uniform(84, 98) if i % 3 == 0 else rng.uniform(68, 86)
        rr, sym_score = rng.uniform(18, 22.5), rng.uniform(3.5, 5.8)
        hh = int(rng.choice([0, 1], p=[0.85, 0.15]))
        rows.append((age, temp, hr, spo2, sys_bp, dia_bp, rr, sym_score, 0, hh, "Moderate"))

    for i in range(n_per_class):
        age = int(rng.integers(4, 78))
        rows.append((age, rng.uniform(36.2, 37.5), rng.uniform(60, 94), rng.uniform(96.5, 100.0), rng.uniform(104, 130), rng.uniform(64, 84), rng.uniform(12, 18.5), rng.uniform(1.0, 3.2), 0, 0, "Low"))

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["severity"])
    df["temperature"] = (df["temperature"] + rng.normal(0, 0.35, size=len(df))).clip(34.0, 42.5).round(1)
    df["heart_rate"] = (df["heart_rate"] + rng.normal(0, 6.0, size=len(df))).clip(35, 200).round(0).astype(int)
    df["spo2"] = (df["spo2"] + rng.normal(0, 1.1, size=len(df))).clip(70.0, 100.0).round(1)
    df["systolic_bp"] = (df["systolic_bp"] + rng.normal(0, 8.0, size=len(df))).clip(65, 235).round(0).astype(int)
    df["diastolic_bp"] = (df["diastolic_bp"] + rng.normal(0, 5.0, size=len(df))).clip(38, 145).round(0).astype(int)
    df["diastolic_bp"] = np.minimum(df["diastolic_bp"], df["systolic_bp"] - 15)
    df["respiratory_rate"] = (df["respiratory_rate"] + rng.normal(0, 1.8, size=len(df))).clip(6, 44).round(0).astype(int)
    df["symptom_severity_score"] = (df["symptom_severity_score"] + rng.normal(0, 0.55, size=len(df))).clip(1.0, 10.0).round(2)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def train_and_save_model(regenerate_data: bool = False) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if regenerate_data or not DATASET_PATH.exists():
        generate_synthetic_dataset(600).to_csv(DATASET_PATH, index=False)

    df = pd.read_csv(DATASET_PATH)
    X, y = df[FEATURE_COLUMNS], df["severity"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(
        n_estimators=180, max_depth=12, min_samples_split=4, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    report = classification_report(y_test, y_pred, labels=PRIORITY_CLASSES, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=PRIORITY_CLASSES)

    importances = sorted(
        [{"feature": c, "label": FEATURE_LABELS[c], "importance": round(float(imp) * 100, 2)} for c, imp in zip(FEATURE_COLUMNS, clf.feature_importances_)],
        key=lambda x: x["importance"], reverse=True,
    )
    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]) * 100, 2),
            "recall": round(float(report[cls]["recall"]) * 100, 2),
            "f1_score": round(float(report[cls]["f1-score"]) * 100, 2),
            "support": int(report[cls]["support"]),
        } for cls in PRIORITY_CLASSES
    }

    metrics = {
        "model_name": "Random Forest Classifier (Scikit-learn)",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")) * 100, 2),
        "cv_accuracy_mean": round(float(np.mean(cv_scores)) * 100, 2),
        "cv_accuracy_std": round(float(np.std(cv_scores)) * 100, 2),
        "classes": PRIORITY_CLASSES,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "feature_importances": importances,
    }
    joblib.dump({"model": clf, "feature_columns": FEATURE_COLUMNS, "classes": list(clf.classes_)}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class TriagePredictor:
    def __init__(self):
        self._artifact = None
        self._metrics = None
        self.ensure_loaded()

    def ensure_loaded(self):
        if not MODEL_PATH.exists() or not METRICS_PATH.exists():
            train_and_save_model(regenerate_data=True)
        self._artifact = joblib.load(MODEL_PATH)
        self._metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def retrain(self) -> dict:
        self._metrics = train_and_save_model(regenerate_data=True)
        self._artifact = joblib.load(MODEL_PATH)
        return self._metrics

    def get_metrics(self) -> dict:
        if self._metrics is None:
            self.ensure_loaded()
        return self._metrics

    def predict(self, p: dict) -> dict:
        sym = extract_symptom_features(str(p.get("symptoms", "")))
        row = pd.DataFrame([{
            "age": float(p["age"]), "temperature": float(p["temperature"]), "heart_rate": float(p["heart_rate"]),
            "spo2": float(p["spo2"]), "systolic_bp": float(p["systolic_bp"]), "diastolic_bp": float(p["diastolic_bp"]),
            "respiratory_rate": float(p["respiratory_rate"]),
            "symptom_severity_score": sym["symptom_severity_score"],
            "has_critical_symptom": sym["has_critical_symptom"],
            "has_high_symptom": sym["has_high_symptom"],
        }], columns=FEATURE_COLUMNS)

        clf = self._artifact["model"]
        probs = {c: 0.0 for c in PRIORITY_CLASSES}
        for cls, pr in zip(clf.classes_, clf.predict_proba(row)[0]):
            probs[cls] = round(float(pr) * 100, 1)

        pred_cls = max(probs, key=probs.get)
        conf = probs[pred_cls]
        factors = self._explain(p, sym)
        reason = (
            f"Predicted as {pred_cls} ({conf:.1f}% model confidence) primarily driven by: {'; '.join(factors)}."
            if factors else
            f"Predicted as {pred_cls} ({conf:.1f}% model confidence) because all simulated vital signs are within normal physiological reference ranges."
        )
        return {"predicted_priority": pred_cls, "confidence": conf, "probabilities": probs, "reason": reason, "factors": factors}

    @staticmethod
    def _explain(p: dict, sym: dict) -> list:
        f = []
        spo2, sys_bp, dia_bp = float(p["spo2"]), float(p["systolic_bp"]), float(p["diastolic_bp"])
        hr, rr, temp, age = float(p["heart_rate"]), float(p["respiratory_rate"]), float(p["temperature"]), float(p["age"])
        if spo2 < 90: f.append(f"critically low oxygen saturation (SpO2 {spo2:.1f}%)")
        elif spo2 < 94: f.append(f"reduced oxygen saturation (SpO2 {spo2:.1f}%)")
        if sys_bp < 90 or dia_bp < 60: f.append(f"hypotensive blood pressure ({int(sys_bp)}/{int(dia_bp)} mmHg)")
        elif sys_bp >= 180 or dia_bp >= 110: f.append(f"severely elevated blood pressure ({int(sys_bp)}/{int(dia_bp)} mmHg)")
        elif sys_bp >= 145 or dia_bp >= 95: f.append(f"elevated blood pressure ({int(sys_bp)}/{int(dia_bp)} mmHg)")
        if hr >= 130: f.append(f"severe tachycardia (HR {int(hr)} bpm)")
        elif hr <= 48: f.append(f"severe bradycardia (HR {int(hr)} bpm)")
        elif hr > 105: f.append(f"elevated heart rate (HR {int(hr)} bpm)")
        if rr >= 28 or rr <= 9: f.append(f"abnormal respiratory distress ({int(rr)} breaths/min)")
        elif rr >= 22: f.append(f"elevated respiratory rate ({int(rr)} breaths/min)")
        if temp >= 40.0: f.append(f"extreme hyperpyrexia ({temp:.1f}°C)")
        elif temp <= 35.2: f.append(f"hypothermia ({temp:.1f}°C)")
        elif temp >= 38.8: f.append(f"high fever ({temp:.1f}°C)")
        elif temp >= 37.6: f.append(f"mild-to-moderate fever ({temp:.1f}°C)")
        if sym["has_critical_symptom"]:
            f.append(f"critical-tier symptoms ({', '.join(sym['matched_symptoms'][:3]) or 'critical presentation'})")
        elif sym["has_high_symptom"]:
            f.append(f"high-urgency symptoms ({', '.join(sym['matched_symptoms'][:3]) or 'high-risk presentation'})")
        elif sym["symptom_severity_score"] >= 3.5:
            f.append(f"moderate symptoms ({', '.join(sym['matched_symptoms'][:3]) or 'moderate presentation'})")
        if age >= 75 and f:
            f.append(f"advanced age risk context ({int(age)} yrs)")
        return f


# ==============================================================================
# 3. MIN-HEAP PRIORITY QUEUE DATA STRUCTURE (FIFO ARRIVAL TIE-BREAKER)
# ==============================================================================

def parse_arrival_epoch(ts: str) -> float:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts or "", fmt).timestamp()
        except ValueError:
            continue
    return 0.0


class PatientPriorityQueue:
    """Binary Min-Heap keyed by (priority_rank, arrival_epoch, seq, patient)."""
    def __init__(self):
        self._heap = []
        self._counter = 0

    def push(self, patient: dict) -> None:
        rank = PRIORITY_RANK.get(patient.get("predicted_priority", "Low"), 4)
        self._counter += 1
        heapq.heappush(self._heap, (rank, parse_arrival_epoch(patient.get("arrival_time", "")), self._counter, dict(patient)))

    def pop(self):
        if not self._heap:
            return None
        rank, _, _, pat = heapq.heappop(self._heap)
        pat["priority_rank"] = rank
        return pat

    def peek(self):
        if not self._heap:
            return None
        rank, _, _, pat = self._heap[0]
        copy = dict(pat)
        copy["priority_rank"] = rank
        return copy

    def __len__(self) -> int:
        return len(self._heap)

    def to_ordered_list(self) -> list:
        copy = list(self._heap)
        ordered = []
        pos = 1
        while copy:
            rank, _, _, pat = heapq.heappop(copy)
            item = dict(pat)
            item["priority_rank"] = rank
            item["queue_position"] = pos
            ordered.append(item)
            pos += 1
        return ordered

    @classmethod
    def from_patients(cls, patients: list, statuses=None):
        pq = cls()
        for p in patients:
            if statuses is None or p.get("status") in statuses:
                pq.push(p)
        return pq


def prioritize_patients(patients: list, statuses=None) -> list:
    return PatientPriorityQueue.from_patients(patients, statuses=statuses).to_ordered_list()


# ==============================================================================
# 4. SQLITE DATABASE LAYER
# ==============================================================================

def get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                symptoms TEXT NOT NULL,
                temperature REAL NOT NULL,
                heart_rate INTEGER NOT NULL,
                spo2 REAL NOT NULL,
                systolic_bp INTEGER NOT NULL,
                diastolic_bp INTEGER NOT NULL,
                blood_pressure TEXT NOT NULL,
                respiratory_rate INTEGER NOT NULL,
                predicted_priority TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                classification_reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Waiting',
                arrival_time TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS patient_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                previous_status TEXT,
                new_status TEXT NOT NULL,
                note TEXT,
                changed_by TEXT NOT NULL,
                changed_at TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
            );
        """)
        if conn.execute("SELECT COUNT(*) FROM admins").fetchone()[0] == 0:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.executemany(
                "INSERT INTO admins (username, password_hash, full_name, role, created_at) VALUES (?, ?, ?, ?, ?)",
                [
                    ("admin", generate_password_hash("admin123"), "Dr. Ananya Sharma", "Chief Triage Administrator", now),
                    ("triage", generate_password_hash("hospital2026"), "Dr. Rohan Patel", "Emergency Duty Officer", now),
                ],
            )


def verify_admin(username: str, password: str):
    with get_conn() as conn:
        row = conn.execute("SELECT id, username, password_hash, full_name, role FROM admins WHERE username = ?", (username.strip(),)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"]}
    return None


def generate_next_patient_id() -> str:
    prefix = f"PAT-{datetime.now().year}-"
    with get_conn() as conn:
        rows = conn.execute("SELECT patient_id FROM patients WHERE patient_id LIKE ?", (f"{prefix}%",)).fetchall()
    max_num = max((int(r["patient_id"].split("-")[-1]) for r in rows if r["patient_id"].split("-")[-1].isdigit()), default=0)
    return f"{prefix}{max_num + 1:04d}"


def _row_to_patient(row) -> dict:
    item = dict(row)
    item["probabilities"] = json.loads(item.pop("probabilities_json", "{}"))
    item["is_demo"] = bool(item.get("is_demo", 0))
    return item


def create_patient(rec: dict, actor: str = "admin") -> dict:
    now = rec.get("arrival_time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = rec.get("status", "Waiting")
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO patients (patient_id, name, age, gender, symptoms, temperature, heart_rate, spo2,
               systolic_bp, diastolic_bp, blood_pressure, respiratory_rate, predicted_priority, confidence,
               probabilities_json, classification_reason, status, arrival_time, updated_at, is_demo)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                rec["patient_id"], rec["name"], int(rec["age"]), rec["gender"], rec["symptoms"],
                float(rec["temperature"]), int(rec["heart_rate"]), float(rec["spo2"]),
                int(rec["systolic_bp"]), int(rec["diastolic_bp"]), f"{int(rec['systolic_bp'])}/{int(rec['diastolic_bp'])}",
                int(rec["respiratory_rate"]), rec["predicted_priority"], float(rec["confidence"]),
                json.dumps(rec.get("probabilities", {})), rec["classification_reason"],
                status, now, now, 1 if rec.get("is_demo") else 0,
            ),
        )
        conn.execute(
            "INSERT INTO patient_history (patient_id, previous_status, new_status, note, changed_by, changed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (rec["patient_id"], None, status, f"Registered and classified as {rec['predicted_priority']} ({rec['confidence']}% confidence).", actor, now),
        )
        return _row_to_patient(conn.execute("SELECT * FROM patients WHERE patient_id = ?", (rec["patient_id"],)).fetchone())


def get_all_patients() -> list:
    with get_conn() as conn:
        return [_row_to_patient(r) for r in conn.execute("SELECT * FROM patients ORDER BY arrival_time ASC, id ASC").fetchall()]


def get_patient_by_id(pid: str):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (pid,)).fetchone()
        if not row:
            return None
        pat = _row_to_patient(row)
        hist = conn.execute("SELECT id, previous_status, new_status, note, changed_by, changed_at FROM patient_history WHERE patient_id = ? ORDER BY id DESC", (pid,)).fetchall()
        pat["history"] = [dict(h) for h in hist]
        return pat


def update_patient_status(pid: str, new_status: str, actor: str = "admin", note=None):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        ex = conn.execute("SELECT status FROM patients WHERE patient_id = ?", (pid,)).fetchone()
        if not ex:
            return None
        conn.execute("UPDATE patients SET status = ?, updated_at = ? WHERE patient_id = ?", (new_status, now, pid))
        conn.execute(
            "INSERT INTO patient_history (patient_id, previous_status, new_status, note, changed_by, changed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (pid, ex["status"], new_status, note or f"Status changed from {ex['status']} to {new_status}.", actor, now),
        )
    return get_patient_by_id(pid)


def seed_demo_patients(predictor: TriagePredictor, force: bool = False) -> int:
    with get_conn() as conn:
        if not force and conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] > 0:
            return 0
    now = datetime.now()
    samples = [
        ("Rajesh Verma", 64, "Male", "Chest Pain, Severe Shortness of Breath", 37.2, 142, 84.0, 82, 52, 32, "Waiting", 18),
        ("Meera Nair", 72, "Female", "Stroke Symptoms (Slurred Speech / Weakness), Dizziness / Weakness", 37.0, 116, 89.0, 204, 122, 26, "Waiting", 9),
        ("Kabir Deshmukh", 29, "Male", "Severe Bleeding, Head Injury / Trauma", 36.1, 138, 87.5, 84, 50, 30, "Under Treatment", 32),
        ("Priya Menon", 41, "Female", "Persistent High Fever, Severe Dehydration / Vomiting", 39.6, 122, 92.0, 96, 62, 25, "Waiting", 24),
        ("Arjun Kulkarni", 55, "Male", "Severe Abdominal Pain, Persistent High Fever", 39.2, 118, 93.0, 168, 102, 24, "Waiting", 14),
        ("Sunita Joshi", 36, "Female", "Moderate Fever, Persistent Cough / Wheezing", 38.4, 102, 95.2, 134, 85, 21, "Waiting", 42),
        ("Vikram Malhotra", 48, "Male", "Moderate Pain / Migraine, Dizziness / Weakness", 37.4, 98, 96.0, 146, 92, 19, "Under Treatment", 51),
        ("Aisha Siddiqui", 23, "Female", "Minor Cut / Sprain", 36.7, 78, 99.0, 116, 74, 15, "Waiting", 55),
        ("Rohan Chatterjee", 31, "Male", "Mild Cough / Cold, Mild Headache", 37.1, 74, 98.5, 120, 78, 16, "Attended", 95),
        ("Lakshmi Iyer", 59, "Female", "Suspected Fracture / Dislocation, Head Injury / Trauma", 37.3, 115, 93.5, 154, 96, 23, "Attended", 115),
    ]
    for name, age, gender, sym, temp, hr, spo2, sbp, dbp, rr, status, mins in samples:
        case = {"age": age, "temperature": temp, "heart_rate": hr, "spo2": spo2, "systolic_bp": sbp, "diastolic_bp": dbp, "respiratory_rate": rr, "symptoms": sym}
        pred = predictor.predict(case)
        create_patient({
            "patient_id": generate_next_patient_id(), "name": name, "gender": gender, **case,
            "predicted_priority": pred["predicted_priority"], "confidence": pred["confidence"],
            "probabilities": pred["probabilities"], "classification_reason": pred["reason"],
            "status": status, "arrival_time": (now - timedelta(minutes=mins)).strftime("%Y-%m-%d %H:%M:%S"), "is_demo": True,
        }, actor="Demo Seed")
    return len(samples)


# ==============================================================================
# 5. EMBEDDED FRONTEND ASSETS (HTML, CSS, JS, FALLBACK SVG SILHOUETTE)
# ==============================================================================

FALLBACK_SILHOUETTE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 420">
  <defs>
    <radialGradient id="lav" cx="46%" cy="24%" r="36%">
      <stop offset="0%" stop-color="#c4b5e8" stop-opacity="0.92"/>
      <stop offset="100%" stop-color="#fafaf8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="peach" cx="56%" cy="54%" r="34%">
      <stop offset="0%" stop-color="#f7a88a" stop-opacity="0.88"/>
      <stop offset="100%" stop-color="#fafaf8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="sage" cx="44%" cy="80%" r="36%">
      <stop offset="0%" stop-color="#b6d9be" stop-opacity="0.82"/>
      <stop offset="100%" stop-color="#fafaf8" stop-opacity="0"/>
    </radialGradient>
    <filter id="softBlur"><feGaussianBlur stdDeviation="8"/></filter>
  </defs>
  <rect width="320" height="420" fill="#fafaf8"/>
  <g filter="url(#softBlur)">
    <ellipse cx="152" cy="96" rx="46" ry="56" fill="url(#lav)"/>
    <path d="M126 146 C100 162 68 186 64 252 L56 380 L262 380 L254 252 C250 186 218 162 192 146 Z" fill="url(#lav)"/>
    <circle cx="182" cy="222" r="78" fill="url(#peach)"/>
    <ellipse cx="148" cy="316" rx="88" ry="80" fill="url(#sage)"/>
  </g>
</svg>"""

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MediQueue AI — Intelligent Hospital Emergency Patient Prioritization System</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="/assets/styles.css" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
</head>
<body>

  <!-- ===================================================================== -->
  <!-- PAGE 1: SERENE HEALTHCARE EDITORIAL LOGIN PAGE                        -->
  <!-- ===================================================================== -->
  <section id="login-view" class="login-view">
    <div class="app-canvas login-canvas">
      <!-- Top Minimal Header -->
      <div class="login-topbar">
        <div class="brand-petal">
          <svg viewBox="0 0 28 28" fill="none" aria-hidden="true" width="22" height="22">
            <path d="M14 2C15.5 8 20 12.5 26 14C20 15.5 15.5 20 14 26C12.5 20 8 15.5 2 14C8 12.5 12.5 8 14 2Z" fill="#232528"/>
          </svg>
          <span>MediQueue AI</span>
        </div>
        <div class="login-status-pill">
          <span class="lime-dot"></span>
          <span>Academic Simulation Prototype</span>
        </div>
      </div>

      <!-- Main Split Layout -->
      <div class="login-bento-grid">
        <!-- Left Hero & Silhouette -->
        <div class="login-hero-col">
          <div class="login-hero-text">
            <span class="eyebrow-label">EMERGENCY TRIAGE INSIGHT</span>
            <h1 class="hero-light-title">Prioritizing every critical moment.</h1>
            <p class="hero-light-sub">
              Simulated clinical triage combining a Scikit-learn Random Forest classifier with a
              Min-Heap Priority Queue so critical patients are always attended to first.
            </p>
          </div>

          <div class="login-visual-row">
            <div class="silhouette-stage login-silhouette">
              <img
                src="/assets/biometric-aura"
                alt="Soft ethereal pastel biometric silhouette"
                class="aura-silhouette-img"
              />
              <!-- Annotated Hairline Callouts -->
              <div class="callout-pin pin-top-left">
                <div class="callout-text">
                  <span class="callout-kicker">ML Accuracy</span>
                  <strong class="callout-val">99.4%</strong>
                </div>
                <svg class="callout-line" viewBox="0 0 84 48" fill="none" aria-hidden="true">
                  <path d="M0 10 H36 L78 42" stroke="#363940" stroke-width="0.9"/>
                  <circle cx="78" cy="42" r="4.5" fill="#d8e84e"/>
                </svg>
              </div>
              <div class="callout-pin pin-bottom-left">
                <div class="callout-text">
                  <span class="callout-kicker">Queue Order</span>
                  <strong class="callout-val">Min-Heap</strong>
                </div>
                <svg class="callout-line" viewBox="0 0 72 34" fill="none" aria-hidden="true">
                  <path d="M0 10 H32 L64 28" stroke="#363940" stroke-width="0.9"/>
                  <circle cx="64" cy="28" r="4.5" fill="#d8e84e"/>
                </svg>
              </div>
            </div>

            <!-- Interactive 01/02/03 Process Stepper -->
            <div class="tech-diagram-stack" id="login-process-stepper" role="tablist" aria-label="System Architecture Steps">
              <button type="button" class="tech-step is-active" data-step="0" role="tab" aria-selected="true">
                <div class="tech-step-head">
                  <span class="step-check"></span>
                  <span class="tech-step-title">Simulated vitals &amp; symptom scoring</span>
                </div>
                <div class="tech-step-desc">Processes Temp, HR, SpO2, BP, RR and symptoms into structured features.</div>
              </button>
              <button type="button" class="tech-step" data-step="1" role="tab" aria-selected="false">
                <div class="tech-step-head">
                  <span class="step-check"></span>
                  <span class="tech-step-title">Scikit-learn severity prediction</span>
                </div>
                <div class="tech-step-desc">Classifies Critical, High, Moderate, or Low with confidence probabilities.</div>
              </button>
              <button type="button" class="tech-step" data-step="2" role="tab" aria-selected="false">
                <div class="tech-step-head">
                  <span class="step-check"></span>
                  <span class="tech-step-title">Priority Queue with FIFO tie-break</span>
                </div>
                <div class="tech-step-desc">Highest urgency surfaces first; earliest arrival wins equal-priority ties.</div>
              </button>
            </div>
          </div>
        </div>

        <!-- Right Soft Lavender Auth Bento Card -->
        <div class="login-form-col">
          <div class="bento-card bento-lavender auth-card">
            <div class="auth-card-head">
              <span class="eyebrow-label">HOSPITAL PORTAL</span>
              <h3>Administrator sign in</h3>
              <p>Sign in to monitor simulated patients, triage predictions, and the live priority queue.</p>
            </div>

            <form id="login-form" class="auth-form" novalidate>
              <div class="form-group">
                <label for="login-username">Username</label>
                <div class="input-with-icon">
                  <input type="text" id="login-username" name="username" placeholder="Enter username (admin)" autocomplete="username" required />
                </div>
              </div>

              <div class="form-group">
                <label for="login-password">Password</label>
                <div class="input-with-icon">
                  <input type="password" id="login-password" name="password" placeholder="Enter password" autocomplete="current-password" required />
                  <button type="button" id="toggle-password-btn" class="icon-btn-inline" title="Show/hide password" aria-label="Toggle password visibility">
                    SHOW
                  </button>
                </div>
              </div>

              <div id="login-error" class="form-error hidden" role="alert"></div>

              <button type="submit" id="login-submit-btn" class="btn btn-lime btn-block btn-lg">
                <span>Enter triage portal</span>
                <span class="btn-arrow">&rarr;</span>
              </button>
            </form>

            <div class="demo-credentials-box">
              <div class="demo-cred-title">Demo accounts (click to autofill)</div>
              <div class="demo-cred-buttons">
                <button type="button" class="cred-chip" data-user="admin" data-pass="admin123">
                  <span>Chief Administrator</span>
                  <code>admin / admin123</code>
                </button>
                <button type="button" class="cred-chip" data-user="triage" data-pass="hospital2026">
                  <span>Emergency Officer</span>
                  <code>triage / hospital2026</code>
                </button>
              </div>
            </div>

            <div class="login-disclaimer">
              <strong>Academic Simulation Only:</strong> Trained on synthetic educational data. Must not be used for real-world medical triage or treatment decisions.
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- AUTHENTICATED APPLICATION SHELL (PAGES 2 - 6, NO SIDEBAR)             -->
  <!-- ===================================================================== -->
  <div id="app-shell" class="app-shell hidden">
    <div class="app-canvas workspace-canvas">
      <!-- Subtle Academic Disclaimer Bar -->
      <div class="disclaimer-ribbon" role="note">
        <span class="lime-dot"></span>
        <span>Academic Simulation Prototype Only — Synthetic health parameters &amp; educational ML model. Not for real-world clinical triage.</span>
      </div>

      <!-- Minimal Horizontal Top Navigation (Zero Sidebar) -->
      <nav class="top-nav-bar" aria-label="Main Navigation">
        <div class="top-nav-brand">
          <svg viewBox="0 0 28 28" fill="none" aria-hidden="true" width="22" height="22">
            <path d="M14 2C15.5 8 20 12.5 26 14C20 15.5 15.5 20 14 26C12.5 20 8 15.5 2 14C8 12.5 12.5 8 14 2Z" fill="#232528"/>
          </svg>
          <span class="brand-name">MediQueue AI</span>
        </div>

        <div class="top-nav">
          <button type="button" class="nav-item active" data-page="dashboard">Dashboard</button>
          <button type="button" class="nav-item" data-page="register">Register Patient</button>
          <button type="button" class="nav-item" data-page="queue">
            <span>Priority Queue</span>
            <span id="nav-waiting-badge" class="nav-badge">0</span>
          </button>
          <button type="button" class="nav-item" data-page="details">Patient Details</button>
          <button type="button" class="nav-item" data-page="ml">ML Prediction</button>
        </div>

        <div class="top-nav-utilities">
          <div class="global-search-box">
            <input type="search" id="global-search-input" placeholder="Search patient or ID..." />
          </div>
          <button type="button" id="sound-toggle-btn" class="util-btn" title="Toggle critical emergency alert sound">
            <span id="sound-toggle-label">Alerts: ON</span>
          </button>
          <button type="button" id="sidebar-export-csv" class="util-btn" title="Export patient CSV">CSV</button>
          <button type="button" id="sidebar-seed-demo" class="util-btn" title="Load demo patients">+ Demo</button>
          <button type="button" id="sidebar-clear-demo" class="util-btn util-danger" title="Clear demo data">Clear</button>
          <div class="admin-inline" title="Signed-in Administrator">
            <span id="admin-avatar" class="admin-avatar">AS</span>
            <span id="admin-name" class="admin-name">Admin</span>
            <span id="admin-role" class="hidden">Emergency Triage</span>
          </div>
          <button type="button" id="logout-btn" class="util-btn">Sign out</button>
        </div>
      </nav>

      <!-- Live Soft Telemetry Marquee (Pause on Hover) -->
      <div class="telemetry-ticker-wrap" aria-label="Live triage telemetry">
        <div class="telemetry-ticker-track" id="telemetry-ticker-track">
          <div class="telemetry-ticker-group" id="telemetry-ticker-g1">
            <span>Status: Live Triage Simulation</span>
            <span class="ticker-sep">&bull;</span>
            <span>Scikit-learn Random Forest Classifier</span>
            <span class="ticker-sep">&bull;</span>
            <span>Min-Heap Priority Queue (FIFO Tie-Break)</span>
            <span class="ticker-sep">&bull;</span>
            <span>SQLite Persistent Storage</span>
            <span class="ticker-sep">&bull;</span>
          </div>
          <div class="telemetry-ticker-group" id="telemetry-ticker-g2" aria-hidden="true">
            <span>Status: Live Triage Simulation</span>
            <span class="ticker-sep">&bull;</span>
            <span>Scikit-learn Random Forest Classifier</span>
            <span class="ticker-sep">&bull;</span>
            <span>Min-Heap Priority Queue (FIFO Tie-Break)</span>
            <span class="ticker-sep">&bull;</span>
            <span>SQLite Persistent Storage</span>
            <span class="ticker-sep">&bull;</span>
          </div>
        </div>
      </div>

      <!-- Critical Patient Emergency Alert Pill Banner -->
      <div id="critical-alert-banner" class="critical-alert-banner hidden" role="alert">
        <div class="critical-alert-left">
          <span class="critical-beacon"></span>
          <div>
            <div class="critical-alert-title">
              Emergency Alert — <span id="critical-alert-count">0</span> critical patient(s) require immediate attention
            </div>
            <div id="critical-alert-summary" class="critical-alert-summary"></div>
          </div>
        </div>
        <div class="critical-alert-actions">
          <button type="button" id="critical-alert-inspect-btn" class="btn btn-danger btn-sm">Inspect top critical &rarr;</button>
          <button type="button" id="critical-alert-queue-btn" class="btn btn-soft btn-sm">View queue</button>
        </div>
      </div>

      <!-- Contextual Page Header (shown on pages 3–6; dashboard uses its own hero) -->
      <header id="subpage-header" class="subpage-header hidden">
        <div>
          <span class="eyebrow-label">MEDIQUEUE TRIAGE WORKSPACE</span>
          <h1 id="topbar-title" class="subpage-title">Emergency Triage Dashboard</h1>
          <p id="topbar-subtitle" class="subpage-subtitle">Real-time simulated severity analytics &amp; priority queue monitoring</p>
        </div>
        <button type="button" id="topbar-register-btn" class="btn btn-lime">
          <span>+ Register patient</span>
          <span class="btn-arrow">&rarr;</span>
        </button>
      </header>

      <!-- ================================================================= -->
      <!-- MAIN CONTENT AREA                                                 -->
      <!-- ================================================================= -->
      <main class="main-content">

        <!-- =============================================================== -->
        <!-- PAGE 2: SERENE BENTO HEALTHCARE DASHBOARD                       -->
        <!-- =============================================================== -->
        <section id="page-dashboard" class="page-section active">
          <!-- Two-Column Dribbble-Style Hero + Pastel Bento Grid -->
          <div class="bento-dashboard-grid">
            <!-- LEFT HERO INSIGHT PANEL -->
            <div class="bento-hero-panel">
              <div class="bento-hero-main">
                <div class="bento-hero-copy">
                  <span class="eyebrow-label">EMERGENCY TRIAGE INSIGHT</span>
                  <h2 id="dash-hero-headline" class="hero-light-title">
                    Triage queue is<br />prioritized.
                  </h2>
                  <p id="dash-hero-sub" class="hero-light-sub">
                    Critical patients are automatically elevated to the top of the queue by ML severity &amp; arrival time.
                  </p>
                  <div class="hero-cta-row">
                    <button type="button" id="dash-attend-next-btn" class="btn btn-lime">
                      <span>Call next urgent</span>
                      <span class="btn-arrow">&rarr;</span>
                    </button>
                    <button type="button" id="dash-hero-register-btn" class="btn btn-soft">
                      + Register patient
                    </button>
                  </div>
                </div>

                <!-- Glowing Translucent Human Silhouette with Live Annotated Pins -->
                <div class="silhouette-stage dash-silhouette">
                  <img
                    src="/assets/biometric-aura"
                    alt="Glowing pastel biometric human silhouette"
                    class="aura-silhouette-img"
                  />
                  <div class="callout-pin pin-top-left">
                    <div class="callout-text">
                      <span class="callout-kicker">Top Critical</span>
                      <strong id="pin-critical-stat" class="callout-val">0 cases</strong>
                    </div>
                    <svg class="callout-line" viewBox="0 0 88 54" fill="none" aria-hidden="true">
                      <path d="M0 12 H36 L80 46" stroke="#3a3d44" stroke-width="0.9"/>
                      <circle cx="80" cy="46" r="4.5" fill="#d8e84e"/>
                    </svg>
                  </div>

                  <div class="callout-pin pin-bottom-left">
                    <div class="callout-text">
                      <span class="callout-kicker">Waiting Queue</span>
                      <strong id="pin-waiting-stat" class="callout-val">0 active</strong>
                    </div>
                    <svg class="callout-line" viewBox="0 0 74 36" fill="none" aria-hidden="true">
                      <path d="M0 10 H30 L66 30" stroke="#3a3d44" stroke-width="0.9"/>
                      <circle cx="66" cy="30" r="4.5" fill="#d8e84e"/>
                    </svg>
                  </div>
                </div>
              </div>

              <!-- Airy Bottom KPI Trend Strip (All 7 Required KPIs) -->
              <div class="hero-kpi-strip">
                <div class="kpi-card kpi-total">
                  <div class="kpi-label">Total</div>
                  <div id="kpi-total" class="kpi-value">0</div>
                  <div class="kpi-foot">Registered</div>
                </div>
                <div class="kpi-card kpi-critical">
                  <div class="kpi-label">Critical</div>
                  <div id="kpi-critical" class="kpi-value">0</div>
                  <div class="kpi-foot"><span class="dot-inline red"></span>Rank #1</div>
                </div>
                <div class="kpi-card kpi-high">
                  <div class="kpi-label">High</div>
                  <div id="kpi-high" class="kpi-value">0</div>
                  <div class="kpi-foot"><span class="dot-inline orange"></span>Rank #2</div>
                </div>
                <div class="kpi-card kpi-moderate">
                  <div class="kpi-label">Moderate</div>
                  <div id="kpi-moderate" class="kpi-value">0</div>
                  <div class="kpi-foot"><span class="dot-inline yellow"></span>Rank #3</div>
                </div>
                <div class="kpi-card kpi-low">
                  <div class="kpi-label">Low</div>
                  <div id="kpi-low" class="kpi-value">0</div>
                  <div class="kpi-foot"><span class="dot-inline green"></span>Rank #4</div>
                </div>
                <div class="kpi-card kpi-waiting">
                  <div class="kpi-label">Waiting</div>
                  <div id="kpi-waiting" class="kpi-value">0</div>
                  <div id="kpi-under-treatment-note" class="kpi-foot">0 in care</div>
                </div>
                <div class="kpi-card kpi-attended">
                  <div class="kpi-label">Attended</div>
                  <div id="kpi-attended" class="kpi-value">0</div>
                  <div class="kpi-foot">Completed</div>
                </div>
              </div>
            </div>

            <!-- RIGHT PASTEL SILK BENTO COLUMN -->
            <div class="bento-right-column">
              <!-- Top Row: Lavender Next Up + Sage Triage Protocol -->
              <div class="bento-row-2">
                <div class="bento-card bento-lavender clickable-bento" id="bento-next-card">
                  <div class="bento-card-head">
                    <h3>Next in queue</h3>
                    <button type="button" id="dash-view-queue-btn" class="arrow-link-btn" aria-label="Open priority queue">&rarr;</button>
                  </div>
                  <div id="bento-next-list" class="next-list">
                    <div class="next-item-empty">Loading queue...</div>
                  </div>
                </div>

                <div class="bento-card bento-sage">
                  <div class="bento-card-head">
                    <h3>Triage checklist</h3>
                    <button type="button" id="bento-goto-ml-btn" class="arrow-link-btn" aria-label="Open ML insights">&rarr;</button>
                  </div>
                  <ul class="sage-checklist">
                    <li><span class="check-circle checked">&#10003;</span><span>ML Random Forest active</span></li>
                    <li><span class="check-circle checked">&#10003;</span><span>Min-Heap queue synced</span></li>
                    <li><span class="check-circle checked">&#10003;</span><span>SQLite storage connected</span></li>
                    <li><span class="check-circle"></span><span id="checklist-waiting-note">Review waiting criticals</span></li>
                  </ul>
                </div>
              </div>

              <!-- Middle Wide Warm Golden Amber Card: Status by Priority Chart -->
              <div class="bento-card bento-amber">
                <div class="bento-card-head">
                  <div>
                    <h3>Triage status breakdown</h3>
                    <div class="bento-big-stat">
                      <span id="bento-active-stat" class="big-stat-num">0</span>
                      <span class="big-stat-unit">active patients in emergency workflow</span>
                    </div>
                  </div>
                  <span class="bento-corner-tag">Live</span>
                </div>
                <div class="chart-wrap chart-wrap-bento">
                  <canvas id="chart-status-priority"></canvas>
                </div>
              </div>

              <!-- Bottom Row: Sage Priority Distribution + Lavender Radial ML Gauge -->
              <div class="bento-row-2">
                <div class="bento-card bento-sage">
                  <div class="bento-card-head">
                    <h3>Priority split</h3>
                    <span class="bento-corner-tag">4 tiers</span>
                  </div>
                  <div class="chart-wrap chart-wrap-mini">
                    <canvas id="chart-priority-dist"></canvas>
                  </div>
                </div>

                <div class="bento-card bento-lavender gauge-card">
                  <div class="bento-card-head">
                    <h3>ML accuracy</h3>
                    <span class="bento-corner-tag">Scikit-learn</span>
                  </div>
                  <div class="radial-gauge-wrap">
                    <svg class="radial-gauge-svg" viewBox="0 0 220 132" fill="none" aria-hidden="true">
                      <g id="gauge-ticks"></g>
                    </svg>
                    <div class="gauge-center-text">
                      <div id="dash-ml-acc" class="gauge-big-val">99.4%</div>
                      <div class="gauge-sub">synthetic test score</div>
                    </div>
                    <div class="gauge-scale-labels">
                      <span>0%</span>
                      <span>100%</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <!-- Full-Width Waiting Queue Table Below Bento -->
          <div class="card porcelain-table-card">
            <div class="card-header card-header-wrap">
              <div>
                <h3>Emergency Waiting List</h3>
                <p class="card-subtitle">Automatically ordered by Min-Heap Priority Queue (Critical &rarr; Low, FIFO arrival-time tie-breaker)</p>
              </div>
              <button type="button" id="dash-table-queue-btn" class="btn btn-soft btn-sm">Open full priority queue &rarr;</button>
            </div>
            <div class="table-responsive">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Patient</th>
                    <th>Vitals</th>
                    <th>Symptoms</th>
                    <th>Priority</th>
                    <th>Arrival Time</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody id="dash-waiting-tbody">
                  <tr><td colspan="7" class="empty-cell">Loading waiting queue...</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- =============================================================== -->
        <!-- PAGE 3: REGISTER NEW PATIENT                                    -->
        <!-- =============================================================== -->
        <section id="page-register" class="page-section">
          <div class="two-col-layout register-layout">
            <div class="card">
              <div class="card-header card-header-wrap">
                <div>
                  <h3>Register New Emergency Patient</h3>
                  <p class="card-subtitle">Enter simulated patient vitals to predict severity and enqueue automatically</p>
                </div>
                <div class="patient-id-pill">
                  <span>Auto ID:</span>
                  <strong id="reg-patient-id-display">PAT-2026-0001</strong>
                </div>
              </div>

              <div class="preset-bar">
                <span class="preset-label">Quick demo fill:</span>
                <button type="button" class="preset-btn preset-critical" data-preset="critical">Critical</button>
                <button type="button" class="preset-btn preset-high" data-preset="high">High</button>
                <button type="button" class="preset-btn preset-moderate" data-preset="moderate">Moderate</button>
                <button type="button" class="preset-btn preset-low" data-preset="low">Low</button>
                <button type="button" id="reg-reset-btn" class="preset-btn preset-reset">Reset</button>
              </div>

              <form id="register-patient-form" class="patient-form" novalidate>
                <div class="form-section-title">1. Patient Demographics</div>
                <div class="form-grid-3">
                  <div class="form-group">
                    <label for="reg-patient-id">Patient ID (Auto)</label>
                    <input type="text" id="reg-patient-id" readonly class="readonly-input" />
                  </div>
                  <div class="form-group">
                    <label for="reg-name">Full Name *</label>
                    <input type="text" id="reg-name" name="name" placeholder="e.g., Aarav Sharma" required />
                  </div>
                  <div class="form-group">
                    <label for="reg-age">Age (Years) *</label>
                    <input type="number" id="reg-age" name="age" min="0" max="120" placeholder="45" required />
                  </div>
                </div>

                <div class="form-grid-2">
                  <div class="form-group">
                    <label for="reg-gender">Gender *</label>
                    <select id="reg-gender" name="gender" required>
                      <option value="Male">Male</option>
                      <option value="Female">Female</option>
                      <option value="Other">Other</option>
                    </select>
                  </div>
                  <div class="form-group">
                    <label for="reg-custom-symptoms">Additional Symptoms</label>
                    <input type="text" id="reg-custom-symptoms" placeholder="Optional comma-separated symptoms" />
                  </div>
                </div>

                <div class="form-section-title">2. Presenting Symptoms *</div>
                <div id="reg-symptom-chips" class="symptom-chips-grid"></div>

                <div class="form-section-title">3. Simulated Health Parameters *</div>
                <div class="form-grid-3">
                  <div class="form-group">
                    <label for="reg-temp">Temperature (°C) <span class="hint">36.1–37.2</span></label>
                    <input type="number" id="reg-temp" name="temperature" step="0.1" min="32" max="43.5" placeholder="37.0" required />
                  </div>
                  <div class="form-group">
                    <label for="reg-hr">Heart Rate (bpm) <span class="hint">60–100</span></label>
                    <input type="number" id="reg-hr" name="heart_rate" min="25" max="240" placeholder="82" required />
                  </div>
                  <div class="form-group">
                    <label for="reg-spo2">SpO2 (%) <span class="hint">95–100</span></label>
                    <input type="number" id="reg-spo2" name="spo2" step="0.5" min="50" max="100" placeholder="98" required />
                  </div>
                </div>

                <div class="form-grid-3">
                  <div class="form-group">
                    <label for="reg-sys-bp">Systolic BP (mmHg) <span class="hint">90–120</span></label>
                    <input type="number" id="reg-sys-bp" name="systolic_bp" min="50" max="260" placeholder="120" required />
                  </div>
                  <div class="form-group">
                    <label for="reg-dia-bp">Diastolic BP (mmHg) <span class="hint">60–80</span></label>
                    <input type="number" id="reg-dia-bp" name="diastolic_bp" min="30" max="160" placeholder="80" required />
                  </div>
                  <div class="form-group">
                    <label for="reg-rr">Resp. Rate (/min) <span class="hint">12–20</span></label>
                    <input type="number" id="reg-rr" name="respiratory_rate" min="4" max="60" placeholder="16" required />
                  </div>
                </div>

                <div id="register-error" class="form-error hidden" role="alert"></div>

                <div class="form-actions">
                  <button type="submit" id="register-submit-btn" class="btn btn-lime btn-lg">
                    <span>Submit patient &amp; predict severity</span>
                    <span class="btn-arrow">&rarr;</span>
                  </button>
                </div>
              </form>
            </div>

            <div class="bento-card bento-lavender result-side-card">
              <div class="card-header">
                <div>
                  <h3>ML Triage Result</h3>
                  <p class="card-subtitle">Automated severity &amp; priority queue placement</p>
                </div>
              </div>

              <div id="reg-result-placeholder" class="result-placeholder">
                <div class="placeholder-pill">Ready to evaluate</div>
                <h4>Submit simulated vitals</h4>
                <p>Fill out the registration form to classify severity with Scikit-learn and enqueue automatically.</p>
                <ol class="how-it-works-list">
                  <li>Vitals validated and symptoms encoded into numeric urgency features.</li>
                  <li>Random Forest model predicts severity category &amp; confidence.</li>
                  <li>Patient persisted in SQLite and placed in the Min-Heap Priority Queue.</li>
                </ol>
              </div>

              <div id="reg-result-output" class="result-output hidden">
                <div id="reg-result-banner" class="severity-banner">
                  <div class="severity-banner-label">Predicted Severity</div>
                  <div id="reg-result-priority" class="severity-banner-value">Critical</div>
                  <div id="reg-result-confidence" class="severity-banner-sub">95.2% Confidence</div>
                </div>

                <div class="result-meta-grid">
                  <div class="result-meta-item">
                    <span>Patient ID</span>
                    <strong id="reg-res-pid">—</strong>
                  </div>
                  <div class="result-meta-item">
                    <span>Waiting Queue Rank</span>
                    <strong id="reg-res-rank">#1</strong>
                  </div>
                </div>

                <div class="result-section">
                  <h4>Class Probabilities</h4>
                  <div id="reg-res-probs" class="prob-bars"></div>
                </div>

                <div class="result-section">
                  <h4>Reason for Classification</h4>
                  <p id="reg-res-reason" class="reason-box"></p>
                </div>

                <div class="btn-group btn-group-full">
                  <button type="button" id="reg-view-detail-btn" class="btn btn-lime btn-sm">Patient details</button>
                  <button type="button" id="reg-view-queue-btn" class="btn btn-soft btn-sm">Priority queue</button>
                </div>
              </div>
            </div>
          </div>
        </section>

        <!-- =============================================================== -->
        <!-- PAGE 4: PATIENT PRIORITY QUEUE                                  -->
        <!-- =============================================================== -->
        <section id="page-queue" class="page-section">
          <div class="card">
            <div class="card-header card-header-wrap">
              <div>
                <h3>Patient Priority Queue</h3>
                <p class="card-subtitle">
                  Min-Heap ordering: Critical (1) &rarr; High (2) &rarr; Moderate (3) &rarr; Low (4) with earliest Arrival Time tie-breaking
                </p>
              </div>
              <div class="btn-group">
                <button type="button" id="queue-attend-next-btn" class="btn btn-lime btn-sm">
                  <span>Call next urgent</span>
                  <span class="btn-arrow">&rarr;</span>
                </button>
                <button type="button" id="queue-export-btn" class="btn btn-soft btn-sm">Download CSV</button>
              </div>
            </div>

            <div class="queue-tabs" role="tablist">
              <button type="button" class="tab-btn active" data-view="waiting">Waiting List</button>
              <button type="button" class="tab-btn" data-view="active">Active Queue</button>
              <button type="button" class="tab-btn" data-view="all">All Patients</button>
              <button type="button" class="tab-btn" data-view="history">Patient History</button>
            </div>

            <div class="filter-bar">
              <div class="filter-search">
                <input type="search" id="queue-search-input" placeholder="Search by patient name, ID, or symptom..." />
              </div>

              <div class="priority-filter-pills" id="queue-priority-filters">
                <button type="button" class="filter-pill active" data-priority="All">All</button>
                <button type="button" class="filter-pill pill-f-critical" data-priority="Critical">Critical</button>
                <button type="button" class="filter-pill pill-f-high" data-priority="High">High</button>
                <button type="button" class="filter-pill pill-f-moderate" data-priority="Moderate">Moderate</button>
                <button type="button" class="filter-pill pill-f-low" data-priority="Low">Low</button>
              </div>

              <select id="queue-status-filter" class="status-select" aria-label="Filter by status">
                <option value="All">All Statuses</option>
                <option value="Waiting">Waiting</option>
                <option value="Under Treatment">Under Treatment</option>
                <option value="Attended">Attended</option>
              </select>
            </div>

            <div class="queue-meta-strip">
              <span id="queue-count-label">Showing 0 patients</span>
              <span class="queue-hint">Click any patient row to inspect complete vitals, ML reasoning, and update status</span>
            </div>

            <div class="table-responsive">
              <table class="data-table queue-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Patient ID</th>
                    <th>Patient &amp; Age</th>
                    <th>Symptoms</th>
                    <th>Health Parameters</th>
                    <th>Priority</th>
                    <th>Arrival Time</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody id="queue-tbody">
                  <tr><td colspan="8" class="empty-cell">Loading priority queue...</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- =============================================================== -->
        <!-- PAGE 5: PATIENT DETAILS                                         -->
        <!-- =============================================================== -->
        <section id="page-details" class="page-section">
          <div class="details-toolbar">
            <button type="button" id="details-back-btn" class="btn btn-soft btn-sm">&larr; Back to queue</button>
            <div class="details-switcher">
              <label for="details-patient-select">Patient:</label>
              <select id="details-patient-select"></select>
            </div>
            <button type="button" id="details-delete-btn" class="btn btn-outline-danger btn-sm">Delete record</button>
          </div>

          <div id="details-empty" class="card empty-state-card hidden">
            <h3>No patient records available</h3>
            <p>Register a new patient or load sample demo patients to inspect clinical details.</p>
            <div class="btn-group" style="justify-content:center;">
              <button type="button" id="details-goto-register" class="btn btn-lime btn-sm">Register patient</button>
              <button type="button" id="details-load-demo" class="btn btn-soft btn-sm">Load demo data</button>
            </div>
          </div>

          <div id="details-content" class="details-content">
            <div class="bento-card bento-lavender detail-hero-card">
              <div class="detail-hero-main">
                <div class="detail-title-row">
                  <h2 id="det-name">—</h2>
                  <span id="det-priority-badge" class="priority-badge">Critical</span>
                  <span id="det-status-badge" class="status-badge">Waiting</span>
                </div>
                <div class="detail-sub-meta">
                  <span><strong>ID:</strong> <span id="det-id">—</span></span>
                  <span><strong>Age / Gender:</strong> <span id="det-age-gender">—</span></span>
                  <span><strong>Arrival:</strong> <span id="det-arrival">—</span></span>
                  <span><strong>Queue:</strong> <span id="det-queue-pos">—</span></span>
                </div>
              </div>
              <div class="detail-confidence-box">
                <div class="conf-label">ML Confidence</div>
                <div id="det-confidence" class="conf-value">0%</div>
              </div>
            </div>

            <div class="bento-card bento-sage status-control-card">
              <div class="status-control-left">
                <h3>Update Patient Status</h3>
                <p class="card-subtitle">Updates SQLite, Priority Queue, and Dashboard live</p>
              </div>
              <div class="status-control-right">
                <input type="text" id="det-status-note" class="status-note-input" placeholder="Optional note (e.g., Moved to ER Bay 2)" />
                <div class="status-btn-group">
                  <button type="button" class="btn status-action-btn" data-status="Waiting">Waiting</button>
                  <button type="button" class="btn status-action-btn" data-status="Under Treatment">Under Treatment</button>
                  <button type="button" class="btn status-action-btn" data-status="Attended">Attended</button>
                </div>
              </div>
            </div>

            <div class="vitals-detail-grid" id="det-vitals-grid"></div>

            <div class="two-col-layout">
              <div class="card">
                <div class="card-header">
                  <div>
                    <h3>Predicted Severity &amp; Classification Reason</h3>
                    <p class="card-subtitle">Simulated health parameters driving the ML output</p>
                  </div>
                </div>
                <div class="detail-symptoms-wrap">
                  <div class="sub-label">Reported Symptoms</div>
                  <div id="det-symptoms-list" class="symptom-tag-list"></div>
                </div>
                <div class="detail-reason-wrap">
                  <div class="sub-label">Reason for Classification</div>
                  <p id="det-reason" class="reason-box"></p>
                </div>
                <div class="detail-probs-wrap">
                  <div class="sub-label">Class Probability Breakdown</div>
                  <div id="det-probs" class="prob-bars"></div>
                </div>
              </div>

              <div class="card">
                <div class="card-header">
                  <div>
                    <h3>Patient Status History</h3>
                    <p class="card-subtitle">Audit log stored in SQLite</p>
                  </div>
                </div>
                <div id="det-history-timeline" class="history-timeline"></div>
              </div>
            </div>
          </div>
        </section>

        <!-- =============================================================== -->
        <!-- PAGE 6: MACHINE LEARNING PREDICTION & INSIGHTS                  -->
        <!-- =============================================================== -->
        <section id="page-ml" class="page-section">
          <div class="ml-disclaimer-banner">
            <strong>Educational ML Simulation:</strong> Trained on a synthetic dataset of
            <span id="ml-dataset-size-inline">2,400</span> simulated records. Predictions illustrate Scikit-learn triage classification and are not medically validated diagnoses.
          </div>

          <div class="two-col-layout ml-sim-layout">
            <div class="card">
              <div class="card-header card-header-wrap">
                <div>
                  <h3>Interactive ML Severity Simulator</h3>
                  <p class="card-subtitle">Test simulated health parameters live without adding to the queue</p>
                </div>
                <div class="preset-bar compact">
                  <button type="button" class="preset-btn preset-critical" data-ml-preset="critical">Critical</button>
                  <button type="button" class="preset-btn preset-high" data-ml-preset="high">High</button>
                  <button type="button" class="preset-btn preset-moderate" data-ml-preset="moderate">Moderate</button>
                  <button type="button" class="preset-btn preset-low" data-ml-preset="low">Low</button>
                </div>
              </div>

              <form id="ml-sim-form" class="ml-sim-form" novalidate>
                <div class="form-grid-3">
                  <div class="form-group">
                    <label for="ml-age">Age (Years)</label>
                    <input type="number" id="ml-age" value="58" min="0" max="120" required />
                  </div>
                  <div class="form-group">
                    <label for="ml-temp">Temp (°C)</label>
                    <input type="number" id="ml-temp" value="38.9" step="0.1" min="32" max="43.5" required />
                  </div>
                  <div class="form-group">
                    <label for="ml-hr">Heart Rate (bpm)</label>
                    <input type="number" id="ml-hr" value="124" min="25" max="240" required />
                  </div>
                </div>
                <div class="form-grid-4">
                  <div class="form-group">
                    <label for="ml-spo2">SpO2 (%)</label>
                    <input type="number" id="ml-spo2" value="91.0" step="0.5" min="50" max="100" required />
                  </div>
                  <div class="form-group">
                    <label for="ml-sys-bp">Systolic BP</label>
                    <input type="number" id="ml-sys-bp" value="164" min="50" max="260" required />
                  </div>
                  <div class="form-group">
                    <label for="ml-dia-bp">Diastolic BP</label>
                    <input type="number" id="ml-dia-bp" value="100" min="30" max="160" required />
                  </div>
                  <div class="form-group">
                    <label for="ml-rr">Resp. Rate</label>
                    <input type="number" id="ml-rr" value="25" min="4" max="60" required />
                  </div>
                </div>
                <div class="form-group">
                  <label for="ml-symptoms">Simulated Symptoms</label>
                  <input type="text" id="ml-symptoms" value="Persistent High Fever, Severe Abdominal Pain" required />
                  <div id="ml-symptom-quick-chips" class="mini-chips-row"></div>
                </div>

                <div id="ml-sim-error" class="form-error hidden" role="alert"></div>

                <button type="submit" id="ml-predict-btn" class="btn btn-lime btn-block">
                  <span>Run Scikit-learn prediction</span>
                  <span class="btn-arrow">&rarr;</span>
                </button>
              </form>
            </div>

            <div class="bento-card bento-amber">
              <div class="card-header">
                <div>
                  <h3>Live Prediction &amp; Confidence</h3>
                  <p class="card-subtitle">Random Forest probability distribution</p>
                </div>
              </div>
              <div id="ml-output-banner" class="severity-banner banner-High">
                <div class="severity-banner-label">Predicted Category</div>
                <div id="ml-output-priority" class="severity-banner-value">High</div>
                <div id="ml-output-confidence" class="severity-banner-sub">Click "Run Scikit-learn prediction"</div>
              </div>
              <div class="chart-wrap chart-wrap-sm">
                <canvas id="chart-ml-probs"></canvas>
              </div>
              <div class="result-section">
                <h4>Explanation</h4>
                <p id="ml-output-reason" class="reason-box">Adjust simulated vitals and run prediction to inspect classification drivers.</p>
              </div>
            </div>
          </div>

          <div class="ml-metrics-grid">
            <div class="bento-card bento-lavender metric-tile">
              <div class="kpi-label">Algorithm</div>
              <div id="ml-metric-algo" class="kpi-value kpi-value-sm">Random Forest</div>
              <div class="kpi-foot">Scikit-learn Pipeline</div>
            </div>
            <div class="bento-card bento-sage metric-tile">
              <div class="kpi-label">Test Accuracy</div>
              <div id="ml-metric-acc" class="kpi-value">—</div>
              <div id="ml-metric-cv" class="kpi-foot">5-Fold CV: —</div>
            </div>
            <div class="bento-card bento-amber metric-tile">
              <div class="kpi-label">Macro F1-Score</div>
              <div id="ml-metric-f1" class="kpi-value">—</div>
              <div class="kpi-foot">4-Class Balanced</div>
            </div>
            <div class="bento-card bento-lavender metric-tile">
              <div class="kpi-label">Synthetic Dataset</div>
              <div id="ml-metric-size" class="kpi-value">—</div>
              <div id="ml-metric-trained" class="kpi-foot">Trained timestamp</div>
            </div>
          </div>

          <div class="charts-grid">
            <div class="card">
              <div class="card-header card-header-wrap">
                <div>
                  <h3>Feature Importance (%)</h3>
                  <p class="card-subtitle">Relative weight of each simulated health parameter</p>
                </div>
                <button type="button" id="ml-retrain-btn" class="btn btn-soft btn-sm">Retrain model</button>
              </div>
              <div class="chart-wrap">
                <canvas id="chart-feature-importance"></canvas>
              </div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <h3>Confusion Matrix &amp; Class Metrics</h3>
                  <p class="card-subtitle">Held-out 20% synthetic test set evaluation</p>
                </div>
              </div>
              <div class="table-responsive">
                <table class="data-table matrix-table" id="ml-confusion-table"></table>
              </div>
              <div class="table-responsive" style="margin-top: 14px;">
                <table class="data-table compact-table" id="ml-class-report-table"></table>
              </div>
            </div>
          </div>
        </section>

      </main>
    </div>
  </div>

  <!-- ===================================================================== -->
  <!-- CLEAR DEMO DATA CONFIRMATION MODAL                                    -->
  <!-- ===================================================================== -->
  <div id="clear-modal" class="modal-overlay hidden" role="dialog" aria-modal="true" aria-labelledby="clear-modal-title">
    <div class="modal-card">
      <div class="modal-header">
        <h3 id="clear-modal-title">Clear Patient Data</h3>
        <button type="button" id="clear-modal-close" class="icon-btn" aria-label="Close modal">&times;</button>
      </div>
      <p class="modal-body-text">
        Choose whether to clear only preloaded sample/demo patients or remove all records from SQLite. Demo data can be reloaded anytime.
      </p>
      <div class="modal-actions">
        <button type="button" id="confirm-clear-demo-btn" class="btn btn-warning btn-sm">Clear demo only</button>
        <button type="button" id="confirm-clear-all-btn" class="btn btn-danger btn-sm">Clear all</button>
        <button type="button" id="cancel-clear-btn" class="btn btn-soft btn-sm">Cancel</button>
      </div>
    </div>
  </div>

  <div id="toast-container" class="toast-container" aria-live="polite"></div>

  <script src="/assets/app.js"></script>
</body>
</html>
"""

STYLES_CSS = """/* ==========================================================================
   MediQueue AI — Serene Pastel-Silk Bento Healthcare UI
   Inspired by ethereal wellness dashboards: muted dusty-lavender outer frame,
   warm porcelain-white rounded canvas, lavender/sage/amber silk bento cards,
   signature chartreuse-lime pills, light editorial typography & smooth motion.
   ========================================================================== */

:root {
  --backdrop-mauve: #9d92a7;
  --backdrop-mauve-deep: #8d8298;
  --porcelain: #fafaf8;
  --porcelain-soft: #f2f1ef;
  --border-hairline: rgba(31, 34, 40, 0.09);
  --border-strong: rgba(31, 34, 40, 0.16);

  --ink: #1e2024;
  --ink-secondary: #4a4e57;
  --ink-muted: #767a84;

  /* Signature Chartreuse / Acid-Lime CTA Accent */
  --lime: #d8e84e;
  --lime-hover: #cbe038;

  /* Pastel Silk Bento Gradients */
  --grad-lavender: linear-gradient(135deg, #f3f1f6 0%, #e5dfee 58%, #d7cbe4 100%);
  --grad-sage: linear-gradient(135deg, #ebf3ec 0%, #d3e5d7 60%, #bdd7c4 100%);
  --grad-amber: linear-gradient(135deg, #f3eee4 0%, #ecd9a8 65%, #e3c77e 100%);
  --grad-rose: linear-gradient(135deg, #f8eded 0%, #f0d7d7 100%);

  /* Semantic Triage Priority Tokens */
  --critical: #c53030;
  --critical-bg: #fae6e6;
  --high: #c05621;
  --high-bg: #f9ebdf;
  --moderate: #976d08;
  --moderate-bg: #f6eed5;
  --low: #276749;
  --low-bg: #e3f1e7;

  --radius-canvas: 28px;
  --radius-card: 22px;
  --radius-pill: 999px;
  --ease-out-expo: cubic-bezier(0.22, 1, 0.36, 1);
  --shadow-canvas: 0 24px 64px rgba(34, 24, 46, 0.24);
  --shadow-soft: 0 6px 20px rgba(30, 32, 36, 0.04);
}

*,
*::before,
*::after {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  font-family: "Plus Jakarta Sans", "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  background: linear-gradient(155deg, var(--backdrop-mauve) 0%, var(--backdrop-mauve-deep) 100%);
  color: var(--ink);
  min-height: 100vh;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

.hidden {
  display: none !important;
}

button,
input,
select {
  font-family: inherit;
}

/* ==========================================================================
   FLOATING PORCELAIN APPLICATION CANVAS
   ========================================================================== */

.login-view,
.app-shell {
  min-height: 100vh;
  padding: 22px 26px;
  display: flex;
  justify-content: center;
  align-items: flex-start;
}

.login-view {
  align-items: center;
}

.app-canvas {
  width: 100%;
  max-width: 1380px;
  background: var(--porcelain);
  border-radius: var(--radius-canvas);
  box-shadow: var(--shadow-canvas);
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.55);
}

.login-canvas {
  padding: 28px 36px 34px;
}

.workspace-canvas {
  min-height: calc(100vh - 44px);
  display: flex;
  flex-direction: column;
}

/* ==========================================================================
   TYPOGRAPHY & BUTTONS
   ========================================================================== */

.eyebrow-label {
  display: inline-block;
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 10px;
}

.hero-light-title {
  margin: 0 0 12px;
  font-size: clamp(2.1rem, 3.6vw, 3.25rem);
  font-weight: 300;
  line-height: 1.08;
  letter-spacing: -0.035em;
  color: var(--ink);
}

.hero-light-sub {
  margin: 0 0 22px;
  font-size: 0.93rem;
  font-weight: 400;
  color: var(--ink-secondary);
  max-width: 390px;
  line-height: 1.55;
}

.lime-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--lime);
  display: inline-block;
  box-shadow: 0 0 0 3px rgba(216, 232, 78, 0.28);
  flex-shrink: 0;
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  padding: 10px 20px;
  border-radius: var(--radius-pill);
  border: 1px solid transparent;
  font-size: 0.85rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.24s var(--ease-out-expo);
}
.btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
.btn-sm {
  padding: 7px 14px;
  font-size: 0.8rem;
}
.btn-lg {
  padding: 12px 24px;
  font-size: 0.9rem;
}
.btn-block {
  width: 100%;
}

.btn-arrow {
  display: inline-block;
  transition: transform 0.24s var(--ease-out-expo);
}
.btn:hover:not(:disabled) .btn-arrow {
  transform: translateX(4px);
}

.btn-lime {
  background: var(--lime);
  color: var(--ink);
  box-shadow: 0 4px 16px rgba(200, 218, 52, 0.34);
}
.btn-lime:hover:not(:disabled) {
  background: var(--lime-hover);
  transform: translateY(-1px);
  box-shadow: 0 8px 22px rgba(200, 218, 52, 0.42);
}

.btn-soft {
  background: rgba(30, 32, 36, 0.055);
  color: var(--ink);
  border-color: var(--border-hairline);
}
.btn-soft:hover:not(:disabled) {
  background: rgba(30, 32, 36, 0.11);
  transform: translateY(-1px);
}

.btn-danger {
  background: var(--critical);
  color: #ffffff;
}
.btn-danger:hover:not(:disabled) {
  background: #a52424;
  transform: translateY(-1px);
}

.btn-outline-danger {
  background: transparent;
  color: var(--critical);
  border-color: rgba(197, 48, 48, 0.35);
}
.btn-outline-danger:hover:not(:disabled) {
  background: var(--critical-bg);
}

.btn-warning {
  background: #d97706;
  color: #ffffff;
}

.btn-group {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.btn-group-full > .btn {
  flex: 1;
}

.icon-btn {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  color: var(--ink);
  cursor: pointer;
  font-size: 1.15rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

/* Priority & Status Soft Pills */
.priority-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: var(--radius-pill);
  font-size: 0.74rem;
  font-weight: 600;
}
.priority-badge::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}
.priority-Critical { background: var(--critical-bg); color: var(--critical); }
.priority-High { background: var(--high-bg); color: var(--high); }
.priority-Moderate { background: var(--moderate-bg); color: var(--moderate); }
.priority-Low { background: var(--low-bg); color: var(--low); }

.status-badge {
  display: inline-flex;
  align-items: center;
  padding: 4px 10px;
  border-radius: var(--radius-pill);
  font-size: 0.74rem;
  font-weight: 600;
}
.status-Waiting { background: #e8e4f3; color: #544180; }
.status-UnderTreatment { background: #f5ebd2; color: #8c630c; }
.status-Attended { background: #dfeee3; color: #246042; }

.demo-chip {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 7px;
  font-size: 0.65rem;
  font-weight: 600;
  border-radius: var(--radius-pill);
  background: rgba(30, 32, 36, 0.08);
  color: var(--ink-muted);
}

/* ==========================================================================
   PASTEL SILK BENTO CARDS
   ========================================================================== */

.bento-card {
  border-radius: var(--radius-card);
  padding: 20px 22px;
  position: relative;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.65);
  transition: transform 0.3s var(--ease-out-expo), box-shadow 0.3s var(--ease-out-expo);
}
.bento-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 28px rgba(45, 36, 62, 0.08);
}

.bento-lavender { background: var(--grad-lavender); }
.bento-sage { background: var(--grad-sage); }
.bento-amber { background: var(--grad-amber); }

.bento-card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.bento-card-head h3 {
  margin: 0;
  font-size: 1rem;
  font-weight: 500;
  letter-spacing: -0.015em;
  color: var(--ink);
}

.arrow-link-btn {
  background: transparent;
  border: none;
  font-size: 1.05rem;
  color: var(--ink);
  cursor: pointer;
  padding: 2px 4px;
  transition: transform 0.22s var(--ease-out-expo);
}
.arrow-link-btn:hover,
.bento-card:hover .arrow-link-btn {
  transform: translateX(4px);
}

.bento-corner-tag {
  font-size: 0.72rem;
  font-weight: 500;
  color: var(--ink-secondary);
  opacity: 0.85;
}

.card {
  background: #ffffff;
  border: 1px solid var(--border-hairline);
  border-radius: var(--radius-card);
  padding: 22px 24px;
  box-shadow: var(--shadow-soft);
  margin-bottom: 18px;
  transition: border-color 0.24s ease, box-shadow 0.24s ease;
}
.card:hover {
  border-color: rgba(157, 146, 167, 0.45);
}

.card-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 16px;
}
.card-header-wrap {
  flex-wrap: wrap;
}
.card-header h3 {
  margin: 0;
  font-size: 1.05rem;
  font-weight: 600;
  letter-spacing: -0.015em;
}
.card-subtitle {
  margin: 3px 0 0;
  font-size: 0.8rem;
  color: var(--ink-muted);
}

/* ==========================================================================
   PAGE 1: LOGIN LAYOUT
   ========================================================================== */

.login-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 24px;
  gap: 12px;
  flex-wrap: wrap;
}
.brand-petal {
  display: flex;
  align-items: center;
  gap: 9px;
  font-weight: 600;
  font-size: 0.98rem;
  letter-spacing: -0.02em;
}
.login-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 14px;
  border-radius: var(--radius-pill);
  background: var(--porcelain-soft);
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--ink-secondary);
}

.login-bento-grid {
  display: grid;
  grid-template-columns: 1.25fr 0.85fr;
  gap: 32px;
  align-items: center;
}

.login-visual-row {
  display: grid;
  grid-template-columns: 1fr 0.95fr;
  gap: 16px;
  align-items: center;
}

/* Ethereal Silhouette + Annotated Callout Pins */
.silhouette-stage {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 290px;
}
.dash-silhouette {
  min-height: 310px;
}
.aura-silhouette-img {
  width: 100%;
  max-width: 265px;
  height: auto;
  display: block;
  mix-blend-mode: multiply;
  -webkit-mask-image: radial-gradient(ellipse 68% 72% at 50% 48%, #000 58%, transparent 98%);
  mask-image: radial-gradient(ellipse 68% 72% at 50% 48%, #000 58%, transparent 98%);
  animation: auraFloat 7.5s ease-in-out infinite;
  transition: transform 0.45s var(--ease-out-expo);
}
@keyframes auraFloat {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-7px); }
}

.callout-pin {
  position: absolute;
  display: flex;
  align-items: flex-start;
  pointer-events: none;
  z-index: 2;
}
.pin-top-left {
  top: 20%;
  left: -4px;
}
.pin-bottom-left {
  bottom: 18%;
  left: 6px;
}
.callout-text {
  display: flex;
  flex-direction: column;
  line-height: 1.15;
  margin-right: -4px;
}
.callout-kicker {
  font-size: 0.69rem;
  color: var(--ink-muted);
  white-space: nowrap;
}
.callout-val {
  font-size: 0.92rem;
  font-weight: 500;
  color: var(--ink);
  white-space: nowrap;
}
.callout-line {
  width: 78px;
  height: auto;
  overflow: visible;
}

/* Interactive Login Process Stepper */
.tech-diagram-stack {
  display: grid;
  gap: 8px;
}
.tech-step {
  text-align: left;
  width: 100%;
  background: rgba(30, 32, 36, 0.03);
  border: 1px solid var(--border-hairline);
  border-radius: 16px;
  padding: 11px 14px;
  cursor: pointer;
  transition: all 0.28s var(--ease-out-expo);
}
.tech-step:hover {
  background: rgba(211, 229, 215, 0.45);
  transform: translateX(3px);
}
.tech-step.is-active {
  background: var(--grad-sage);
  border-color: rgba(39, 103, 73, 0.18);
  transform: translateX(0);
}
.tech-step-head {
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--ink);
}
.step-check {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 1.5px solid var(--ink-muted);
  flex-shrink: 0;
  transition: all 0.25s ease;
}
.tech-step.is-active .step-check {
  background: var(--lime);
  border-color: var(--lime);
  box-shadow: 0 0 0 3px rgba(216, 232, 78, 0.35);
}
.tech-step-desc {
  max-height: 0;
  overflow: hidden;
  opacity: 0;
  font-size: 0.76rem;
  color: var(--ink-secondary);
  transition: max-height 0.4s var(--ease-out-expo), opacity 0.3s ease, margin-top 0.3s ease;
}
.tech-step.is-active .tech-step-desc {
  max-height: 80px;
  opacity: 1;
  margin-top: 6px;
}

.auth-card {
  padding: 28px 26px;
}
.auth-card-head h3 {
  margin: 0 0 6px;
  font-size: 1.55rem;
  font-weight: 400;
  letter-spacing: -0.025em;
}
.auth-card-head p {
  margin: 0 0 20px;
  font-size: 0.83rem;
  color: var(--ink-secondary);
}

.input-with-icon {
  position: relative;
  display: flex;
  align-items: center;
}
.icon-btn-inline {
  position: absolute;
  right: 12px;
  background: transparent;
  border: none;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  color: var(--ink-muted);
  cursor: pointer;
}

.demo-credentials-box {
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid rgba(30, 32, 36, 0.1);
}
.demo-cred-title {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--ink-secondary);
  margin-bottom: 8px;
}
.demo-cred-buttons {
  display: grid;
  gap: 7px;
}
.cred-chip {
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: rgba(255, 255, 255, 0.68);
  border: 1px solid rgba(30, 32, 36, 0.08);
  border-radius: 12px;
  padding: 8px 12px;
  font-size: 0.79rem;
  color: var(--ink);
  cursor: pointer;
  transition: all 0.2s var(--ease-out-expo);
}
.cred-chip:hover {
  background: #ffffff;
  border-color: var(--ink);
  transform: translateX(3px);
}
.cred-chip code {
  font-size: 0.75rem;
  color: var(--ink-secondary);
}

.login-disclaimer {
  margin-top: 16px;
  font-size: 0.73rem;
  color: var(--ink-secondary);
  background: rgba(255, 255, 255, 0.52);
  padding: 10px 12px;
  border-radius: 12px;
}

/* ==========================================================================
   AUTHENTICATED HORIZONTAL TOP NAVIGATION (NO SIDEBAR)
   ========================================================================== */

.disclaimer-ribbon {
  background: rgba(30, 32, 36, 0.045);
  border-bottom: 1px solid var(--border-hairline);
  padding: 7px 24px;
  font-size: 0.73rem;
  color: var(--ink-secondary);
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  text-align: center;
}

.top-nav-bar {
  position: sticky;
  top: 0;
  z-index: 50;
  background: rgba(250, 250, 248, 0.88);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border-hairline);
  padding: 12px 26px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  transition: box-shadow 0.25s ease, background-color 0.25s ease;
}
.top-nav-bar.is-scrolled {
  background: rgba(250, 250, 248, 0.96);
  box-shadow: 0 6px 20px rgba(34, 24, 46, 0.06);
}

.top-nav-brand {
  display: flex;
  align-items: center;
  gap: 9px;
}
.brand-name {
  font-size: 0.98rem;
  font-weight: 600;
  letter-spacing: -0.02em;
}

.top-nav {
  display: flex;
  align-items: center;
  gap: 4px;
  background: var(--porcelain-soft);
  padding: 4px;
  border-radius: var(--radius-pill);
  overflow-x: auto;
}

.nav-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 14px;
  border-radius: var(--radius-pill);
  border: none;
  background: transparent;
  color: var(--ink-secondary);
  font-size: 0.8rem;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.22s var(--ease-out-expo);
}
.nav-item:hover {
  color: var(--ink);
  background: rgba(255, 255, 255, 0.6);
}
.nav-item.active {
  background: #ffffff;
  color: var(--ink);
  font-weight: 600;
  box-shadow: 0 2px 8px rgba(30, 32, 36, 0.07);
}

.nav-badge {
  padding: 1px 7px;
  border-radius: var(--radius-pill);
  background: var(--lime);
  color: var(--ink);
  font-size: 0.7rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.top-nav-utilities {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.global-search-box input {
  width: 175px;
  padding: 7px 13px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  font-size: 0.78rem;
  color: var(--ink);
  outline: none;
  transition: all 0.2s ease;
}
.global-search-box input:focus {
  background: #ffffff;
  border-color: var(--backdrop-mauve);
  width: 205px;
}

.util-btn {
  padding: 6px 11px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: transparent;
  color: var(--ink-secondary);
  font-size: 0.75rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s ease;
}
.util-btn:hover {
  background: var(--porcelain-soft);
  color: var(--ink);
}
.util-btn.util-danger:hover {
  background: var(--critical-bg);
  color: var(--critical);
  border-color: rgba(197, 48, 48, 0.25);
}

.admin-inline {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px 3px 4px;
  border-radius: var(--radius-pill);
  background: var(--porcelain-soft);
}
.admin-avatar {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: var(--ink);
  color: #ffffff;
  font-size: 0.68rem;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.admin-name {
  font-size: 0.75rem;
  font-weight: 600;
}

/* Soft Monospace-Free Telemetry Ticker */
.telemetry-ticker-wrap {
  overflow: hidden;
  border-bottom: 1px solid var(--border-hairline);
  background: rgba(242, 241, 239, 0.6);
  padding: 6px 0;
}
.telemetry-ticker-track {
  display: flex;
  width: max-content;
  animation: tickerScroll 36s linear infinite;
}
.telemetry-ticker-wrap:hover .telemetry-ticker-track {
  animation-play-state: paused;
}
.telemetry-ticker-group {
  display: flex;
  align-items: center;
  gap: 16px;
  padding-right: 16px;
  font-size: 0.73rem;
  font-weight: 500;
  color: var(--ink-muted);
  white-space: nowrap;
}
.ticker-sep {
  color: var(--backdrop-mauve);
}
@keyframes tickerScroll {
  0% { transform: translateX(0); }
  100% { transform: translateX(-50%); }
}

/* Emergency Critical Banner */
.critical-alert-banner {
  margin: 16px 26px 0;
  padding: 12px 18px;
  border-radius: 18px;
  background: var(--grad-rose);
  border: 1px solid rgba(197, 48, 48, 0.22);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.critical-alert-left {
  display: flex;
  align-items: center;
  gap: 12px;
}
.critical-beacon {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--critical);
  flex-shrink: 0;
  animation: criticalPulse 1.5s infinite;
}
@keyframes criticalPulse {
  0% { box-shadow: 0 0 0 0 rgba(197, 48, 48, 0.55); }
  70% { box-shadow: 0 0 0 8px rgba(197, 48, 48, 0); }
  100% { box-shadow: 0 0 0 0 rgba(197, 48, 48, 0); }
}
.critical-alert-title {
  font-size: 0.86rem;
  font-weight: 600;
  color: #8f1d1d;
}
.critical-alert-summary {
  font-size: 0.79rem;
  color: #6b2222;
}
.critical-alert-actions {
  display: flex;
  gap: 8px;
}

/* Subpage Header */
.subpage-header {
  padding: 20px 26px 4px;
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}
.subpage-title {
  margin: 0;
  font-size: 1.85rem;
  font-weight: 300;
  letter-spacing: -0.03em;
  line-height: 1.1;
}
.subpage-subtitle {
  margin: 4px 0 0;
  font-size: 0.83rem;
  color: var(--ink-muted);
}

/* ==========================================================================
   MAIN CONTENT & BENTO DASHBOARD (PAGE 2)
   ========================================================================== */

.main-content {
  padding: 22px 26px 30px;
  flex: 1;
}

.page-section {
  display: none;
}
.page-section.active {
  display: block;
}

.bento-dashboard-grid {
  display: grid;
  grid-template-columns: 1.12fr 0.96fr;
  gap: 22px;
  align-items: stretch;
  margin-bottom: 22px;
}

.bento-hero-panel {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 8px 6px 0;
  gap: 18px;
}

.bento-hero-main {
  display: grid;
  grid-template-columns: 0.95fr 1.05fr;
  gap: 12px;
  align-items: center;
}

.hero-cta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}

/* Bottom Airy KPI Strip inside Left Hero Panel */
.hero-kpi-strip {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 8px;
  padding-top: 16px;
  border-top: 1px solid var(--border-hairline);
}
.kpi-card {
  padding: 10px 8px;
  border-radius: 14px;
  background: var(--porcelain-soft);
  transition: transform 0.24s var(--ease-out-expo), background-color 0.24s ease;
}
.kpi-card:hover {
  transform: translateY(-2px);
  background: #ffffff;
  box-shadow: 0 6px 16px rgba(30, 32, 36, 0.06);
}
.kpi-critical {
  background: var(--critical-bg);
}
.kpi-label {
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--ink-muted);
  white-space: nowrap;
}
.kpi-value {
  font-size: 1.55rem;
  font-weight: 400;
  letter-spacing: -0.03em;
  line-height: 1.15;
  margin: 4px 0 2px;
  font-variant-numeric: tabular-nums;
}
.kpi-value-sm {
  font-size: 1.2rem;
  margin: 6px 0 4px;
}
.kpi-foot {
  font-size: 0.67rem;
  color: var(--ink-muted);
  display: flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
}
.dot-inline {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  display: inline-block;
}
.dot-inline.red { background: var(--critical); }
.dot-inline.orange { background: var(--high); }
.dot-inline.yellow { background: #d4a017; }
.dot-inline.green { background: var(--low); }

/* Right Bento Stack */
.bento-right-column {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.bento-row-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

/* Lavender Next Up List */
.next-list {
  display: grid;
  gap: 10px;
}
.next-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 9px;
  border-bottom: 1px solid rgba(30, 32, 36, 0.08);
  cursor: pointer;
  transition: transform 0.2s var(--ease-out-expo);
}
.next-item:last-child {
  padding-bottom: 0;
  border-bottom: none;
}
.next-item:hover {
  transform: translateX(3px);
}
.next-item-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.7rem;
  color: var(--ink-muted);
}
.next-item-name {
  font-size: 0.85rem;
  font-weight: 500;
  color: var(--ink);
}
.next-item-sub {
  font-size: 0.72rem;
  color: var(--ink-secondary);
}
.next-item-empty {
  font-size: 0.8rem;
  color: var(--ink-muted);
}

/* Sage Triage Checklist */
.sage-checklist {
  list-style: none;
  margin: 0;
  padding: 0;
  display: grid;
  gap: 10px;
}
.sage-checklist li {
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 0.81rem;
  color: var(--ink);
}
.check-circle {
  width: 17px;
  height: 17px;
  border-radius: 50%;
  border: 1.5px solid rgba(30, 32, 36, 0.25);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.65rem;
  font-weight: 700;
  flex-shrink: 0;
}
.check-circle.checked {
  background: var(--lime);
  border-color: var(--lime);
  color: var(--ink);
}

/* Warm Golden Amber Wide Stat */
.bento-big-stat {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin-top: 4px;
}
.big-stat-num {
  font-size: 2.3rem;
  font-weight: 300;
  letter-spacing: -0.04em;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}
.big-stat-unit {
  font-size: 0.78rem;
  color: var(--ink-secondary);
}

.chart-wrap {
  position: relative;
  height: 260px;
  width: 100%;
}
.chart-wrap-bento {
  height: 150px;
}
.chart-wrap-mini {
  height: 155px;
}
.chart-wrap-sm {
  height: 190px;
}

/* Radial Tick Gauge (mirrors Recovery 92% dial) */
.radial-gauge-wrap {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  padding-top: 4px;
}
.radial-gauge-svg {
  width: 100%;
  max-width: 196px;
  height: auto;
  display: block;
}
.gauge-center-text {
  position: absolute;
  top: 48%;
  left: 50%;
  transform: translate(-50%, -22%);
  text-align: center;
}
.gauge-big-val {
  font-size: 1.75rem;
  font-weight: 300;
  letter-spacing: -0.03em;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}
.gauge-sub {
  font-size: 0.68rem;
  color: var(--ink-muted);
  margin-top: 4px;
  white-space: nowrap;
}
.gauge-scale-labels {
  width: 100%;
  max-width: 186px;
  display: flex;
  justify-content: space-between;
  font-size: 0.68rem;
  color: var(--ink-muted);
  margin-top: -6px;
}

/* ==========================================================================
   TABLES, QUEUE, FORMS & DETAILS
   ========================================================================== */

.table-responsive {
  overflow-x: auto;
  width: 100%;
}
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
}
.data-table th {
  text-align: left;
  padding: 10px 12px;
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--ink-muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  border-bottom: 1px solid var(--border-hairline);
  white-space: nowrap;
}
.data-table td {
  padding: 11px 12px;
  border-bottom: 1px solid var(--border-hairline);
  vertical-align: middle;
}
.data-table tbody tr.clickable-row {
  cursor: pointer;
  transition: background-color 0.18s ease;
}
.data-table tbody tr.clickable-row:hover {
  background: rgba(229, 223, 238, 0.35);
}
.data-table tbody tr.row-critical {
  background: rgba(250, 230, 230, 0.48);
}
.data-table tbody tr.row-critical:hover {
  background: rgba(250, 230, 230, 0.82);
}

.empty-cell {
  text-align: center;
  padding: 32px 16px !important;
  color: var(--ink-muted);
}

.queue-rank-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 30px;
  height: 26px;
  padding: 0 8px;
  border-radius: var(--radius-pill);
  background: var(--porcelain-soft);
  font-weight: 600;
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
}
.rank-1 {
  background: var(--critical);
  color: #ffffff;
}

.vitals-mini-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  max-width: 265px;
}
.vital-pill {
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: var(--radius-pill);
  background: var(--porcelain-soft);
  color: var(--ink-secondary);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.vital-pill.abnormal {
  background: var(--critical-bg);
  color: var(--critical);
  font-weight: 600;
}
.vital-pill.elevated {
  background: var(--high-bg);
  color: var(--high);
  font-weight: 600;
}

.queue-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 14px;
}
.tab-btn {
  padding: 7px 14px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  color: var(--ink-secondary);
  font-size: 0.79rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s ease;
}
.tab-btn.active {
  background: var(--ink);
  color: #ffffff;
  border-color: var(--ink);
}

.filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}
.filter-search {
  flex: 1;
  min-width: 210px;
}
.filter-search input,
.status-select {
  width: 100%;
  padding: 8px 14px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-strong);
  background: var(--porcelain);
  font-size: 0.82rem;
  color: var(--ink);
  outline: none;
}
.status-select {
  width: auto;
}
.priority-filter-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}
.filter-pill {
  padding: 6px 12px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--ink-secondary);
  cursor: pointer;
}
.filter-pill.active {
  background: var(--ink);
  color: #ffffff;
  border-color: var(--ink);
}
.filter-pill.pill-f-critical.active { background: var(--critical); border-color: var(--critical); }
.filter-pill.pill-f-high.active { background: var(--high); border-color: var(--high); }
.filter-pill.pill-f-moderate.active { background: var(--moderate); border-color: var(--moderate); }
.filter-pill.pill-f-low.active { background: var(--low); border-color: var(--low); }

.queue-meta-strip {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 0.75rem;
  color: var(--ink-muted);
  margin-bottom: 10px;
}

/* Layouts & Forms */
.two-col-layout {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
  align-items: start;
}
.register-layout {
  grid-template-columns: 1.4fr 0.95fr;
}
.ml-sim-layout {
  grid-template-columns: 1.15fr 1fr;
}
.charts-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
.ml-metrics-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}
.metric-tile .kpi-value {
  font-size: 1.9rem;
}

.patient-id-pill {
  padding: 5px 13px;
  border-radius: var(--radius-pill);
  background: var(--grad-lavender);
  font-size: 0.78rem;
}

.preset-bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 9px 12px;
  border-radius: 14px;
  background: var(--porcelain-soft);
  margin-bottom: 16px;
}
.preset-bar.compact {
  padding: 0;
  background: transparent;
  margin-bottom: 0;
}
.preset-label {
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--ink-muted);
}
.preset-btn {
  padding: 4px 11px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: #ffffff;
  font-size: 0.74rem;
  font-weight: 600;
  cursor: pointer;
}
.preset-critical { color: var(--critical); background: var(--critical-bg); }
.preset-high { color: var(--high); background: var(--high-bg); }
.preset-moderate { color: var(--moderate); background: var(--moderate-bg); }
.preset-low { color: var(--low); background: var(--low-bg); }

.form-section-title {
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin: 16px 0 10px;
  padding-bottom: 6px;
  border-bottom: 1px solid var(--border-hairline);
}

.form-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.form-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.form-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }

.form-group {
  margin-bottom: 13px;
}
.form-group label {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--ink-secondary);
  margin-bottom: 6px;
}
.form-group .hint {
  font-size: 0.7rem;
  font-weight: 400;
  color: var(--ink-muted);
}
.form-group input,
.form-group select {
  width: 100%;
  padding: 10px 14px;
  border-radius: 14px;
  border: 1px solid var(--border-strong);
  background: rgba(255, 255, 255, 0.85);
  font-size: 0.86rem;
  color: var(--ink);
  outline: none;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.form-group input:focus,
.form-group select:focus {
  border-color: var(--backdrop-mauve-deep);
  background: #ffffff;
  box-shadow: 0 0 0 3px rgba(157, 146, 167, 0.2);
}
.readonly-input {
  background: var(--porcelain-soft) !important;
  color: var(--ink-muted) !important;
}

.symptom-chips-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 12px;
}
.symptom-chip {
  padding: 6px 12px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--ink-secondary);
  cursor: pointer;
  transition: all 0.18s ease;
}
.symptom-chip:hover {
  background: #e9e4f0;
  color: var(--ink);
}
.symptom-chip.selected {
  background: var(--ink);
  color: #ffffff;
  border-color: var(--ink);
}
.symptom-chip.tier-critical.selected { background: var(--critical); border-color: var(--critical); }
.symptom-chip.tier-high.selected { background: var(--high); border-color: var(--high); }

.mini-chips-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}
.mini-chip {
  font-size: 0.72rem;
  padding: 3px 10px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-hairline);
  background: var(--porcelain-soft);
  color: var(--ink-secondary);
  cursor: pointer;
}
.mini-chip:hover {
  background: var(--lime);
  color: var(--ink);
}

.form-error {
  padding: 10px 14px;
  border-radius: 14px;
  background: var(--critical-bg);
  color: var(--critical);
  font-size: 0.82rem;
  font-weight: 600;
  margin-bottom: 12px;
}

/* Prediction Side Result */
.placeholder-pill {
  display: inline-block;
  padding: 4px 12px;
  border-radius: var(--radius-pill);
  background: rgba(255, 255, 255, 0.72);
  font-size: 0.72rem;
  font-weight: 600;
  margin-bottom: 10px;
}
.result-placeholder h4 {
  margin: 0 0 6px;
  font-size: 1.15rem;
  font-weight: 400;
}
.result-placeholder p {
  margin: 0 0 14px;
  font-size: 0.82rem;
  color: var(--ink-secondary);
}
.how-it-works-list {
  margin: 0;
  padding-left: 18px;
  font-size: 0.8rem;
  color: var(--ink-secondary);
  display: grid;
  gap: 7px;
}

.severity-banner {
  border-radius: 18px;
  padding: 18px;
  text-align: center;
  margin-bottom: 14px;
}
.banner-Critical { background: var(--critical-bg); color: var(--critical); }
.banner-High { background: var(--high-bg); color: var(--high); }
.banner-Moderate { background: var(--moderate-bg); color: var(--moderate); }
.banner-Low { background: var(--low-bg); color: var(--low); }

.severity-banner-label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
.severity-banner-value { font-size: 1.95rem; font-weight: 400; letter-spacing: -0.03em; margin: 2px 0; }
.severity-banner-sub { font-size: 0.8rem; font-weight: 600; }

.result-meta-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 10px;
  margin-bottom: 14px;
}
.result-meta-item {
  background: rgba(255, 255, 255, 0.68);
  border-radius: 14px;
  padding: 10px 12px;
}
.result-meta-item span { display: block; font-size: 0.7rem; color: var(--ink-muted); }
.result-meta-item strong { font-size: 0.9rem; }

.result-section { margin-bottom: 14px; }
.result-section h4,
.sub-label {
  margin: 0 0 8px;
  font-size: 0.74rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-muted);
}

.prob-bars { display: grid; gap: 8px; }
.prob-row-head { display: flex; justify-content: space-between; font-size: 0.78rem; font-weight: 500; margin-bottom: 3px; }
.prob-track { height: 7px; border-radius: var(--radius-pill); background: rgba(30, 32, 36, 0.1); overflow: hidden; }
.prob-fill { height: 100%; border-radius: var(--radius-pill); transition: width 0.35s var(--ease-out-expo); }
.fill-Critical { background: var(--critical); }
.fill-High { background: var(--high); }
.fill-Moderate { background: #d4a017; }
.fill-Low { background: var(--low); }

.reason-box {
  margin: 0;
  background: rgba(255, 255, 255, 0.72);
  border-radius: 14px;
  padding: 12px 14px;
  font-size: 0.82rem;
  color: var(--ink-secondary);
}

/* Patient Details (Page 5) */
.details-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 16px;
}
.details-switcher {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.82rem;
  font-weight: 600;
}
.details-switcher select {
  padding: 7px 14px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-strong);
  background: #ffffff;
  font-size: 0.82rem;
  min-width: 240px;
}

.detail-hero-card,
.status-control-card {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 14px;
  margin-bottom: 16px;
}
.detail-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}
.detail-title-row h2 {
  margin: 0;
  font-size: 1.6rem;
  font-weight: 400;
  letter-spacing: -0.025em;
}
.detail-sub-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin-top: 6px;
  font-size: 0.8rem;
  color: var(--ink-secondary);
}
.detail-confidence-box {
  background: rgba(255, 255, 255, 0.72);
  border-radius: 16px;
  padding: 10px 18px;
  text-align: center;
}
.conf-label { font-size: 0.7rem; color: var(--ink-muted); }
.conf-value { font-size: 1.55rem; font-weight: 400; font-variant-numeric: tabular-nums; }

.status-control-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.status-note-input {
  padding: 8px 14px;
  border-radius: var(--radius-pill);
  border: 1px solid var(--border-strong);
  background: rgba(255, 255, 255, 0.82);
  font-size: 0.81rem;
  min-width: 210px;
}
.status-btn-group { display: flex; flex-wrap: wrap; gap: 6px; }
.status-action-btn { background: rgba(255, 255, 255, 0.7); color: var(--ink); }
.status-action-btn.active-status[data-status="Waiting"] { background: #544180; color: #ffffff; }
.status-action-btn.active-status[data-status="Under Treatment"] { background: #b7791f; color: #ffffff; }
.status-action-btn.active-status[data-status="Attended"] { background: var(--lime); color: var(--ink); }

.vitals-detail-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.vital-card {
  background: #ffffff;
  border: 1px solid var(--border-hairline);
  border-radius: 18px;
  padding: 16px;
  transition: transform 0.22s var(--ease-out-expo);
}
.vital-card:hover { transform: translateY(-2px); }
.vital-card.state-critical { background: var(--grad-rose); }
.vital-card.state-elevated { background: var(--grad-amber); }
.vital-card.state-normal { background: var(--grad-sage); }
.vital-card-title { font-size: 0.72rem; font-weight: 600; color: var(--ink-muted); }
.vital-card-val { font-size: 1.5rem; font-weight: 400; margin: 6px 0 3px; font-variant-numeric: tabular-nums; }
.vital-card-ref { font-size: 0.72rem; color: var(--ink-secondary); }
.vital-state-pill {
  display: inline-block;
  margin-top: 8px;
  padding: 2px 9px;
  border-radius: var(--radius-pill);
  font-size: 0.69rem;
  font-weight: 600;
  background: rgba(255, 255, 255, 0.72);
}

.symptom-tag-list { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
.symptom-tag { padding: 5px 11px; border-radius: var(--radius-pill); background: var(--porcelain-soft); font-size: 0.76rem; font-weight: 500; }

.history-timeline { display: grid; gap: 10px; }
.history-item { padding: 10px 14px; border-radius: 14px; background: var(--porcelain-soft); }
.history-item-head { display: flex; justify-content: space-between; font-size: 0.79rem; font-weight: 600; }
.history-time { font-size: 0.72rem; font-weight: 400; color: var(--ink-muted); }
.history-note { font-size: 0.78rem; color: var(--ink-secondary); margin: 3px 0; }
.history-actor { font-size: 0.71rem; color: var(--ink-muted); }

/* ML Page */
.ml-disclaimer-banner {
  background: var(--grad-lavender);
  border-radius: 16px;
  padding: 12px 16px;
  font-size: 0.81rem;
  color: var(--ink-secondary);
  margin-bottom: 18px;
}
.matrix-table td, .matrix-table th { text-align: center; padding: 7px; font-size: 0.78rem; }
.matrix-diag { background: var(--grad-sage); font-weight: 700; }
.compact-table td, .compact-table th { padding: 7px 9px; font-size: 0.78rem; }

/* Modal & Toasts */
.modal-overlay {
  position: fixed;
  inset: 0;
  background: rgba(34, 24, 46, 0.45);
  backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
  z-index: 100;
}
.modal-card {
  width: 100%;
  max-width: 440px;
  background: var(--porcelain);
  border-radius: var(--radius-card);
  padding: 24px;
  box-shadow: var(--shadow-canvas);
}
.modal-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.modal-header h3 { margin: 0; font-size: 1.1rem; font-weight: 600; }
.modal-body-text { margin: 0 0 18px; font-size: 0.84rem; color: var(--ink-secondary); }
.modal-actions { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }

.toast-container {
  position: fixed;
  bottom: 22px;
  right: 22px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  z-index: 120;
  max-width: 360px;
}
.toast {
  background: var(--ink);
  color: #ffffff;
  padding: 11px 16px;
  border-radius: 16px;
  font-size: 0.82rem;
  font-weight: 500;
  box-shadow: 0 12px 28px rgba(30, 32, 36, 0.22);
}
.toast.toast-critical { background: var(--critical); }
.toast.toast-success { border-left: 4px solid var(--lime); }

/* ==========================================================================
   SMOOTH ITMONKS-INSPIRED DAMPED REVEALS
   ========================================================================== */

.reveal-up {
  opacity: 0;
  transform: translateY(14px);
  transition: opacity 0.56s var(--ease-out-expo), transform 0.6s var(--ease-out-expo);
  transition-delay: var(--reveal-delay, 0ms);
}
.reveal-up.is-visible {
  opacity: 1;
  transform: translateY(0);
}

@media (prefers-reduced-motion: reduce) {
  .reveal-up,
  .aura-silhouette-img,
  .telemetry-ticker-track {
    animation: none !important;
    transition: none !important;
    opacity: 1 !important;
    transform: none !important;
  }
}

/* ==========================================================================
   RESPONSIVE BREAKPOINTS
   ========================================================================== */

@media (max-width: 1140px) {
  .bento-dashboard-grid,
  .login-bento-grid,
  .charts-grid,
  .two-col-layout,
  .register-layout,
  .ml-sim-layout {
    grid-template-columns: 1fr;
  }
  .ml-metrics-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 820px) {
  .login-view,
  .app-shell {
    padding: 10px;
  }
  .login-canvas {
    padding: 20px;
  }
  .bento-hero-main,
  .login-visual-row,
  .bento-row-2 {
    grid-template-columns: 1fr;
  }
  .hero-kpi-strip {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
  .top-nav-bar,
  .main-content,
  .subpage-header {
    padding-left: 16px;
    padding-right: 16px;
  }
  .global-search-box {
    display: none;
  }
  .form-grid-3,
  .form-grid-4 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@media (max-width: 540px) {
  .form-grid-2,
  .form-grid-3,
  .form-grid-4,
  .ml-metrics-grid {
    grid-template-columns: 1fr;
  }
}
"""

APP_JS = """/* ==========================================================================
   MediQueue AI — Frontend Application Logic
   Connects all 6 pages to the Python Flask REST API, Scikit-learn ML model,
   Min-Heap Priority Queue, and SQLite database.
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // Application State
  // ------------------------------------------------------------------------
  const state = {
    admin: null,
    currentPage: "dashboard",
    soundEnabled: true,
    symptomsCatalog: [],
    selectedRegSymptoms: new Set(),
    queueView: "waiting", // waiting | active | all | history
    queuePriority: "All",
    queueStatus: "All",
    queueSearch: "",
    selectedPatientId: null,
    lastRegisteredPatientId: null,
    topCriticalPatientId: null,
    allPatientsCache: [],
    charts: {
      priorityDist: null,
      statusByPriority: null,
      mlProbs: null,
      featureImportance: null,
    },
  };

  const PAGE_META = {
    dashboard: {
      title: "Emergency Triage Dashboard",
      subtitle: "Real-time simulated severity analytics & priority queue overview",
    },
    register: {
      title: "Register New Patient",
      subtitle: "Enter simulated health parameters for automated ML severity classification",
    },
    queue: {
      title: "Patient Priority Queue",
      subtitle: "Min-Heap priority ordering (Critical → Low) with FIFO arrival-time tie-breaking",
    },
    details: {
      title: "Patient Clinical Details",
      subtitle: "Complete simulated vitals, ML classification reasoning, and status updates",
    },
    ml: {
      title: "Machine Learning Prediction & Model Insights",
      subtitle: "Scikit-learn Random Forest simulator, feature importances & synthetic evaluation metrics",
    },
  };

  const DEMO_PRESETS = {
    critical: {
      name: "Devika Rao",
      age: 67,
      gender: "Female",
      symptoms: ["Chest Pain", "Severe Shortness of Breath"],
      temperature: 37.3,
      heart_rate: 146,
      spo2: 83.0,
      systolic_bp: 80,
      diastolic_bp: 50,
      respiratory_rate: 33,
    },
    high: {
      name: "Siddharth Verma",
      age: 46,
      gender: "Male",
      symptoms: ["Persistent High Fever", "Severe Abdominal Pain"],
      temperature: 39.5,
      heart_rate: 120,
      spo2: 92.0,
      systolic_bp: 168,
      diastolic_bp: 102,
      respiratory_rate: 25,
    },
    moderate: {
      name: "Neha Gupta",
      age: 34,
      gender: "Female",
      symptoms: ["Moderate Fever", "Dizziness / Weakness"],
      temperature: 38.3,
      heart_rate: 101,
      spo2: 95.5,
      systolic_bp: 136,
      diastolic_bp: 86,
      respiratory_rate: 20,
    },
    low: {
      name: "Karan Mehta",
      age: 25,
      gender: "Male",
      symptoms: ["Mild Cough / Cold", "Mild Headache"],
      temperature: 36.8,
      heart_rate: 76,
      spo2: 99.0,
      systolic_bp: 118,
      diastolic_bp: 76,
      respiratory_rate: 15,
    },
  };

  // ------------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function statusClass(status) {
    if (status === "Waiting") return "status-Waiting";
    if (status === "Under Treatment") return "status-UnderTreatment";
    return "status-Attended";
  }

  async function api(url, options = {}) {
    const config = {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };
    const res = await fetch(url, config);
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && !url.includes("/api/auth/")) {
      showLoginView();
      showToast("Session expired. Please sign in again.", "error");
      throw new Error(data.error || "Unauthorized");
    }
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function showToast(message, type = "info") {
    const container = $("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(20px)";
      toast.style.transition = "all 0.25s ease";
      setTimeout(() => toast.remove(), 260);
    }, 4200);
  }

  function playCriticalAlertSound() {
    if (!state.soundEnabled) return;
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      [0, 0.22].forEach((offset) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, ctx.currentTime + offset);
        gain.gain.setValueAtTime(0.08, ctx.currentTime + offset);
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + offset + 0.16);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(ctx.currentTime + offset);
        osc.stop(ctx.currentTime + offset + 0.17);
      });
    } catch (_) {
      // Ignore browser autoplay restrictions gracefully
    }
  }

  function getVitalSeverityClass(type, value, extra) {
    if (type === "spo2") {
      if (value < 90) return "abnormal";
      if (value < 94) return "elevated";
      return "normal";
    }
    if (type === "hr") {
      if (value >= 130 || value <= 48) return "abnormal";
      if (value > 105 || value < 55) return "elevated";
      return "normal";
    }
    if (type === "temp") {
      if (value >= 40.0 || value <= 35.2) return "abnormal";
      if (value >= 38.0) return "elevated";
      return "normal";
    }
    if (type === "bp") {
      const sys = value;
      const dia = extra;
      if (sys < 90 || dia < 60 || sys >= 180 || dia >= 110) return "abnormal";
      if (sys >= 145 || dia >= 95) return "elevated";
      return "normal";
    }
    if (type === "rr") {
      if (value >= 28 || value <= 9) return "abnormal";
      if (value >= 22) return "elevated";
      return "normal";
    }
    return "normal";
  }

  function renderProbBars(container, probs) {
    const order = ["Critical", "High", "Moderate", "Low"];
    container.innerHTML = order
      .map((cls) => {
        const val = Number(probs?.[cls] ?? 0).toFixed(1);
        return `
          <div class="prob-row">
            <div class="prob-row-head">
              <span>${cls}</span>
              <span>${val}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill fill-${cls}" style="width: ${Math.min(100, Number(val))}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // ------------------------------------------------------------------------
  // Smooth Motion Engine (itmonks-style Staggered Reveals, Counters, Stepper)
  // ------------------------------------------------------------------------
  let revealObserver = null;
  let stepperTimer = null;

  function initScrollRevealObserver() {
    if (typeof IntersectionObserver === "undefined") return;
    revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
    );
  }

  function triggerStaggeredReveals(rootEl) {
    if (!rootEl) return;
    const targets = rootEl.querySelectorAll(
      ".bento-card, .kpi-card, .card, .vital-card, .login-hero-col, .login-form-col"
    );
    targets.forEach((el, idx) => {
      el.classList.add("reveal-up");
      el.classList.remove("is-visible");
      el.style.setProperty("--reveal-delay", `${Math.min(idx, 8) * 60}ms`);
    });

    requestAnimationFrame(() => {
      targets.forEach((el) => {
        const rect = el.getBoundingClientRect();
        if (rect.top < window.innerHeight * 0.96 || !revealObserver) {
          el.classList.add("is-visible");
        } else {
          revealObserver.observe(el);
        }
      });
    });
  }

  function renderRadialGauge(percentVal = 99.4) {
    const group = $("gauge-ticks");
    if (!group) return;
    const pct = Math.max(0, Math.min(100, Number(percentVal) || 0));
    const totalTicks = 40;
    const cx = 110;
    const cy = 108;
    const rOuter = 86;
    const rInner = 74;
    const startAngle = -200;
    const endAngle = 20;
    const activeIdx = Math.round((pct / 100) * (totalTicks - 1));

    let svg = "";
    for (let i = 0; i < totalTicks; i++) {
      const t = i / (totalTicks - 1);
      const deg = startAngle + t * (endAngle - startAngle);
      const rad = (deg * Math.PI) / 180;
      const isNeedle = i === activeIdx;
      const r1 = isNeedle ? rInner - 5 : rInner;
      const r2 = isNeedle ? rOuter + 4 : rOuter;
      const x1 = (cx + Math.cos(rad) * r1).toFixed(1);
      const y1 = (cy + Math.sin(rad) * r1).toFixed(1);
      const x2 = (cx + Math.cos(rad) * r2).toFixed(1);
      const y2 = (cy + Math.sin(rad) * r2).toFixed(1);
      const stroke = isNeedle ? "#1e2024" : i <= activeIdx ? "rgba(30,32,36,0.58)" : "rgba(30,32,36,0.18)";
      const width = isNeedle ? "2.4" : "1.1";
      svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" />`;
    }
    group.innerHTML = svg;
    const labelEl = $("dash-ml-acc");
    if (labelEl) labelEl.textContent = `${pct.toFixed(1)}%`;
  }

  function animateCounter(el, targetVal) {
    if (!el) return;
    const end = Number(targetVal) || 0;
    const start = Number(el.dataset.lastVal ?? 0);
    el.dataset.lastVal = String(end);
    if (start === end || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      el.textContent = end;
      return;
    }
    const duration = 460;
    const startTime = performance.now();
    function tick(now) {
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      el.textContent = Math.round(start + (end - start) * eased);
      if (progress < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function updateTelemetryTicker(summary) {
    const html = `
      <span>STATUS: <strong class="cobalt-tag">(LEAD OP)</strong></span>
      <span class="ticker-sep">//</span>
      <span>REGISTERED: ${summary.total_patients}</span>
      <span class="ticker-sep">//</span>
      <span>CRITICAL: ${summary.critical}</span>
      <span class="ticker-sep">//</span>
      <span>WAITING QUEUE: ${summary.waiting}</span>
      <span class="ticker-sep">//</span>
      <span>UNDER TREATMENT: ${summary.under_treatment}</span>
      <span class="ticker-sep">//</span>
      <span>ATTENDED: ${summary.attended}</span>
      <span class="ticker-sep">//</span>
      <span>ML: SCIKIT-LEARN RANDOM FOREST</span>
      <span class="ticker-sep">//</span>
      <span>MIN-HEAP PRIORITY + FIFO TIE-BREAK</span>
      <span class="ticker-sep">//</span>
    `;
    const g1 = $("telemetry-ticker-g1");
    const g2 = $("telemetry-ticker-g2");
    if (g1) g1.innerHTML = html;
    if (g2) g2.innerHTML = html;
  }

  function initLoginStepperAndParallax() {
    const stepper = $("login-process-stepper");
    if (stepper) {
      const steps = Array.from(stepper.querySelectorAll(".tech-step"));
      const setActive = (index) => {
        steps.forEach((btn, i) => {
          const active = i === index;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
      };
      steps.forEach((btn, i) => {
        btn.addEventListener("click", () => {
          setActive(i);
          if (stepperTimer) clearInterval(stepperTimer);
        });
      });
      let current = 0;
      stepperTimer = setInterval(() => {
        if ($("login-view").classList.contains("hidden")) return;
        current = (current + 1) % steps.length;
        setActive(current);
      }, 4800);
    }

    // Subtle damped mouse parallax on the glowing silhouette stages
    document.querySelectorAll(".silhouette-stage").forEach((stage) => {
      const img = stage.querySelector(".aura-silhouette-img");
      if (!img || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      stage.addEventListener("mousemove", (e) => {
        const rect = stage.getBoundingClientRect();
        const dx = ((e.clientX - rect.left) / rect.width - 0.5) * 10;
        const dy = ((e.clientY - rect.top) / rect.height - 0.5) * 10;
        img.style.animation = "none";
        img.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
      });
      stage.addEventListener("mouseleave", () => {
        img.style.transform = "";
        img.style.animation = "";
      });
    });
  }

  function initStickyNavScroll() {
    const navBar = document.querySelector(".top-nav-bar");
    if (!navBar) return;
    const onScroll = () => {
      navBar.classList.toggle("is-scrolled", window.scrollY > 18);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ------------------------------------------------------------------------
  // Authentication & View Switching
  // ------------------------------------------------------------------------
  function showLoginView() {
    state.admin = null;
    $("login-view").classList.remove("hidden");
    $("app-shell").classList.add("hidden");
    triggerStaggeredReveals($("login-view"));
  }

  function showAppShell(admin) {
    state.admin = admin;
    $("login-view").classList.add("hidden");
    $("app-shell").classList.remove("hidden");

    const name = admin.full_name || admin.username || "Administrator";
    $("admin-name").textContent = name;
    $("admin-role").textContent = admin.role || "Hospital Administrator";
    const initials = name
      .replace(/^Dr\\.\\s*/i, "")
      .split(/\\s+/)
      .slice(0, 2)
      .map((w) => w[0]?.toUpperCase() || "")
      .join("");
    $("admin-avatar").textContent = initials || "AD";
  }

  async function checkSession() {
    try {
      const res = await api("/api/auth/me");
      if (res.authenticated && res.admin) {
        showAppShell(res.admin);
        await bootstrapAppData();
        navigateTo("dashboard");
      } else {
        showLoginView();
      }
    } catch (_) {
      showLoginView();
    }
  }

  async function bootstrapAppData() {
    await Promise.all([loadSymptomsCatalog(), refreshDashboard(), refreshNextPatientId(), refreshDashboardGauge()]);
  }

  async function refreshDashboardGauge() {
    try {
      const data = await api("/api/ml/metrics");
      renderRadialGauge(data.metrics?.accuracy ?? 99.4);
    } catch (_) {
      renderRadialGauge(99.4);
    }
  }

  function navigateTo(pageName, options = {}) {
    if (!PAGE_META[pageName]) return;
    state.currentPage = pageName;

    document.querySelectorAll(".page-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `page-${pageName}`);
    });
    document.querySelectorAll(".top-nav .nav-item[data-page]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageName);
    });

    $("topbar-title").textContent = PAGE_META[pageName].title;
    $("topbar-subtitle").textContent = PAGE_META[pageName].subtitle;
    const subHeader = $("subpage-header");
    if (subHeader) subHeader.classList.toggle("hidden", pageName === "dashboard");
    triggerStaggeredReveals($(`page-${pageName}`));

    if (pageName === "dashboard") {
      refreshDashboard();
    } else if (pageName === "register") {
      refreshNextPatientId();
    } else if (pageName === "queue") {
      refreshPriorityQueue();
    } else if (pageName === "details") {
      openPatientDetails(options.patientId || state.selectedPatientId);
    } else if (pageName === "ml") {
      loadMlInsights();
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 2: DASHBOARD
  // ------------------------------------------------------------------------
  async function refreshDashboard() {
    try {
      const data = await api("/api/dashboard");
      const s = data.summary;

      animateCounter($("kpi-total"), s.total_patients);
      animateCounter($("kpi-critical"), s.critical);
      animateCounter($("kpi-high"), s.high);
      animateCounter($("kpi-moderate"), s.moderate);
      animateCounter($("kpi-low"), s.low);
      animateCounter($("kpi-waiting"), s.waiting);
      $("kpi-under-treatment-note").textContent = `${s.under_treatment} in care`;
      animateCounter($("kpi-attended"), s.attended);
      $("nav-waiting-badge").textContent = s.waiting;
      updateTelemetryTicker(s);

      // Update serene Bento Hero dynamic copy, callout pins & cards
      const activeTotal = (s.waiting || 0) + (s.under_treatment || 0);
      const heroHeadline = $("dash-hero-headline");
      if (heroHeadline) {
        heroHeadline.innerHTML =
          s.critical > 0
            ? `${s.critical} critical case${s.critical > 1 ? "s" : ""}<br />need attention.`
            : `Triage queue is<br />balanced.`;
      }
      const pinCrit = $("pin-critical-stat");
      if (pinCrit) pinCrit.textContent = `${s.critical} critical`;
      const pinWait = $("pin-waiting-stat");
      if (pinWait) pinWait.textContent = `${s.waiting} waiting`;
      animateCounter($("bento-active-stat"), activeTotal);
      const checkNote = $("checklist-waiting-note");
      if (checkNote) checkNote.textContent = s.waiting > 0 ? `${s.waiting} waiting in priority queue` : "All waiting patients attended";

      renderBentoNextUp(data.top_waiting || []);
      renderCriticalAlertBanner(data.critical_alerts || []);
      renderDashboardCharts(data.priority_distribution, data.status_by_priority);
      renderDashboardWaitingPreview(data.top_waiting || []);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderBentoNextUp(waitingList) {
    const container = $("bento-next-list");
    if (!container) return;
    const topItems = waitingList.slice(0, 3);
    if (!topItems.length) {
      container.innerHTML = `<div class="next-item-empty">No waiting patients in queue.</div>`;
      return;
    }
    const dotColor = { Critical: "#c53030", High: "#c05621", Moderate: "#b7860b", Low: "#276749" };
    container.innerHTML = topItems
      .map(
        (p) => `
        <div class="next-item" data-pid="${escapeHtml(p.patient_id)}">
          <div>
            <div class="next-item-meta">
              <span style="width:7px;height:7px;border-radius:50%;background:${dotColor[p.predicted_priority] || "#1e2024"};display:inline-block;"></span>
              <span>#${p.queue_position} &bull; ${escapeHtml(p.predicted_priority)}</span>
            </div>
            <div class="next-item-name">${escapeHtml(p.name)}</div>
            <div class="next-item-sub">SpO2 ${p.spo2}% · HR ${p.heart_rate} · ${escapeHtml(p.patient_id)}</div>
          </div>
          <span style="font-size:0.85rem;color:var(--ink-muted);">&rarr;</span>
        </div>
      `
      )
      .join("");

    container.querySelectorAll(".next-item").forEach((item) => {
      item.addEventListener("click", () => {
        navigateTo("details", { patientId: item.dataset.pid });
      });
    });
  }

  function renderCriticalAlertBanner(criticalAlerts) {
    const banner = $("critical-alert-banner");
    const waitingCritical = criticalAlerts.filter((p) => p.status === "Waiting");
    const activeCritical = waitingCritical.length > 0 ? waitingCritical : criticalAlerts;

    if (!activeCritical.length) {
      banner.classList.add("hidden");
      state.topCriticalPatientId = null;
      return;
    }

    const top = activeCritical[0];
    state.topCriticalPatientId = top.patient_id;
    $("critical-alert-count").textContent = activeCritical.length;
    $("critical-alert-summary").textContent =
      `Top Urgent: ${top.name} (${top.patient_id}) — SpO2 ${top.spo2}%, HR ${top.heart_rate} bpm, BP ${top.blood_pressure} mmHg [${top.status}]`;
    banner.classList.remove("hidden");
  }

  function renderDashboardCharts(priorityDist, statusByPriority) {
    if (typeof Chart === "undefined") return;

    const labels = ["Critical", "High", "Moderate", "Low"];
    const colors = ["#c53030", "#c05621", "#d4a017", "#276749"];
    const counts = labels.map((l) => priorityDist?.[l] || 0);
    const uiFont = { family: "'Plus Jakarta Sans', system-ui, sans-serif", size: 11 };

    // Chart 1: Soft pastel doughnut inside Sage Bento card
    const ctx1 = $("chart-priority-dist").getContext("2d");
    if (state.charts.priorityDist) state.charts.priorityDist.destroy();
    state.charts.priorityDist = new Chart(ctx1, {
      type: "doughnut",
      data: {
        labels,
        datasets: [
          {
            data: counts,
            backgroundColor: colors,
            borderColor: "#d9e8dc",
            borderWidth: 2,
            hoverOffset: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: {
            position: "right",
            labels: { padding: 8, usePointStyle: true, boxWidth: 7, color: "#1e2024", font: uiFont },
          },
        },
      },
    });

    // Chart 2: Soft rounded bars inside Warm Golden Amber Bento card
    const ctx2 = $("chart-status-priority").getContext("2d");
    if (state.charts.statusByPriority) state.charts.statusByPriority.destroy();
    state.charts.statusByPriority = new Chart(ctx2, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Waiting",
            data: labels.map((l) => statusByPriority?.[l]?.Waiting || 0),
            backgroundColor: "#544180",
            borderRadius: 6,
          },
          {
            label: "Under Treatment",
            data: labels.map((l) => statusByPriority?.[l]?.["Under Treatment"] || 0),
            backgroundColor: "#b7791f",
            borderRadius: 6,
          },
          {
            label: "Attended",
            data: labels.map((l) => statusByPriority?.[l]?.Attended || 0),
            backgroundColor: "#276749",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true, grid: { display: false }, ticks: { color: "#1e2024", font: uiFont } },
          y: { stacked: true, beginAtZero: true, grid: { color: "rgba(30,32,36,0.08)" }, ticks: { precision: 0, color: "#4a4e57", font: uiFont } },
        },
        plugins: {
          legend: {
            position: "top",
            align: "end",
            labels: { padding: 10, usePointStyle: true, boxWidth: 7, color: "#1e2024", font: uiFont },
          },
        },
      },
    });
  }

  function renderDashboardWaitingPreview(waitingList) {
    const tbody = $("dash-waiting-tbody");
    if (!waitingList.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No patients currently waiting in the Priority Queue.</td></tr>`;
      return;
    }

    tbody.innerHTML = waitingList
      .map((p) => {
        const rankClass = p.queue_position === 1 ? "rank-1" : "";
        const rowClass = p.predicted_priority === "Critical" ? "clickable-row row-critical" : "clickable-row";
        return `
          <tr class="${rowClass}" data-patient-id="${escapeHtml(p.patient_id)}">
            <td><span class="queue-rank-badge ${rankClass}">#${p.queue_position}</span></td>
            <td>
              <strong>${escapeHtml(p.name)}</strong>${p.is_demo ? '<span class="demo-chip">DEMO</span>' : ""}
              <div style="font-size:0.76rem;color:var(--text-muted)">${escapeHtml(p.patient_id)} &bull; ${p.age} yrs, ${escapeHtml(p.gender)}</div>
            </td>
            <td>
              <div class="vitals-mini-grid">
                <span class="vital-pill ${getVitalSeverityClass("spo2", p.spo2)}">SpO2 ${p.spo2}%</span>
                <span class="vital-pill ${getVitalSeverityClass("hr", p.heart_rate)}">HR ${p.heart_rate}</span>
                <span class="vital-pill ${getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp)}">BP ${escapeHtml(p.blood_pressure)}</span>
                <span class="vital-pill ${getVitalSeverityClass("temp", p.temperature)}">${p.temperature}°C</span>
              </div>
            </td>
            <td style="max-width:210px;">${escapeHtml(p.symptoms)}</td>
            <td>
              <span class="priority-badge priority-${escapeHtml(p.predicted_priority)}">${escapeHtml(p.predicted_priority)}</span>
              <div style="font-size:0.72rem;color:var(--text-muted);margin-top:3px;">${p.confidence}% conf.</div>
            </td>
            <td style="white-space:nowrap;font-size:0.8rem;">${escapeHtml(p.arrival_time)}</td>
            <td>
              <button type="button" class="btn btn-outline btn-sm open-detail-trigger" data-pid="${escapeHtml(p.patient_id)}">Inspect</button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr.clickable-row").forEach((row) => {
      row.addEventListener("click", () => {
        navigateTo("details", { patientId: row.dataset.patientId });
      });
    });
  }

  // ------------------------------------------------------------------------
  // PAGE 3: REGISTER NEW PATIENT
  // ------------------------------------------------------------------------
  async function loadSymptomsCatalog() {
    try {
      const data = await api("/api/symptoms");
      state.symptomsCatalog = data.symptoms || [];
      renderSymptomChips();
      renderMlQuickChips();
    } catch (_) {
      // Fallback empty
    }
  }

  function renderSymptomChips() {
    const container = $("reg-symptom-chips");
    container.innerHTML = state.symptomsCatalog
      .map((sym) => {
        const selected = state.selectedRegSymptoms.has(sym.name) ? "selected" : "";
        return `
          <button type="button" class="symptom-chip tier-${escapeHtml(sym.tier)} ${selected}" data-symptom="${escapeHtml(sym.name)}">
            ${escapeHtml(sym.name)}
          </button>
        `;
      })
      .join("");

    container.querySelectorAll(".symptom-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const name = chip.dataset.symptom;
        if (state.selectedRegSymptoms.has(name)) {
          state.selectedRegSymptoms.delete(name);
          chip.classList.remove("selected");
        } else {
          state.selectedRegSymptoms.add(name);
          chip.classList.add("selected");
        }
      });
    });
  }

  async function refreshNextPatientId() {
    try {
      const data = await api("/api/patients/next-id");
      $("reg-patient-id").value = data.patient_id;
      $("reg-patient-id-display").textContent = data.patient_id;
    } catch (_) {}
  }

  function applyRegistrationPreset(presetKey) {
    const p = DEMO_PRESETS[presetKey];
    if (!p) return;
    $("reg-name").value = p.name;
    $("reg-age").value = p.age;
    $("reg-gender").value = p.gender;
    $("reg-temp").value = p.temperature;
    $("reg-hr").value = p.heart_rate;
    $("reg-spo2").value = p.spo2;
    $("reg-sys-bp").value = p.systolic_bp;
    $("reg-dia-bp").value = p.diastolic_bp;
    $("reg-rr").value = p.respiratory_rate;
    $("reg-custom-symptoms").value = "";
    state.selectedRegSymptoms = new Set(p.symptoms);
    renderSymptomChips();
    $("register-error").classList.add("hidden");
  }

  function resetRegistrationForm() {
    $("register-patient-form").reset();
    state.selectedRegSymptoms.clear();
    renderSymptomChips();
    $("register-error").classList.add("hidden");
    refreshNextPatientId();
  }

  async function handleRegisterSubmit(e) {
    e.preventDefault();
    const errBox = $("register-error");
    errBox.classList.add("hidden");

    const symptomsArr = Array.from(state.selectedRegSymptoms);
    const customSym = $("reg-custom-symptoms").value.trim();
    if (customSym) symptomsArr.push(customSym);
    const symptomsStr = symptomsArr.join(", ");

    const payload = {
      name: $("reg-name").value.trim(),
      age: $("reg-age").value,
      gender: $("reg-gender").value,
      symptoms: symptomsStr,
      temperature: $("reg-temp").value,
      heart_rate: $("reg-hr").value,
      spo2: $("reg-spo2").value,
      systolic_bp: $("reg-sys-bp").value,
      diastolic_bp: $("reg-dia-bp").value,
      respiratory_rate: $("reg-rr").value,
    };

    const submitBtn = $("register-submit-btn");
    submitBtn.disabled = true;
    submitBtn.textContent = "Running ML Classification...";

    try {
      const res = await api("/api/patients", {
        method: "POST",
        body: JSON.stringify(payload),
      });

      const pred = res.prediction;
      const patient = res.patient;
      state.lastRegisteredPatientId = patient.patient_id;

      // Update Prediction Result Side Card
      $("reg-result-placeholder").classList.add("hidden");
      $("reg-result-output").classList.remove("hidden");

      const banner = $("reg-result-banner");
      banner.className = `severity-banner banner-${pred.predicted_priority}`;
      $("reg-result-priority").textContent = pred.predicted_priority;
      $("reg-result-confidence").textContent = `${pred.confidence}% Model Confidence`;
      $("reg-res-pid").textContent = patient.patient_id;
      $("reg-res-rank").textContent = `#${res.queue_position} of ${res.waiting_total} waiting`;
      $("reg-res-reason").textContent = pred.reason;
      renderProbBars($("reg-res-probs"), pred.probabilities);

      // Update next auto-generated ID and dashboard counters
      $("reg-patient-id").value = res.next_patient_id;
      $("reg-patient-id-display").textContent = res.next_patient_id;
      await refreshDashboard();

      if (pred.predicted_priority === "Critical") {
        playCriticalAlertSound();
        showToast(
          `CRITICAL EMERGENCY: ${patient.name} (${patient.patient_id}) placed at Queue #${res.queue_position}!`,
          "critical"
        );
      } else {
        showToast(
          `${patient.name} classified as ${pred.predicted_priority} (Queue #${res.queue_position}).`,
          "success"
        );
      }
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Submit Patient & Predict Severity";
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 4: PATIENT PRIORITY QUEUE
  // ------------------------------------------------------------------------
  async function refreshPriorityQueue() {
    const params = new URLSearchParams({
      view: state.queueView,
      priority: state.queuePriority,
      status: state.queueStatus,
      search: state.queueSearch,
    });

    try {
      const data = await api(`/api/patients?${params.toString()}`);
      const list = data.patients || [];
      $("nav-waiting-badge").textContent = data.waiting_count ?? 0;
      $("queue-count-label").textContent = `Showing ${list.length} patient(s) in Priority Queue order`;

      const tbody = $("queue-tbody");
      if (!list.length) {
        tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No patients match the selected queue view and filters.</td></tr>`;
        return;
      }

      tbody.innerHTML = list
        .map((p) => {
          const isCritActive = p.predicted_priority === "Critical" && p.status !== "Attended";
          const rowClass = isCritActive ? "clickable-row row-critical" : "clickable-row";
          const rankNum = state.queueView === "waiting" ? p.waiting_position : p.queue_position;
          const rankClass = rankNum === 1 && p.status === "Waiting" ? "rank-1" : "";
          return `
            <tr class="${rowClass}" data-patient-id="${escapeHtml(p.patient_id)}">
              <td><span class="queue-rank-badge ${rankClass}">#${rankNum}</span></td>
              <td style="white-space:nowrap;"><strong>${escapeHtml(p.patient_id)}</strong></td>
              <td>
                <strong>${escapeHtml(p.name)}</strong>${p.is_demo ? '<span class="demo-chip">DEMO</span>' : ""}
                <div style="font-size:0.76rem;color:var(--text-muted)">${p.age} yrs &bull; ${escapeHtml(p.gender)}</div>
              </td>
              <td style="max-width:210px;">${escapeHtml(p.symptoms)}</td>
              <td>
                <div class="vitals-mini-grid">
                  <span class="vital-pill ${getVitalSeverityClass("temp", p.temperature)}">T: ${p.temperature}°C</span>
                  <span class="vital-pill ${getVitalSeverityClass("hr", p.heart_rate)}">HR: ${p.heart_rate}</span>
                  <span class="vital-pill ${getVitalSeverityClass("spo2", p.spo2)}">SpO2: ${p.spo2}%</span>
                  <span class="vital-pill ${getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp)}">BP: ${escapeHtml(p.blood_pressure)}</span>
                  <span class="vital-pill ${getVitalSeverityClass("rr", p.respiratory_rate)}">RR: ${p.respiratory_rate}</span>
                </div>
              </td>
              <td>
                <span class="priority-badge priority-${escapeHtml(p.predicted_priority)}">${escapeHtml(p.predicted_priority)}</span>
                <div style="font-size:0.72rem;color:var(--text-muted);margin-top:3px;">${p.confidence}% conf.</div>
              </td>
              <td style="white-space:nowrap;font-size:0.8rem;">${escapeHtml(p.arrival_time)}</td>
              <td><span class="status-badge ${statusClass(p.status)}">${escapeHtml(p.status)}</span></td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("tr.clickable-row").forEach((row) => {
        row.addEventListener("click", () => {
          navigateTo("details", { patientId: row.dataset.patientId });
        });
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleAttendNextPatient() {
    try {
      const res = await api("/api/queue/attend-next", { method: "POST" });
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") {
        await refreshPriorityQueue();
      }
      navigateTo("details", { patientId: res.patient.patient_id });
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 5: PATIENT DETAILS
  // ------------------------------------------------------------------------
  async function openPatientDetails(targetPatientId = null) {
    try {
      const allData = await api("/api/patients?view=all");
      const allPatients = allData.patients || [];
      state.allPatientsCache = allPatients;

      const select = $("details-patient-select");
      if (!allPatients.length) {
        select.innerHTML = `<option value="">No patients</option>`;
        $("details-empty").classList.remove("hidden");
        $("details-content").classList.add("hidden");
        $("details-delete-btn").classList.add("hidden");
        return;
      }

      $("details-empty").classList.add("hidden");
      $("details-content").classList.remove("hidden");
      $("details-delete-btn").classList.remove("hidden");

      select.innerHTML = allPatients
        .map(
          (p) =>
            `<option value="${escapeHtml(p.patient_id)}">${escapeHtml(p.patient_id)} — ${escapeHtml(p.name)} (${escapeHtml(p.predicted_priority)} · ${escapeHtml(p.status)})</option>`
        )
        .join("");

      const chosenId =
        targetPatientId && allPatients.some((p) => p.patient_id === targetPatientId)
          ? targetPatientId
          : allPatients[0].patient_id;

      state.selectedPatientId = chosenId;
      select.value = chosenId;

      const detailRes = await api(`/api/patients/${encodeURIComponent(chosenId)}`);
      renderPatientDetailView(detailRes.patient);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderPatientDetailView(p) {
    $("det-name").textContent = p.name;
    $("det-id").textContent = p.patient_id;
    $("det-age-gender").textContent = `${p.age} years / ${p.gender}`;
    $("det-arrival").textContent = p.arrival_time;
    $("det-queue-pos").textContent = p.waiting_position ? `#${p.waiting_position} in Waiting Queue` : `Not waiting (${p.status})`;
    $("det-confidence").textContent = `${p.confidence}%`;

    const prioBadge = $("det-priority-badge");
    prioBadge.className = `priority-badge priority-${p.predicted_priority}`;
    prioBadge.textContent = p.predicted_priority;

    const stBadge = $("det-status-badge");
    stBadge.className = `status-badge ${statusClass(p.status)}`;
    stBadge.textContent = p.status;

    // Highlight active status update button
    document.querySelectorAll(".status-action-btn").forEach((btn) => {
      btn.classList.toggle("active-status", btn.dataset.status === p.status);
    });

    // Vitals cards
    const vitals = [
      {
        title: "Oxygen Saturation (SpO2)",
        val: `${p.spo2}%`,
        ref: "Normal: 95% – 100%",
        level: getVitalSeverityClass("spo2", p.spo2),
      },
      {
        title: "Heart Rate",
        val: `${p.heart_rate} bpm`,
        ref: "Normal: 60 – 100 bpm",
        level: getVitalSeverityClass("hr", p.heart_rate),
      },
      {
        title: "Blood Pressure",
        val: `${p.blood_pressure} mmHg`,
        ref: "Normal: 90/60 – 120/80 mmHg",
        level: getVitalSeverityClass("bp", p.systolic_bp, p.diastolic_bp),
      },
      {
        title: "Body Temperature",
        val: `${p.temperature} °C`,
        ref: "Normal: 36.1 – 37.2 °C",
        level: getVitalSeverityClass("temp", p.temperature),
      },
      {
        title: "Respiratory Rate",
        val: `${p.respiratory_rate} /min`,
        ref: "Normal: 12 – 20 breaths/min",
        level: getVitalSeverityClass("rr", p.respiratory_rate),
      },
    ];

    const stateMap = {
      abnormal: { cls: "state-critical", pill: "state-pill-critical", text: "Critical Range" },
      elevated: { cls: "state-elevated", pill: "state-pill-elevated", text: "Abnormal / Elevated" },
      normal: { cls: "state-normal", pill: "state-pill-normal", text: "Normal Range" },
    };

    $("det-vitals-grid").innerHTML = vitals
      .map((v) => {
        const meta = stateMap[v.level] || stateMap.normal;
        return `
          <div class="vital-card ${meta.cls}">
            <div class="vital-card-title">${v.title}</div>
            <div class="vital-card-val">${escapeHtml(v.val)}</div>
            <div class="vital-card-ref">${v.ref}</div>
            <span class="vital-state-pill ${meta.pill}">${meta.text}</span>
          </div>
        `;
      })
      .join("");

    // Symptoms tags
    const symList = (p.symptoms || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    $("det-symptoms-list").innerHTML = symList
      .map((s) => `<span class="symptom-tag">${escapeHtml(s)}</span>`)
      .join("");

    // Reason & probabilities
    $("det-reason").textContent = p.classification_reason;
    renderProbBars($("det-probs"), p.probabilities);

    // Audit History timeline
    const history = p.history || [];
    $("det-history-timeline").innerHTML = history.length
      ? history
          .map(
            (h) => `
            <div class="history-item">
              <div class="history-item-head">
                <span>${h.previous_status ? `${escapeHtml(h.previous_status)} → ` : "Registered → "}${escapeHtml(h.new_status)}</span>
                <span class="history-time">${escapeHtml(h.changed_at)}</span>
              </div>
              <div class="history-note">${escapeHtml(h.note || "")}</div>
              <div class="history-actor">Recorded by: ${escapeHtml(h.changed_by)}</div>
            </div>
          `
          )
          .join("")
      : `<div style="color:var(--text-muted);font-size:0.85rem;">No history events recorded.</div>`;
  }

  async function handleUpdatePatientStatus(newStatus) {
    if (!state.selectedPatientId) return;
    const note = $("det-status-note").value.trim();
    try {
      const res = await api(`/api/patients/${encodeURIComponent(state.selectedPatientId)}/status`, {
        method: "PATCH",
        body: JSON.stringify({ status: newStatus, note }),
      });
      $("det-status-note").value = "";
      renderPatientDetailView(res.patient);
      await refreshDashboard();
      showToast(res.message, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleDeleteCurrentPatient() {
    if (!state.selectedPatientId) return;
    const confirmed = window.confirm(
      `Permanently remove patient ${state.selectedPatientId} from the database?`
    );
    if (!confirmed) return;
    try {
      const res = await api(`/api/patients/${encodeURIComponent(state.selectedPatientId)}`, {
        method: "DELETE",
      });
      showToast(res.message, "success");
      state.selectedPatientId = null;
      await refreshDashboard();
      navigateTo("queue");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // PAGE 6: MACHINE LEARNING PREDICTION & MODEL INSIGHTS
  // ------------------------------------------------------------------------
  function renderMlQuickChips() {
    const quick = [
      "Chest Pain",
      "Severe Shortness of Breath",
      "Persistent High Fever",
      "Head Injury / Trauma",
      "Moderate Fever",
      "Mild Cough / Cold",
    ];
    $("ml-symptom-quick-chips").innerHTML = quick
      .map((s) => `<button type="button" class="mini-chip" data-ml-sym="${escapeHtml(s)}">+ ${escapeHtml(s)}</button>`)
      .join("");

    $("ml-symptom-quick-chips")
      .querySelectorAll(".mini-chip")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          const input = $("ml-symptoms");
          const current = input.value
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean);
          if (!current.includes(btn.dataset.mlSym)) {
            current.push(btn.dataset.mlSym);
            input.value = current.join(", ");
          }
        });
      });
  }

  function applyMlPreset(key) {
    const p = DEMO_PRESETS[key];
    if (!p) return;
    $("ml-age").value = p.age;
    $("ml-temp").value = p.temperature;
    $("ml-hr").value = p.heart_rate;
    $("ml-spo2").value = p.spo2;
    $("ml-sys-bp").value = p.systolic_bp;
    $("ml-dia-bp").value = p.diastolic_bp;
    $("ml-rr").value = p.respiratory_rate;
    $("ml-symptoms").value = p.symptoms.join(", ");
    runMlSimulatorPrediction();
  }

  async function loadMlInsights() {
    try {
      const data = await api("/api/ml/metrics");
      renderMlMetrics(data.metrics);
      // Run an initial live prediction so Page 6 immediately showcases output!
      await runMlSimulatorPrediction();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function renderMlMetrics(m) {
    $("ml-dataset-size-inline").textContent = m.dataset_size.toLocaleString();
    $("ml-metric-algo").textContent = "Random Forest";
    $("ml-metric-acc").textContent = `${m.accuracy}%`;
    $("ml-metric-cv").textContent = `5-Fold CV: ${m.cv_accuracy_mean}% (±${m.cv_accuracy_std}%)`;
    $("ml-metric-f1").textContent = `${m.macro_f1}%`;
    $("ml-metric-size").textContent = m.dataset_size.toLocaleString();
    $("ml-metric-trained").textContent = `Trained: ${m.trained_at}`;

    // Feature importance horizontal bar chart (sharp monochrome ink)
    if (typeof Chart !== "undefined") {
      const ctx = $("chart-feature-importance").getContext("2d");
      if (state.charts.featureImportance) state.charts.featureImportance.destroy();
      const features = m.feature_importances || [];
      const monoFont = { family: "'IBM Plex Mono', Consolas, monospace", size: 10.5 };
      state.charts.featureImportance = new Chart(ctx, {
        type: "bar",
        data: {
          labels: features.map((f) => f.label),
          datasets: [
            {
              label: "Importance (%)",
              data: features.map((f) => f.importance),
              backgroundColor: "#141517",
              borderRadius: 0,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { beginAtZero: true, grid: { color: "#c9cdd1" }, ticks: { color: "#555a60", font: monoFont }, title: { display: true, text: "IMPORTANCE (%)", color: "#141517", font: monoFont } },
            y: { grid: { display: false }, ticks: { color: "#141517", font: monoFont } },
          },
          plugins: { legend: { display: false } },
        },
      });
    }

    // Confusion Matrix table
    const classes = m.classes || ["Critical", "High", "Moderate", "Low"];
    const cm = m.confusion_matrix || [];
    let cmHtml = `
      <thead>
        <tr>
          <th>Actual \\\\ Predicted</th>
          ${classes.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}
        </tr>
      </thead>
      <tbody>
    `;
    cm.forEach((row, rIdx) => {
      cmHtml += `<tr><th>${escapeHtml(classes[rIdx])}</th>`;
      row.forEach((val, cIdx) => {
        cmHtml += `<td class="${rIdx === cIdx ? "matrix-diag" : ""}">${val}</td>`;
      });
      cmHtml += `</tr>`;
    });
    cmHtml += `</tbody>`;
    $("ml-confusion-table").innerHTML = cmHtml;

    // Per-class report table
    const perClass = m.per_class || {};
    $("ml-class-report-table").innerHTML = `
      <thead>
        <tr>
          <th>Severity Class</th>
          <th>Precision</th>
          <th>Recall</th>
          <th>F1-Score</th>
          <th>Test Support</th>
        </tr>
      </thead>
      <tbody>
        ${classes
          .map((cls) => {
            const c = perClass[cls] || {};
            return `
              <tr>
                <td><span class="priority-badge priority-${cls}">${cls}</span></td>
                <td>${c.precision ?? 0}%</td>
                <td>${c.recall ?? 0}%</td>
                <td><strong>${c.f1_score ?? 0}%</strong></td>
                <td>${c.support ?? 0}</td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    `;
  }

  async function runMlSimulatorPrediction(e) {
    if (e) e.preventDefault();
    const errBox = $("ml-sim-error");
    errBox.classList.add("hidden");

    const payload = {
      age: $("ml-age").value,
      temperature: $("ml-temp").value,
      heart_rate: $("ml-hr").value,
      spo2: $("ml-spo2").value,
      systolic_bp: $("ml-sys-bp").value,
      diastolic_bp: $("ml-dia-bp").value,
      respiratory_rate: $("ml-rr").value,
      symptoms: $("ml-symptoms").value.trim(),
    };

    try {
      const res = await api("/api/ml/predict", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const pred = res.prediction;

      const banner = $("ml-output-banner");
      banner.className = `severity-banner banner-${pred.predicted_priority}`;
      $("ml-output-priority").textContent = pred.predicted_priority;
      $("ml-output-confidence").textContent = `${pred.confidence}% Model Confidence`;
      $("ml-output-reason").textContent = pred.reason;

      if (typeof Chart !== "undefined") {
        const ctx = $("chart-ml-probs").getContext("2d");
        if (state.charts.mlProbs) state.charts.mlProbs.destroy();
        const labels = ["Critical", "High", "Moderate", "Low"];
        const monoFont = { family: "'IBM Plex Mono', Consolas, monospace", size: 10.5 };
        state.charts.mlProbs = new Chart(ctx, {
          type: "bar",
          data: {
            labels,
            datasets: [
              {
                label: "Probability (%)",
                data: labels.map((l) => pred.probabilities[l] || 0),
                backgroundColor: ["#c81e1e", "#c24e0c", "#946c04", "#166534"],
                borderRadius: 0,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
              y: { beginAtZero: true, max: 100, grid: { color: "#c9cdd1" }, ticks: { callback: (v) => `${v}%`, color: "#555a60", font: monoFont } },
              x: { grid: { display: false }, ticks: { color: "#141517", font: monoFont } },
            },
            plugins: { legend: { display: false } },
          },
        });
      }
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  }

  async function handleRetrainModel() {
    const btn = $("ml-retrain-btn");
    btn.disabled = true;
    btn.textContent = "Retraining...";
    try {
      const res = await api("/api/ml/retrain", { method: "POST" });
      renderMlMetrics(res.metrics);
      await runMlSimulatorPrediction();
      showToast("Scikit-learn Random Forest retrained successfully!", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Retrain Model";
    }
  }

  // ------------------------------------------------------------------------
  // Data Management Tools (CSV Export, Seed Demo, Clear Demo Modal)
  // ------------------------------------------------------------------------
  function triggerCsvDownload() {
    window.location.href = "/api/patients/export/csv";
    showToast("Downloading patient records CSV...", "info");
  }

  async function handleSeedDemoData() {
    try {
      const res = await api("/api/patients/seed-demo", { method: "POST" });
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") await refreshPriorityQueue();
      if (state.currentPage === "details") await openPatientDetails();
      if (state.currentPage === "register") await refreshNextPatientId();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function handleClearData(mode) {
    try {
      const res = await api("/api/patients/clear-demo", {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      $("clear-modal").classList.add("hidden");
      showToast(res.message, "success");
      await refreshDashboard();
      if (state.currentPage === "queue") await refreshPriorityQueue();
      if (state.currentPage === "details") await openPatientDetails();
      if (state.currentPage === "register") await refreshNextPatientId();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------------
  // Event Binding
  // ------------------------------------------------------------------------
  function bindEvents() {
    // Login Page
    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const errEl = $("login-error");
      errEl.classList.add("hidden");
      const btn = $("login-submit-btn");
      btn.disabled = true;
      btn.textContent = "Signing In...";
      try {
        const res = await api("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            username: $("login-username").value.trim(),
            password: $("login-password").value,
          }),
        });
        showAppShell(res.admin);
        await bootstrapAppData();
        navigateTo("dashboard");
        showToast(`Welcome back, ${res.admin.full_name}!`, "success");
      } catch (err) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.textContent = "Sign In to Emergency Portal";
      }
    });

    $("toggle-password-btn").addEventListener("click", () => {
      const input = $("login-password");
      const showing = input.type === "password";
      input.type = showing ? "text" : "password";
      $("toggle-password-btn").textContent = showing ? "HIDE" : "SHOW";
    });

    document.querySelectorAll(".cred-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("login-username").value = chip.dataset.user;
        $("login-password").value = chip.dataset.pass;
        $("login-error").classList.add("hidden");
      });
    });

    // Logout
    $("logout-btn").addEventListener("click", async () => {
      try {
        await api("/api/auth/logout", { method: "POST" });
      } catch (_) {}
      showLoginView();
      showToast("Signed out successfully.", "info");
    });

    // Top horizontal navigation
    document.querySelectorAll(".top-nav .nav-item[data-page]").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.page));
    });

    // Topbar actions
    $("topbar-register-btn").addEventListener("click", () => navigateTo("register"));
    $("sound-toggle-btn").addEventListener("click", () => {
      state.soundEnabled = !state.soundEnabled;
      $("sound-toggle-label").textContent = state.soundEnabled ? "ALERTS: ON" : "ALERTS: OFF";
    });

    $("global-search-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        state.queueSearch = e.target.value.trim();
        state.queueView = "all";
        $("queue-search-input").value = state.queueSearch;
        document.querySelectorAll(".queue-tabs .tab-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.view === "all");
        });
        navigateTo("queue");
      }
    });

    // Critical Banner actions
    $("critical-alert-inspect-btn").addEventListener("click", () => {
      if (state.topCriticalPatientId) {
        navigateTo("details", { patientId: state.topCriticalPatientId });
      }
    });
    $("critical-alert-queue-btn").addEventListener("click", () => {
      state.queueView = "active";
      state.queuePriority = "Critical";
      syncQueueFilterUi();
      navigateTo("queue");
    });

    // Dashboard actions
    $("dash-attend-next-btn").addEventListener("click", handleAttendNextPatient);
    $("dash-view-queue-btn").addEventListener("click", () => navigateTo("queue"));
    if ($("dash-hero-register-btn")) {
      $("dash-hero-register-btn").addEventListener("click", () => navigateTo("register"));
    }
    if ($("dash-table-queue-btn")) {
      $("dash-table-queue-btn").addEventListener("click", () => navigateTo("queue"));
    }
    if ($("bento-goto-ml-btn")) {
      $("bento-goto-ml-btn").addEventListener("click", () => navigateTo("ml"));
    }

    // Registration Page
    document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyRegistrationPreset(btn.dataset.preset));
    });
    $("reg-reset-btn").addEventListener("click", resetRegistrationForm);
    $("register-patient-form").addEventListener("submit", handleRegisterSubmit);
    $("reg-view-detail-btn").addEventListener("click", () => {
      if (state.lastRegisteredPatientId) {
        navigateTo("details", { patientId: state.lastRegisteredPatientId });
      }
    });
    $("reg-view-queue-btn").addEventListener("click", () => {
      state.queueView = "waiting";
      syncQueueFilterUi();
      navigateTo("queue");
    });

    // Priority Queue Page
    $("queue-attend-next-btn").addEventListener("click", handleAttendNextPatient);
    $("queue-export-btn").addEventListener("click", triggerCsvDownload);

    document.querySelectorAll(".queue-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.queueView = btn.dataset.view;
        state.queueStatus = "All";
        $("queue-status-filter").value = "All";
        syncQueueFilterUi();
        refreshPriorityQueue();
      });
    });

    document.querySelectorAll("#queue-priority-filters .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.queuePriority = pill.dataset.priority;
        syncQueueFilterUi();
        refreshPriorityQueue();
      });
    });

    $("queue-status-filter").addEventListener("change", (e) => {
      state.queueStatus = e.target.value;
      refreshPriorityQueue();
    });

    let searchTimer = null;
    $("queue-search-input").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.queueSearch = e.target.value.trim();
        refreshPriorityQueue();
      }, 180);
    });

    // Patient Details Page
    $("details-back-btn").addEventListener("click", () => navigateTo("queue"));
    $("details-patient-select").addEventListener("change", (e) => {
      if (e.target.value) openPatientDetails(e.target.value);
    });
    $("details-delete-btn").addEventListener("click", handleDeleteCurrentPatient);
    $("details-goto-register").addEventListener("click", () => navigateTo("register"));
    $("details-load-demo").addEventListener("click", handleSeedDemoData);

    document.querySelectorAll(".status-action-btn").forEach((btn) => {
      btn.addEventListener("click", () => handleUpdatePatientStatus(btn.dataset.status));
    });

    // ML Page
    document.querySelectorAll(".preset-btn[data-ml-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyMlPreset(btn.dataset.mlPreset));
    });
    $("ml-sim-form").addEventListener("submit", runMlSimulatorPrediction);
    $("ml-retrain-btn").addEventListener("click", handleRetrainModel);

    // Sidebar Data & Tools
    $("sidebar-export-csv").addEventListener("click", triggerCsvDownload);
    $("sidebar-seed-demo").addEventListener("click", handleSeedDemoData);
    $("sidebar-clear-demo").addEventListener("click", () => {
      $("clear-modal").classList.remove("hidden");
    });

    // Clear Data Modal
    $("clear-modal-close").addEventListener("click", () => $("clear-modal").classList.add("hidden"));
    $("cancel-clear-btn").addEventListener("click", () => $("clear-modal").classList.add("hidden"));
    $("confirm-clear-demo-btn").addEventListener("click", () => handleClearData("demo"));
    $("confirm-clear-all-btn").addEventListener("click", () => handleClearData("all"));
    $("clear-modal").addEventListener("click", (e) => {
      if (e.target.id === "clear-modal") $("clear-modal").classList.add("hidden");
    });
  }

  function syncQueueFilterUi() {
    document.querySelectorAll(".queue-tabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === state.queueView);
    });
    document.querySelectorAll("#queue-priority-filters .filter-pill").forEach((p) => {
      p.classList.toggle("active", p.dataset.priority === state.queuePriority);
    });
  }

  // ------------------------------------------------------------------------
  // Bootstrap
  // ------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    initScrollRevealObserver();
    initLoginStepperAndParallax();
    initStickyNavScroll();
    bindEvents();
    checkSession();
  });
})();
"""


# ==============================================================================
# 6. FLASK APPLICATION & REST API ROUTES
# ==============================================================================

app = Flask(__name__)
app.secret_key = os.environ.get("TRIAGE_SECRET_KEY", "mediqueue-single-file-secret-2026")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

predictor = TriagePredictor()
init_db()
seed_demo_patients(predictor, force=False)


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "admin" not in session:
            return jsonify({"error": "Authentication required. Please log in."}), 401
        return fn(*args, **kwargs)
    return wrapper


def validate_vitals(data: dict, require_identity: bool = True):
    if not isinstance(data, dict):
        return None, "Request body must be valid JSON."
    cleaned = {}
    if require_identity:
        name = str(data.get("name", "")).strip()
        if not (2 <= len(name) <= 100):
            return None, "Patient name must be between 2 and 100 characters."
        gender = str(data.get("gender", "")).strip()
        if gender not in ("Male", "Female", "Other"):
            return None, "Gender must be Male, Female, or Other."
        cleaned["name"], cleaned["gender"] = name, gender

    symptoms = str(data.get("symptoms", "")).strip()
    if not symptoms:
        return None, "Please select or describe at least one symptom."
    cleaned["symptoms"] = symptoms[:500]

    rules = [
        ("age", int, 0, 120, "Age must be between 0 and 120."),
        ("temperature", float, 32.0, 43.5, "Temperature must be between 32.0°C and 43.5°C."),
        ("heart_rate", int, 25, 240, "Heart rate must be between 25 and 240 bpm."),
        ("spo2", float, 50.0, 100.0, "SpO2 must be between 50% and 100%."),
        ("systolic_bp", int, 50, 260, "Systolic BP must be between 50 and 260 mmHg."),
        ("diastolic_bp", int, 30, 160, "Diastolic BP must be between 30 and 160 mmHg."),
        ("respiratory_rate", int, 4, 60, "Respiratory rate must be between 4 and 60 breaths/min."),
    ]
    for key, cast, lo, hi, msg in rules:
        raw = data.get(key)
        if raw is None or str(raw).strip() == "":
            return None, f"Missing required field: {key}."
        try:
            val = cast(float(raw)) if cast is int else round(float(raw), 1)
        except (ValueError, TypeError):
            return None, msg
        if not (lo <= val <= hi):
            return None, msg
        cleaned[key] = val

    if cleaned["diastolic_bp"] >= cleaned["systolic_bp"]:
        return None, "Diastolic blood pressure must be lower than systolic blood pressure."
    return cleaned, None


@app.route("/")
def route_index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/assets/styles.css")
def route_css():
    return Response(STYLES_CSS, mimetype="text/css")


@app.route("/assets/app.js")
def route_js():
    return Response(APP_JS, mimetype="application/javascript")


@app.route("/assets/biometric-aura")
def route_aura():
    if LOCAL_AURA_IMAGE.exists():
        return send_file(LOCAL_AURA_IMAGE, mimetype="image/jpeg")
    return Response(FALLBACK_SILHOUETTE_SVG, mimetype="image/svg+xml")


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    d = request.get_json(silent=True) or {}
    admin = verify_admin(str(d.get("username", "")), str(d.get("password", "")))
    if not admin:
        return jsonify({"error": "Invalid username or password. Try admin / admin123."}), 401
    session["admin"] = admin
    return jsonify({"message": "Login successful.", "admin": admin})


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    session.pop("admin", None)
    return jsonify({"message": "Logged out."})


@app.route("/api/auth/me", methods=["GET"])
def api_me():
    admin = session.get("admin")
    return jsonify({"authenticated": bool(admin), "admin": admin})


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms():
    return jsonify({"symptoms": [{"name": k, "tier": v["tier"], "score": v["score"]} for k, v in SYMPTOM_CATALOG.items()]})


@app.route("/api/dashboard", methods=["GET"])
@login_required
def api_dashboard():
    all_p = get_all_patients()
    wq = PatientPriorityQueue.from_patients(all_p, statuses=("Waiting",))
    active = prioritize_patients(all_p, statuses=("Waiting", "Under Treatment"))
    p_counts = {c: 0 for c in PRIORITY_CLASSES}
    s_counts = {"Waiting": 0, "Under Treatment": 0, "Attended": 0}
    s_by_p = {c: {"Waiting": 0, "Under Treatment": 0, "Attended": 0} for c in PRIORITY_CLASSES}
    for p in all_p:
        p_counts[p["predicted_priority"]] += 1
        s_counts[p["status"]] += 1
        s_by_p[p["predicted_priority"]][p["status"]] += 1
    return jsonify({
        "summary": {
            "total_patients": len(all_p), "critical": p_counts["Critical"], "high": p_counts["High"],
            "moderate": p_counts["Moderate"], "low": p_counts["Low"], "waiting": s_counts["Waiting"],
            "under_treatment": s_counts["Under Treatment"], "attended": s_counts["Attended"],
        },
        "priority_distribution": p_counts,
        "status_by_priority": s_by_p,
        "critical_alerts": [p for p in active if p["predicted_priority"] == "Critical"],
        "next_in_queue": wq.peek(),
        "top_waiting": wq.to_ordered_list()[:6],
    })


@app.route("/api/patients/next-id", methods=["GET"])
@login_required
def api_next_id():
    return jsonify({"patient_id": generate_next_patient_id()})


@app.route("/api/patients", methods=["GET"])
@login_required
def api_patients():
    view = request.args.get("view", "all").lower()
    prio = request.args.get("priority", "All")
    stat = request.args.get("status", "All")
    q = request.args.get("search", "").strip().lower()

    all_p = get_all_patients()
    wq = PatientPriorityQueue.from_patients(all_p, statuses=("Waiting",))
    w_map = {p["patient_id"]: p["queue_position"] for p in wq.to_ordered_list()}

    if view == "waiting":
        ordered = prioritize_patients(all_p, statuses=("Waiting",))
    elif view == "active":
        ordered = prioritize_patients(all_p, statuses=("Waiting", "Under Treatment"))
    elif view == "history":
        ordered = prioritize_patients(all_p, statuses=("Attended",))
    else:
        ordered = prioritize_patients(all_p, statuses=("Waiting", "Under Treatment")) + prioritize_patients(all_p, statuses=("Attended",))
        for i, item in enumerate(ordered, 1):
            item["queue_position"] = i

    filtered = []
    for p in ordered:
        p["waiting_position"] = w_map.get(p["patient_id"])
        p["priority_rank"] = PRIORITY_RANK.get(p["predicted_priority"], 4)
        if prio != "All" and p["predicted_priority"] != prio:
            continue
        if stat != "All" and p["status"] != stat:
            continue
        if q and q not in f"{p['patient_id']} {p['name']} {p['symptoms']}".lower():
            continue
        filtered.append(p)
    return jsonify({"patients": filtered, "total_matching": len(filtered), "waiting_count": len(wq), "next_waiting": wq.peek()})


@app.route("/api/patients", methods=["POST"])
@login_required
def api_register():
    cleaned, err = validate_vitals(request.get_json(silent=True), require_identity=True)
    if err:
        return jsonify({"error": err}), 400
    pred = predictor.predict(cleaned)
    pid = generate_next_patient_id()
    created = create_patient({
        "patient_id": pid, **cleaned,
        "predicted_priority": pred["predicted_priority"], "confidence": pred["confidence"],
        "probabilities": pred["probabilities"], "classification_reason": pred["reason"],
        "status": "Waiting", "is_demo": False,
    }, actor=session["admin"]["full_name"])
    waiting = prioritize_patients(get_all_patients(), statuses=("Waiting",))
    qpos = next((p["queue_position"] for p in waiting if p["patient_id"] == pid), len(waiting))
    return jsonify({"message": f"Patient {pid} registered.", "patient": created, "prediction": pred, "queue_position": qpos, "waiting_total": len(waiting), "next_patient_id": generate_next_patient_id()}), 201


@app.route("/api/patients/<pid>", methods=["GET"])
@login_required
def api_detail(pid):
    pat = get_patient_by_id(pid)
    if not pat:
        return jsonify({"error": "Patient not found."}), 404
    waiting = prioritize_patients(get_all_patients(), statuses=("Waiting",))
    pat["waiting_position"] = next((p["queue_position"] for p in waiting if p["patient_id"] == pid), None)
    return jsonify({"patient": pat})


@app.route("/api/patients/<pid>/status", methods=["PATCH"])
@login_required
def api_status(pid):
    d = request.get_json(silent=True) or {}
    st = str(d.get("status", "")).strip()
    if st not in VALID_STATUSES:
        return jsonify({"error": "Invalid status."}), 400
    updated = update_patient_status(pid, st, actor=session["admin"]["full_name"], note=str(d.get("note", "")).strip() or None)
    if not updated:
        return jsonify({"error": "Patient not found."}), 404
    return jsonify({"message": f"Patient {pid} updated to {st}.", "patient": updated})


@app.route("/api/queue/attend-next", methods=["POST"])
@login_required
def api_attend_next():
    pq = PatientPriorityQueue.from_patients(get_all_patients(), statuses=("Waiting",))
    nxt = pq.pop()
    if not nxt:
        return jsonify({"error": "No waiting patients in queue."}), 404
    updated = update_patient_status(nxt["patient_id"], "Under Treatment", actor=session["admin"]["full_name"], note="Dequeued from Priority Queue.")
    return jsonify({"message": f"Called {updated['name']} ({updated['patient_id']}).", "patient": updated})


@app.route("/api/patients/<pid>", methods=["DELETE"])
@login_required
def api_delete(pid):
    with get_conn() as conn:
        if conn.execute("DELETE FROM patients WHERE patient_id = ?", (pid,)).rowcount == 0:
            return jsonify({"error": "Patient not found."}), 404
    return jsonify({"message": f"Deleted {pid}."})


@app.route("/api/patients/clear-demo", methods=["POST"])
@login_required
def api_clear():
    clear_all = (request.get_json(silent=True) or {}).get("mode") == "all"
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM patients" if clear_all else "DELETE FROM patients WHERE is_demo = 1")
    return jsonify({"message": f"Cleared {cur.rowcount} records.", "removed": cur.rowcount})


@app.route("/api/patients/seed-demo", methods=["POST"])
@login_required
def api_seed():
    added = seed_demo_patients(predictor, force=True)
    return jsonify({"message": f"Loaded {added} demo patients.", "added": added})


@app.route("/api/patients/export/csv", methods=["GET"])
@login_required
def api_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Queue Rank", "Patient ID", "Name", "Age", "Gender", "Symptoms", "Temp (C)", "HR", "SpO2 (%)", "BP", "RR", "Priority", "Confidence (%)", "Status", "Arrival Time"])
    for p in prioritize_patients(get_all_patients()):
        w.writerow([p["queue_position"], p["patient_id"], p["name"], p["age"], p["gender"], p["symptoms"], p["temperature"], p["heart_rate"], p["spo2"], p["blood_pressure"], p["respiratory_rate"], p["predicted_priority"], p["confidence"], p["status"], p["arrival_time"]])
    return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=hospital_emergency_patients.csv"})


@app.route("/api/ml/metrics", methods=["GET"])
@login_required
def api_ml_metrics():
    return jsonify({"metrics": predictor.get_metrics()})


@app.route("/api/ml/predict", methods=["POST"])
@login_required
def api_ml_predict():
    cleaned, err = validate_vitals(request.get_json(silent=True), require_identity=False)
    if err:
        return jsonify({"error": err}), 400
    return jsonify({"prediction": predictor.predict(cleaned), "inputs": cleaned})


@app.route("/api/ml/retrain", methods=["POST"])
@login_required
def api_ml_retrain():
    return jsonify({"message": "Model retrained.", "metrics": predictor.retrain()})


if __name__ == "__main__":
    print("=" * 68)
    print("  MediQueue AI — Single-File Standalone Edition")
    print("  Academic Simulation Prototype — Not for real medical triage")
    print("  Open in browser: http://127.0.0.1:5000  (Login: admin / admin123)")
    print("=" * 68)
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
