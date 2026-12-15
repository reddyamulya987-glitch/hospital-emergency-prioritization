"""
Inference & Explainability Service for Simulated Patient Severity Prediction.
Loads the trained Scikit-learn model, runs classification, and builds an
interpretable explanation of the contributing health parameters.
"""

import json
import joblib
import pandas as pd

from model.generate_dataset import PRIORITY_CLASSES, extract_symptom_features
from model.train_model import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH, train_and_save_model


class TriagePredictor:
    """Wrapper around the trained Scikit-learn triage severity model."""

    def __init__(self):
        self._artifact = None
        self._metrics = None
        self.ensure_loaded()

    def ensure_loaded(self) -> None:
        if not MODEL_PATH.exists() or not METRICS_PATH.exists():
            train_and_save_model(regenerate_data=True)
        self._artifact = joblib.load(MODEL_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            self._metrics = json.load(f)

    def retrain(self) -> dict:
        self._metrics = train_and_save_model(regenerate_data=True)
        self._artifact = joblib.load(MODEL_PATH)
        return self._metrics

    def get_metrics(self) -> dict:
        if self._metrics is None:
            self.ensure_loaded()
        return self._metrics

    def predict(self, patient_data: dict) -> dict:
        """
        Predict simulated patient severity category, confidence, class probabilities,
        and human-readable contributing factors.
        """
        if self._artifact is None:
            self.ensure_loaded()

        age = float(patient_data["age"])
        temperature = float(patient_data["temperature"])
        heart_rate = float(patient_data["heart_rate"])
        spo2 = float(patient_data["spo2"])
        systolic_bp = float(patient_data["systolic_bp"])
        diastolic_bp = float(patient_data["diastolic_bp"])
        respiratory_rate = float(patient_data["respiratory_rate"])
        symptoms_text = str(patient_data.get("symptoms", ""))

        sym_info = extract_symptom_features(symptoms_text)

        row = pd.DataFrame(
            [
                {
                    "age": age,
                    "temperature": temperature,
                    "heart_rate": heart_rate,
                    "spo2": spo2,
                    "systolic_bp": systolic_bp,
                    "diastolic_bp": diastolic_bp,
                    "respiratory_rate": respiratory_rate,
                    "symptom_severity_score": sym_info["symptom_severity_score"],
                    "has_critical_symptom": sym_info["has_critical_symptom"],
                    "has_high_symptom": sym_info["has_high_symptom"],
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        clf = self._artifact["model"]
        raw_probs = clf.predict_proba(row)[0]
        model_classes = list(clf.classes_)

        probabilities = {cls: 0.0 for cls in PRIORITY_CLASSES}
        for cls, prob in zip(model_classes, raw_probs):
            probabilities[cls] = round(float(prob) * 100, 1)

        predicted_class = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted_class]

        # Build clear human-readable explanation of simulated physiological drivers
        factors = self._explain_parameters(
            age=age,
            temperature=temperature,
            heart_rate=heart_rate,
            spo2=spo2,
            systolic_bp=systolic_bp,
            diastolic_bp=diastolic_bp,
            respiratory_rate=respiratory_rate,
            sym_info=sym_info,
        )

        if factors:
            reason_summary = (
                f"Predicted as {predicted_class} ({confidence:.1f}% model confidence) "
                f"primarily driven by: {'; '.join(factors)}."
            )
        else:
            reason_summary = (
                f"Predicted as {predicted_class} ({confidence:.1f}% model confidence) "
                f"because all simulated vital signs are within normal physiological reference ranges "
                f"and reported symptoms indicate low immediate urgency."
            )

        return {
            "predicted_priority": predicted_class,
            "confidence": round(float(confidence), 1),
            "probabilities": probabilities,
            "reason": reason_summary,
            "factors": factors,
            "symptom_severity_score": sym_info["symptom_severity_score"],
            "matched_symptoms": sym_info["matched_symptoms"],
        }

    @staticmethod
    def _explain_parameters(
        age: float,
        temperature: float,
        heart_rate: float,
        spo2: float,
        systolic_bp: float,
        diastolic_bp: float,
        respiratory_rate: float,
        sym_info: dict,
    ) -> list[str]:
        factors = []

        # Oxygen saturation
        if spo2 < 90:
            factors.append(f"critically low oxygen saturation (SpO2 {spo2:.1f}%)")
        elif spo2 < 94:
            factors.append(f"reduced oxygen saturation (SpO2 {spo2:.1f}%)")

        # Blood pressure
        if systolic_bp < 90 or diastolic_bp < 60:
            factors.append(f"hypotensive blood pressure ({int(systolic_bp)}/{int(diastolic_bp)} mmHg)")
        elif systolic_bp >= 180 or diastolic_bp >= 110:
            factors.append(f"severely elevated blood pressure ({int(systolic_bp)}/{int(diastolic_bp)} mmHg)")
        elif systolic_bp >= 145 or diastolic_bp >= 95:
            factors.append(f"elevated blood pressure ({int(systolic_bp)}/{int(diastolic_bp)} mmHg)")

        # Heart rate
        if heart_rate >= 130:
            factors.append(f"severe tachycardia (HR {int(heart_rate)} bpm)")
        elif heart_rate <= 48:
            factors.append(f"severe bradycardia (HR {int(heart_rate)} bpm)")
        elif heart_rate > 105:
            factors.append(f"elevated heart rate (HR {int(heart_rate)} bpm)")
        elif heart_rate < 55:
            factors.append(f"low heart rate (HR {int(heart_rate)} bpm)")

        # Respiratory rate
        if respiratory_rate >= 28 or respiratory_rate <= 9:
            factors.append(f"abnormal respiratory distress ({int(respiratory_rate)} breaths/min)")
        elif respiratory_rate >= 22:
            factors.append(f"elevated respiratory rate ({int(respiratory_rate)} breaths/min)")

        # Temperature
        if temperature >= 40.0:
            factors.append(f"extreme hyperpyrexia ({temperature:.1f}°C)")
        elif temperature <= 35.2:
            factors.append(f"hypothermia ({temperature:.1f}°C)")
        elif temperature >= 38.8:
            factors.append(f"high fever ({temperature:.1f}°C)")
        elif temperature >= 37.6:
            factors.append(f"mild-to-moderate fever ({temperature:.1f}°C)")

        # Symptoms
        if sym_info["has_critical_symptom"]:
            matched = ", ".join(sym_info["matched_symptoms"][:3]) or "critical symptom presentation"
            factors.append(f"critical-tier symptoms ({matched})")
        elif sym_info["has_high_symptom"]:
            matched = ", ".join(sym_info["matched_symptoms"][:3]) or "high-risk symptom presentation"
            factors.append(f"high-urgency symptoms ({matched})")
        elif sym_info["symptom_severity_score"] >= 3.5:
            matched = ", ".join(sym_info["matched_symptoms"][:3]) or "moderate symptom presentation"
            factors.append(f"moderate symptoms ({matched})")

        if age >= 75 and factors:
            factors.append(f"advanced age risk context ({int(age)} yrs)")

        return factors
