"""
Flask Backend Server for Intelligent Hospital Emergency Patient Prioritization System.

Connects:
- Frontend UI (HTML/CSS/JS + Chart.js)
- Scikit-learn ML Severity Classifier (model/predictor.py)
- Min-Heap Priority Queue (backend/priority_queue.py)
- SQLite Persistent Database (database/db.py)
"""

import csv
from functools import wraps
import io
import os
from pathlib import Path
from flask import Flask, Response, jsonify, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix

from backend.priority_queue import PRIORITY_RANK, PatientPriorityQueue, prioritize_patients
from database import db
from model.generate_dataset import PRIORITY_CLASSES, SYMPTOM_CATALOG
from model.predictor import TriagePredictor

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR / "templates"),
    static_folder=str(FRONTEND_DIR / "static"),
)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.secret_key = os.environ.get("TRIAGE_SECRET_KEY", "hospital-triage-academic-sim-secret-2026")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Initialize ML predictor and SQLite database on startup
predictor = TriagePredictor()
db.init_db()
db.seed_demo_patients(predictor, force=False)


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "admin" not in session:
            return jsonify({"error": "Authentication required. Please log in."}), 401
        return fn(*args, **kwargs)
    return wrapper


def validate_vitals_payload(data: dict, require_identity: bool = True) -> tuple[dict | None, str | None]:
    """Validate and sanitize patient registration or ML simulator input."""
    if not isinstance(data, dict):
        return None, "Request body must be a valid JSON object."

    cleaned = {}

    if require_identity:
        name = str(data.get("name", "")).strip()
        if len(name) < 2 or len(name) > 100:
            return None, "Patient name must be between 2 and 100 characters."
        cleaned["name"] = name

        gender = str(data.get("gender", "")).strip()
        if gender not in ("Male", "Female", "Other"):
            return None, "Gender must be Male, Female, or Other."
        cleaned["gender"] = gender

    symptoms = str(data.get("symptoms", "")).strip()
    if not symptoms:
        return None, "Please select or describe at least one symptom."
    if len(symptoms) > 500:
        return None, "Symptoms description must be 500 characters or fewer."
    cleaned["symptoms"] = symptoms

    numeric_rules = [
        ("age", int, 0, 120, "Age must be a whole number between 0 and 120."),
        ("temperature", float, 32.0, 43.5, "Body temperature must be between 32.0°C and 43.5°C."),
        ("heart_rate", int, 25, 240, "Heart rate must be between 25 and 240 bpm."),
        ("spo2", float, 50.0, 100.0, "Oxygen saturation (SpO2) must be between 50% and 100%."),
        ("systolic_bp", int, 50, 260, "Systolic blood pressure must be between 50 and 260 mmHg."),
        ("diastolic_bp", int, 30, 160, "Diastolic blood pressure must be between 30 and 160 mmHg."),
        ("respiratory_rate", int, 4, 60, "Respiratory rate must be between 4 and 60 breaths/min."),
    ]

    for field, cast_fn, low, high, err_msg in numeric_rules:
        raw_val = data.get(field)
        if raw_val is None or str(raw_val).strip() == "":
            return None, f"Missing required field: {field.replace('_', ' ')}."
        try:
            val = cast_fn(float(raw_val)) if cast_fn is int else round(float(raw_val), 1)
        except (ValueError, TypeError):
            return None, err_msg
        if val < low or val > high:
            return None, err_msg
        cleaned[field] = val

    if cleaned["diastolic_bp"] >= cleaned["systolic_bp"]:
        return None, "Diastolic blood pressure must be lower than systolic blood pressure."

    return cleaned, None


# ---------------------------------------------------------------------------
# Frontend Route
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health_check():
    """Health check endpoint reporting service status and active database engine."""
    return jsonify({"status": "ok", "service": "MediQueue AI", "database": db.get_db_engine_name()}), 200


# ---------------------------------------------------------------------------
# Authentication Endpoints
# ---------------------------------------------------------------------------

@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    if not username or not password:
        return jsonify({"error": "Please enter both username and password."}), 400

    admin = db.verify_admin(username, password)
    if not admin:
        return jsonify({"error": "Invalid username or password. Try admin / admin123."}), 401

    session["admin"] = admin
    return jsonify({"message": "Login successful.", "admin": admin})


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    session.pop("admin", None)
    return jsonify({"message": "Logged out successfully."})


@app.route("/api/auth/me", methods=["GET"])
def api_me():
    admin = session.get("admin")
    if not admin:
        return jsonify({"authenticated": False, "admin": None})
    return jsonify({"authenticated": True, "admin": admin})


# ---------------------------------------------------------------------------
# Dashboard & Analytics Endpoint
# ---------------------------------------------------------------------------

@app.route("/api/dashboard", methods=["GET"])
@login_required
def api_dashboard():
    all_patients = db.get_all_patients()
    waiting_queue = PatientPriorityQueue.from_patients(all_patients, statuses=("Waiting",))
    waiting_ordered = waiting_queue.to_ordered_list()
    active_ordered = prioritize_patients(all_patients, statuses=("Waiting", "Under Treatment"))

    priority_counts = {p: 0 for p in PRIORITY_CLASSES}
    status_counts = {"Waiting": 0, "Under Treatment": 0, "Attended": 0}
    status_by_priority = {
        p: {"Waiting": 0, "Under Treatment": 0, "Attended": 0} for p in PRIORITY_CLASSES
    }

    for p in all_patients:
        prio = p["predicted_priority"]
        st = p["status"]
        if prio in priority_counts:
            priority_counts[prio] += 1
        if st in status_counts:
            status_counts[st] += 1
        if prio in status_by_priority and st in status_by_priority[prio]:
            status_by_priority[prio][st] += 1

    # Unattended critical alerts (Waiting or Under Treatment)
    critical_alerts = [
        p for p in active_ordered if p["predicted_priority"] == "Critical"
    ]

    # Average vitals per priority level for analytical insight
    avg_vitals = {}
    for prio in PRIORITY_CLASSES:
        group = [p for p in all_patients if p["predicted_priority"] == prio]
        if group:
            avg_vitals[prio] = {
                "spo2": round(sum(x["spo2"] for x in group) / len(group), 1),
                "heart_rate": round(sum(x["heart_rate"] for x in group) / len(group), 1),
                "temperature": round(sum(x["temperature"] for x in group) / len(group), 1),
                "respiratory_rate": round(sum(x["respiratory_rate"] for x in group) / len(group), 1),
            }
        else:
            avg_vitals[prio] = {"spo2": 0, "heart_rate": 0, "temperature": 0, "respiratory_rate": 0}

    demo_count = sum(1 for p in all_patients if p["is_demo"])

    return jsonify(
        {
            "summary": {
                "total_patients": len(all_patients),
                "critical": priority_counts["Critical"],
                "high": priority_counts["High"],
                "moderate": priority_counts["Moderate"],
                "low": priority_counts["Low"],
                "waiting": status_counts["Waiting"],
                "under_treatment": status_counts["Under Treatment"],
                "attended": status_counts["Attended"],
                "demo_count": demo_count,
            },
            "priority_distribution": priority_counts,
            "status_by_priority": status_by_priority,
            "avg_vitals_by_priority": avg_vitals,
            "critical_alerts": critical_alerts,
            "next_in_queue": waiting_queue.peek(),
            "top_waiting": waiting_ordered[:6],
        }
    )


# ---------------------------------------------------------------------------
# Patient Registration, Priority Queue & Details Endpoints
# ---------------------------------------------------------------------------

@app.route("/api/patients/next-id", methods=["GET"])
@login_required
def api_next_patient_id():
    return jsonify({"patient_id": db.generate_next_patient_id()})


@app.route("/api/patients", methods=["GET"])
@login_required
def api_list_patients():
    view = request.args.get("view", "all").strip().lower()
    priority_filter = request.args.get("priority", "All").strip()
    status_filter = request.args.get("status", "All").strip()
    search = request.args.get("search", "").strip().lower()

    all_patients = db.get_all_patients()

    # Compute exact waiting-list queue rank for every waiting patient
    waiting_pq = PatientPriorityQueue.from_patients(all_patients, statuses=("Waiting",))
    waiting_rank_map = {
        p["patient_id"]: p["queue_position"] for p in waiting_pq.to_ordered_list()
    }

    # Build Priority Queue based on requested view
    if view == "waiting":
        ordered = prioritize_patients(all_patients, statuses=("Waiting",))
    elif view == "active":
        ordered = prioritize_patients(all_patients, statuses=("Waiting", "Under Treatment"))
    elif view == "history":
        # Attended patients, prioritized by severity & arrival time via PQ
        ordered = prioritize_patients(all_patients, statuses=("Attended",))
    else:
        # All patients: Active (Waiting / Under Treatment) first in PQ order, then Attended in PQ order
        active = prioritize_patients(all_patients, statuses=("Waiting", "Under Treatment"))
        attended = prioritize_patients(all_patients, statuses=("Attended",))
        ordered = active + attended
        for idx, item in enumerate(ordered, start=1):
            item["queue_position"] = idx

    # Attach waiting queue position explicitly
    for item in ordered:
        item["waiting_position"] = waiting_rank_map.get(item["patient_id"])
        item["priority_rank"] = PRIORITY_RANK.get(item["predicted_priority"], 4)

    # Apply priority, status, and search filters while preserving Priority Queue order
    filtered = []
    for p in ordered:
        if priority_filter != "All" and p["predicted_priority"] != priority_filter:
            continue
        if status_filter != "All" and p["status"] != status_filter:
            continue
        if search:
            haystack = f"{p['patient_id']} {p['name']} {p['symptoms']}".lower()
            if search not in haystack:
                continue
        filtered.append(p)

    return jsonify(
        {
            "patients": filtered,
            "total_matching": len(filtered),
            "waiting_count": len(waiting_pq),
            "next_waiting": waiting_pq.peek(),
        }
    )


@app.route("/api/patients", methods=["POST"])
@login_required
def api_register_patient():
    payload = request.get_json(silent=True)
    cleaned, err = validate_vitals_payload(payload, require_identity=True)
    if err:
        return jsonify({"error": err}), 400

    prediction = predictor.predict(cleaned)
    patient_id = db.generate_next_patient_id()

    record = {
        "patient_id": patient_id,
        **cleaned,
        "predicted_priority": prediction["predicted_priority"],
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
        "classification_reason": prediction["reason"],
        "status": "Waiting",
        "is_demo": False,
    }

    actor = session["admin"]["full_name"]
    created = db.create_patient(record, changed_by=actor)

    # Determine patient's immediate Priority Queue position among Waiting patients
    all_patients = db.get_all_patients()
    waiting_ordered = prioritize_patients(all_patients, statuses=("Waiting",))
    queue_pos = next(
        (p["queue_position"] for p in waiting_ordered if p["patient_id"] == patient_id),
        len(waiting_ordered),
    )

    return (
        jsonify(
            {
                "message": f"Patient {patient_id} registered and prioritized successfully.",
                "patient": created,
                "prediction": prediction,
                "queue_position": queue_pos,
                "waiting_total": len(waiting_ordered),
                "next_patient_id": db.generate_next_patient_id(),
            }
        ),
        201,
    )


@app.route("/api/patients/<patient_id>", methods=["GET"])
@login_required
def api_patient_detail(patient_id: str):
    patient = db.get_patient_by_id(patient_id)
    if not patient:
        return jsonify({"error": f"Patient '{patient_id}' not found."}), 404

    all_patients = db.get_all_patients()
    waiting_ordered = prioritize_patients(all_patients, statuses=("Waiting",))
    queue_pos = next(
        (p["queue_position"] for p in waiting_ordered if p["patient_id"] == patient_id),
        None,
    )
    patient["waiting_position"] = queue_pos
    patient["priority_rank"] = PRIORITY_RANK.get(patient["predicted_priority"], 4)
    return jsonify({"patient": patient})


@app.route("/api/patients/<patient_id>/status", methods=["PATCH"])
@login_required
def api_update_status(patient_id: str):
    payload = request.get_json(silent=True) or {}
    new_status = str(payload.get("status", "")).strip()
    note = str(payload.get("note", "")).strip() or None

    if new_status not in db.VALID_STATUSES:
        return (
            jsonify(
                {"error": f"Invalid status. Choose from: {', '.join(db.VALID_STATUSES)}."}
            ),
            400,
        )

    actor = session["admin"]["full_name"]
    updated = db.update_patient_status(patient_id, new_status, changed_by=actor, note=note)
    if not updated:
        return jsonify({"error": f"Patient '{patient_id}' not found."}), 404

    return jsonify({"message": f"Patient {patient_id} updated to '{new_status}'.", "patient": updated})


@app.route("/api/queue/attend-next", methods=["POST"])
@login_required
def api_attend_next():
    """Dequeue the highest-priority waiting patient via PatientPriorityQueue.pop()."""
    all_patients = db.get_all_patients()
    pq = PatientPriorityQueue.from_patients(all_patients, statuses=("Waiting",))
    next_patient = pq.pop()
    if not next_patient:
        return jsonify({"error": "No waiting patients in the Priority Queue."}), 404

    actor = session["admin"]["full_name"]
    updated = db.update_patient_status(
        next_patient["patient_id"],
        "Under Treatment",
        changed_by=actor,
        note="Dequeued as top priority patient from the Emergency Priority Queue.",
    )
    return jsonify(
        {
            "message": f"Called {updated['name']} ({updated['patient_id']}) — {updated['predicted_priority']} priority.",
            "patient": updated,
            "remaining_waiting": len(pq),
        }
    )


@app.route("/api/patients/<patient_id>", methods=["DELETE"])
@login_required
def api_delete_patient(patient_id: str):
    deleted = db.delete_patient(patient_id)
    if not deleted:
        return jsonify({"error": f"Patient '{patient_id}' not found."}), 404
    return jsonify({"message": f"Patient {patient_id} removed from records."})


@app.route("/api/patients/clear-demo", methods=["POST"])
@login_required
def api_clear_demo():
    payload = request.get_json(silent=True) or {}
    clear_all = payload.get("mode") == "all"
    removed = db.clear_demo_patients(clear_all=clear_all)
    label = "all patient records" if clear_all else "demo patient records"
    return jsonify({"message": f"Cleared {removed} {label}.", "removed": removed})


@app.route("/api/patients/seed-demo", methods=["POST"])
@login_required
def api_seed_demo():
    added = db.seed_demo_patients(predictor, force=True)
    return jsonify({"message": f"Loaded {added} simulated demo patients.", "added": added})


@app.route("/api/patients/export/csv", methods=["GET"])
@login_required
def api_export_csv():
    all_patients = db.get_all_patients()
    ordered = prioritize_patients(all_patients)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "Queue Rank",
            "Patient ID",
            "Patient Name",
            "Age",
            "Gender",
            "Symptoms",
            "Temperature (C)",
            "Heart Rate (bpm)",
            "SpO2 (%)",
            "Blood Pressure (mmHg)",
            "Respiratory Rate (breaths/min)",
            "Predicted Priority",
            "Model Confidence (%)",
            "Status",
            "Arrival Time",
            "Classification Reason",
        ]
    )
    for p in ordered:
        writer.writerow(
            [
                p["queue_position"],
                p["patient_id"],
                p["name"],
                p["age"],
                p["gender"],
                p["symptoms"],
                p["temperature"],
                p["heart_rate"],
                p["spo2"],
                p["blood_pressure"],
                p["respiratory_rate"],
                p["predicted_priority"],
                p["confidence"],
                p["status"],
                p["arrival_time"],
                p["classification_reason"],
            ]
        )

    csv_data = output.getvalue()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=hospital_emergency_patients.csv"
        },
    )


# ---------------------------------------------------------------------------
# Machine Learning Endpoints (Page 6)
# ---------------------------------------------------------------------------

@app.route("/api/ml/metrics", methods=["GET"])
@login_required
def api_ml_metrics():
    metrics = predictor.get_metrics()
    symptom_list = [
        {"name": name, "tier": meta["tier"], "score": meta["score"]}
        for name, meta in SYMPTOM_CATALOG.items()
    ]
    return jsonify({"metrics": metrics, "symptoms": symptom_list})


@app.route("/api/ml/predict", methods=["POST"])
@login_required
def api_ml_predict():
    payload = request.get_json(silent=True)
    cleaned, err = validate_vitals_payload(payload, require_identity=False)
    if err:
        return jsonify({"error": err}), 400

    prediction = predictor.predict(cleaned)
    return jsonify({"prediction": prediction, "inputs": cleaned})


@app.route("/api/ml/retrain", methods=["POST"])
@login_required
def api_ml_retrain():
    metrics = predictor.retrain()
    return jsonify({"message": "ML model retrained on synthetic dataset.", "metrics": metrics})


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms():
    symptom_list = [
        {"name": name, "tier": meta["tier"], "score": meta["score"]}
        for name, meta in SYMPTOM_CATALOG.items()
    ]
    return jsonify({"symptoms": symptom_list})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
