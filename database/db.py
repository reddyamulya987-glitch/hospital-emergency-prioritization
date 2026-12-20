"""
Dual-Mode Database Layer (Online PostgreSQL + Local SQLite)
for Intelligent Hospital Emergency Patient Prioritization System.

- Production / Online: Automatically uses PostgreSQL when DATABASE_URL is set.
- Local Development: Automatically falls back to SQLite (database/hospital_triage.db).
"""

from contextlib import contextmanager
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sqlite3
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None

DB_DIR = Path(__file__).resolve().parent
DB_PATH = DB_DIR / "hospital_triage.db"

VALID_STATUSES = ("Waiting", "Under Treatment", "Attended")
VALID_PRIORITIES = ("Critical", "High", "Moderate", "Low")


def _get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def is_postgres() -> bool:
    return bool(_get_database_url())


def get_db_engine_name() -> str:
    return "PostgreSQL" if is_postgres() else "SQLite"


def _adapt_sql(sql: str) -> str:
    return sql.replace("?", "%s") if is_postgres() else sql


@contextmanager
def db_cursor():
    """Yield an active DB cursor, committing on success and closing cleanly."""
    if is_postgres():
        if psycopg2 is None:
            raise RuntimeError("psycopg2-binary is required when DATABASE_URL is set.")
        conn = psycopg2.connect(_get_database_url())
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        DB_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            cur = conn.cursor()
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db() -> None:
    """Initialize schema (PostgreSQL or SQLite) and seed default administrator accounts."""
    pk_col = "SERIAL PRIMARY KEY" if is_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"

    statements = [
        f"""
        CREATE TABLE IF NOT EXISTS admins (
            id {pk_col},
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Hospital Administrator',
            created_at TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS patients (
            id {pk_col},
            patient_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            symptoms TEXT NOT NULL,
            temperature DOUBLE PRECISION NOT NULL,
            heart_rate INTEGER NOT NULL,
            spo2 DOUBLE PRECISION NOT NULL,
            systolic_bp INTEGER NOT NULL,
            diastolic_bp INTEGER NOT NULL,
            blood_pressure TEXT NOT NULL,
            respiratory_rate INTEGER NOT NULL,
            predicted_priority TEXT NOT NULL,
            confidence DOUBLE PRECISION NOT NULL,
            probabilities_json TEXT NOT NULL,
            classification_reason TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Waiting',
            arrival_time TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            is_demo INTEGER NOT NULL DEFAULT 0
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS patient_history (
            id {pk_col},
            patient_id TEXT NOT NULL,
            previous_status TEXT,
            new_status TEXT NOT NULL,
            note TEXT,
            changed_by TEXT NOT NULL,
            changed_at TEXT NOT NULL,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
        )
        """,
    ]

    with db_cursor() as cur:
        for stmt in statements:
            cur.execute(stmt)

        cur.execute("SELECT COUNT(*) AS cnt FROM admins")
        row = cur.fetchone()
        count = int(row["cnt"])
        if count == 0:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            default_admins = [
                ("admin", generate_password_hash("admin123"), "Dr. Ananya Sharma", "Chief Triage Administrator", now_str),
                ("triage", generate_password_hash("hospital2026"), "Dr. Rohan Patel", "Emergency Duty Officer", now_str),
            ]
            cur.executemany(
                _adapt_sql(
                    """
                    INSERT INTO admins (username, password_hash, full_name, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """
                ),
                default_admins,
            )


def verify_admin(username: str, password: str) -> dict | None:
    """Authenticate an administrator account."""
    with db_cursor() as cur:
        cur.execute(
            _adapt_sql("SELECT id, username, password_hash, full_name, role FROM admins WHERE username = ?"),
            (username.strip(),),
        )
        row = cur.fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {
                "id": row["id"],
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
            }
    return None


def generate_next_patient_id() -> str:
    """Generate the next sequential Patient ID (e.g., PAT-2026-0001)."""
    year = datetime.now().year
    prefix = f"PAT-{year}-"
    with db_cursor() as cur:
        cur.execute(
            _adapt_sql("SELECT patient_id FROM patients WHERE patient_id LIKE ?"),
            (f"{prefix}%",),
        )
        rows = cur.fetchall()
    max_num = 0
    for row in rows:
        pid = row["patient_id"]
        try:
            num = int(pid.split("-")[-1])
            if num > max_num:
                max_num = num
        except ValueError:
            continue
    return f"{prefix}{max_num + 1:04d}"


def _row_to_patient(row) -> dict:
    item = dict(row)
    try:
        item["probabilities"] = json.loads(item.pop("probabilities_json", "{}"))
    except json.JSONDecodeError:
        item["probabilities"] = {}
    item["is_demo"] = bool(item.get("is_demo", 0))
    return item


def create_patient(record: dict, changed_by: str = "admin") -> dict:
    """Insert a new patient record and create the initial registration history entry."""
    now_str = record.get("arrival_time") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    updated_str = record.get("updated_at") or now_str
    status = record.get("status", "Waiting")

    with db_cursor() as cur:
        cur.execute(
            _adapt_sql(
                """
                INSERT INTO patients (
                    patient_id, name, age, gender, symptoms,
                    temperature, heart_rate, spo2, systolic_bp, diastolic_bp, blood_pressure,
                    respiratory_rate, predicted_priority, confidence, probabilities_json,
                    classification_reason, status, arrival_time, updated_at, is_demo
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
            ),
            (
                record["patient_id"],
                record["name"],
                int(record["age"]),
                record["gender"],
                record["symptoms"],
                float(record["temperature"]),
                int(record["heart_rate"]),
                float(record["spo2"]),
                int(record["systolic_bp"]),
                int(record["diastolic_bp"]),
                f"{int(record['systolic_bp'])}/{int(record['diastolic_bp'])}",
                int(record["respiratory_rate"]),
                record["predicted_priority"],
                float(record["confidence"]),
                json.dumps(record.get("probabilities", {})),
                record["classification_reason"],
                status,
                now_str,
                updated_str,
                1 if record.get("is_demo") else 0,
            ),
        )

        cur.execute(
            _adapt_sql(
                """
                INSERT INTO patient_history (patient_id, previous_status, new_status, note, changed_by, changed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """
            ),
            (
                record["patient_id"],
                None,
                status,
                f"Registered and classified as {record['predicted_priority']} ({record['confidence']}% confidence).",
                changed_by,
                now_str,
            ),
        )

        cur.execute(
            _adapt_sql("SELECT * FROM patients WHERE patient_id = ?"),
            (record["patient_id"],),
        )
        created = cur.fetchone()
        return _row_to_patient(created)


def get_all_patients() -> list[dict]:
    """Fetch all patient records from the active database."""
    with db_cursor() as cur:
        cur.execute("SELECT * FROM patients ORDER BY arrival_time ASC, id ASC")
        rows = cur.fetchall()
    return [_row_to_patient(r) for r in rows]


def get_patient_by_id(patient_id: str) -> dict | None:
    """Fetch a single patient record along with its status history log."""
    with db_cursor() as cur:
        cur.execute(_adapt_sql("SELECT * FROM patients WHERE patient_id = ?"), (patient_id,))
        row = cur.fetchone()
        if not row:
            return None
        patient = _row_to_patient(row)
        cur.execute(
            _adapt_sql(
                """
                SELECT id, previous_status, new_status, note, changed_by, changed_at
                FROM patient_history
                WHERE patient_id = ?
                ORDER BY id DESC
                """
            ),
            (patient_id,),
        )
        history_rows = cur.fetchall()
        patient["history"] = [dict(h) for h in history_rows]
        return patient


def update_patient_status(
    patient_id: str, new_status: str, changed_by: str = "admin", note: str | None = None
) -> dict | None:
    """Update a patient's triage status and append a history log entry."""
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Must be one of {VALID_STATUSES}.")

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db_cursor() as cur:
        cur.execute(_adapt_sql("SELECT status FROM patients WHERE patient_id = ?"), (patient_id,))
        existing = cur.fetchone()
        if not existing:
            return None

        prev_status = existing["status"]
        cur.execute(
            _adapt_sql("UPDATE patients SET status = ?, updated_at = ? WHERE patient_id = ?"),
            (new_status, now_str, patient_id),
        )
        cur.execute(
            _adapt_sql(
                """
                INSERT INTO patient_history (patient_id, previous_status, new_status, note, changed_by, changed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """
            ),
            (
                patient_id,
                prev_status,
                new_status,
                note or f"Status changed from {prev_status} to {new_status}.",
                changed_by,
                now_str,
            ),
        )

    return get_patient_by_id(patient_id)


def delete_patient(patient_id: str) -> bool:
    """Delete a patient record by Patient ID."""
    with db_cursor() as cur:
        cur.execute(_adapt_sql("DELETE FROM patients WHERE patient_id = ?"), (patient_id,))
        return cur.rowcount > 0


def clear_demo_patients(clear_all: bool = False) -> int:
    """Delete demo patients (or all patients if clear_all=True). Returns deleted count."""
    with db_cursor() as cur:
        if clear_all:
            cur.execute("DELETE FROM patients")
        else:
            cur.execute("DELETE FROM patients WHERE is_demo = 1")
        return cur.rowcount


def count_patients() -> int:
    with db_cursor() as cur:
        cur.execute("SELECT COUNT(*) AS cnt FROM patients")
        return int(cur.fetchone()["cnt"])


def seed_demo_patients(predictor, force: bool = False) -> int:
    """
    Insert realistic simulated demo patients so the website can be demonstrated immediately.
    Predictions are computed live through the trained Scikit-learn model!
    """
    if not force and count_patients() > 0:
        return 0

    now = datetime.now()
    sample_cases = [
        {
            "name": "Rajesh Verma",
            "age": 64,
            "gender": "Male",
            "symptoms": "Chest Pain, Severe Shortness of Breath",
            "temperature": 37.2,
            "heart_rate": 142,
            "spo2": 84.0,
            "systolic_bp": 82,
            "diastolic_bp": 52,
            "respiratory_rate": 32,
            "status": "Waiting",
            "minutes_ago": 18,
        },
        {
            "name": "Meera Nair",
            "age": 72,
            "gender": "Female",
            "symptoms": "Stroke Symptoms (Slurred Speech / Weakness), Dizziness / Weakness",
            "temperature": 37.0,
            "heart_rate": 116,
            "spo2": 89.0,
            "systolic_bp": 204,
            "diastolic_bp": 122,
            "respiratory_rate": 26,
            "status": "Waiting",
            "minutes_ago": 9,
        },
        {
            "name": "Kabir Deshmukh",
            "age": 29,
            "gender": "Male",
            "symptoms": "Severe Bleeding, Head Injury / Trauma",
            "temperature": 36.1,
            "heart_rate": 138,
            "spo2": 87.5,
            "systolic_bp": 84,
            "diastolic_bp": 50,
            "respiratory_rate": 30,
            "status": "Under Treatment",
            "minutes_ago": 32,
        },
        {
            "name": "Priya Menon",
            "age": 41,
            "gender": "Female",
            "symptoms": "Persistent High Fever, Severe Dehydration / Vomiting",
            "temperature": 39.6,
            "heart_rate": 122,
            "spo2": 92.0,
            "systolic_bp": 96,
            "diastolic_bp": 62,
            "respiratory_rate": 25,
            "status": "Waiting",
            "minutes_ago": 24,
        },
        {
            "name": "Arjun Kulkarni",
            "age": 55,
            "gender": "Male",
            "symptoms": "Severe Abdominal Pain, Persistent High Fever",
            "temperature": 39.2,
            "heart_rate": 118,
            "spo2": 93.0,
            "systolic_bp": 168,
            "diastolic_bp": 102,
            "respiratory_rate": 24,
            "status": "Waiting",
            "minutes_ago": 14,
        },
        {
            "name": "Sunita Joshi",
            "age": 36,
            "gender": "Female",
            "symptoms": "Moderate Fever, Persistent Cough / Wheezing",
            "temperature": 38.4,
            "heart_rate": 102,
            "spo2": 95.2,
            "systolic_bp": 134,
            "diastolic_bp": 85,
            "respiratory_rate": 21,
            "status": "Waiting",
            "minutes_ago": 42,
        },
        {
            "name": "Vikram Malhotra",
            "age": 48,
            "gender": "Male",
            "symptoms": "Moderate Pain / Migraine, Dizziness / Weakness",
            "temperature": 37.4,
            "heart_rate": 98,
            "spo2": 96.0,
            "systolic_bp": 146,
            "diastolic_bp": 92,
            "respiratory_rate": 19,
            "status": "Under Treatment",
            "minutes_ago": 51,
        },
        {
            "name": "Aisha Siddiqui",
            "age": 23,
            "gender": "Female",
            "symptoms": "Minor Cut / Sprain",
            "temperature": 36.7,
            "heart_rate": 78,
            "spo2": 99.0,
            "systolic_bp": 116,
            "diastolic_bp": 74,
            "respiratory_rate": 15,
            "status": "Waiting",
            "minutes_ago": 55,
        },
        {
            "name": "Rohan Chatterjee",
            "age": 31,
            "gender": "Male",
            "symptoms": "Mild Cough / Cold, Mild Headache",
            "temperature": 37.1,
            "heart_rate": 74,
            "spo2": 98.5,
            "systolic_bp": 120,
            "diastolic_bp": 78,
            "respiratory_rate": 16,
            "status": "Attended",
            "minutes_ago": 95,
        },
        {
            "name": "Lakshmi Iyer",
            "age": 59,
            "gender": "Female",
            "symptoms": "Suspected Fracture / Dislocation, Head Injury / Trauma",
            "temperature": 37.3,
            "heart_rate": 115,
            "spo2": 93.5,
            "systolic_bp": 154,
            "diastolic_bp": 96,
            "respiratory_rate": 23,
            "status": "Attended",
            "minutes_ago": 115,
        },
    ]

    inserted = 0
    for case in sample_cases:
        prediction = predictor.predict(case)
        arrival_dt = now - timedelta(minutes=case["minutes_ago"])
        arrival_str = arrival_dt.strftime("%Y-%m-%d %H:%M:%S")
        pid = generate_next_patient_id()

        record = {
            "patient_id": pid,
            "name": case["name"],
            "age": case["age"],
            "gender": case["gender"],
            "symptoms": case["symptoms"],
            "temperature": case["temperature"],
            "heart_rate": case["heart_rate"],
            "spo2": case["spo2"],
            "systolic_bp": case["systolic_bp"],
            "diastolic_bp": case["diastolic_bp"],
            "respiratory_rate": case["respiratory_rate"],
            "predicted_priority": prediction["predicted_priority"],
            "confidence": prediction["confidence"],
            "probabilities": prediction["probabilities"],
            "classification_reason": prediction["reason"],
            "status": case["status"],
            "arrival_time": arrival_str,
            "updated_at": arrival_str,
            "is_demo": True,
        }
        create_patient(record, changed_by="Demo Seed")
        inserted += 1

    return inserted
