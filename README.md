# Intelligent Hospital Emergency Patient Prioritization System (`MediQueue AI`)

> **IMPORTANT ACADEMIC DISCLAIMER:**
> This project is an **academic simulation prototype only**, built for educational demonstration of Machine Learning classification and Priority Queue data structures. All training data and sample patients are **100% synthetic**. This software must **NOT** be used for real-world medical triage, diagnosis, or clinical treatment decisions.

---

## 1. Project Overview

**MediQueue AI** is a full-stack web application that simulates an emergency department triage workflow:

1. **Simulated Health Parameter Collection:** Collects patient demographics, presenting symptoms, body temperature (°C), heart rate (bpm), oxygen saturation (SpO2 %), blood pressure (systolic/diastolic mmHg), and respiratory rate (breaths/min).
2. **Machine Learning Severity Prediction:** Uses a **Scikit-learn Random Forest Classifier** trained on a synthetic educational dataset (`2,400` simulated patient records) to classify patients into four urgency levels:
   - **Critical** (Red — Priority Rank 1)
   - **High** (Orange — Priority Rank 2)
   - **Moderate** (Yellow — Priority Rank 3)
   - **Low** (Green — Priority Rank 4)
3. **Priority Queue Data Structure (`heapq` Min-Heap):** Automatically organizes patients so higher-urgency patients are always placed before less-urgent patients. When two patients share the same severity tier, **earliest arrival time (FIFO)** breaks the tie deterministically.
4. **Interactive Healthcare Dashboard & Storage:** Persists all patients, administrator accounts, and status audit logs in **SQLite**, with live **Chart.js** visualizations (bundled locally for 100% offline presentation reliability).

---

## 2. Technology Stack

| Layer | Technology |
|---|---|
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (ES6+), Chart.js (bundled locally) |
| **Backend** | Python 3, Flask, Werkzeug password hashing & session auth |
| **Machine Learning** | Scikit-learn (`RandomForestClassifier`), Joblib |
| **Data Processing** | Pandas, NumPy |
| **Data Structure** | Custom Min-Heap Priority Queue (`heapq`) in `backend/priority_queue.py` |
| **Database** | SQLite (`database/hospital_triage.db`) |

No paid APIs, external cloud services, or API keys are required.

---

## 3. Folder Structure

```text
D:\HospitalEmergencyPrioritization\
├── app.py                              # Application entry point (launches Flask server)
├── run.bat                             # One-click Windows launcher for college demo
├── requirements.txt                    # Python package dependencies
├── README.md                           # Documentation & setup instructions
├── backend/
│   ├── __init__.py
│   ├── server.py                       # Flask REST API, auth, validation, CSV export
│   └── priority_queue.py               # Min-Heap Priority Queue with arrival-time tie-breaking
├── model/
│   ├── __init__.py
│   ├── generate_dataset.py             # Synthetic educational dataset generator (Pandas/NumPy)
│   ├── train_model.py                  # Scikit-learn model training, evaluation & metrics export
│   ├── predictor.py                    # Inference service + human-readable classification reasons
│   ├── synthetic_triage_dataset.csv    # Generated synthetic dataset (2,400 records)
│   ├── triage_model.joblib             # Serialized trained Random Forest model
│   └── model_metrics.json              # Accuracy, Macro F1, 5-fold CV, Confusion Matrix, Importances
├── database/
│   ├── __init__.py
│   ├── db.py                           # SQLite schema, CRUD, history log, demo seeding/clearing
│   └── hospital_triage.db              # SQLite database (auto-created & seeded on startup)
└── frontend/
    ├── templates/
    │   └── index.html                  # Complete 6-page healthcare web interface
    └── static/
        ├── css/
        │   └── styles.css              # Modern white/light-blue/teal responsive healthcare theme
        └── js/
            ├── vendor/
            │   └── chart.umd.min.js    # Offline-ready Chart.js library
            └── app.js                  # Interactive frontend controller connected to Flask API
```

---

## 4. Application Pages & Features

1. **Page 1 — Hospital Administrator Login**
   - Secure session-based login with password hashing.
   - Pre-configured demo accounts (with one-click autofill buttons):
     - `admin` / `admin123` *(Chief Triage Administrator)*
     - `triage` / `hospital2026` *(Emergency Duty Officer)*
2. **Page 2 — Emergency Triage Dashboard**
   - Live KPI cards: Total Registered, Critical, High, Moderate, Low, Waiting, Under Treatment, and Attended.
   - Interactive Chart.js visualizations: Priority Distribution Doughnut Chart & Status-by-Priority Stacked Bar Chart.
   - Critical Patient Emergency Alert Banner + Top Priority Waiting List preview with one-click dequeue.
3. **Page 3 — Register New Patient**
   - Auto-generated sequential Patient ID (`PAT-YYYY-XXXX`).
   - Structured symptom selector chips + custom symptoms + validated vital signs with normal-range hints.
   - Quick demo case preset buttons (`Critical`, `High`, `Moderate`, `Low`) for fast classroom presentations.
   - Instant ML prediction result card with predicted priority, confidence %, 4-class probabilities, explanation, and exact queue rank.
4. **Page 4 — Patient Priority Queue**
   - Powered by `PatientPriorityQueue` (`heapq` min-heap).
   - Tabs for **Waiting List**, **Active Queue**, **All Patients**, and **Patient History (Attended)**.
   - Search by Patient Name, ID, or Symptoms; filter by Priority and Status.
   - **"Call Next Urgent Patient (Dequeue)"** pops the highest-priority waiting patient and moves them to *Under Treatment*.
   - **Download CSV** exports all prioritized patient records.
5. **Page 5 — Patient Details**
   - Complete vital-sign breakdown with Normal / Elevated / Critical visual indicators.
   - ML predicted severity, model confidence, class probability distribution, and detailed **Reason for Classification**.
   - One-click status updates (**Waiting**, **Under Treatment**, **Attended**) with optional notes and full SQLite **Status History Timeline**.
6. **Page 6 — Machine Learning Prediction & Model Insights**
   - Interactive **What-If ML Severity Simulator** to test simulated vital signs live without adding records.
   - Live model metrics: Test Accuracy, Macro F1-Score, 5-Fold Cross-Validation, Feature Importance Bar Chart, 4×4 Confusion Matrix, and per-class Precision/Recall/F1 table.
   - **Retrain Model** button to regenerate synthetic data and retrain Scikit-learn on demand.

---

## 5. Installation & Execution Instructions

### Option A: Quick Start (Pre-configured Virtual Environment)

A Python virtual environment (`.venv`) with all dependencies and the trained ML model is already set up in `D:\HospitalEmergencyPrioritization`:

1. Double-click **`run.bat`** inside `D:\HospitalEmergencyPrioritization`, **OR** open PowerShell/Command Prompt:
   ```powershell
   cd D:\HospitalEmergencyPrioritization
   .\.venv\Scripts\python.exe app.py
   ```
2. Open your browser and visit:
   ```
   http://127.0.0.1:5000
   ```
3. Sign in with **`admin`** / **`admin123`**.

### Option B: Fresh Installation on Any Machine

```powershell
cd D:\HospitalEmergencyPrioritization
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# (Optional) Regenerate synthetic dataset and retrain Scikit-learn model
python -m model.train_model

# Start the Flask web application
python app.py
```

### Option C: Deploy Free Online on Render.com (Get a Public Shareable Link)

This repository is pre-configured for **Render.com** with `render.yaml`, `Procfile`, `gunicorn`, and `/health` check:

1. Create a free public repository on [GitHub](https://github.com/new) (e.g., `hospital-emergency-prioritization`).
2. Push this project folder from PowerShell:
   ```powershell
   cd D:\HospitalEmergencyPrioritization
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
   git push -u origin main
   ```
3. Go to [Render.com](https://render.com) and sign in with GitHub.
4. Click **New + → Blueprint** (uses `render.yaml` automatically) **OR** **New + → Web Service**:
   - **Repository:** Select your GitHub repository
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt && python -m model.train_model`
   - **Start Command:** `gunicorn app:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT`
   - **Instance Type:** Free
5. Click **Create Web Service** and wait 2–4 minutes for the build to finish.
6. Share your live public URL (`https://<your-service-name>.onrender.com`) with anyone!

> *Note on Render Free Tier:* The service sleeps after 15 minutes of inactivity and wakes up automatically (~30–50 seconds on the first visit). Demo patients are automatically re-seeded if the container restarts.

---

## 6. Presentation Demo Walkthrough

1. **Login Page:** Highlight the academic disclaimer and click `admin / admin123` to sign in.
2. **Dashboard:** Show the 10 preloaded simulated demo patients, live Critical Emergency Alert Banner, KPI cards, and Chart.js visualizations.
3. **Register New Patient:** Click **"Critical Case"** quick-fill (or enter custom vitals), click **Submit Patient**, and show the instant ML severity prediction, confidence score, emergency alert notification, and automatic jump to the top of the Priority Queue.
4. **Priority Queue:** Show that Critical patients appear ahead of High, Moderate, and Low patients, and demonstrate **FIFO arrival-time tie-breaking** among patients in the same tier. Filter by priority, search by name/ID, or click **"Call Next Urgent Patient (Dequeue)"**.
5. **Patient Details:** Click any patient row to display complete vitals, explainable classification reasoning, status history timeline, and update their status to **Under Treatment** or **Attended**.
6. **ML Prediction:** Open the **ML Prediction** tab to showcase the live Scikit-learn simulator, Feature Importances, and Confusion Matrix.
7. **Data Management:** Demonstrate **Export CSV**, **Clear Demo Data**, and **Load Demo Data**.
