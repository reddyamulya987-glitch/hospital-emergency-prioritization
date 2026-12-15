"""
Root Launcher for Intelligent Hospital Emergency Patient Prioritization System.

Run locally with:
    python app.py

Run in production (Render.com) with:
    gunicorn app:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT
"""

import os
from backend.server import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    print("=" * 68)
    print("  Intelligent Hospital Emergency Patient Prioritization System")
    print("  Academic Simulation Prototype — Not for real medical triage")
    print(f"  Running at: http://127.0.0.1:{port}")
    print("=" * 68)
    app.run(host=host, port=port, debug=False)
