"""
Root Launcher for Intelligent Hospital Emergency Patient Prioritization System.

Run locally with:
    python app.py
"""

from backend.server import app

if __name__ == "__main__":
    print("=" * 68)
    print("  Intelligent Hospital Emergency Patient Prioritization System")
    print("  Academic Simulation Prototype — Not for real medical triage")
    print("  Running at: http://127.0.0.1:5000")
    print("=" * 68)
    app.run(host="127.0.0.1", port=5000, debug=False)
