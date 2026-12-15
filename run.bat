@echo off
title MediQueue AI - Intelligent Hospital Emergency Patient Prioritization System
cd /d "%~dp0"
echo ====================================================================
echo   MediQueue AI - Hospital Emergency Patient Prioritization System
echo   Academic Simulation Prototype (Not for real medical triage)
echo ====================================================================
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    python app.py
)
pause
