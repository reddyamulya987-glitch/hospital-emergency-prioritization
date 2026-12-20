@echo off
title MediQueue AI - Cloudflare Public Tunnel Launcher
cd /d "%~dp0"
echo ====================================================================
echo   MediQueue AI - Local Flask + Cloudflare Tunnel Public Link
echo   Academic Simulation Prototype (Not for real medical triage)
echo ====================================================================
echo Starting Flask server on http://127.0.0.1:5000 ...
start "MediQueue AI Flask Server" cmd /c "D:\HospitalEmergencyPrioritization\.venv\Scripts\python.exe app.py"
timeout /t 4 /nobreak >nul
echo Starting Cloudflare Tunnel (copy the https://....trycloudflare.com link below)...
cloudflared tunnel --url http://127.0.0.1:5000
pause
