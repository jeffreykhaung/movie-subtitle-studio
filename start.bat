@echo off
REM Movie Subtitle Studio - Windows starter.
REM Double-click this file: it creates a venv on first run, installs
REM dependencies, then starts the web server on http://0.0.0.0:8000
REM Open it from your phone on the same Wi-Fi at http://<PC-IP>:8000
REM (find the IP with: ipconfig)

setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not on PATH.
    echo Install Python 3.12 from https://www.python.org/downloads/ and tick
    echo "Add python.exe to PATH" during setup, then run this file again.
    pause
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo FFmpeg was not found on PATH.
    echo Install it with: winget install Gyan.FFmpeg
    echo Then close this window, open a new one, and run this file again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create the virtual environment.
        pause
        exit /b 1
    )
)

echo Installing dependencies (first run takes a few minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency install failed - see the errors above.
    pause
    exit /b 1
)

echo.
echo Starting Movie Subtitle Studio on http://0.0.0.0:8000
echo Open http://localhost:8000 on this PC, or http://^<PC-IP^>:8000 from your phone.
echo Keep this window open while you use the app. Press Ctrl+C to stop.
set HF_HUB_DISABLE_XET=1
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
pause
