@echo off
title Hand Tracking Filter - Flying Love ^& High-FPS Async
cd /d "%~dp0"

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0hand_tracking_filter.py" %*
) else if exist "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" "%~dp0hand_tracking_filter.py" %*
) else if exist "%~dp0..\venv\Scripts\python.exe" (
    "%~dp0..\venv\Scripts\python.exe" "%~dp0hand_tracking_filter.py" %*
) else (
    python "%~dp0hand_tracking_filter.py" %*
)

if errorlevel 1 (
    echo.
    echo [ERROR] Program berhenti dengan kode error %errorlevel%.
    pause
)
