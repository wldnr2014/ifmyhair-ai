@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Create a Python virtual environment and install requirements-app.txt first.
  pause
  exit /b 1
)
venv\Scripts\python.exe app.py
