@echo off
rem One-line offline launch (Windows):
rem   run.bat   ->   http://127.0.0.1:8000
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" -m uvicorn api.app:app --host 127.0.0.1 --port 8000