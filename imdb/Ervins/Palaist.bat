@echo off
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto beigas
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto beigas
)
".venv\Scripts\python.exe" bots.py --gui
if not errorlevel 1 exit /b 0
:beigas
pause
