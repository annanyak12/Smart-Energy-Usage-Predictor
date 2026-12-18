@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo No virtual environment found. Run run_training.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
streamlit run dashboard_final.py
pause
