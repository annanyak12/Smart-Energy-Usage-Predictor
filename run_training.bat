@echo off
REM Cleans the full dataset and trains the model. Run from the project folder.
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo Creating virtual environment ...
  python -m venv .venv || goto :err
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt || goto :err
) else (
  call .venv\Scripts\activate.bat
)
python -m src.train_model %*
if errorlevel 1 goto :err
echo.
echo Training finished. Now run run_dashboard.bat
pause
exit /b 0
:err
echo.
echo Something failed - read the message above. See README.md "Troubleshooting".
pause
exit /b 1
