@echo off
title CardioStrat Clinical AI Command Center
cd /d "%~dp0"

echo ======================================================================
echo  Starting CardioStrat Clinical Diagnostic Dashboard...
echo ======================================================================

:: Check if virtual environment exists
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment 'venv' not found!
    echo Please run setup first or train models.
    pause
    exit /b 1
)

:: Launch browser after 2 seconds in the background
start /min cmd /c "timeout /t 2 /nobreak >nul && (start msedge --app=http://localhost:8501 || start http://localhost:8501)"

:: Start Streamlit server using venv python
echo Starting local clinical server at http://localhost:8501...
"venv\Scripts\python.exe" -m streamlit run app.py --server.headless=true --server.port=8501

pause
