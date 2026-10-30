@echo off
title Launch Quantum Cancer Discovery Platform
echo =========================================================================
echo    Launching Quantum Cancer Therapeutics Discovery Prototype
echo =========================================================================
echo.
cd /d "%~dp0"
echo 1. Launching FastAPI REST backend in background...
start "FastAPI Server (Port 8000)" cmd /c "python main_api.py"
timeout /t 3 /nobreak >nul
echo 2. Launching Streamlit Web User Interface...
start "Streamlit UI (Port 8501)" cmd /c "python -m streamlit run app.py --server.port 8501"
echo.
echo Platform successfully initiated!
echo Streamlit UI: http://localhost:8501
echo REST API Docs: http://localhost:8000/docs
echo.
pause
