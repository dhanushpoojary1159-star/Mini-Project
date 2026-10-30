@echo off
title Quantum Cancer Therapeutics Discovery - REST API Server
echo =========================================================================
echo    Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics
echo    FastAPI REST Backend Service (Swagger at http://localhost:8000/docs)
echo =========================================================================
echo.
cd /d "%~dp0"
echo Starting FastAPI REST API Server on http://localhost:8000 ...
echo.
python main_api.py
pause
