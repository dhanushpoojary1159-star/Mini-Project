@echo off
title Quantum Cancer Therapeutics Discovery - Streamlit App
echo =========================================================================
echo    Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics
echo    Visvesvaraya Technological University (VTU) Mini Project
echo    Canara Engineering College - Information Science and Engineering
echo =========================================================================
echo.
cd /d "%~dp0"
echo Starting Streamlit Web Application on http://localhost:8501 ...
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
