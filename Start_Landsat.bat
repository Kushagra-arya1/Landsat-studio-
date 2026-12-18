@echo off
cd /d "%~dp0"
title Landsat Studio Launcher
color 0B

:MENU
cls
echo ==========================================
echo           LANDSAT STUDIO
echo ==========================================
echo.
echo  1. V1 - Satellite Image Processing
echo  2. V2 - Image Mosaicking
echo  3. V3 - AI/ML Classification
echo  4. V4 - Terrain and Hydrology
echo  5. Exit
echo.
echo ==========================================

choice /c 12345 /n /m "Select version: "

if errorlevel 5 exit /b
if errorlevel 4 goto V4
if errorlevel 3 goto V3
if errorlevel 2 goto V2
if errorlevel 1 goto V1

:V1
".venv\Scripts\python.exe" -m streamlit run "landsat_web\app.py" --server.port 8501 --server.address localhost
pause
goto MENU

:V2
".venv\Scripts\python.exe" -m streamlit run "Landsat_Studio_V2\landsat_v2\app.py" --server.port 8502 --server.address localhost
pause
goto MENU

:V3
call "%~dp0Landsat_Studio_V3_Accuracy\Landsat_Studio_V3\Start_V3.bat"
cd /d "%~dp0"
goto MENU

:V4
cd /d "%~dp0Landsat_Studio_V4"
".venv\Scripts\python.exe" -m streamlit run "landsat_v4\app.py" --server.port 8504 --server.address localhost
cd /d "%~dp0"
pause
goto MENU
