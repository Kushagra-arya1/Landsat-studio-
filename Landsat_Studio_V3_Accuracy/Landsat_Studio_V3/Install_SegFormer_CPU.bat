@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install -r landsat_v3\requirements-transformer.txt
pause
