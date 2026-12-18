@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run Install_V3.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe -m streamlit run landsat_v3\app.py --server.port 8503 --server.address localhost
pause
