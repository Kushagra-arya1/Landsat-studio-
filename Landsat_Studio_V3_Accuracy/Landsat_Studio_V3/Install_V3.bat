@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
.venv\Scripts\python.exe -m pip install -r landsat_v3\requirements.txt
if errorlevel 1 goto fail
echo Installation completed.
pause
exit /b 0
:fail
echo Installation failed. Install 64-bit Python 3.11 from python.org and retry.
pause
exit /b 1
