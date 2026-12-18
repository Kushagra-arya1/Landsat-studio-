@echo off
setlocal
cd /d "%~dp0"
title Landsat Studio Setup

echo Checking Python versions...
py -3.14 --version || goto FAILED
py -3.11 --version || goto FAILED

call :INSTALL ".venv" "3.14" "requirements_v1_v2.lock.txt" || goto FAILED

call :INSTALL "Landsat_Studio_V3_Accuracy\Landsat_Studio_V3\.venv" "3.11" "requirements_v3.lock.txt" || goto FAILED

call :INSTALL "Landsat_Studio_V4\.venv" "3.11" "requirements_v4.lock.txt" || goto FAILED

echo.
echo Python dependency setup completed.
echo Configure datasets and models before running Start_Landsat.bat
pause
exit /b 0

:INSTALL
if not exist "%~3" exit /b 1

if exist "%~1\" (
    if not exist "%~1\.landsat_setup_managed" (
        echo Existing environment protected: %~1
        echo Run setup on a fresh project copy.
        exit /b 1
    )
) else (
    mkdir "%~1" || exit /b 1
    type nul > "%~1\.landsat_setup_managed"
)

if not exist "%~1\Scripts\python.exe" (
    py -%~2 -m venv "%~1" || exit /b 1
)

"%~1\Scripts\python.exe" -m pip install -r "%~3" || exit /b 1
"%~1\Scripts\python.exe" -m pip check || exit /b 1
exit /b 0

:FAILED
echo Setup stopped. Check the error above.
pause
exit /b 1
