@echo off
rem One-time Windows setup: creates .venv and installs the CPU runtime.
setlocal
title FaceAlbumManager setup
cd /d "%~dp0"

set "PROJECT=%CD%"
set "VENV=%PROJECT%\.venv"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
  echo Creating virtual environment in %VENV%
  python -m venv "%VENV%"
  if errorlevel 1 (
    echo Could not create the virtual environment.
    echo Install Python 3.10+ from https://www.python.org/downloads/ and make sure "python" is on PATH.
    pause
    exit /b 1
  )
)

echo Upgrading pip...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo Installing core runtime dependencies...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Installing the InsightFace face stack (CPU)...
"%PY%" -m pip install -r requirements-face.txt
if errorlevel 1 goto :failed

echo.
echo Setup complete.
echo   1. Put the buffalo_l ONNX files in models\buffalo_l (see models\README.md).
echo   2. Run run.bat
echo.
echo For NVIDIA GPU inference run setup-gpu.bat instead.
pause
exit /b 0

:failed
echo.
echo Setup failed. Fix the error above and run setup.bat again.
pause
exit /b 1
