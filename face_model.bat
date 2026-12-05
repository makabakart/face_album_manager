@echo off
rem Thin wrapper around: python -m app.tools.face_model
rem Works for export / classify / evaluate / calibrate / versions / readiness / ...
setlocal
cd /d "%~dp0"

set "PROJECT=%CD%"
set "PY=%PROJECT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%PROJECT%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

"%PY%" -m app.tools.face_model %*
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
