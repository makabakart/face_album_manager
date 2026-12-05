@echo off
rem Foreground service mode (no launcher, no browser). Useful for Task Scheduler.
setlocal
cd /d "%~dp0"

set "PROJECT=%CD%"
set "PY=%PROJECT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%PROJECT%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "FAM_DISABLE_AUTO_SCAN=1"
if not defined FAM_SERVICE_HOST set "FAM_SERVICE_HOST=127.0.0.1"
if not defined FAM_SERVICE_PORT set "FAM_SERVICE_PORT=8765"

"%PY%" -m uvicorn app.main:app --host "%FAM_SERVICE_HOST%" --port "%FAM_SERVICE_PORT%" --log-level warning
exit /b %ERRORLEVEL%
