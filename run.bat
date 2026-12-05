@echo off
rem FaceAlbumManager launcher for Windows.
rem Creates nothing: run setup.bat once, then keep this window open while using the app.
setlocal
title FaceAlbumManager
cd /d "%~dp0"

set "PROJECT=%CD%"
set "PY=%PROJECT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%PROJECT%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined FAM_HOST set "FAM_HOST=127.0.0.1"
if not defined FAM_PORT set "FAM_PORT=8765"
if not defined FAM_PORT_END set "FAM_PORT_END=8799"
if not defined FAM_KEEP_WINDOW set "FAM_KEEP_WINDOW=1"

echo Starting FaceAlbumManager...
echo Project: %PROJECT%
echo The launcher probes ports %FAM_PORT%-%FAM_PORT_END%, then verifies the page before opening a browser.
echo.
echo Running read-only startup preflight...
"%PY%" -m app.tools.startup_doctor --host "%FAM_HOST%" --start-port %FAM_PORT% --stop-port %FAM_PORT_END% --limit 12
if errorlevel 1 (
  echo Startup preflight did not find a usable port.
  echo Close the process using the configured ports, or set FAM_PORT / FAM_PORT_END to a free range.
  if "%FAM_KEEP_WINDOW%"=="1" pause
  exit /b 1
)
echo.
"%PY%" -m app.serve
if errorlevel 1 (
  echo FaceAlbumManager failed to start.
  echo Re-run the diagnostic:
  echo   "%PY%" -m app.tools.startup_doctor --host "%FAM_HOST%" --start-port %FAM_PORT% --stop-port %FAM_PORT_END% --limit 12
  echo Then check logs\startup.log and data\server.json.
  if "%FAM_KEEP_WINDOW%"=="1" pause
  exit /b 1
)

if "%FAM_KEEP_WINDOW%"=="1" (
  echo.
  echo Launcher finished. If the browser did not open, use the Manual URL printed above.
  pause
)

endlocal
