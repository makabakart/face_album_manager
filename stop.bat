@echo off
rem Stop the local FaceAlbumManager process recorded in data\server.json.
setlocal
cd /d "%~dp0"

set "PROJECT=%CD%"
set "PY=%PROJECT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%PROJECT%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

"%PY%" -m app.tools.project_control stop %*
endlocal
