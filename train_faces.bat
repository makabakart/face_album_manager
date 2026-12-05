@echo off
rem Labeled-folder training: python -m app.tools.labeled_train
rem Example (choose your labeled dataset folder): train_faces.bat "D:\labeled" --preflight
setlocal
cd /d "%~dp0"

set "PROJECT=%CD%"
set "PY=%PROJECT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "PYTHONPATH=%PROJECT%;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

"%PY%" -m app.tools.labeled_train %*

endlocal
