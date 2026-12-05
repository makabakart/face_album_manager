@echo off
rem Windows setup with NVIDIA GPU inference (CUDA + cuDNN runtime DLLs).
rem CPU-only users only need setup.bat.
setlocal
title FaceAlbumManager GPU setup
cd /d "%~dp0"

set "PROJECT=%CD%"
set "VENV=%PROJECT%\.venv"
set "PY=%VENV%\Scripts\python.exe"
set "CUDA_DEPS=%PROJECT%\.cuda-deps"

if not exist "%PY%" (
  echo Creating virtual environment in %VENV%
  python -m venv "%VENV%"
  if errorlevel 1 (
    echo Could not create the virtual environment. Install Python 3.10+ first.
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

echo Installing onnxruntime-gpu...
"%PY%" -m pip install onnxruntime-gpu
if errorlevel 1 goto :failed

echo Installing InsightFace without its CPU onnxruntime dependency...
"%PY%" -m pip install --no-deps insightface
if errorlevel 1 goto :failed

echo Installing InsightFace helper packages...
"%PY%" -m pip install onnx scikit-image requests tqdm easydict prettytable matplotlib
if errorlevel 1 goto :failed

echo Installing CUDA runtime DLL wheels into %CUDA_DEPS%
"%PY%" -m pip install --only-binary=:all: --upgrade --target "%CUDA_DEPS%" -r requirements-cuda.txt
if errorlevel 1 goto :failed

echo.
echo GPU setup complete.
echo   1. Put the buffalo_l ONNX files in models\buffalo_l (see models\README.md).
echo   2. Run run.bat and check the engine status in the UI.
echo If CUDA still fails to load, update your NVIDIA driver and verify with:
echo   "%PY%" -c "import onnxruntime as ort; print(ort.get_available_providers())"
pause
exit /b 0

:failed
echo.
echo GPU setup failed. Fix the error above and run setup-gpu.bat again.
pause
exit /b 1
