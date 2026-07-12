@echo off
setlocal

set PYTHONUTF8=1
set APP_NAME=SilverFaceControl
set MODEL_FILE=shape_predictor_68_face_landmarks.dat

if not exist "%MODEL_FILE%" (
  echo.
  echo Missing %MODEL_FILE%.
  echo Put the dlib 68-point model file in this folder before packaging.
  echo.
  pause
  exit /b 1
)

python -c "import sys; raise SystemExit(0 if sys.version_info < (3, 12) else 1)" >nul 2>nul
if errorlevel 1 (
  echo.
  echo Warning: dlib is difficult to install on Windows Python 3.12+.
  echo Recommended: use Python 3.10 or 3.11 for this project.
  echo.
)

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -c "import dlib" >nul 2>nul
if errorlevel 1 (
  echo.
  echo dlib is not installed in this Python environment.
  echo If you are using Conda, run:
  echo   conda install -c conda-forge dlib
  echo.
  pause
  exit /b 1
)

python -c "import cv2, numpy, dlib, pyautogui; print('Runtime imports: OK')"
if errorlevel 1 (
  echo.
  echo Runtime import check failed. Fix the Python environment before packaging.
  echo.
  pause
  exit /b 1
)

python -m PyInstaller --noconfirm --clean --onefile --windowed ^
  --name %APP_NAME% ^
  --add-data "%MODEL_FILE%;." ^
  --collect-all cv2 ^
  --collect-all dlib ^
  face_control.py

echo.
echo Build finished. Check dist\%APP_NAME%.exe
pause
