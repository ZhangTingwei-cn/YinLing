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

python -c "import cv2, numpy, dlib, pyautogui; print('Runtime imports: OK')"
if errorlevel 1 (
  echo.
  echo Runtime import check failed. Fix the Python environment before packaging.
  echo.
  pause
  exit /b 1
)

python -m PyInstaller --noconfirm --clean --onedir --windowed ^
  --name %APP_NAME% ^
  --add-data "%MODEL_FILE%;." ^
  --collect-all cv2 ^
  --collect-all dlib ^
  face_control.py

echo.
echo Build finished. Open dist\%APP_NAME%\%APP_NAME%.exe
pause
