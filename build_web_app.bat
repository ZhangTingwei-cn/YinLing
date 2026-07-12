@echo off
setlocal

set PYTHONUTF8=1
set APP_NAME=SilverFaceWeb
set MODEL_FILE=shape_predictor_68_face_landmarks.dat

if not exist "%MODEL_FILE%" (
  echo.
  echo Missing %MODEL_FILE%.
  echo Put the dlib 68-point model file in this folder before packaging.
  echo.
  pause
  exit /b 1
)

if not exist "frontend\index.html" (
  echo.
  echo Missing frontend\index.html.
  echo.
  pause
  exit /b 1
)

python -c "import cv2, numpy, dlib, pyautogui, flask; print('Runtime imports: OK')"
if errorlevel 1 (
  echo.
  echo Runtime import check failed. Install dependencies before packaging.
  echo Conda recommended:
  echo   conda install -c conda-forge dlib opencv numpy pyautogui pyinstaller flask
  echo.
  pause
  exit /b 1
)

python -m PyInstaller --noconfirm --clean --onefile ^
  --name %APP_NAME% ^
  --add-data "%MODEL_FILE%;." ^
  --add-data "frontend;frontend" ^
  --collect-all cv2 ^
  --collect-all dlib ^
  --collect-all flask ^
  web_app.py

echo.
echo Build finished. Run dist\%APP_NAME%.exe and open http://127.0.0.1:7860
pause
