@echo off
setlocal

set PYTHONUTF8=1
set APP_NAME=SilverFaceWeb

if not exist "frontend\index.html" (
  echo.
  echo Missing frontend\index.html.
  echo.
  pause
  exit /b 1
)

python -c "import cv2, numpy, mediapipe, pyautogui, flask; print('Runtime imports: OK')"
if errorlevel 1 (
  echo.
  echo Runtime import check failed. Install dependencies before packaging.
  echo Run: python -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

python -m PyInstaller --noconfirm --clean --onefile ^
  --name %APP_NAME% ^
  --add-data "frontend;frontend" ^
  --collect-all cv2 ^
  --collect-all mediapipe ^
  --collect-all flask ^
  web_app.py

echo.
echo Build finished. Run dist\%APP_NAME%.exe and open http://127.0.0.1:7860
pause
