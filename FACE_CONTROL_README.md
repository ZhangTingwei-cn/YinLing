# Silver Face Control

This is the focused silver-economy demo module for face-based interaction.

## Run

```powershell
python face_control.py --self-test
python face_control.py
```

If you only want to show the visual recognition layer and avoid moving the mouse:

```powershell
python face_control.py --demo-safe
```

## Web UI

The web application now uses MediaPipe as its default local face-landmark
engine. It does not need the dlib 68-point `.dat` model file:

```powershell
python -m pip install -r requirements.txt
python web_app.py --open
```

Start the local web version:

```powershell
python web_app.py --open
```

Or double-click/run:

```powershell
run_web.bat
```

Then open:

```text
http://127.0.0.1:7860
```

The page in `frontend/index.html` calls the Python backend APIs:

- `/api/status`
- `/api/camera-check`
- `/api/start`
- `/api/stop`
- `/api/camera-frame.jpg`
- `/api/camera-stream.mjpg`

Click `开始识别` in the web page to start the local OpenCV/MediaPipe recognition
stream. Web mode is display-first and will not move or click the mouse. The
web camera view uses a clean overlay and MJPEG streaming for smoother display.

The primary workflow is: start recognition, calibrate head position, practice
blink actions, then enter the elder-friendly home screen. To use the legacy
dlib engine for comparison, run `python web_app.py --engine dlib --open`.

The web UI also includes a face-control demonstration layer:

- The left navigation is simplified for roadshow use: common elder workflows
  stay visible, while secondary/demo pages are under `更多页面`.
- The `字号` controls switch between standard, large, and extra-large text and
  remember the user's choice in the browser.
- `语音控制`: uses the browser speech-recognition API. In Chrome/Edge, click it
  and say commands such as `视频通话`, `看新闻`, `启动摄像头`, `开启面控`,
  `放大字体`, `特大字号`, `向下`, or `关闭面控`.
- `面控指针`: shows a visible cursor controlled by head movement in the page.
- Blink once: clicks the item under the face cursor.
- Blink twice quickly: triggers a double-click action.
- `滚轮`: uses upward/downward gaze to scroll the current page.
- `系统鼠标`: optional real OS mouse control through `pyautogui`; keep it off
  during normal demos unless you are deliberately testing system-level control.

## Required model file

This section only applies to the legacy `face_control.py` program or the
optional `--engine dlib` mode. The default web application does not require it.

Download and unzip:

```text
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
```

Put `shape_predictor_68_face_landmarks.dat` next to `face_control.py`.

## Windows dlib note

On Windows, `dlib` often fails on Python 3.12 because pip tries to compile it
locally. The most reliable setup for this demo is Python 3.10 or 3.11.

Recommended Conda setup on Windows:

```powershell
conda env update -f environment.yml --prune
conda activate GC
python face_control.py --self-test
```

If you already have the `GC` Conda environment active, install the compiled
`dlib` package and the rest of the runtime packages from conda-forge:

```powershell
conda activate GC
conda install -c conda-forge dlib opencv numpy pyautogui pyinstaller
python face_control.py --self-test
```

Do not keep rerunning `pip install -r requirements.txt` in the Conda environment
unless the self-test still says a non-dlib package is missing.

For a normal Python venv, use Python 3.10/3.11 and only try pip `dlib` after
installing official CMake and Microsoft C++ Build Tools:

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\Activate.ps1
$env:PYTHONUTF8="1"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-pip-with-dlib.txt
```

If pip reports `CMake is not installed`, prefer the Conda route above unless
you really want to install local build tools.

## Controls

- Mouth open and hold: activate or pause the system.
- Head movement: move the mouse when active.
- Eye gaze to screen edge: snap the pointer to a nearby edge zone when active.
- Blink click: off by default. Press `B` to enable it during testing.
- `Space`: activate or pause.
- `C`: recenter head pose.
- `S`: toggle eye snap.
- `Q` or `Esc`: quit.

## Package

On the roadshow laptop, use the active Python/Conda environment that already
passes `python face_control.py --self-test`.

Single-file executable:

```powershell
build_face_control.bat
```

The executable will be generated at `dist\SilverFaceControl.exe`.

Folder package, usually faster to start and easier to debug:

```powershell
build_face_control_folder.bat
```

Open `dist\SilverFaceControl\SilverFaceControl.exe`.

Web executable:

```powershell
build_web_app.bat
```

Run `dist\SilverFaceWeb.exe`, then open `http://127.0.0.1:7860`.

Packaging notes:

- Build on Windows 64-bit if the target machines are Windows 64-bit.
- The single-file `.exe` can be large because it includes Python, OpenCV, dlib,
  pyautogui, and the 68-point landmark model.
- First launch may be slower because PyInstaller extracts files to a temporary
  folder.
- Target machines still need a working camera driver and permission to access
  the camera.
- If another machine blocks the app, check Windows Defender/antivirus and
  camera privacy settings first.
