import argparse
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

import face_control
import mediapipe_control


ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
INDEX_FILE = FRONTEND_DIR / "index.html"


def display_angle(value: float) -> float:
    while value > 90.0:
        value -= 180.0
    while value < -90.0:
        value += 180.0
    return value


class WebFaceService:
    def __init__(self, camera_index: int = 0, engine: str = "mediapipe"):
        self.camera_index = camera_index
        self.engine = engine
        self.active_engine = engine
        self.mode = "demo"
        self.running = False
        self.camera_error = ""
        self.message = "Demo 模式就绪"
        self.controller = None
        self.capture = None
        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.last_jpeg = None
        self.started_at = time.time()
        self.stream_fps = 24
        self.jpeg_quality = 72
        self.control_enabled = False
        self.real_mouse_enabled = False
        self.click_enabled = True
        self.double_click_enabled = True
        self.scroll_enabled = True

    def _selected_engine(self):
        """Keep the roadshow usable when the new optional package is unavailable."""
        if self.engine != "mediapipe" or not mediapipe_control.find_missing_dependencies():
            return self.engine

        dlib_ready = not face_control.find_missing_dependencies()
        has_model = face_control.resource_path(face_control.MODEL_FILE).exists()
        return "dlib" if dlib_ready and has_model else "mediapipe"

    def _backend(self, selected_engine: str):
        return mediapipe_control if selected_engine == "mediapipe" else face_control

    def check_ready(self):
        selected_engine = self._selected_engine()
        backend = self._backend(selected_engine)
        missing = backend.find_missing_dependencies()
        model_path = face_control.resource_path(face_control.MODEL_FILE)
        needs_dlib_model = selected_engine == "dlib"
        if needs_dlib_model and not model_path.exists():
            missing.append(face_control.MODEL_FILE)
        return {
            "ready": not missing and (not needs_dlib_model or model_path.exists()),
            "missing": missing,
            "engine": selected_engine,
            "requestedEngine": self.engine,
            "usingFallback": selected_engine != self.engine,
            "modelPath": str(model_path) if needs_dlib_model and model_path.exists() else "",
        }

    def start_demo(self):
        self.stop()
        with self.lock:
            self.mode = "demo"
            self.running = True
            self.camera_error = ""
            self.message = "Demo 模式已启动，可浏览前端流程"
            self.started_at = time.time()
        return self.status()

    def start_camera(self):
        ready = self.check_ready()
        if not ready["ready"]:
            with self.lock:
                self.mode = "demo"
                self.running = False
                self.camera_error = "依赖或模型未就绪：" + "、".join(ready["missing"])
                self.message = self.camera_error
            return self.status()

        self.stop()

        import cv2

        args = argparse.Namespace(camera=self.camera_index, demo_safe=True, clean_overlay=True)
        selected_engine = ready["engine"]
        try:
            controller = (
                mediapipe_control.MediaPipeFaceController(args)
                if selected_engine == "mediapipe"
                else face_control.FaceController(args)
            )
        except Exception as exc:
            with self.lock:
                self.mode = "demo"
                self.running = False
                self.camera_error = f"无法启动 {selected_engine} 识别引擎：{exc}"
                self.message = self.camera_error
            return self.status()
        controller.config.detection_scale = 0.42
        controller.config.target_fps = self.stream_fps
        controller.config.head_dead_zone = 0.85
        controller.config.head_sensitivity = 1.45
        controller.config.head_smoothing = 0.36
        controller.config.max_move_per_frame = 14
        controller.config.blink_ear_threshold = 0.25
        controller.config.blink_consecutive_frames = 1
        controller.config.blink_click_cooldown = 0.42
        controller.config.double_blink_window = 0.9
        controller.mouth_toggle_enabled = False
        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            with self.lock:
                self.mode = "demo"
                self.running = False
                self.camera_error = f"无法打开摄像头 {self.camera_index}，请检查权限和占用情况"
                self.message = self.camera_error
            return self.status()

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, controller.config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, controller.config.frame_height)
        capture.set(cv2.CAP_PROP_FPS, controller.config.target_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.controller = controller
        self.active_engine = selected_engine
        self.capture = capture
        self.stop_event.clear()
        with self.lock:
            self.mode = "camera"
            self.running = True
            self.camera_error = ""
            self.message = "Camera 模式已启动"
            self.started_at = time.time()
            self.last_jpeg = None

        self.thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.thread.start()
        return self.status()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        self.thread = None
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:
                pass
        self.capture = None
        controller = self.controller
        self.controller = None
        if controller is not None and hasattr(controller, "close"):
            try:
                controller.close()
            except Exception:
                pass
        with self.lock:
            self.running = False
            self.last_jpeg = None
            if self.mode == "camera":
                self.message = "识别服务已暂停"

    def _camera_loop(self):
        import cv2

        frame_interval = 1.0 / max(1, self.stream_fps)
        while not self.stop_event.is_set():
            loop_started = time.time()
            ok, frame = self.capture.read() if self.capture is not None else (False, None)
            if not ok or frame is None:
                with self.lock:
                    self.camera_error = "摄像头画面读取失败"
                    self.message = self.camera_error
                time.sleep(0.08)
                continue

            try:
                self.controller.active = self.real_mouse_enabled
                self.controller.blink_click = self.click_enabled and self.real_mouse_enabled
                self.controller.double_blink_click = self.double_click_enabled and self.real_mouse_enabled
                self.controller.scroll_control = self.scroll_enabled and self.real_mouse_enabled
                self.controller.mouth_toggle_enabled = False
                processed = self.controller.process_frame(frame)
                ok, encoded = cv2.imencode(".jpg", processed, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    with self.lock:
                        self.last_jpeg = encoded.tobytes()
                        self.camera_error = ""
                        self.message = "Camera 识别运行中"
            except Exception as exc:
                with self.lock:
                    self.camera_error = f"识别处理异常：{exc}"
                    self.message = self.camera_error
                time.sleep(0.1)

            elapsed = time.time() - loop_started
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    def status(self):
        controller = self.controller
        with self.lock:
            uptime_minutes = max(0, int((time.time() - self.started_at) / 60))
            face_detected = bool(controller.last_face_detected) if controller else False
            failed = int(controller.failed_detections) if controller else 0
            blink_count = int(controller.blink_total) if controller else 0
            recognition_rate = 92 if face_detected else 78
            if controller:
                recognition_rate = max(55, min(99, int(96 - min(failed, 40))))

            return {
                "mode": self.mode,
                "engine": self.active_engine if self.running else self._selected_engine(),
                "running": self.running,
                "systemActive": self.control_enabled,
                "controlEnabled": self.control_enabled,
                "realMouseEnabled": self.real_mouse_enabled,
                "clickEnabled": self.click_enabled,
                "doubleClickEnabled": self.double_click_enabled,
                "scrollEnabled": self.scroll_enabled,
                "cameraFrameAvailable": self.last_jpeg is not None,
                "cameraError": self.camera_error,
                "message": self.message,
                "faceDetected": face_detected,
                "blinkCount": blink_count,
                "doubleClickCount": int(controller.double_click_total) if controller else 0,
                "scrollCount": int(controller.scroll_total) if controller else 0,
                "cursorDx": round(float(controller.last_dx), 2) if controller else 0,
                "cursorDy": round(float(controller.last_dy), 2) if controller else 0,
                "gazeDirection": controller.gaze_direction if controller else "center",
                "lastAction": controller.last_action if controller else "idle",
                "pitch": f"{display_angle(controller.last_pitch):+.1f}" if controller else "0.0",
                "yaw": f"{display_angle(controller.last_yaw):+.1f}" if controller else "0.0",
                "roll": f"{display_angle(controller.last_roll):+.1f}" if controller else "0.0",
                "mouthShape": controller.last_mouth_shape if controller else "closed",
                "recognitionRate": recognition_rate,
                "trainingMinutes": max(1, uptime_minutes),
                "successClicks": blink_count,
                "falseTouches": 0,
                "failedDetections": failed,
                "calibrationState": (
                    "已校准" if controller and controller.base_pitch is not None else "待校准"
                ),
            }

    def configure_control(self, data):
        with self.lock:
            requested_engine = data.get("engine")
            if requested_engine in ("mediapipe", "dlib") and not self.running:
                self.engine = requested_engine
                self.active_engine = self._selected_engine()
            if "controlEnabled" in data:
                self.control_enabled = bool(data["controlEnabled"])
            if "realMouseEnabled" in data:
                self.real_mouse_enabled = bool(data["realMouseEnabled"])
            if "clickEnabled" in data:
                self.click_enabled = bool(data["clickEnabled"])
            if "doubleClickEnabled" in data:
                self.double_click_enabled = bool(data["doubleClickEnabled"])
            if "scrollEnabled" in data:
                self.scroll_enabled = bool(data["scrollEnabled"])
            if not self.control_enabled:
                self.real_mouse_enabled = False
            self.message = "面控已开启" if self.control_enabled else "面控已关闭"
        return self.status()

    def recenter(self):
        controller = self.controller
        if controller is None:
            return self.status()
        with self.lock:
            if hasattr(controller, "recenter_next_face"):
                controller.recenter_next_face()
            else:
                controller.base_pitch = None
                controller.base_yaw = None
                controller.base_roll = None
                controller.smooth_dx = 0.0
                controller.smooth_dy = 0.0
                controller.status_message = "Calibrating"
            self.message = "请正视摄像头，正在校准"
        return self.status()

    def latest_frame(self):
        with self.lock:
            return self.last_jpeg

    def stream_frames(self):
        boundary = b"--frame\r\n"
        delay = 1.0 / max(1, self.stream_fps)
        while True:
            frame = self.latest_frame()
            if frame is None:
                time.sleep(0.08)
                continue
            yield boundary
            yield b"Content-Type: image/jpeg\r\n"
            yield f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
            yield frame
            yield b"\r\n"
            time.sleep(delay)


service = WebFaceService()
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/status")
def api_status():
    return jsonify(service.status())


@app.get("/api/camera-check")
def api_camera_check():
    result = service.check_ready()
    if service.mode == "camera" and service.running:
        result["ready"] = True
        result["cameraOpen"] = True
        return jsonify(result)

    if result["ready"]:
        try:
            import cv2

            cap = cv2.VideoCapture(service.camera_index)
            result["cameraOpen"] = bool(cap.isOpened())
            cap.release()
            if not result["cameraOpen"]:
                result["ready"] = False
                result["missing"] = ["camera"]
        except Exception as exc:
            result["ready"] = False
            result["missing"] = [f"camera: {exc}"]
    return jsonify(result)


@app.post("/api/start")
def api_start():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "demo")
    if mode == "camera":
        return jsonify(service.start_camera())
    return jsonify(service.start_demo())


@app.post("/api/stop")
def api_stop():
    service.stop()
    return jsonify(service.status())


@app.post("/api/control")
def api_control():
    data = request.get_json(silent=True) or {}
    return jsonify(service.configure_control(data))


@app.post("/api/recenter")
def api_recenter():
    return jsonify(service.recenter())


@app.get("/api/camera-frame.jpg")
def api_camera_frame():
    frame = service.latest_frame()
    if frame is None:
        return Response(status=204)
    return Response(frame, mimetype="image/jpeg")


@app.get("/api/camera-stream.mjpg")
def api_camera_stream():
    return Response(
        service.stream_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/devices")
def api_devices():
    return jsonify(
        [
            {"id": "A-01", "location": "居家客厅", "user": "王爷爷", "status": "正常", "version": "V2.2"},
            {"id": "A-02", "location": "社区康养站", "user": "刘奶奶", "status": "正常", "version": "V2.2"},
            {"id": "B-07", "location": "养老机构活动室", "user": "公共设备", "status": "维护中", "version": "V2.1"},
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Silver Face Control Web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--engine", choices=("mediapipe", "dlib"), default="mediapipe")
    parser.add_argument("--open", action="store_true", help="open browser automatically")
    return parser.parse_args()


def main():
    args = parse_args()
    service.camera_index = args.camera
    service.engine = args.engine
    service.active_engine = args.engine
    if not INDEX_FILE.exists():
        raise SystemExit(f"Missing frontend file: {INDEX_FILE}")

    url = f"http://{args.host}:{args.port}"
    if args.open:
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"Silver Face Control Web: {url}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
