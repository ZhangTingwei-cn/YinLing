import argparse
import importlib.util
import math
import sys
import time
from collections import deque
from pathlib import Path


APP_NAME = "Silver Face Control"
MODEL_FILE = "shape_predictor_68_face_landmarks.dat"

DEPENDENCIES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "dlib": "dlib",
    "pyautogui": "pyautogui",
}


class Config:
    camera_index = 0
    frame_width = 640
    frame_height = 480
    detection_scale = 0.5
    target_fps = 28

    mouth_open_threshold = 0.16
    mouth_hold_seconds = 0.45
    mouth_cooldown_seconds = 1.2

    blink_ear_threshold = 0.21
    blink_consecutive_frames = 2
    blink_click_cooldown = 0.75
    double_blink_window = 0.75

    head_dead_zone = 1.3
    head_sensitivity = 1.55
    head_smoothing = 0.22
    max_move_per_frame = 18

    gaze_dead_zone_x = 0.48
    gaze_dead_zone_y = 0.55
    gaze_hold_seconds = 1.0
    gaze_snap_cooldown = 1.1
    gaze_smoothing = 0.28
    scroll_cooldown = 0.45
    scroll_units = 4


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resource_path(name: str) -> Path:
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        bundled = Path(bundle_dir) / name
        if bundled.exists():
            return bundled
    return app_dir() / name


def find_missing_dependencies() -> list[str]:
    missing = []
    for module_name, package_name in DEPENDENCIES.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    return missing


def show_message(title: str, message: str, error: bool = False) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if error:
            messagebox.showerror(title, message)
        else:
            messagebox.showinfo(title, message)
        root.destroy()
    except Exception:
        print(f"{title}: {message}")


def runtime_self_test(probe_camera: bool = False) -> int:
    print(f"{APP_NAME} self test")
    print(f"Python: {sys.executable}")
    print(f"App dir: {app_dir()}")

    missing = find_missing_dependencies()
    if missing:
        print("Missing Python packages:")
        for package in missing:
            print(f"  - {package}")
    else:
        print("Python packages: OK")

    model_path = resource_path(MODEL_FILE)
    if model_path.exists():
        print(f"Landmark model: OK ({model_path})")
    else:
        print(f"Landmark model: MISSING ({model_path})")

    if probe_camera and "opencv-python" not in missing:
        import cv2

        cap = cv2.VideoCapture(Config.camera_index)
        opened = cap.isOpened()
        print(f"Camera {Config.camera_index}: {'OK' if opened else 'FAILED'}")
        cap.release()
    elif probe_camera:
        print("Camera probe skipped because opencv-python is missing.")

    return 1 if missing or not model_path.exists() else 0


def ensure_runtime_ready() -> bool:
    missing = find_missing_dependencies()
    model_path = resource_path(MODEL_FILE)

    problems = []
    if missing:
        problems.append("Missing Python packages:")
        problems.extend(f"  - {package}" for package in missing)
        problems.append("")
        problems.append("Install them with:")
        problems.append("  python -m pip install -r requirements.txt")

    if not model_path.exists():
        problems.append(f"Missing dlib landmark model: {MODEL_FILE}")
        problems.append("Download and unzip it from:")
        problems.append("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        problems.append(f"Put the .dat file in: {app_dir()}")

    if problems:
        message = "\n".join(problems)
        print(message)
        show_message(APP_NAME, message, error=True)
        return False

    return True


def distance(p1, p2) -> float:
    return math.hypot(float(p1[0] - p2[0]), float(p1[1] - p2[1]))


def angle_delta(current: float, baseline: float) -> float:
    return (current - baseline + 180.0) % 360.0 - 180.0


def eye_aspect_ratio(eye) -> float:
    vertical_a = distance(eye[1], eye[5])
    vertical_b = distance(eye[2], eye[4])
    horizontal = distance(eye[0], eye[3])
    if horizontal <= 0:
        return 0.0
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def mouth_open_ratio(landmarks) -> float:
    mouth_width = distance(landmarks[48], landmarks[54])
    inner_a = distance(landmarks[62], landmarks[66])
    inner_b = distance(landmarks[63], landmarks[65])
    if mouth_width <= 0:
        return 0.0
    return ((inner_a + inner_b) / 2.0) / mouth_width


def largest_face_index(rectangles) -> int:
    best_index = 0
    best_area = 0
    for index, rect in enumerate(rectangles):
        area = max(0, rect.right() - rect.left()) * max(0, rect.bottom() - rect.top())
        if area > best_area:
            best_area = area
            best_index = index
    return best_index


def rect_to_tuple(rect, scale: float) -> tuple[int, int, int, int]:
    return (
        int(rect.left() / scale),
        int(rect.top() / scale),
        int(rect.right() / scale),
        int(rect.bottom() / scale),
    )


def shape_to_np(shape, scale: float):
    import numpy as np

    points = np.zeros((68, 2), dtype="int")
    for index, point in enumerate(shape.parts()):
        points[index] = (int(point.x / scale), int(point.y / scale))
    return points


def draw_polyline(frame, points, indexes, color, closed=False, thickness=1):
    import cv2
    import numpy as np

    pts = np.array([points[i] for i in indexes], dtype=np.int32)
    cv2.polylines(frame, [pts], closed, color, thickness, cv2.LINE_AA)


def estimate_eye_gaze(gray_frame, eye_points):
    import cv2
    import numpy as np

    x, y, width, height = cv2.boundingRect(eye_points)
    if width < 8 or height < 4:
        return 0.0, 0.0, None

    pad_x = max(4, int(width * 0.25))
    pad_y = max(3, int(height * 0.5))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(gray_frame.shape[1], x + width + pad_x)
    y1 = min(gray_frame.shape[0], y + height + pad_y)

    roi = gray_frame[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0, 0.0, None

    local_eye = eye_points.copy()
    local_eye[:, 0] -= x0
    local_eye[:, 1] -= y0

    mask = np.zeros(roi.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, local_eye.astype(np.int32), 255)

    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    masked = cv2.bitwise_and(blurred, blurred, mask=mask)
    pixels = masked[mask > 0]
    if pixels.size < 10:
        return 0.0, 0.0, None

    threshold = max(20, int(np.percentile(pixels, 18)))
    _, binary = cv2.threshold(masked, threshold, 255, cv2.THRESH_BINARY_INV)
    binary = cv2.bitwise_and(binary, binary, mask=mask)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0, None

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 2:
        return 0.0, 0.0, None

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return 0.0, 0.0, None

    pupil_x = int(moments["m10"] / moments["m00"])
    pupil_y = int(moments["m01"] / moments["m00"])
    center_x = float(np.mean(local_eye[:, 0]))
    center_y = float(np.mean(local_eye[:, 1]))

    norm_x = (pupil_x - center_x) / max(1.0, width / 2.0)
    norm_y = (pupil_y - center_y) / max(1.0, height / 2.0)
    norm_x = float(np.clip(norm_x, -1.0, 1.0))
    norm_y = float(np.clip(norm_y, -1.0, 1.0))

    return norm_x, norm_y, (x0 + pupil_x, y0 + pupil_y)


def solve_head_pose(frame, landmarks):
    import cv2
    import numpy as np

    image_points = np.array(
        [
            landmarks[30],
            landmarks[8],
            landmarks[36],
            landmarks[45],
            landmarks[48],
            landmarks[54],
        ],
        dtype="double",
    )

    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ],
        dtype="double",
    )

    height, width = frame.shape[:2]
    focal_length = width
    center = (width / 2, height / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
        dtype="double",
    )
    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection = np.hstack((rotation_matrix, translation_vector))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection)
    pitch = float(euler_angles[0, 0])
    yaw = float(euler_angles[1, 0])
    roll = float(euler_angles[2, 0])

    nose_tip = tuple(image_points[0].astype(int))
    nose_end, _ = cv2.projectPoints(
        np.array([(0.0, 0.0, 700.0)]),
        rotation_vector,
        translation_vector,
        camera_matrix,
        dist_coeffs,
    )
    nose_end = tuple(nose_end[0][0].astype(int))

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "nose_tip": nose_tip,
        "nose_end": nose_end,
    }


class FaceController:
    def __init__(self, args):
        import cv2
        import dlib
        import pyautogui

        self.cv2 = cv2
        self.dlib = dlib
        self.pyautogui = pyautogui
        self.config = Config()
        self.camera_index = args.camera
        self.demo_safe = args.demo_safe
        self.clean_overlay = getattr(args, "clean_overlay", False)

        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(resource_path(MODEL_FILE)))

        self.active = False
        self.head_control = True
        self.blink_click = False
        self.double_blink_click = True
        self.scroll_control = False
        self.eye_snap = True
        self.mouth_toggle_enabled = True

        self.base_pitch = None
        self.base_yaw = None
        self.base_roll = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.last_dx = 0.0
        self.last_dy = 0.0
        self.smooth_gaze_x = 0.0
        self.smooth_gaze_y = 0.0

        self.blink_frames = 0
        self.blink_total = 0
        self.double_click_total = 0
        self.last_blink_click = 0.0
        self.last_blink_event_time = 0.0
        self.last_action = "idle"

        self.mouth_state = "closed"
        self.mouth_since = time.time()
        self.mouth_latched = False
        self.last_mouth_toggle = 0.0

        self.gaze_direction = "center"
        self.gaze_since = time.time()
        self.last_gaze_snap = 0.0
        self.last_scroll_time = 0.0
        self.scroll_total = 0
        self.gaze_trace = deque(maxlen=22)

        self.no_face_frames = 0
        self.frame_failures = 0
        self.fps = 0.0
        self.last_frame_time = time.time()
        self.status_message = "Paused"
        self.last_face_detected = False
        self.last_pitch = 0.0
        self.last_yaw = 0.0
        self.last_roll = 0.0
        self.last_mouth_shape = "closed"
        self.last_mouth_ratio = 0.0
        self.failed_detections = 0

        pyautogui.PAUSE = 0

    def toggle_active(self):
        self.active = not self.active
        self.status_message = "ACTIVE" if self.active else "PAUSED"

    def recenter(self, pose):
        self.base_pitch = pose["pitch"]
        self.base_yaw = pose["yaw"]
        self.base_roll = pose["roll"]
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.status_message = "Recentered"

    def handle_mouth(self, ratio: float):
        now = time.time()
        current = "open" if ratio >= self.config.mouth_open_threshold else "closed"
        if current != self.mouth_state:
            self.mouth_state = current
            self.mouth_since = now
            if current == "closed":
                self.mouth_latched = False

        if (
            self.mouth_toggle_enabled
            and
            current == "open"
            and not self.mouth_latched
            and now - self.mouth_since >= self.config.mouth_hold_seconds
            and now - self.last_mouth_toggle >= self.config.mouth_cooldown_seconds
        ):
            self.toggle_active()
            self.mouth_latched = True
            self.last_mouth_toggle = now

    def handle_blink(self, ear: float):
        now = time.time()
        if ear < self.config.blink_ear_threshold:
            self.blink_frames += 1
            return

        if self.blink_frames >= self.config.blink_consecutive_frames:
            self.blink_total += 1
            is_double = 0 < now - self.last_blink_event_time <= self.config.double_blink_window
            self.last_blink_event_time = now

            if is_double:
                self.double_click_total += 1
                self.last_action = "double-click"
                if self.active and self.double_blink_click and now - self.last_blink_click > self.config.blink_click_cooldown:
                    try:
                        self.pyautogui.doubleClick()
                        self.last_blink_click = now
                        self.status_message = "Double blink"
                    except Exception as exc:
                        self.active = False
                        self.status_message = f"Mouse paused: {exc}"
            elif self.active and self.blink_click and now - self.last_blink_click > self.config.blink_click_cooldown:
                try:
                    self.pyautogui.click()
                    self.last_blink_click = now
                    self.status_message = "Blink click"
                    self.last_action = "click"
                except Exception as exc:
                    self.active = False
                    self.status_message = f"Mouse paused: {exc}"
            elif not is_double:
                self.last_action = "blink"
        self.blink_frames = 0

    def handle_head_motion(self, pose):
        if self.base_pitch is None or self.base_yaw is None:
            self.recenter(pose)
            return

        delta_yaw = angle_delta(pose["yaw"], self.base_yaw)
        delta_pitch = angle_delta(pose["pitch"], self.base_pitch)

        if abs(delta_yaw) < self.config.head_dead_zone:
            delta_yaw = 0.0
        if abs(delta_pitch) < self.config.head_dead_zone:
            delta_pitch = 0.0

        raw_dx = delta_yaw * self.config.head_sensitivity
        raw_dy = delta_pitch * self.config.head_sensitivity

        alpha = self.config.head_smoothing
        self.smooth_dx = alpha * raw_dx + (1 - alpha) * self.smooth_dx
        self.smooth_dy = alpha * raw_dy + (1 - alpha) * self.smooth_dy

        dx = max(-self.config.max_move_per_frame, min(self.config.max_move_per_frame, self.smooth_dx))
        dy = max(-self.config.max_move_per_frame, min(self.config.max_move_per_frame, self.smooth_dy))
        self.last_dx = dx
        self.last_dy = dy

        if self.active and self.head_control and (abs(dx) > 0.7 or abs(dy) > 0.7):
            try:
                self.pyautogui.moveRel(dx, dy)
                self.last_action = "move"
            except Exception as exc:
                self.active = False
                self.status_message = f"Mouse paused: {exc}"

    def gaze_to_direction(self, gaze_x: float, gaze_y: float) -> str:
        if abs(gaze_x) >= abs(gaze_y):
            if gaze_x < -self.config.gaze_dead_zone_x:
                return "left"
            if gaze_x > self.config.gaze_dead_zone_x:
                return "right"
        else:
            if gaze_y < -self.config.gaze_dead_zone_y:
                return "up"
            if gaze_y > self.config.gaze_dead_zone_y:
                return "down"
        return "center"

    def handle_gaze_snap(self, left_gaze, right_gaze, left_pupil, right_pupil, face_center):
        now = time.time()
        gaze_x = (left_gaze[0] + right_gaze[0]) / 2.0
        gaze_y = (left_gaze[1] + right_gaze[1]) / 2.0
        alpha = self.config.gaze_smoothing
        self.smooth_gaze_x = alpha * gaze_x + (1 - alpha) * self.smooth_gaze_x
        self.smooth_gaze_y = alpha * gaze_y + (1 - alpha) * self.smooth_gaze_y

        if left_pupil and right_pupil:
            trace_point = ((left_pupil[0] + right_pupil[0]) // 2, (left_pupil[1] + right_pupil[1]) // 2)
        else:
            trace_point = (
                int(face_center[0] + self.smooth_gaze_x * 60),
                int(face_center[1] + self.smooth_gaze_y * 40),
            )
        self.gaze_trace.append(trace_point)

        direction = self.gaze_to_direction(self.smooth_gaze_x, self.smooth_gaze_y)
        if direction != self.gaze_direction:
            self.gaze_direction = direction
            self.gaze_since = now

        if (
            self.active
            and self.eye_snap
            and direction != "center"
            and now - self.gaze_since >= self.config.gaze_hold_seconds
            and now - self.last_gaze_snap >= self.config.gaze_snap_cooldown
        ):
            self.snap_cursor(direction)
            self.last_gaze_snap = now
            self.gaze_since = now

        if (
            self.active
            and self.scroll_control
            and direction in ("up", "down")
            and now - self.gaze_since >= 0.35
            and now - self.last_scroll_time >= self.config.scroll_cooldown
        ):
            amount = self.config.scroll_units if direction == "up" else -self.config.scroll_units
            try:
                self.pyautogui.scroll(amount)
                self.scroll_total += 1
                self.last_scroll_time = now
                self.last_action = f"scroll-{direction}"
            except Exception as exc:
                self.active = False
                self.status_message = f"Scroll paused: {exc}"

    def snap_cursor(self, direction: str):
        try:
            screen_w, screen_h = self.pyautogui.size()
            cur_x, cur_y = self.pyautogui.position()
            cols = [0.18, 0.50, 0.82]
            rows = [0.18, 0.50, 0.82]

            if direction == "left":
                x = int(screen_w * 0.14)
                y = int(screen_h * min(rows, key=lambda r: abs(cur_y - screen_h * r)))
            elif direction == "right":
                x = int(screen_w * 0.86)
                y = int(screen_h * min(rows, key=lambda r: abs(cur_y - screen_h * r)))
            elif direction == "up":
                x = int(screen_w * min(cols, key=lambda c: abs(cur_x - screen_w * c)))
                y = int(screen_h * 0.14)
            elif direction == "down":
                x = int(screen_w * min(cols, key=lambda c: abs(cur_x - screen_w * c)))
                y = int(screen_h * 0.86)
            else:
                return

            self.pyautogui.moveTo(x, y, duration=0.08)
            self.status_message = f"Eye snap: {direction}"
        except Exception as exc:
            self.active = False
            self.status_message = f"Snap paused: {exc}"

    def update_fps(self):
        now = time.time()
        elapsed = max(0.001, now - self.last_frame_time)
        instant = 1.0 / elapsed
        self.fps = instant if self.fps == 0 else 0.88 * self.fps + 0.12 * instant
        self.last_frame_time = now

    def process_frame(self, frame):
        import cv2
        import numpy as np

        self.update_fps()
        small = cv2.resize(frame, None, fx=self.config.detection_scale, fy=self.config.detection_scale)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rectangles = self.detector(gray_small, 0)

        if len(rectangles) == 0:
            self.no_face_frames += 1
            self.failed_detections += 1
            self.last_face_detected = False
            self.last_mouth_shape = "closed"
            if self.clean_overlay:
                self.draw_clean_no_face(frame)
            else:
                self.draw_no_face(frame)
            return frame

        self.no_face_frames = 0
        self.last_face_detected = True
        rect = rectangles[largest_face_index(rectangles)]
        shape = self.predictor(gray_small, rect)
        landmarks = shape_to_np(shape, self.config.detection_scale)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        mouth_ratio = mouth_open_ratio(landmarks)
        pose = solve_head_pose(frame, landmarks)
        self.last_mouth_ratio = mouth_ratio
        self.last_mouth_shape = "open" if mouth_ratio >= self.config.mouth_open_threshold else "closed"

        left_gaze = estimate_eye_gaze(gray, left_eye)
        right_gaze = estimate_eye_gaze(gray, right_eye)
        face_center = (int(np.mean(landmarks[:, 0])), int(np.mean(landmarks[:, 1])))

        self.handle_blink(ear)
        self.handle_mouth(mouth_ratio)
        if pose:
            self.handle_head_motion(pose)
            if self.base_pitch is not None and self.base_yaw is not None and self.base_roll is not None:
                self.last_pitch = angle_delta(pose["pitch"], self.base_pitch)
                self.last_yaw = angle_delta(pose["yaw"], self.base_yaw)
                self.last_roll = angle_delta(pose["roll"], self.base_roll)
        self.handle_gaze_snap(left_gaze[:2], right_gaze[:2], left_gaze[2], right_gaze[2], face_center)

        if self.clean_overlay:
            self.draw_clean_overlay(frame, landmarks, rect_to_tuple(rect, self.config.detection_scale), pose)
        else:
            self.draw_overlay(frame, landmarks, rect_to_tuple(rect, self.config.detection_scale), pose, ear, mouth_ratio)
        return frame

    def draw_no_face(self, frame):
        import cv2

        self.draw_panel(frame)
        color = (0, 120, 255) if self.no_face_frames < 30 else (0, 0, 255)
        cv2.putText(frame, "No face detected", (28, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        cv2.putText(frame, "Check camera angle / lighting", (28, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)
        self.draw_footer(frame)

    def draw_clean_no_face(self, frame):
        import cv2

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 160, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            "No face",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 160, 255),
            2,
            cv2.LINE_AA,
        )

    def draw_panel(self, frame):
        import cv2
        import numpy as np

        overlay = frame.copy()
        h, w = frame.shape[:2]
        cv2.rectangle(overlay, (12, 12), (min(w - 12, 390), 142), (12, 22, 34), -1)
        cv2.rectangle(overlay, (12, h - 52), (w - 12, h - 12), (12, 22, 34), -1)
        cv2.addWeighted(overlay, 0.52, frame, 0.48, 0, frame)
        cv2.rectangle(frame, (12, 12), (min(w - 12, 390), 142), (0, 210, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (12, h - 52), (w - 12, h - 12), (0, 210, 255), 1, cv2.LINE_AA)

    def draw_footer(self, frame):
        import cv2

        h = frame.shape[0]
        cv2.putText(
            frame,
            "Q Exit   Space Active   C Recenter   B BlinkClick   S EyeSnap",
            (24, h - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 245, 255),
            1,
            cv2.LINE_AA,
        )

    def draw_overlay(self, frame, landmarks, face_rect, pose, ear, mouth_ratio):
        import cv2

        self.draw_panel(frame)
        x1, y1, x2, y2 = face_rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 255), 2, cv2.LINE_AA)

        draw_polyline(frame, landmarks, range(0, 17), (90, 220, 255), False, 1)
        draw_polyline(frame, landmarks, range(17, 22), (90, 220, 255), False, 1)
        draw_polyline(frame, landmarks, range(22, 27), (90, 220, 255), False, 1)
        draw_polyline(frame, landmarks, range(27, 36), (90, 220, 255), False, 1)
        draw_polyline(frame, landmarks, range(36, 42), (0, 255, 160), True, 1)
        draw_polyline(frame, landmarks, range(42, 48), (0, 255, 160), True, 1)
        draw_polyline(frame, landmarks, range(48, 60), (255, 110, 210), True, 1)
        draw_polyline(frame, landmarks, range(60, 68), (255, 110, 210), True, 1)

        for index in [30, 36, 39, 42, 45, 48, 54, 62, 66]:
            cv2.circle(frame, tuple(landmarks[index]), 2, (255, 255, 255), -1, cv2.LINE_AA)

        for point in self.gaze_trace:
            cv2.circle(frame, point, 2, (0, 180, 255), -1, cv2.LINE_AA)
        if len(self.gaze_trace) > 1:
            for p1, p2 in zip(self.gaze_trace, list(self.gaze_trace)[1:]):
                cv2.line(frame, p1, p2, (0, 180, 255), 1, cv2.LINE_AA)

        if pose:
            cv2.line(frame, pose["nose_tip"], pose["nose_end"], (255, 180, 60), 2, cv2.LINE_AA)

        status_color = (80, 255, 130) if self.active else (0, 160, 255)
        cv2.putText(frame, f"{APP_NAME}", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 245, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"State: {self.status_message}", (28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS {self.fps:04.1f}   Blink {self.blink_total}", (28, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"EAR {ear:.2f}   Mouth {mouth_ratio:.2f}   Gaze {self.gaze_direction}",
            (28, 132),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 245, 255),
            1,
            cv2.LINE_AA,
        )

        if pose:
            if self.base_pitch is None or self.base_yaw is None or self.base_roll is None:
                text = "Head calibrating"
            else:
                rel_pitch = angle_delta(pose["pitch"], self.base_pitch)
                rel_yaw = angle_delta(pose["yaw"], self.base_yaw)
                rel_roll = angle_delta(pose["roll"], self.base_roll)
                text = f"Head X {rel_pitch:+04.1f}  Y {rel_yaw:+04.1f}  R {rel_roll:+04.1f}"
            cv2.putText(frame, text, (frame.shape[1] - 390, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 210, 255), 1, cv2.LINE_AA)

        flags = [
            f"Head:{'ON' if self.head_control else 'OFF'}",
            f"BlinkClick:{'ON' if self.blink_click else 'OFF'}",
            f"EyeSnap:{'ON' if self.eye_snap else 'OFF'}",
        ]
        cv2.putText(frame, "   ".join(flags), (frame.shape[1] - 390, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 245, 255), 1, cv2.LINE_AA)
        self.draw_footer(frame)

    def draw_clean_overlay(self, frame, landmarks, face_rect, pose):
        import cv2

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = face_rect
        x1 = max(2, min(w - 3, x1))
        y1 = max(2, min(h - 3, y1))
        x2 = max(2, min(w - 3, x2))
        y2 = max(2, min(h - 3, y2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 255), 2, cv2.LINE_AA)
        draw_polyline(frame, landmarks, range(0, 17), (70, 210, 255), False, 1)
        draw_polyline(frame, landmarks, range(17, 22), (70, 210, 255), False, 1)
        draw_polyline(frame, landmarks, range(22, 27), (70, 210, 255), False, 1)
        draw_polyline(frame, landmarks, range(27, 36), (70, 210, 255), False, 1)
        draw_polyline(frame, landmarks, range(36, 42), (0, 255, 150), True, 1)
        draw_polyline(frame, landmarks, range(42, 48), (0, 255, 150), True, 1)
        draw_polyline(frame, landmarks, range(48, 60), (255, 120, 210), True, 1)
        draw_polyline(frame, landmarks, range(60, 68), (255, 120, 210), True, 1)

        for index in [30, 36, 39, 42, 45, 48, 54, 62, 66]:
            cv2.circle(frame, tuple(landmarks[index]), 2, (255, 255, 255), -1, cv2.LINE_AA)

        if pose:
            cv2.line(frame, pose["nose_tip"], pose["nose_end"], (255, 180, 60), 2, cv2.LINE_AA)

    def run(self) -> int:
        import cv2

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            message = f"Cannot open camera {self.camera_index}. Check the camera connection and permissions."
            show_message(APP_NAME, message, error=True)
            print(message)
            return 2

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)

        window_name = APP_NAME
        window_flags = cv2.WINDOW_NORMAL
        if hasattr(cv2, "WINDOW_GUI_NORMAL"):
            window_flags |= cv2.WINDOW_GUI_NORMAL
        cv2.namedWindow(window_name, window_flags)
        cv2.resizeWindow(window_name, self.config.frame_width, self.config.frame_height)

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.frame_failures += 1
                    if self.frame_failures > 30:
                        message = "Camera stream interrupted. Please reconnect the camera."
                        show_message(APP_NAME, message, error=True)
                        print(message)
                        return 3
                    time.sleep(0.03)
                    continue
                self.frame_failures = 0

                if self.demo_safe:
                    self.active = False
                    self.blink_click = False

                frame = self.process_frame(frame)
                cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    self.toggle_active()
                elif key == ord("c") and self.base_pitch is not None and self.base_yaw is not None:
                    self.base_pitch = None
                    self.base_yaw = None
                    self.status_message = "Recenter next face"
                elif key == ord("b"):
                    self.blink_click = not self.blink_click
                    self.status_message = f"BlinkClick {'ON' if self.blink_click else 'OFF'}"
                elif key == ord("s"):
                    self.eye_snap = not self.eye_snap
                    self.status_message = f"EyeSnap {'ON' if self.eye_snap else 'OFF'}"
                elif key == ord("h"):
                    self.head_control = not self.head_control
                    self.status_message = f"Head {'ON' if self.head_control else 'OFF'}"
        except KeyboardInterrupt:
            return 0
        except Exception as exc:
            message = f"Program error: {exc}"
            show_message(APP_NAME, message, error=True)
            print(message)
            return 4
        finally:
            cap.release()
            cv2.destroyAllWindows()

        return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--self-test", action="store_true", help="check dependencies and model file")
    parser.add_argument("--probe-camera", action="store_true", help="open the camera during self test")
    parser.add_argument("--camera", type=int, default=0, help="camera index, default 0")
    parser.add_argument(
        "--demo-safe",
        action="store_true",
        help="show detection UI without moving or clicking the mouse",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    Config.camera_index = args.camera

    if args.self_test:
        return runtime_self_test(args.probe_camera)

    if not ensure_runtime_ready():
        return 1

    controller = FaceController(args)
    return controller.run()


if __name__ == "__main__":
    raise SystemExit(main())
