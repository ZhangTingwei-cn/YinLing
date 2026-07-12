"""MediaPipe face-control backend used by the local web application.

The controller intentionally mirrors the public state of face_control.FaceController
so the Flask API and the web UI can switch engines without changing their contract.
"""

from __future__ import annotations

import importlib.util
import time
from collections import deque

import face_control


DEPENDENCIES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "mediapipe": "mediapipe",
    "pyautogui": "pyautogui",
}

# Clockwise contours with six points each. These orders are suitable for EAR.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (263, 387, 385, 362, 380, 373)
MOUTH_OUTER = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)
MOUTH_INNER = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)


def find_missing_dependencies() -> list[str]:
    return [package for module, package in DEPENDENCIES.items() if importlib.util.find_spec(module) is None]


class MediaPipeFaceController(face_control.FaceController):
    """Local 478-point MediaPipe implementation for head, blink and gaze control."""

    engine_name = "mediapipe"

    def __init__(self, args):
        import cv2
        import mediapipe as mp
        import pyautogui

        self.cv2 = cv2
        self.mp = mp
        self.pyautogui = pyautogui
        self.config = face_control.Config()
        self.camera_index = args.camera
        self.demo_safe = args.demo_safe
        self.clean_overlay = getattr(args, "clean_overlay", False)

        # The bundled solution keeps tracking state between camera frames and does
        # not require dlib's external .dat landmark file.
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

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
        self.gaze_trace = deque(maxlen=18)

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

    def close(self):
        try:
            self.mesh.close()
        except Exception:
            pass

    def recenter_next_face(self):
        self.base_pitch = None
        self.base_yaw = None
        self.base_roll = None
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.status_message = "Calibrating"

    @staticmethod
    def _as_pixels(landmarks, width: int, height: int):
        import numpy as np

        return np.array([(int(point.x * width), int(point.y * height)) for point in landmarks], dtype=np.int32)

    @staticmethod
    def _face_rectangle(points):
        import numpy as np

        x1, y1 = np.min(points, axis=0)
        x2, y2 = np.max(points, axis=0)
        return int(x1), int(y1), int(x2), int(y2)

    @staticmethod
    def _pose_landmarks(points):
        """Create only the 68-point slots used by face_control.solve_head_pose."""
        import numpy as np

        landmarks = np.zeros((68, 2), dtype=np.int32)
        landmarks[30] = points[1]     # nose tip
        landmarks[8] = points[152]    # chin
        landmarks[36] = points[33]    # left eye corner
        landmarks[45] = points[263]   # right eye corner
        landmarks[48] = points[61]    # mouth left
        landmarks[54] = points[291]   # mouth right
        return landmarks

    @staticmethod
    def _mouth_ratio(points) -> float:
        outer_width = face_control.distance(points[61], points[291])
        if outer_width <= 0:
            return 0.0
        vertical_a = face_control.distance(points[13], points[14])
        vertical_b = face_control.distance(points[78], points[308])
        return ((vertical_a + vertical_b) / 2.0) / outer_width

    def process_frame(self, frame):
        import cv2
        import numpy as np

        self.update_fps()
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.mesh.process(rgb)
        faces = result.multi_face_landmarks

        if not faces:
            self.no_face_frames += 1
            self.failed_detections += 1
            self.last_face_detected = False
            self.last_mouth_shape = "closed"
            self.draw_clean_no_face(frame)
            return frame

        points = self._as_pixels(faces[0].landmark, width, height)
        left_eye = points[list(LEFT_EYE)]
        right_eye = points[list(RIGHT_EYE)]
        ear = (face_control.eye_aspect_ratio(left_eye) + face_control.eye_aspect_ratio(right_eye)) / 2.0
        mouth_ratio = self._mouth_ratio(points)
        pose = face_control.solve_head_pose(frame, self._pose_landmarks(points))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        left_gaze = face_control.estimate_eye_gaze(gray, left_eye)
        right_gaze = face_control.estimate_eye_gaze(gray, right_eye)
        center = (int(np.mean(points[:, 0])), int(np.mean(points[:, 1])))

        self.no_face_frames = 0
        self.last_face_detected = True
        self.last_mouth_ratio = mouth_ratio
        self.last_mouth_shape = "open" if mouth_ratio >= self.config.mouth_open_threshold else "closed"
        self.handle_blink(ear)
        self.handle_mouth(mouth_ratio)
        if pose:
            self.handle_head_motion(pose)
            if self.base_pitch is not None:
                self.last_pitch = face_control.angle_delta(pose["pitch"], self.base_pitch)
                self.last_yaw = face_control.angle_delta(pose["yaw"], self.base_yaw)
                self.last_roll = face_control.angle_delta(pose["roll"], self.base_roll)
        self.handle_gaze_snap(left_gaze[:2], right_gaze[:2], left_gaze[2], right_gaze[2], center)
        self._draw_clean_overlay(frame, points, self._face_rectangle(points), pose)
        return frame

    def _draw_clean_overlay(self, frame, points, face_rect, pose):
        import cv2
        import numpy as np

        x1, y1, x2, y2 = face_rect
        color = (45, 210, 135) if self.active else (0, 185, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        for indexes, line_color in ((LEFT_EYE, (90, 255, 190)), (RIGHT_EYE, (90, 255, 190)), (MOUTH_OUTER, (255, 125, 210))):
            contour = np.array([points[index] for index in indexes], dtype=np.int32)
            cv2.polylines(frame, [contour], True, line_color, 1, cv2.LINE_AA)
        if pose:
            cv2.line(frame, pose["nose_tip"], pose["nose_end"], (255, 190, 70), 2, cv2.LINE_AA)
        cv2.putText(frame, "Face ready" if self.active else "Face detected", (x1, max(28, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Blink {self.blink_total}  {self.last_action}", (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)

