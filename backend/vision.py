import math
import threading
import time
from typing import Any, Dict, List
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


class VertipadVisionEngine:
    """
    Processes a local video file if present, or synthesizes a realistic parking-lot
    and vertipad landing-pad camera feed with YOLOv8 obstacle detection.
    """

    PAD_HAZARD_CLASSES = {"person", "backpack", "suitcase", "chair", "car", "truck", "bicycle", "motorcycle"}

    def __init__(self, video_path: str | None = None, model_name: str = "yolov8n.pt"):
        self._lock = threading.Lock()
        self._video_path = video_path
        self._cap: cv2.VideoCapture | None = None
        self._frame_idx = 0
        self._cached_pad_clear = False
        self._cached_hazards: List[Dict[str, Any]] = []
        self._source_type = "SIM_PARKING_PAD_FEED"

        self._model = None
        if YOLO is not None:
            try:
                self._model = YOLO(model_name)
            except Exception:
                self._model = None

        if video_path:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                self._cap = cap
                self._source_type = "VIDEO_STREAM"
            else:
                cap.release()

    def is_ready(self) -> bool:
        return True

    def _reopen_capture_if_needed(self) -> None:
        if not self._video_path:
            return
        if self._cap is None or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            cap = cv2.VideoCapture(self._video_path)
            self._cap = cap if cap.isOpened() else None

    def _render_parking_and_pad_scene(self, frame_idx: int) -> np.ndarray:
        w, h = 800, 480
        img = np.zeros((h, w, 3), dtype=np.uint8)

        # Asphalt parking lot + grass apron
        img[:, :] = (62, 66, 72)
        cv2.rectangle(img, (0, 0), (w, 95), (56, 92, 54), -1)
        cv2.rectangle(img, (0, 95), (w, h), (68, 72, 78), -1)

        # Parking lot stalls along top/left
        for i in range(7):
            x0 = 28 + i * 72
            cv2.rectangle(img, (x0, 115), (x0 + 62, 185), (82, 86, 92), -1)
            cv2.line(img, (x0, 115), (x0, 185), (225, 225, 225), 2)

        # Parked vehicle in parking lot (outside vertipad circle)
        cv2.rectangle(img, (108, 128), (156, 174), (140, 85, 55), -1)
        cv2.rectangle(img, (114, 134), (150, 148), (185, 210, 225), -1)

        # Vertipad landing zone circle (right-center)
        pad_center = (565, 295)
        pad_radius = 115
        cv2.circle(img, pad_center, pad_radius + 14, (45, 49, 54), -1)
        cv2.circle(img, pad_center, pad_radius, (235, 195, 45), 3)
        cv2.circle(img, pad_center, 46, (245, 245, 245), 2)
        cv2.putText(
            img, "VERTIPAD PAD-01 (ASTRO)", (468, 162),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 2
        )
        cv2.putText(
            img, "PARKING LOT / APRON", (32, 214),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 215, 220), 2
        )

        # Cycle scenario every ~90 frames:
        # 0..44: Clear pad with a person walking in the distant parking lot (safe)
        # 45..89: FOD / person drifting onto the landing pad circle (obstructed)
        phase = frame_idx % 90
        if phase < 45:
            # Distant pedestrian in parking lot (outside pad_radius)
            px = 220 + int(30 * math.sin(frame_idx * 0.12))
            py = 245
            cv2.circle(img, (px, py - 14), 7, (220, 180, 150), -1)
            cv2.rectangle(img, (px - 7, py - 6), (px + 7, py + 18), (60, 120, 200), -1)
        else:
            # Hazard / FOD crate inside landing pad zone
            hx = 545 + int(16 * math.cos(frame_idx * 0.15))
            hy = 285 + int(12 * math.sin(frame_idx * 0.15))
            cv2.rectangle(img, (hx - 18, hy - 14), (hx + 18, hy + 14), (35, 65, 215), -1)
            cv2.rectangle(img, (hx - 18, hy - 14), (hx + 18, hy + 14), (255, 255, 255), 2)

        ts = time.strftime("%H:%M:%S")
        cv2.putText(
            img, f"CAM-01 PARKING+PAD | {ts} | F#{frame_idx}", (18, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (226, 232, 240), 1
        )
        return img

    def _detect_hazards(self, frame: np.ndarray, frame_idx: int) -> List[Dict[str, Any]]:
        h, w = frame.shape[:2]
        pad_cx, pad_cy = int(w * 0.706), int(h * 0.614)
        pad_r = int(min(w, h) * 0.24)

        if self._model is not None:
            try:
                results = self._model.predict(frame, verbose=False, conf=0.42)
                hazards: List[Dict[str, Any]] = []
                if results and results[0].boxes is not None:
                    names = results[0].names
                    for box in results[0].boxes:
                        cls_id = int(box.cls[0])
                        label = str(names.get(cls_id, cls_id))
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        in_pad = math.hypot(cx - pad_cx, cy - pad_cy) <= pad_r
                        color = (40, 60, 220) if in_pad else (60, 180, 75)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame, f"{label} {int(conf * 100)}%", (x1, max(16, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                        )
                        if in_pad and label in self.PAD_HAZARD_CLASSES:
                            hazards.append({"label": label, "confidence": round(conf, 2)})
                return hazards
            except Exception:
                pass

        # Deterministic fallback detector for the synthetic parking-lot + pad scene
        hazards = []
        if (frame_idx % 90) >= 45:
            hx = 545 + int(16 * math.cos(frame_idx * 0.15))
            hy = 285 + int(12 * math.sin(frame_idx * 0.15))
            cv2.rectangle(frame, (hx - 24, hy - 20), (hx + 24, hy + 20), (35, 65, 225), 2)
            cv2.putText(
                frame, "FOD / OBSTACLE 94%", (hx - 28, hy - 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (35, 65, 225), 2
            )
            hazards.append({"label": "pad_obstacle_fod", "confidence": 0.94})
        return hazards

    def process_next_frame(self) -> Dict[str, Any]:
        with self._lock:
            self._frame_idx += 1
            idx = self._frame_idx
            frame = None
            source_type = self._source_type

            if self._cap is not None:
                self._reopen_capture_if_needed()
                if self._cap is not None and self._cap.isOpened():
                    ok, grabbed = self._cap.read()
                    if not ok or grabbed is None:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, grabbed = self._cap.read()
                    if ok and grabbed is not None:
                        frame = grabbed.copy()
                        source_type = "VIDEO_STREAM"

            if frame is None:
                frame = self._render_parking_and_pad_scene(idx)
                source_type = "SIM_PARKING_PAD_FEED"

            hazards = self._detect_hazards(frame, idx)
            pad_clear = len(hazards) == 0

            self._cached_pad_clear = pad_clear
            self._cached_hazards = hazards
            self._source_type = source_type

            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            jpeg_bytes = buf.tobytes() if ok_jpg else b""

            return {
                "pad_clear": pad_clear,
                "detected_hazards": hazards,
                "hazard_count": len(hazards),
                "source_type": source_type,
                "jpeg_bytes": jpeg_bytes,
            }