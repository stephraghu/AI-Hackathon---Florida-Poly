import threading
import cv2
from ultralytics import YOLO


class VertipadVisionEngine:
    def __init__(self, video_source: str, model_path: str = "yolov8n.pt"):
        self.video_source = str(video_source)
        self.model = YOLO(model_path)
        self._lock = threading.Lock()
        self.cap = self._open_capture()

        # Safety zone scaled to 480px-wide frame space
        self.safety_zone = (110, 75, 370, 300)
        self.hazards = {"person", "backpack", "suitcase", "chair"}
        self._frame_counter = 0
        self._detect_every_n = 3
        self._cached_pad_clear = True
        self._cached_hazards = []
        self._cached_boxes = []

    def _open_capture(self):
        cap = cv2.VideoCapture(self.video_source)
        try:
            # Avoid huge internal frame buffers that can cause stale/corrupt seeks
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _reopen_capture(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = self._open_capture()

    def is_ready(self) -> bool:
        return bool(self.cap is not None and self.cap.isOpened())

    def _is_overlapping(self, box_a, box_b):
        return not (
            box_a[2] < box_b[0]
            or box_a[0] > box_b[2]
            or box_a[3] < box_b[1]
            or box_a[1] > box_b[3]
        )

    def _read_looping_frame(self, max_attempts: int = 15):
        if not self.is_ready():
            self._reopen_capture()
        if not self.is_ready():
            raise RuntimeError(f"Cannot open video source: {self.video_source}")

        retried_loop = False
        for _ in range(max_attempts):
            ret, frame = self.cap.read()
            if ret and frame is not None and frame.size > 0:
                return frame

            # End of stream or corrupt frame: reopen from start once per cycle
            if not retried_loop:
                retried_loop = True
                self._reopen_capture()
                if not self.is_ready():
                    break

        raise RuntimeError(f"Unable to decode valid frame from: {self.video_source}")

    def _resize_480w(self, frame):
        h, w = frame.shape[:2]
        target_w = 480
        if w != target_w:
            scale = target_w / float(w)
            return cv2.resize(frame, (target_w, max(1, int(h * scale))))
        return frame

    def process_next_frame(self, simulated_thermal: bool = False):
        with self._lock:
            raw_frame = self._read_looping_frame()
            display_frame = self._resize_480w(raw_frame)

            if simulated_thermal:
                gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
                display_frame = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

            self._frame_counter += 1
            run_yolo = (self._frame_counter % self._detect_every_n) == 1

            if run_yolo:
                results = self.model.predict(display_frame, imgsz=480, verbose=False)[0]
                pad_clear = True
                detected_hazards = []
                drawn_boxes = []

                for box in results.boxes:
                    cls_name = self.model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                    if conf >= 0.45:
                        is_hazard = cls_name in self.hazards and self._is_overlapping(
                            [x1, y1, x2, y2], self.safety_zone
                        )
                        if is_hazard:
                            pad_clear = False
                            detected_hazards.append(
                                {
                                    "label": cls_name,
                                    "confidence": round(conf, 2),
                                    "box": [x1, y1, x2, y2],
                                }
                            )
                            box_color = (0, 0, 255)
                        else:
                            box_color = (0, 200, 0)

                        drawn_boxes.append(
                            (x1, y1, x2, y2, f"{cls_name} {conf:.2f}", box_color)
                        )

                self._cached_pad_clear = pad_clear
                self._cached_hazards = detected_hazards
                self._cached_boxes = drawn_boxes

            sx1, sy1, sx2, sy2 = self.safety_zone
            cv2.rectangle(display_frame, (sx1, sy1), (sx2, sy2), (255, 200, 0), 2)
            cv2.putText(
                display_frame,
                "PAD SAFETY ZONE",
                (sx1, max(18, sy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                2,
            )

            for x1, y1, x2, y2, label, box_color in self._cached_boxes:
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(
                    display_frame,
                    label,
                    (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2,
                )

            ok, buf = cv2.imencode(
                ".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72]
            )
            jpeg_bytes = buf.tobytes() if ok else b""

            return {
                "pad_clear": self._cached_pad_clear,
                "detected_hazards": self._cached_hazards,
                "hazard_count": len(self._cached_hazards),
                "jpeg_bytes": jpeg_bytes,
            }