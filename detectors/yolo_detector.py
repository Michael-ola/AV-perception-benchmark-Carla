from __future__ import annotations

from typing import List
import numpy as np
from ultralytics import YOLO

from detectors.base_detector import BaseDetector, Detection


class YOLODetector(BaseDetector):
    name = "yolo"

    def __init__(self, model_path: str) -> None:
        self.model = YOLO(model_path)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None:
            return []

        results = self.model(frame, verbose=False)[0]
        detections: List[Detection] = []

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.model.names[cls]

            # ✅ PERSON ONLY
            if label != "person":
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ✅ clamp safety
            x1 = max(0, x1)
            y1 = max(0, y1)

            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections