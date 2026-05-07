from __future__ import annotations

from typing import List
import numpy as np
from ultralytics import YOLO

from models.base_model import BaseModelService, Detection


class YOLOService(BaseModelService):
    name = "yolo"

    def __init__(self, model_path: str, device: str = "cuda") -> None:
        self.model = YOLO(model_path)
        self.device = device
        print(f"[YOLOService] Loaded model: {model_path} on device={device}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, verbose=False, device=self.device)[0]
        detections: List[Detection] = []

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.model.names[cls]

            # ✅ ONLY PERSON
            if label != "person":
                continue

            # ✅ STRONG THRESHOLD
            if conf < 0.4:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections