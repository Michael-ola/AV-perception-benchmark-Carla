from __future__ import annotations

from typing import List
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from detectors.base_detector import BaseDetector, Detection


class FasterRCNNDetector(BaseDetector):
    name = "faster_rcnn"

    def __init__(self, device: str | None = None) -> None:
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = fasterrcnn_resnet50_fpn(pretrained=True)
        self.model.to(self.device)
        self.model.eval()

        self.transform = T.Compose([T.ToTensor()])

        # COCO class index for person = 1
        self.person_class_id = 1

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None:
            return []

        image = self.transform(frame).to(self.device)

        with torch.no_grad():
            outputs = self.model([image])[0]

        detections: List[Detection] = []

        for box, label, score in zip(
            outputs["boxes"],
            outputs["labels"],
            outputs["scores"],
        ):
            if label.item() != self.person_class_id:
                continue

            confidence = float(score.item())

            # threshold (important for stability)
            if confidence < 0.6:
                continue

            x1, y1, x2, y2 = box.tolist()

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = int(x2)
            y2 = int(y2)

            # remove tiny noise
            if (y2 - y1) < 30:
                continue

            detections.append(
                Detection(
                    label="person",
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections