from __future__ import annotations

from typing import List
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

from models.base_model import BaseModelService, Detection


COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
    "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
    "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "N/A", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


class FasterRCNNService(BaseModelService):
    name = "faster_rcnn"

    def __init__(self, device: str = "cuda", score_threshold: float = 0.6) -> None:
        self.device = device
        self.score_threshold = score_threshold

        self.model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
        self.model.to(self.device)
        self.model.eval()

        print(f"[FasterRCNNService] Loaded model on device={device}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        rgb = frame[:, :, ::-1].copy()
        tensor = to_tensor(rgb).to(self.device)

        with torch.no_grad():
            outputs = self.model([tensor])[0]

        boxes = outputs["boxes"].detach().cpu().numpy()
        labels = outputs["labels"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()

        detections: List[Detection] = []

        for box, label, score in zip(boxes, labels, scores):
            confidence = float(score)

            # ✅ HIGHER THRESHOLD
            if confidence < self.score_threshold:
                continue

            class_name = COCO_INSTANCE_CATEGORY_NAMES[int(label)]

            # ✅ ONLY PERSON
            if class_name != "person":
                continue

            x1, y1, x2, y2 = box.tolist()

            # ✅ SIZE FILTER (VERY IMPORTANT)
            if (y2 - y1) < 40:
                continue

            detections.append(
                Detection(
                    label="person",
                    confidence=confidence,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                )
            )

        # ✅ KEEP ONLY TOP-K (avoid duplicates explosion)
        detections = sorted(detections, key=lambda d: d.confidence, reverse=True)[:5]

        return detections