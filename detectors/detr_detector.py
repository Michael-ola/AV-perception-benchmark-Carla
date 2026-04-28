from __future__ import annotations

from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import DetrImageProcessor, DetrForObjectDetection

from detectors.base_detector import BaseDetector, Detection


class DETRDetector(BaseDetector):
    name = "detr"

    def __init__(
        self,
        model_name: str = "facebook/detr-resnet-50",
        device: str | None = None,
        score_threshold: float = 0.05,
    ) -> None:
        self.model_name = model_name
        self.score_threshold = score_threshold

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.processor = DetrImageProcessor.from_pretrained(model_name)
        self.model = DetrForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        frame: BGR uint8 image from OpenCV/CARLA pipeline
        returns: list[Detection] in the shared project format
        """
        if frame is None:
            return []

        # DETR/HF expects RGB PIL or numpy image
        rgb = frame[:, :, ::-1]
        pil_image = Image.fromarray(rgb)

        inputs = self.processor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [[pil_image.height, pil_image.width]],
            device=self.device,
        )

        results = self.processor.post_process_object_detection(
            outputs,
            threshold=self.score_threshold,
            target_sizes=target_sizes,
        )[0]

        detections: List[Detection] = []

        for score, label, box in zip(
            results["scores"],
            results["labels"],
            results["boxes"],
        ):
            confidence = float(score.item())
            class_id = int(label.item())
            class_name = self.model.config.id2label[class_id]

            x1, y1, x2, y2 = box.tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            detections.append(
                Detection(
                    label=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections