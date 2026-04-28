from __future__ import annotations

from typing import List
import numpy as np

from detectors.base_detector import BaseDetector, Detection


class FasterRCNNDetector(BaseDetector):
    name = "faster_rcnn"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "Faster R-CNN detector not implemented yet. Keep the same Detection output format."
        )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        raise NotImplementedError