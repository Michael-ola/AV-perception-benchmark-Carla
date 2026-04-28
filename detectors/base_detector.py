from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: BBox


class BaseDetector:
    name: str = "base"

    def detect(self, frame: np.ndarray, frame_id: int | None = None) -> List[Detection]:
        raise NotImplementedError