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

class BaseModelService:
    name: str = "base"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        raise NotImplementedError