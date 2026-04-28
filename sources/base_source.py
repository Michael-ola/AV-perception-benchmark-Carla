from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FrameData:
    frame: np.ndarray
    frame_id: int


class BaseSource:
    def get_frame_data(self) -> FrameData | None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError