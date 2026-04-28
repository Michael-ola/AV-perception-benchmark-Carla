from __future__ import annotations

import numpy as np

from sources.base_source import BaseSource, FrameData
from sensors import SensorManager


class CarlaSource(BaseSource):
    def __init__(self, sensor_manager: SensorManager) -> None:
        self.sensor_manager = sensor_manager

    def get_frame_data(self) -> FrameData | None:
        image = self.sensor_manager.get_latest_image()
        if image is None:
            return None

        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))
        frame = arr[:, :, :3].copy()

        return FrameData(frame=frame, frame_id=image.frame)

    def reset(self) -> None:
        self.sensor_manager.flush_all()

    def close(self) -> None:
        pass