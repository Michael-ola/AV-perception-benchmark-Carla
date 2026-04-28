from __future__ import annotations

import config
from sensors import SensorManager
from sources.base_source import BaseSource
from sources.carla_source import CarlaSource


def build_source(sensor_manager: SensorManager) -> BaseSource:
    if config.APP_MODE == "carla":
        return CarlaSource(sensor_manager)

    raise NotImplementedError(f"Source mode '{config.APP_MODE}' not implemented yet.")