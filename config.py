from __future__ import annotations

import carla

HOST = "localhost"
PORT = 2000
TIMEOUT = 10.0

APP_MODE = "carla"

TOWN_NAME = "Town02"
SPAWN_INDEX = 0

IMG_W = 1280
IMG_H = 720
FOV = 90 #100

FIXED_DELTA = 0.05
SCENARIO_SECONDS = 17

INTERCEPT_DISTANCE = 55.0
PED_START_DELAY = 3.5
CROSSING_SPEED = 1.1
EGO_THROTTLE = 0.45

# CARLA side now uses only the remote detector client
DETECTOR_NAME = "websocket"

# detector to request from the remote server
REMOTE_DETECTOR_NAME = "yolo"   # "yolo", "detr", "faster_rcnn"

# websocket detector server
WS_SERVER_URL = "ws://127.0.0.1:8765"
WS_JPEG_QUALITY = 80
WS_TIMEOUT = 10.0

ENABLE_BRAKING = True

MIN_PERSON_CONF = 0.3 #0.25
BRAKE_RISK_THRESH = 0.25 #0.42
MONITOR_RISK_THRESH = 0.22

WINDOW_NAME = "CARLA Forced Pedestrian Crossing"

WEATHERS = [
    ("ClearNoon", carla.WeatherParameters.ClearNoon),
    ("WetCloudyNoon", carla.WeatherParameters.WetCloudyNoon),
    ("HardRainNoon", carla.WeatherParameters.HardRainNoon),
    (
        "Night",
        carla.WeatherParameters(
            cloudiness=20.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=5.0,
            sun_altitude_angle=-80.0,
            fog_density=5.0,
            wetness=0.0,
        ),
    ),
]