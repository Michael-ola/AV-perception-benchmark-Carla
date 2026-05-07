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
# After the pedestrian has moved this far past the crossing center,
# the ego vehicle is allowed to continue.
RESUME_AFTER_PED_CLEAR = True
PED_CLEAR_DISTANCE = 3.0  # meters
INTERCEPT_DISTANCE = 55.0
PED_START_DELAY = 3.5
CROSSING_SPEED = 1.1
EGO_THROTTLE = 0.55

# CARLA side now uses only the remote detector client
DETECTOR_NAME = "websocket"

# detector to request from the remote server
REMOTE_DETECTOR_NAME = "faster_rcnn"   # "yolo", "detr", "faster_rcnn"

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
    # 1. Clear noon baseline
    ("ClearNoon", carla.WeatherParameters.ClearNoon),

    # 2. Heavy rain
   (
    "HeavyRain",
        carla.WeatherParameters(
            cloudiness=30.0,
            precipitation=90.0,
            precipitation_deposits=80.0,
            wind_intensity=60.0,
            sun_altitude_angle=75.0,
            fog_density=0.0,
            fog_distance=0.0,
            wetness=90.0,
        ),
    ),

    # 3. Dense fog
    (
        "DenseFog",
        carla.WeatherParameters(
            cloudiness=80.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=10.0,
            sun_altitude_angle=70.0,
            fog_density=85.0,
            fog_distance=8.0,
            fog_falloff=0.1,
            wetness=0.0,
        ),
    ),

    # 4. Night
    (
        "Night",
        carla.WeatherParameters(
            cloudiness=20.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wind_intensity=5.0,
            sun_altitude_angle=-80.0,
            fog_density=5.0,
            fog_distance=0.0,
            wetness=0.0,
        ),
    ),

    # 5. Rainy night
    (
        "RainyNight",
        carla.WeatherParameters(
            cloudiness=90.0,
            precipitation=85.0,
            precipitation_deposits=80.0,
            wind_intensity=60.0,
            sun_altitude_angle=-80.0,
            fog_density=20.0,
            fog_distance=20.0,
            wetness=100.0,
        ),
    ),
]