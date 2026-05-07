from __future__ import annotations

from collections import deque
from queue import Queue
from typing import Deque, List

import carla


class SensorManager:
    def __init__(self) -> None:
        self.actors: List[carla.Actor] = []

        self.image_queue: Deque[carla.Image] = deque(maxlen=5)
        self.chase_image_queue: Deque[carla.Image] = deque(maxlen=5)

        self.collision_queue: Queue = Queue()

    def attach_camera(
        self,
        world: carla.World,
        bp_lib: carla.BlueprintLibrary,
        ego: carla.Vehicle,
        img_w: int,
        img_h: int,
        fov: float,
    ) -> carla.Sensor:
        camera_bp = bp_lib.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(img_w))
        camera_bp.set_attribute("image_size_y", str(img_h))
        camera_bp.set_attribute("fov", str(fov))

        camera_tf = carla.Transform(
            carla.Location(x=2.8, z=1.35),
            carla.Rotation(pitch=-2.0, yaw=0.0, roll=0.0),
        )

        camera = world.spawn_actor(camera_bp, camera_tf, attach_to=ego)
        camera.listen(lambda image: self.image_queue.append(image))

        self.actors.append(camera)
        return camera

    def attach_chase_camera(
        self,
        world: carla.World,
        bp_lib: carla.BlueprintLibrary,
        ego: carla.Vehicle,
        img_w: int,
        img_h: int,
        fov: float = 90.0,
    ) -> carla.Sensor:
        camera_bp = bp_lib.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(img_w))
        camera_bp.set_attribute("image_size_y", str(img_h))
        camera_bp.set_attribute("fov", str(fov))

        chase_tf = carla.Transform(
            carla.Location(x=-6.5, z=3.0),
            carla.Rotation(pitch=-15.0, yaw=0.0, roll=0.0),
        )

        chase_camera = world.spawn_actor(camera_bp, chase_tf, attach_to=ego)
        chase_camera.listen(lambda image: self.chase_image_queue.append(image))

        self.actors.append(chase_camera)
        return chase_camera

    def attach_collision_sensor(
        self,
        world: carla.World,
        bp_lib: carla.BlueprintLibrary,
        ego: carla.Vehicle,
    ) -> carla.Sensor:
        collision_bp = bp_lib.find("sensor.other.collision")

        collision_sensor = world.spawn_actor(
            collision_bp,
            carla.Transform(),
            attach_to=ego,
        )

        collision_sensor.listen(lambda event: self.collision_queue.put(event))

        self.actors.append(collision_sensor)
        return collision_sensor

    def get_latest_image(self) -> carla.Image | None:
        if not self.image_queue:
            return None
        return self.image_queue[-1]

    def get_latest_chase_image(self) -> carla.Image | None:
        if not self.chase_image_queue:
            return None
        return self.chase_image_queue[-1]

    def flush_all(self) -> None:
        self.image_queue.clear()
        self.chase_image_queue.clear()

        while not self.collision_queue.empty():
            try:
                self.collision_queue.get_nowait()
            except Exception:
                break