from __future__ import annotations

import queue
from typing import Optional
import carla


class SensorManager:
    def __init__(self) -> None:
        self.image_queue: queue.Queue = queue.Queue()
        self.collision_queue: queue.Queue = queue.Queue()
        self.actors: list[carla.Actor] = []

    def on_camera(self, image: carla.Image) -> None:
        self.image_queue.put(image)

    def on_collision(self, event: carla.CollisionEvent) -> None:
        self.collision_queue.put(event)

    def attach_camera(
        self,
        world: carla.World,
        bp_lib: carla.BlueprintLibrary,
        ego: carla.Vehicle,
        img_w: int,
        img_h: int,
        fov: int,
    ) -> carla.Sensor:
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(img_w))
        cam_bp.set_attribute("image_size_y", str(img_h))
        cam_bp.set_attribute("fov", str(fov))

        cam_tf = carla.Transform(
            carla.Location(x=-7.0, z=4.5),
            carla.Rotation(pitch=-18.0, yaw=0.0, roll=0.0),
        )

        cam = world.spawn_actor(
            cam_bp,
            cam_tf,
            attach_to=ego,
            attachment_type=carla.AttachmentType.Rigid,
        )
        cam.listen(self.on_camera)
        self.actors.append(cam)
        return cam

    def attach_collision_sensor(
        self,
        world: carla.World,
        bp_lib: carla.BlueprintLibrary,
        ego: carla.Vehicle,
    ) -> carla.Sensor:
        col_bp = bp_lib.find("sensor.other.collision")
        sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        sensor.listen(self.on_collision)
        self.actors.append(sensor)
        return sensor

    def get_latest_image(self) -> Optional[carla.Image]:
        latest = None
        while not self.image_queue.empty():
            try:
                latest = self.image_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def flush_queue(self, q: queue.Queue) -> None:
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def flush_all(self) -> None:
        self.flush_queue(self.image_queue)
        self.flush_queue(self.collision_queue)

    def spawn_depth_camera(self, world, vehicle, transform):
        """
        Spawns a CARLA depth camera attached to the ego vehicle
        """
        bp_lib = world.get_blueprint_library()
        blueprint = bp_lib.find("sensor.camera.depth")

        blueprint.set_attribute("image_size_x", "800")
        blueprint.set_attribute("image_size_y", "600")
        blueprint.set_attribute("fov", "90")

        depth_camera = world.spawn_actor(
            blueprint,
            transform,
            attach_to=vehicle
        )

        # ✅ important: track it
        self.actors.append(depth_camera)

        return depth_camera