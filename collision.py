from __future__ import annotations

from dataclasses import dataclass
import math
import carla


@dataclass
class CollisionState:
    sensor_collision: bool = False
    collision_happened: bool = False
    latest_collision_intensity: float = 0.0
    last_collision_other: str = "None"
    collision_frame: int | None = None
    fallback_collision_happened: bool = False
    fallback_collision_frame: int | None = None
    collision_source: str = "none"

    def reset(self) -> None:
        self.sensor_collision = False
        self.collision_happened = False
        self.latest_collision_intensity = 0.0
        self.last_collision_other = "None"
        self.collision_frame = None
        self.fallback_collision_happened = False
        self.fallback_collision_frame = None
        self.collision_source = "none"


class CollisionManager:
    def __init__(self) -> None:
        self.state = CollisionState()

    def reset(self) -> None:
        self.state.reset()

    def process_collision_events(self, collision_queue) -> None:
        got_collision = False

        while not collision_queue.empty():
            try:
                event = collision_queue.get_nowait()
            except Exception:
                break

            got_collision = True

            impulse = event.normal_impulse
            self.state.latest_collision_intensity = math.sqrt(
                impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2
            )

            if self.state.collision_frame is None:
                self.state.collision_frame = event.frame

            other_actor = event.other_actor
            if other_actor is not None:
                try:
                    self.state.last_collision_other = other_actor.type_id
                except Exception:
                    self.state.last_collision_other = "unknown"
            else:
                self.state.last_collision_other = "unknown"

        if got_collision:
            self.state.sensor_collision = True

    def check_fallback_ped_collision(
        self,
        ego: carla.Vehicle | None,
        pedestrian: carla.Actor | None,
        current_image_frame: int,
    ) -> None:
        if ego is None or pedestrian is None:
            return

        try:
            ego_tf = ego.get_transform()
            ped_loc = pedestrian.get_location()
            bb = ego.bounding_box
        except RuntimeError:
            return

        dx = ped_loc.x - ego_tf.location.x
        dy = ped_loc.y - ego_tf.location.y

        yaw = math.radians(ego_tf.rotation.yaw)
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy

        extent_x = bb.extent.x
        extent_y = bb.extent.y

        margin_x = 0.8
        margin_y = 0.8

        inside_x = (-extent_x - margin_x) <= local_x <= (extent_x + margin_x)
        inside_y = (-extent_y - margin_y) <= local_y <= (extent_y + margin_y)

        if inside_x and inside_y:
            self.state.fallback_collision_happened = True
            if self.state.fallback_collision_frame is None:
                self.state.fallback_collision_frame = current_image_frame
            try:
                self.state.last_collision_other = pedestrian.type_id
            except Exception:
                self.state.last_collision_other = "walker.pedestrian"

    def update_ui_collision(self, image_frame: int) -> bool:
        sensor_ui_collision = (
            self.state.collision_frame is not None
            and image_frame >= self.state.collision_frame
        )
        fallback_ui_collision = (
            self.state.fallback_collision_frame is not None
            and image_frame >= self.state.fallback_collision_frame
        )

        self.state.collision_happened = sensor_ui_collision or fallback_ui_collision

        if sensor_ui_collision:
            self.state.collision_source = "sensor"
        elif fallback_ui_collision:
            self.state.collision_source = "fallback"
        else:
            self.state.collision_source = "none"

        return self.state.collision_happened