from __future__ import annotations

import math
import time
import carla


def norm_vec(v: carla.Vector3D) -> carla.Vector3D:
    n = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if n < 1e-6:
        return carla.Vector3D(0.0, 0.0, 0.0)
    return carla.Vector3D(v.x / n, v.y / n, v.z / n)


class ControlManager:
    def __init__(self) -> None:
        self.ped_hit_reaction_done = False
        self.ped_hit_freeze_until: float | None = None

    def reset(self) -> None:
        self.ped_hit_reaction_done = False
        self.ped_hit_freeze_until = None

    def update_pedestrian_crossing(
        self,
        ped_started: bool,
        pedestrian: carla.Actor | None,
        crossing_dir: carla.Vector3D | None,
        crossing_speed: float,
    ) -> None:
        if (
            ped_started
            and pedestrian is not None
            and crossing_dir is not None
            and not self.ped_hit_reaction_done
        ):
            pedestrian.apply_control(
                carla.WalkerControl(
                    direction=crossing_dir,
                    speed=crossing_speed,
                    jump=False,
                )
            )

    def apply_pedestrian_hit_reaction(
        self,
        ego: carla.Vehicle | None,
        pedestrian: carla.Actor | None,
        image_frame: int | None = None,
    ) -> None:
        if self.ped_hit_reaction_done or ego is None or pedestrian is None:
            return

        try:
            ego_tf = ego.get_transform()
            ego_vel = ego.get_velocity()
            fwd = norm_vec(ego_tf.get_forward_vector())

            pedestrian.apply_control(
                carla.WalkerControl(
                    direction=carla.Vector3D(0.0, 0.0, 0.0),
                    speed=0.0,
                    jump=False,
                )
            )

            pedestrian.set_simulate_physics(True)

            ego_speed = math.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)

            forward_strength = 90.0 + 18.0 * ego_speed
            upward_strength = 45.0 + 6.0 * ego_speed
            lateral_strength = 10.0

            impulse = carla.Vector3D(
                x=fwd.x * forward_strength - fwd.y * lateral_strength,
                y=fwd.y * forward_strength + fwd.x * lateral_strength,
                z=upward_strength,
            )

            pedestrian.add_impulse(impulse)

            self.ped_hit_reaction_done = True
            self.ped_hit_freeze_until = time.time() + 1.0

            print(f"✅ Applied pedestrian hit reaction at frame {image_frame}")
        except RuntimeError:
            pass

    # def apply_ego_control(
    #     self,
    #     ego: carla.Vehicle,
    #     ui_collision: bool,
    #     should_brake: bool,
    #     ego_throttle: float,
    # ) -> None:
    #     if ui_collision:
    #         ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
    #     elif should_brake:
    #         ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
    #     else:
    #         ego.apply_control(carla.VehicleControl(throttle=ego_throttle, brake=0.0, steer=0.0))

        
    def apply_ego_control(
        self,
        ego: carla.Vehicle,
        ui_collision: bool,
        should_brake: bool,
        ego_throttle: float,
    ) -> None:
        if ui_collision:
            print("[DEBUG] APPLY CONTROL: COLLISION BRAKE")
            ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        elif should_brake:
            print("[DEBUG] APPLY CONTROL: VISION BRAKE")
            ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        else:
            print(f"[DEBUG] APPLY CONTROL: THROTTLE {ego_throttle}")
            ego.apply_control(carla.VehicleControl(throttle=ego_throttle, brake=0.0, steer=0.0))