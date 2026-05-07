from __future__ import annotations

import math
import carla


def norm_vec(v: carla.Vector3D) -> carla.Vector3D:
    n = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if n < 1e-6:
        return carla.Vector3D(0.0, 0.0, 0.0)
    return carla.Vector3D(v.x / n, v.y / n, v.z / n)


def vec_mul(v: carla.Vector3D, s: float) -> carla.Vector3D:
    return carla.Vector3D(v.x * s, v.y * s, v.z * s)


def add_loc(loc: carla.Location, vec: carla.Vector3D) -> carla.Location:
    return carla.Location(loc.x + vec.x, loc.y + vec.y, loc.z + vec.z)


def speed_mps(vehicle: carla.Vehicle) -> float:
    vel = vehicle.get_velocity()
    return math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)


def speed_kmh(vehicle: carla.Vehicle) -> float:
    return 3.6 * speed_mps(vehicle)


def get_fixed_spawn(world_map: carla.Map, index: int = 0) -> carla.Transform:
    points = world_map.get_spawn_points()
    if not points:
        raise RuntimeError("No vehicle spawn points found.")
    if index >= len(points):
        raise RuntimeError(f"SPAWN_INDEX {index} out of range. Map has {len(points)} spawns.")
    return points[index]


def spawn_ego(
    world: carla.World,
    bp_lib: carla.BlueprintLibrary,
    spawn_tf: carla.Transform,
    actor_store: list[carla.Actor],
) -> carla.Vehicle:
    ego_bp = bp_lib.find("vehicle.lincoln.mkz_2020")
    if ego_bp is None:
        vehicle_bps = [
            bp for bp in bp_lib.filter("vehicle.*")
            if bp.has_attribute("number_of_wheels")
            and int(bp.get_attribute("number_of_wheels").as_int()) == 4
        ]
        ego_bp = vehicle_bps[0]

    if ego_bp.has_attribute("role_name"):
        ego_bp.set_attribute("role_name", "hero")

    ego = world.try_spawn_actor(ego_bp, spawn_tf)
    if ego is None:
        raise RuntimeError("Failed to spawn ego vehicle.")

    actor_store.append(ego)
    return ego


def move_spectator(world: carla.World, ego: carla.Vehicle) -> None:
    tf = ego.get_transform()
    fwd = norm_vec(tf.get_forward_vector())
    cam_loc = add_loc(tf.location, vec_mul(fwd, -12.0))
    cam_loc.z += 6.0

    world.get_spectator().set_transform(
        carla.Transform(
            cam_loc,
            carla.Rotation(pitch=-20.0, yaw=tf.rotation.yaw, roll=0.0),
        )
    )


def compute_fixed_intercept(
    world_map: carla.Map,
    spawn_tf: carla.Transform,
    distance_ahead: float,
) -> carla.Waypoint:
    spawn_wp = world_map.get_waypoint(
        spawn_tf.location,
        project_to_road=True,
        lane_type=carla.LaneType.Driving,
    )
    if spawn_wp is None:
        raise RuntimeError("Could not get spawn waypoint.")

    current_wp = spawn_wp
    traveled = 0.0

    while traveled < distance_ahead:
        nxt = current_wp.next(2.0)
        if not nxt:
            break
        next_wp = nxt[0]
        traveled += current_wp.transform.location.distance(next_wp.transform.location)
        current_wp = next_wp

    return current_wp


def spawn_forced_collision_pedestrian(
    world: carla.World,
    bp_lib: carla.BlueprintLibrary,
    intercept_wp: carla.Waypoint,
    actor_store: list[carla.Actor],
) -> tuple[carla.Actor, carla.Vector3D, carla.Location]:
    walker_bp = bp_lib.find("walker.pedestrian.0001")
    if walker_bp is None:
        walker_bps = bp_lib.filter("walker.pedestrian.*")
        walker_bp = walker_bps[0]

    if walker_bp.has_attribute("is_invincible"):
        walker_bp.set_attribute("is_invincible", "false")

    lane_center = intercept_wp.transform.location
    lane_center.z += 1.0
    lane_width = intercept_wp.lane_width

    right = norm_vec(intercept_wp.transform.get_right_vector())

    side = 1.0
    start_offset = 1.15 * lane_width
    end_offset = -1.15 * lane_width

    ped_start = add_loc(lane_center, vec_mul(right, side * start_offset))
    ped_end = add_loc(lane_center, vec_mul(right, side * end_offset))

    ped_start.z = lane_center.z
    ped_end.z = lane_center.z

    crossing_dir = carla.Vector3D(
        ped_end.x - ped_start.x,
        ped_end.y - ped_start.y,
        0.0,
    )
    crossing_dir = norm_vec(crossing_dir)

    yaw = math.degrees(math.atan2(crossing_dir.y, crossing_dir.x))

    ped = world.try_spawn_actor(
        walker_bp,
        carla.Transform(ped_start, carla.Rotation(yaw=yaw)),
    )
    if ped is None:
        raise RuntimeError(f"Pedestrian spawn failed at {ped_start}")

    actor_store.append(ped)

    # world.debug.draw_point(ped_start, size=0.25, color=carla.Color(255, 0, 0), life_time=10.0)
    # world.debug.draw_point(lane_center, size=0.25, color=carla.Color(0, 0, 255), life_time=10.0)
    # world.debug.draw_point(ped_end, size=0.25, color=carla.Color(0, 255, 0), life_time=10.0)

    world.debug.draw_string(
        ped_start + carla.Location(z=1.0),
        "PED START",
        color=carla.Color(255, 255, 255),
        life_time=10.0,
    )
    world.debug.draw_string(
        lane_center + carla.Location(z=1.0),
        "INTERCEPT",
        color=carla.Color(255, 255, 255),
        life_time=10.0,
    )
    world.debug.draw_string(
        ped_end + carla.Location(z=1.0),
        "PED END",
        color=carla.Color(255, 255, 255),
        life_time=10.0,
    )

    print("Pedestrian start:", ped_start)
    print("Intercept point :", lane_center)
    print("Pedestrian end  :", ped_end)

    return ped, crossing_dir, lane_center