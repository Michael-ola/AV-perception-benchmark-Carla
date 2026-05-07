from __future__ import annotations

from performance_logger import PerformanceLogger
import cv2
import carla
import os
import numpy as np
import argparse

import config
from collision import CollisionManager
from control import ControlManager
from decision import DecisionLayer
from detectors.websocket_detector import WebSocketDetector
from logging_utils import CSVLogger
from audio_manager import AudioManager
from scenario import (
    compute_fixed_intercept,
    get_fixed_spawn,
    move_spectator,
    spawn_ego,
    spawn_forced_collision_pedestrian,
    speed_kmh,
    speed_mps,
)
from sensors import SensorManager
from sources.factory import build_source
from ui import draw_ui

from huggingface_hub import login
from dotenv import load_dotenv


load_dotenv()

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)


def safe_destroy(actor):
    try:
        if actor is not None:
            actor.destroy()
    except Exception:
        pass


def carla_image_to_bgr(image: carla.Image | None):
    if image is None:
        return None

    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    frame = arr[:, :, :3].copy()
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="Run CARLA model comparison scenario.")
    parser.add_argument(
        "--model",
        choices=["no_model", "yolo", "detr", "faster_rcnn"],
        default=None,
        help="Detector model to request from the remote detector server.",
    )
    return parser.parse_args()


def build_detector():
    if config.REMOTE_DETECTOR_NAME == "no_model":
        print("No model visual baseline selected. Detector disabled.")
        return None

    if config.DETECTOR_NAME == "websocket":
        return WebSocketDetector(
            server_url=config.WS_SERVER_URL,
            remote_detector_name=config.REMOTE_DETECTOR_NAME,
            jpeg_quality=config.WS_JPEG_QUALITY,
            timeout=config.WS_TIMEOUT,
        )

    raise NotImplementedError(f"Detector '{config.DETECTOR_NAME}' not implemented yet.")


def distance_between_actors(
    actor_a: carla.Actor | None,
    actor_b: carla.Actor | None,
) -> float | None:
    if actor_a is None or actor_b is None:
        return None

    try:
        loc_a = actor_a.get_location()
        loc_b = actor_b.get_location()

        dx = loc_a.x - loc_b.x
        dy = loc_a.y - loc_b.y
        dz = loc_a.z - loc_b.z

        return (dx * dx + dy * dy + dz * dz) ** 0.5

    except RuntimeError:
        return None


def has_pedestrian_cleared_crossing(
    pedestrian: carla.Actor | None,
    crossing_dir: carla.Vector3D | None,
    intercept_location: carla.Location,
    clear_distance: float,
) -> bool:
    if pedestrian is None or crossing_dir is None:
        return False

    try:
        ped_loc = pedestrian.get_location()

        dx = ped_loc.x - intercept_location.x
        dy = ped_loc.y - intercept_location.y
        dz = ped_loc.z - intercept_location.z

        norm = (crossing_dir.x**2 + crossing_dir.y**2 + crossing_dir.z**2) ** 0.5
        if norm < 1e-6:
            return False

        ux = crossing_dir.x / norm
        uy = crossing_dir.y / norm
        uz = crossing_dir.z / norm

        projected_distance = dx * ux + dy * uy + dz * uz

        return projected_distance >= clear_distance

    except RuntimeError:
        return False


def main() -> None:
    args = parse_args()

    if args.model is not None:
        config.REMOTE_DETECTOR_NAME = args.model

    visual_only_baseline = config.REMOTE_DETECTOR_NAME == "no_model"

    print(f"Starting app mode: {config.APP_MODE}")
    print(f"Loading detector: {config.DETECTOR_NAME}")
    print(f"Vision model: {config.REMOTE_DETECTOR_NAME}")

    detector = build_detector()

    if detector is not None:
        print("Detector loaded")
    else:
        print("Detector not loaded for visual-only baseline")

    logger = None
    perf_logger = None

    if not visual_only_baseline:
        logger = CSVLogger(config.REMOTE_DETECTOR_NAME)
        perf_logger = PerformanceLogger(config.REMOTE_DETECTOR_NAME)

    sensor_manager = SensorManager()
    source = build_source(sensor_manager)
    collision_manager = CollisionManager()
    control_manager = ControlManager()
    audio_manager = AudioManager()

    client = carla.Client(config.HOST, config.PORT)
    client.set_timeout(config.TIMEOUT)

    world = client.load_world(config.TOWN_NAME)
    world_map = world.get_map()
    bp_lib = world.get_blueprint_library()
    original_settings = world.get_settings()

    pedestrian = None

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = config.FIXED_DELTA
        world.apply_settings(settings)

        spawn_tf = get_fixed_spawn(world_map, config.SPAWN_INDEX)
        intercept_wp = compute_fixed_intercept(
            world_map,
            spawn_tf,
            config.INTERCEPT_DISTANCE,
        )

        ego = spawn_ego(world, bp_lib, spawn_tf, sensor_manager.actors)

        sensor_manager.attach_camera(
            world,
            bp_lib,
            ego,
            config.IMG_W,
            config.IMG_H,
            config.FOV,
        )

        sensor_manager.attach_chase_camera(
            world,
            bp_lib,
            ego,
            config.IMG_W,
            config.IMG_H,
            config.FOV,
        )

        sensor_manager.attach_collision_sensor(world, bp_lib, ego)

        for _ in range(8):
            world.tick()

        print(f"Map: {world_map.name}")
        print(f"Ego spawn: {spawn_tf.location}")
        print(f"Intercept waypoint: {intercept_wp.transform.location}")

        for weather_name, weather in config.WEATHERS:
            print("\n==============================")
            print(f"Running weather: {weather_name}")
            print("==============================")

            collision_manager.reset()
            control_manager.reset()

            decision_layer = DecisionLayer(
                min_person_conf=config.MIN_PERSON_CONF,
                ttc_brake_thresh=config.BRAKE_RISK_THRESH,
                ttc_monitor_thresh=config.MONITOR_RISK_THRESH,
                braking_enabled=config.ENABLE_BRAKING,
            )

            if pedestrian is not None:
                safe_destroy(pedestrian)
                pedestrian = None

            source.reset()
            world.set_weather(weather)

            ego.set_transform(spawn_tf)
            ego.set_target_velocity(carla.Vector3D(0, 0, 0))
            ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))
            ego.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)
            )

            for _ in range(10):
                world.tick()

            source.reset()

            ped_spawned = False
            ped_started = False
            ped_cleared = False
            collision_sound_played = False
            crossing_dir = None

            scenario_ticks = int(config.SCENARIO_SECONDS / config.FIXED_DELTA)
            ped_start_delay_ticks = int(config.PED_START_DELAY / config.FIXED_DELTA)

            ego_motion_start_tick = None

            resume_after_ped_clear = getattr(config, "RESUME_AFTER_PED_CLEAR", True)
            ped_clear_distance = getattr(config, "PED_CLEAR_DISTANCE", 3.0)

            for tick_idx in range(scenario_ticks):
                current_speed = speed_mps(ego)

                if ego_motion_start_tick is None and current_speed > 0.5:
                    ego_motion_start_tick = tick_idx

                if not ped_spawned and current_speed > 2.0:
                    pedestrian, crossing_dir, _ = spawn_forced_collision_pedestrian(
                        world,
                        bp_lib,
                        intercept_wp,
                        sensor_manager.actors,
                    )
                    ped_spawned = True

                if ped_spawned and not ped_started and ego_motion_start_tick is not None:
                    if (tick_idx - ego_motion_start_tick) >= ped_start_delay_ticks:
                        ped_started = True

                control_manager.update_pedestrian_crossing(
                    ped_started,
                    pedestrian,
                    crossing_dir,
                    config.CROSSING_SPEED,
                )

                world.tick()
                move_spectator(world, ego)

                collision_manager.process_collision_events(
                    sensor_manager.collision_queue
                )

                if (
                    resume_after_ped_clear
                    and ped_started
                    and pedestrian is not None
                    and crossing_dir is not None
                    and not ped_cleared
                ):
                    ped_cleared = has_pedestrian_cleared_crossing(
                        pedestrian=pedestrian,
                        crossing_dir=crossing_dir,
                        intercept_location=intercept_wp.transform.location,
                        clear_distance=ped_clear_distance,
                    )

                    if ped_cleared:
                        print("[SCENARIO] Pedestrian cleared crossing. Ego may continue.")

                ped_relevant = bool(
                    ped_started
                    and not ped_cleared
                    and pedestrian is not None
                )

                ego_ped_distance_m = distance_between_actors(ego, pedestrian)

                frame_data = source.get_frame_data()
                if frame_data is None:
                    continue

                frame = frame_data.frame
                image_frame = frame_data.frame_id

                chase_image = sensor_manager.get_latest_chase_image()
                chase_frame = carla_image_to_bgr(chase_image)

                collision_manager.check_fallback_ped_collision(
                    ego,
                    pedestrian,
                    image_frame,
                )

                ui_collision = collision_manager.update_ui_collision(image_frame)

                if ui_collision and not collision_sound_played:
                    audio_manager.play_pedestrian_cry()
                    collision_sound_played = True

                if detector is None:
                    detections = []
                else:
                    detections = detector.detect(frame, frame_id=image_frame)

                person_dets = [d for d in detections if d.label == "person"]
                num_person_dets = len(person_dets)

                current_speed_kmh = speed_kmh(ego)
                audio_manager.update_engine(current_speed_kmh)

                perception_state = decision_layer.compute_pedestrian_risk(
                    detections=detections,
                    img_w=config.IMG_W,
                    img_h=config.IMG_H,
                    ego_speed_kmh=current_speed_kmh,
                )

                decision_state = decision_layer.make_decision(perception_state)

                if ped_cleared and not ui_collision:
                    decision_state.decision = "PED CLEARED"
                    decision_state.decision_color = (0, 255, 0)
                    decision_state.should_brake = False

                control_manager.apply_ego_control(
                    ego,
                    ui_collision,
                    decision_state.should_brake,
                    config.EGO_THROTTLE,
                )

                if not visual_only_baseline and logger is not None:
                    logger.log_row(
                        weather_name=weather_name,
                        detector_name=config.REMOTE_DETECTOR_NAME,
                        best_person_conf=decision_state.best_person_conf,
                        best_risk=decision_state.best_risk,
                        decision=decision_state.decision,
                        should_brake=decision_state.should_brake,
                        ui_collision=ui_collision,
                        collision_source=collision_manager.state.collision_source,
                        collision_intensity=collision_manager.state.latest_collision_intensity,
                        collision_other=collision_manager.state.last_collision_other,
                        collision_frame=collision_manager.state.collision_frame,
                        fallback_collision_frame=collision_manager.state.fallback_collision_frame,
                        image_frame=image_frame,
                        speed_kmh=current_speed_kmh,
                        ttc=decision_state.ttc,
                        num_person_dets=num_person_dets,
                        ped_relevant=ped_relevant,
                        ego_ped_distance_m=ego_ped_distance_m,
                    )

                frame = draw_ui(
                    frame,
                    weather_name,
                    current_speed_kmh,
                    image_frame,
                    config.REMOTE_DETECTOR_NAME,
                    detections,
                    decision_state,
                    collision_manager.state,
                    config.ENABLE_BRAKING,
                    control_manager.ped_hit_reaction_done,
                    ui_collision,
                    ego_view_frame=chase_frame,
                )

                cv2.imshow(config.WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

        print("Finished all scenarios")

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        if pedestrian is not None:
            safe_destroy(pedestrian)

        source.close()

        if detector is not None and hasattr(detector, "close"):
            detector.close()

        for actor in reversed(sensor_manager.actors):
            safe_destroy(actor)

        world.apply_settings(original_settings)

        if logger is not None:
            logger.close()

        audio_manager.close()
        cv2.destroyAllWindows()

        if not visual_only_baseline and logger is not None and perf_logger is not None:
            perf_logger.compute_and_save(
                frame_log_path=logger.filename
            )
        else:
            print("Visual-only baseline completed. No summary generated.")


if __name__ == "__main__":
    main()