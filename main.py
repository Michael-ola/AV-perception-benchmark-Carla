from __future__ import annotations

import cv2
import carla

import config
from collision import CollisionManager
from control import ControlManager
from decision import DecisionLayer
from detectors.websocket_detector import WebSocketDetector
from logging_utils import CSVLogger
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


def safe_destroy(actor):
    try:
        if actor is not None:
            actor.destroy()
    except Exception:
        pass


def build_detector():
    if config.DETECTOR_NAME == "websocket":
        return WebSocketDetector(
            server_url=config.WS_SERVER_URL,
            remote_detector_name=config.REMOTE_DETECTOR_NAME,
            jpeg_quality=config.WS_JPEG_QUALITY,
            timeout=config.WS_TIMEOUT,
        )

    raise NotImplementedError(f"Detector '{config.DETECTOR_NAME}' not implemented yet.")


def main() -> None:
    print(f"Starting app mode: {config.APP_MODE}")
    print(f"Loading detector: {config.DETECTOR_NAME}")
    detector = build_detector()
    print("✅ Detector loaded")

    logger = CSVLogger()
    sensor_manager = SensorManager()
    source = build_source(sensor_manager)
    collision_manager = CollisionManager()
    control_manager = ControlManager()
    decision_layer = DecisionLayer(
        min_person_conf=0.2,
        ttc_brake_thresh=0.6,     # 🚨 brake if < 0.6 sec
        ttc_monitor_thresh=1.2,   # 👀 monitor if < 1.2 sec
        braking_enabled=True,
    )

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
            world_map, spawn_tf, config.INTERCEPT_DISTANCE
        )

        ego = spawn_ego(world, bp_lib, spawn_tf, sensor_manager.actors)
        sensor_manager.attach_camera(
            world, bp_lib, ego, config.IMG_W, config.IMG_H, config.FOV
        )
        sensor_manager.attach_collision_sensor(world, bp_lib, ego)

        for _ in range(8):
            world.tick()

        print(f"✅ Map: {world_map.name}")
        print(f"✅ Ego spawn: {spawn_tf.location}")
        print(f"✅ Intercept waypoint: {intercept_wp.transform.location}")

        for weather_name, weather in config.WEATHERS:
            collision_manager.reset()
            control_manager.reset()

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
            crossing_dir = None

            scenario_ticks = int(config.SCENARIO_SECONDS / config.FIXED_DELTA)
            ped_start_delay_ticks = int(config.PED_START_DELAY / config.FIXED_DELTA)
            collision_hold_ticks = int(1.5 / config.FIXED_DELTA)

            ego_motion_start_tick = None
            collision_tick = None

            for tick_idx in range(scenario_ticks):
                current_speed = speed_mps(ego)

                if ego_motion_start_tick is None and current_speed > 0.5:
                    ego_motion_start_tick = tick_idx

                if not ped_spawned and current_speed > 2.0:
                    pedestrian, crossing_dir, _ = spawn_forced_collision_pedestrian(
                        world, bp_lib, intercept_wp, sensor_manager.actors
                    )
                    ped_spawned = True

                if ped_spawned and not ped_started and ego_motion_start_tick is not None:
                    if (tick_idx - ego_motion_start_tick) >= ped_start_delay_ticks:
                        ped_started = True

                control_manager.update_pedestrian_crossing(
                    ped_started=ped_started,
                    pedestrian=pedestrian,
                    crossing_dir=crossing_dir,
                    crossing_speed=config.CROSSING_SPEED,
                )

                world.tick()
                move_spectator(world, ego)
                collision_manager.process_collision_events(
                    sensor_manager.collision_queue
                )

                frame_data = source.get_frame_data()
                if frame_data is None:
                    continue

                frame = frame_data.frame
                image_frame = frame_data.frame_id

                collision_manager.check_fallback_ped_collision(
                    ego, pedestrian, image_frame
                )
                ui_collision = collision_manager.update_ui_collision(image_frame)

                if (
                    ui_collision
                    and pedestrian is not None
                    and not control_manager.ped_hit_reaction_done
                ):
                    control_manager.apply_pedestrian_hit_reaction(
                        ego, pedestrian, image_frame
                    )

                detections = detector.detect(frame, frame_id=image_frame)
                print("[DEBUG] all detections:")
                for d in detections:
                    print(f"label={d.label}, conf={d.confidence:.2f}")
                detector_meta = detector.get_latest_metadata()
                det_age = None
                if detector_meta["latest_frame_id"] is not None:
                    det_age = image_frame - detector_meta["latest_frame_id"]

                print(f"[DEBUG] detection_age_frames={det_age}")
                print("[DEBUG] all detections:")
                for d in detections[:5]:
                    print(f"[DEBUG] label={d.label} conf={d.confidence:.3f} bbox={d.bbox}")
                print(
                    f"[DEBUG] frame={image_frame} "
                    f"connected={detector_meta['connected']} "
                    f"det_frame={detector_meta['latest_frame_id']} "
                    f"infer_ms={detector_meta['latest_inference_ms']} "
                    f"err={detector_meta['latest_error']} "
                    f"num_det={len(detections)}"
                )

                detector_meta = detector.get_latest_metadata()
                print(
                    f"[DEBUG] frame={image_frame} "
                    f"connected={detector_meta['connected']} "
                    f"det_frame={detector_meta['latest_frame_id']} "
                    f"infer_ms={detector_meta['latest_inference_ms']} "
                    f"err={detector_meta['latest_error']} "
                    f"num_det={len(detections)}"
                )
                current_speed_kmh = speed_kmh(ego)

                perception_state = decision_layer.compute_pedestrian_risk(
                    detections=detections,
                    img_w=config.IMG_W,
                    img_h=config.IMG_H,
                    ego_speed_kmh=current_speed_kmh,
                )
                decision_state = decision_layer.make_decision(perception_state)

                person_dets = [d for d in detections if d.label == "person"]
                print(f"[DEBUG] person_dets={len(person_dets)}")
                for d in person_dets[:3]:
                    print(f"[DEBUG] person conf={d.confidence:.3f} bbox={d.bbox}")
                control_manager.apply_ego_control(
                    ego=ego,
                    ui_collision=ui_collision,
                    should_brake=decision_state.should_brake,
                    ego_throttle=config.EGO_THROTTLE,
                )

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
                )

                frame = draw_ui(
                    frame=frame,
                    weather_name=weather_name,
                    speed_kmh=current_speed_kmh,
                    image_frame=image_frame,
                    detector_name=config.REMOTE_DETECTOR_NAME,
                    detections=detections,
                    decision_state=decision_state,
                    collision_state=collision_manager.state,
                    braking_enabled=config.ENABLE_BRAKING,
                    ped_hit_reaction_done=control_manager.ped_hit_reaction_done,
                    ui_collision=ui_collision,
                )

                cv2.imshow(config.WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

                if ui_collision and collision_tick is None:
                    collision_tick = tick_idx

                if (
                    collision_tick is not None
                    and (tick_idx - collision_tick) > collision_hold_ticks
                ):
                    break

            ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
            for _ in range(10):
                world.tick()

        print("✅ Finished all scenarios")

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        if pedestrian is not None:
            safe_destroy(pedestrian)

        source.close()

        if hasattr(detector, "close"):
            detector.close()

        for actor in reversed(sensor_manager.actors):
            safe_destroy(actor)

        world.apply_settings(original_settings)
        logger.close()
        cv2.destroyAllWindows()
        print(f"✅ Cleaned up. Logs saved to {logger.filename}")


if __name__ == "__main__":
    main()