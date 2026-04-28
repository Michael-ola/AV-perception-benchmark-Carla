from __future__ import annotations

import cv2
import numpy as np

from decision import DecisionState
from collision import CollisionState
from detectors.base_detector import Detection


def draw_ui(
    frame: np.ndarray,
    weather_name: str,
    speed_kmh: float,
    image_frame: int,
    detector_name: str,
    detections: list[Detection],
    decision_state: DecisionState,
    collision_state: CollisionState,
    braking_enabled: bool,
    ped_hit_reaction_done: bool,
    ui_collision: bool,
) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = (0, 255, 0) if det.label == "person" else (255, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{det.label} {det.confidence:.0%}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    if decision_state.best_box is not None:
        x1, y1, x2, y2, _ = decision_state.best_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            frame,
            f"RISK TARGET {decision_state.best_risk:.2f}",
            (x1, min(y2 + 25, frame.shape[0] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 255), (0, 0, 0), -1)

    cv2.putText(frame, f"Weather: {weather_name}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"Detector: {detector_name}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Person Conf: {decision_state.best_person_conf:.0%}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Risk Score: {decision_state.best_risk:.2f}", (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Brake Enabled: {braking_enabled}", (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Image frame: {image_frame}", (20, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    hit_status = "PED HIT REACTION" if ped_hit_reaction_done else "PED NORMAL"
    cv2.putText(frame, hit_status, (760, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Decision: {decision_state.decision}", (760, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, decision_state.decision_color, 2)

    collision_text = "COLLISION: YES" if ui_collision else "COLLISION: NO"
    collision_color = (0, 0, 255) if ui_collision else (0, 255, 0)
    cv2.putText(frame, collision_text, (760, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, collision_color, 2)
    cv2.putText(frame, f"Other: {collision_state.last_collision_other}", (760, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Source: {collision_state.collision_source}", (760, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Sensor frame: {collision_state.collision_frame}", (760, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Fallback frame: {collision_state.fallback_collision_frame}", (760, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(frame, (0, frame.shape[0] - 40), (frame.shape[1], frame.shape[0]), (25, 25, 25), -1)
    bar_width = int(decision_state.best_risk * frame.shape[1])
    if bar_width > 0:
        cv2.rectangle(
            frame,
            (0, frame.shape[0] - 35),
            (bar_width, frame.shape[0] - 5),
            decision_state.decision_color,
            -1,
        )
    cv2.putText(frame, "Pedestrian Risk Score", (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame