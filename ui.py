from __future__ import annotations

import cv2
import numpy as np


def draw_ui(
    frame,
    weather_name: str,
    speed_kmh: float,
    image_frame: int,
    detector_name: str,
    detections,
    decision_state,
    collision_state,
    braking_enabled: bool,
    ped_hit_reaction_done: bool,
    ui_collision: bool,
):

    h, w, _ = frame.shape

    # =========================
    # TRANSPARENT OVERLAY LAYER
    # =========================
    overlay = frame.copy()

    # ---- small info box (top-left, NOT blocking view) ----
    cv2.rectangle(overlay, (10, 10), (420, 160), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    cv2.putText(frame, f"Weather: {weather_name}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Detector: {detector_name}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Frame: {image_frame}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # =========================
    # RIGHT STATUS PANEL (SMALL)
    # =========================
    cv2.rectangle(frame, (w - 320, 10), (w - 10, 160), (0, 0, 0), -1)

    cv2.putText(frame, f"Decision: {decision_state.decision}",
                (w - 300, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                decision_state.decision_color, 2)

    cv2.putText(frame, f"Brake: {decision_state.should_brake}",
                (w - 300, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)

    ttc = decision_state.ttc
    if ttc is not None:
        cv2.putText(frame, f"TTC: {ttc:.2f}s",
                    (w - 300, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

    # =========================
    # DETECTION VISUALIZATION
    # =========================
    for det in detections:
        x1, y1, x2, y2 = det.bbox

        if det.label == "person":
            color = (0, 0, 255)
        else:
            color = (255, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{det.label} {det.confidence:.2f}",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # =========================
    # COLLISION STATUS (BOTTOM)
    # =========================
    status = "COLLISION: YES" if ui_collision else "COLLISION: NO"
    color = (0, 0, 255) if ui_collision else (0, 255, 0)

    cv2.putText(frame, status, (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return frame