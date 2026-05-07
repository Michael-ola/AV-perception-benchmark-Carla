from __future__ import annotations

import cv2
import numpy as np


def _draw_transparent_box(
    frame,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.35,
):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, color, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


def _resize_keep_aspect(image, target_w: int, target_h: int):
    if image is None:
        return None

    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return None

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def _draw_detection_boxes(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det.bbox

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = max(0, int(x2))
        y2 = max(0, int(y2))

        if det.label == "person":
            color = (0, 0, 255)
        else:
            color = (255, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label_text = f"{det.label} {det.confidence:.2f}"
        text_y = max(20, y1 - 6)

        cv2.putText(
            frame,
            label_text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )


def _draw_ego_view_inset(frame, ego_view_frame):
    if ego_view_frame is None:
        return frame

    h, w = frame.shape[:2]

    inset_w = int(w * 0.45)
    inset_h = int(h * 0.38)

    inset = _resize_keep_aspect(ego_view_frame, inset_w, inset_h)
    if inset is None:
        return frame

    margin = 15
    x1 = w - inset_w - margin
    y1 = h - inset_h - margin
    x2 = w - margin
    y2 = h - margin

    cv2.rectangle(frame, (x1 - 3, y1 - 28), (x2 + 3, y2 + 3), (0, 0, 0), -1)

    frame[y1:y2, x1:x2] = inset

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    cv2.putText(
        frame,
        "Ego vehicle view",
        (x1 + 8, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return frame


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
    ego_view_frame=None,
):
    h, w, _ = frame.shape

    frame = _draw_transparent_box(
        frame,
        top_left=(10, 10),
        bottom_right=(430, 160),
        color=(0, 0, 0),
        alpha=0.35,
    )

    cv2.putText(
        frame,
        f"Weather: {weather_name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Detector: {detector_name}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Speed: {speed_kmh:.1f} km/h",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Frame: {image_frame}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    panel_w = 330
    frame = _draw_transparent_box(
        frame,
        top_left=(w - panel_w - 10, 10),
        bottom_right=(w - 10, 160),
        color=(0, 0, 0),
        alpha=0.75,
    )

    cv2.putText(
        frame,
        f"Decision: {decision_state.decision}",
        (w - panel_w, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        decision_state.decision_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Brake: {decision_state.should_brake}",
        (w - panel_w, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    ttc = decision_state.ttc
    if ttc is not None:
        cv2.putText(
            frame,
            f"TTC: {ttc:.2f}s",
            (w - panel_w, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    _draw_detection_boxes(frame, detections)

    status = "COLLISION: YES" if ui_collision else "COLLISION: NO"
    color = (0, 0, 255) if ui_collision else (0, 255, 0)

    cv2.putText(
        frame,
        status,
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )

    frame = _draw_ego_view_inset(frame, ego_view_frame)

    return frame