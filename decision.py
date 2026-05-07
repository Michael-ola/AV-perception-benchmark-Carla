from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Optional

from detectors.base_detector import Detection


@dataclass
class DecisionState:
    best_person_conf: float = 0.0
    best_risk: float = 0.0
    best_box: tuple[int, int, int, int, float] | None = None
    decision: str = "CLEAR"
    decision_color: tuple[int, int, int] = (0, 255, 0)
    should_brake: bool = False
    ttc: float | None = None


class DecisionLayer:
    def __init__(
        self,
        min_person_conf: float,
        ttc_brake_thresh: float,
        ttc_monitor_thresh: float,
        braking_enabled: bool,
    ) -> None:
        self.min_person_conf = min_person_conf
        self.ttc_brake_thresh = ttc_brake_thresh
        self.ttc_monitor_thresh = ttc_monitor_thresh
        self.braking_enabled = braking_enabled

        self._ema_ttc: Optional[float] = None
        self._alpha = 0.4

        self._decision_history = []
        self._history_size = 5

    def _update_ema(self, value: float) -> float:
        if self._ema_ttc is None:
            self._ema_ttc = value
        else:
            self._ema_ttc = self._alpha * value + (1 - self._alpha) * self._ema_ttc
        return self._ema_ttc

    def compute_pedestrian_risk(
        self,
        detections: Sequence[Detection],
        img_w: int,
        img_h: int,
        ego_speed_kmh: float,
    ) -> DecisionState:

        state = DecisionState()

        img_center_x = img_w / 2.0
        ego_speed = ego_speed_kmh / 3.6

        # filter persons
        person_dets = [
            d for d in detections
            if d.label == "person" and d.confidence >= self.min_person_conf
        ]

        # remove tiny boxes
        person_dets = [
            d for d in person_dets
            if (d.bbox[3] - d.bbox[1]) > 40
        ]

        if not person_dets:
            # ✅ RESET EMA when nothing is seen
            self._ema_ttc = None
            return state

        best_ttc = None
        
        for det in person_dets:
            x1, y1, x2, y2 = det.bbox
            conf = det.confidence

            h = max(1, y2 - y1)
            distance_proxy = 1.0 / h

            if ego_speed > 0.1:
                ttc = distance_proxy / ego_speed
            else:
                ttc = float("inf")

            ttc = max(0.05, min(ttc, 10.0))
            ttc = self._update_ema(ttc)

            box_center_x = (x1 + x2) / 2.0
            center_offset = abs(box_center_x - img_center_x) / img_center_x
            center_score = max(0.0, 1.0 - center_offset)

            risk = (
                0.6 * conf +
                0.25 * center_score +
                0.15 * (1.0 / (ttc + 1e-6))
            )

            if conf > state.best_person_conf:
                state.best_person_conf = conf

            if best_ttc is None or ttc < best_ttc:
                best_ttc = ttc
                state.ttc = ttc
                state.best_risk = risk
                state.best_box = (x1, y1, x2, y2, conf)

        return state

    def make_decision(self, perception_state: DecisionState) -> DecisionState:

        if not self.braking_enabled:
            perception_state.decision = "NO AUTO BRAKE"
            perception_state.decision_color = (180, 180, 180)
            return perception_state

        if perception_state.best_box is None:
            perception_state.decision = "CLEAR"
            perception_state.decision_color = (0, 255, 0)
            self._decision_history.clear()
            return perception_state

        ttc = perception_state.ttc if perception_state.ttc is not None else float("inf")

        if ttc <= self.ttc_brake_thresh:
            raw = "BRAKE"
        elif ttc <= self.ttc_monitor_thresh:
            raw = "MONITOR"
        else:
            raw = "CLEAR"

        self._decision_history.append(raw)
        if len(self._decision_history) > self._history_size:
            self._decision_history.pop(0)

        final = max(set(self._decision_history), key=self._decision_history.count)

        if final == "BRAKE":
            perception_state.decision_color = (0, 0, 255)
            perception_state.should_brake = True
        elif final == "MONITOR":
            perception_state.decision_color = (0, 165, 255)
            perception_state.should_brake = False
        else:
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False
        perception_state.decision = final
        return perception_state