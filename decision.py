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
        self._decision_history = []
        self._history_size = 7
        # ----------------------------
        # ✅ STABILITY (NEW)
        # ----------------------------
        self._ema_ttc: Optional[float] = None
        self._alpha = 0.35  # smoothing factor (0.2–0.5 works well)

        # hysteresis buffer (prevents flicker)
        self._hysteresis = 0.25

        # lock state (prevents rapid flip-flop)
        self._last_decision = "CLEAR"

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

        best_ttc = None

        for det in detections:
            if det.label != "person":
                continue

            x1, y1, x2, y2 = det.bbox
            conf = det.confidence

            w = max(1, x2 - x1)
            h = max(1, y2 - y1)

            # ----------------------------
            # TTC proxy (stable fallback)
            # ----------------------------
            distance_proxy = 1.0 / h

            if ego_speed > 0.1:
                ttc = distance_proxy / ego_speed
            else:
                ttc = float("inf")

            # clamp extreme noise from DETR
            ttc = max(0.05, min(ttc, 10.0))

            # EMA smoothing (THIS FIXES DETR FLUCTUATION)
            ttc = self._update_ema(ttc)

            # center score
            box_center_x = (x1 + x2) / 2.0
            center_offset = abs(box_center_x - img_center_x) / img_center_x
            center_score = max(0.0, 1.0 - center_offset)

            # risk
            risk = (
                0.55 * conf +
                0.25 * center_score +
                0.20 * (1.0 / (ttc + 1e-6))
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
            perception_state.should_brake = False
            return perception_state

        if perception_state.best_box is None:
            perception_state.decision = "CLEAR"
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False
            return perception_state

        if perception_state.best_person_conf < self.min_person_conf:
            perception_state.decision = "CLEAR"
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False
            return perception_state

        ttc = perception_state.ttc if perception_state.ttc is not None else float("inf")

        # raw decision (no hysteresis here anymore)
        if ttc <= self.ttc_brake_thresh:
            raw = "BRAKE"
        elif ttc <= self.ttc_monitor_thresh:
            raw = "MONITOR"
        else:
            raw = "CLEAR"

        # ----------------------------
        # MAJORITY VOTE SMOOTHING
        # ----------------------------
        self._decision_history.append(raw)

        if len(self._decision_history) > self._history_size:
            self._decision_history.pop(0)

        brake_count = self._decision_history.count("BRAKE")
        monitor_count = self._decision_history.count("MONITOR")
        clear_count = self._decision_history.count("CLEAR")

        # choose majority
        if brake_count >= monitor_count and brake_count >= clear_count:
            final = "BRAKE"
            perception_state.should_brake = True
            perception_state.decision_color = (0, 0, 255)

        elif monitor_count >= clear_count:
            final = "MONITOR"
            perception_state.should_brake = False
            perception_state.decision_color = (0, 165, 255)

        else:
            final = "CLEAR"
            perception_state.should_brake = False
            perception_state.decision_color = (0, 255, 0)

        perception_state.decision = final
        return perception_state

        if not self.braking_enabled:
            perception_state.decision = "NO AUTO BRAKE"
            perception_state.decision_color = (180, 180, 180)
            perception_state.should_brake = False
            return perception_state

        if perception_state.best_box is None:
            perception_state.decision = "CLEAR"
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False
            return perception_state

        if perception_state.best_person_conf < self.min_person_conf:
            perception_state.decision = "CLEAR"
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False
            return perception_state

        ttc = perception_state.ttc
        if ttc is None:
            ttc = float("inf")

        # ----------------------------
        # HYSTERESIS DECISION LOGIC
        # ----------------------------

        brake_enter = self.ttc_brake_thresh + self._hysteresis
        brake_exit = self.ttc_brake_thresh - self._hysteresis

        monitor_enter = self.ttc_monitor_thresh + self._hysteresis
        monitor_exit = self.ttc_monitor_thresh - self._hysteresis

        # KEEP STATE STABLE (VERY IMPORTANT FOR DETR)
        if self._last_decision == "BRAKE":
            if ttc < brake_enter:
                decision = "BRAKE"
            elif ttc < monitor_enter:
                decision = "MONITOR"
            else:
                decision = "CLEAR"

        elif self._last_decision == "MONITOR":
            if ttc < brake_exit:
                decision = "BRAKE"
            elif ttc < monitor_enter:
                decision = "MONITOR"
            else:
                decision = "CLEAR"

        else:
            if ttc < self.ttc_brake_thresh:
                decision = "BRAKE"
            elif ttc < self.ttc_monitor_thresh:
                decision = "MONITOR"
            else:
                decision = "CLEAR"

        # apply decision
        if decision == "BRAKE":
            perception_state.decision_color = (0, 0, 255)
            perception_state.should_brake = True

        elif decision == "MONITOR":
            perception_state.decision_color = (0, 165, 255)
            perception_state.should_brake = False

        else:
            perception_state.decision_color = (0, 255, 0)
            perception_state.should_brake = False

        perception_state.decision = decision
        self._last_decision = decision

        return perception_state