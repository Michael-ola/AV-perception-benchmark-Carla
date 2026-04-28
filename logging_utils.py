from __future__ import annotations

import csv
from datetime import datetime


class CSVLogger:
    def __init__(self) -> None:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"forced_crossing_results_{timestamp_str}.csv"
        self.file = open(self.filename, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "timestamp",
            "weather",
            "detector",
            "best_person_conf",
            "risk_score",
            "decision",
            "brake_applied",
            "collision",
            "collision_source",
            "collision_intensity",
            "collision_other",
            "collision_frame",
            "fallback_collision_frame",
            "image_frame",
            "speed_kmh",
        ])

    def log_row(
        self,
        weather_name: str,
        detector_name: str,
        best_person_conf: float,
        best_risk: float,
        decision: str,
        should_brake: bool,
        ui_collision: bool,
        collision_source: str,
        collision_intensity: float,
        collision_other: str,
        collision_frame,
        fallback_collision_frame,
        image_frame: int,
        speed_kmh: float,
    ) -> None:
        self.writer.writerow([
            datetime.now().strftime("%H:%M:%S"),
            weather_name,
            detector_name,
            round(best_person_conf, 3),
            round(best_risk, 3),
            decision,
            int(should_brake),
            int(ui_collision),
            collision_source,
            round(collision_intensity, 3),
            collision_other,
            collision_frame,
            fallback_collision_frame,
            image_frame,
            round(speed_kmh, 2),
        ])

    def close(self) -> None:
        self.file.close()