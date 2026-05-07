from __future__ import annotations

import csv
import os
from datetime import datetime


class CSVLogger:
    def __init__(self, model_name: str) -> None:
        os.makedirs("logs/frame_logs", exist_ok=True)

        self.model_name = model_name
        self.filename = os.path.join("logs", "frame_logs", f"{model_name}.csv")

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
            "ttc",
            "num_person_dets",
            "ped_relevant",
            "ego_ped_distance_m",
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
        ttc: float | None = None,
        num_person_dets: int = 0,
        ped_relevant: bool = False,
        ego_ped_distance_m: float | None = None,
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
            round(ttc, 3) if ttc is not None else None,
            int(num_person_dets),
            int(ped_relevant),
            round(ego_ped_distance_m, 3) if ego_ped_distance_m is not None else None,
        ])

    def close(self) -> None:
        self.file.close()
        print(f"✅ Frame log saved → {self.filename}")