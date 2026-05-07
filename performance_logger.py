import os
import pandas as pd


class PerformanceLogger:
    def __init__(self, model_name: str):
        os.makedirs("logs/summaries", exist_ok=True)

        self.model_name = model_name
        self.filename = os.path.join("logs", "summaries", f"{model_name}.csv")

    def compute_and_save(self, frame_log_path: str):
        if not os.path.exists(frame_log_path):
            print(f"No frame log found at {frame_log_path}. Summary not generated.")
            return

        df = pd.read_csv(frame_log_path)

        if df.empty or "weather" not in df.columns:
            print("Frame log is empty or incomplete. Summary not generated.")
            return

        rows = []

        for weather, group in df.groupby("weather"):
            relevant = group["ped_relevant"] == 1
            non_relevant = group["ped_relevant"] == 0

            relevant_frame_count = int(relevant.sum())
            detected = group["num_person_dets"] > 0

            if relevant_frame_count > 0:
                relevant_detected = detected[relevant]

                pedestrian_detection_rate = relevant_detected.mean()
                pedestrian_miss_rate = 1.0 - pedestrian_detection_rate

                average_detection_confidence = group.loc[
                    relevant & (group["best_person_conf"] > 0),
                    "best_person_conf"
                ].mean()

                extra_false_pedestrian_frame_rate = (
                    group.loc[relevant, "num_person_dets"] > 1
                ).mean()
            else:
                pedestrian_detection_rate = None
                pedestrian_miss_rate = None
                average_detection_confidence = None
                extra_false_pedestrian_frame_rate = None

            if int(non_relevant.sum()) > 0:
                false_positive_non_relevant_frame_rate = (
                    group.loc[non_relevant, "num_person_dets"] > 0
                ).mean()
            else:
                false_positive_non_relevant_frame_rate = None

            relevant_group = group.loc[relevant].copy()

            if (
                len(relevant_group) > 0
                and "ego_ped_distance_m" in relevant_group.columns
            ):
                distance_series = relevant_group["ego_ped_distance_m"].dropna()

                minimum_distance_m = (
                    distance_series.min()
                    if len(distance_series) > 0
                    else None
                )

                brake_relevant = relevant_group[
                    (relevant_group["brake_applied"] == 1)
                    & relevant_group["ego_ped_distance_m"].notna()
                ]

                if len(brake_relevant) > 0:
                    first_brake_distance_m = brake_relevant.iloc[0]["ego_ped_distance_m"]
                else:
                    first_brake_distance_m = None
            else:
                minimum_distance_m = None
                first_brake_distance_m = None

            braking_rate = group["brake_applied"].mean()
            collision_rate = group["collision"].mean()

            rows.append({
                "model": self.model_name,
                "weather": weather,
                "relevant_frame_count": relevant_frame_count,
                "pedestrian_detection_rate": pedestrian_detection_rate,
                "pedestrian_miss_rate": pedestrian_miss_rate,
                "average_detection_confidence": average_detection_confidence,
                "extra_false_pedestrian_frame_rate": extra_false_pedestrian_frame_rate,
                "false_positive_non_relevant_frame_rate": false_positive_non_relevant_frame_rate,
                "first_brake_distance_m": first_brake_distance_m,
                "minimum_distance_m": minimum_distance_m,
                "braking_rate": braking_rate,
                "collision_rate": collision_rate,
            })

        summary = pd.DataFrame(rows)

        if summary.empty or "weather" not in summary.columns:
            print("No valid scenario rows found. Summary not generated.")
            return

        weather_order = ["ClearNoon", "HeavyRain", "DenseFog", "Night", "RainyNight"]
        summary["weather"] = pd.Categorical(
            summary["weather"],
            categories=weather_order,
            ordered=True,
        )
        summary = summary.sort_values("weather")

        summary.to_csv(self.filename, index=False)

        print(f"Saved model summary -> {self.filename}")