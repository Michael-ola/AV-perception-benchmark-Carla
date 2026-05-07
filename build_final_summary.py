import os
import pandas as pd


WEATHER_ORDER = [
    "ClearNoon",
    "HeavyRain",
    "DenseFog",
    "Night",
    "RainyNight",
]


MODEL_ORDER = [
    "yolo",
    "detr",
    "faster_rcnn",
]


FINAL_COLUMNS = [
    "model",
    "weather",
    "relevant_frame_count",
    "pedestrian_detection_rate",
    "pedestrian_miss_rate",
    "average_detection_confidence",
    "extra_false_pedestrian_frame_rate",
    "false_positive_non_relevant_frame_rate",
    "first_brake_distance_m",
    "minimum_distance_m",
    "braking_rate",
    "collision_rate",
]


def build_final_summary():
    summaries_dir = "logs/summaries"

    dfs = []

    for file in os.listdir(summaries_dir):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(summaries_dir, file))

            if "model" in df.columns:
                dfs.append(df)

    if not dfs:
        print("No model summaries found.")
        return

    full = pd.concat(dfs, ignore_index=True)

    summary = (
        full.groupby(["model", "weather"], as_index=False)
        .agg({
            "relevant_frame_count": "sum",
            "pedestrian_detection_rate": "mean",
            "pedestrian_miss_rate": "mean",
            "average_detection_confidence": "mean",
            "extra_false_pedestrian_frame_rate": "mean",
            "false_positive_non_relevant_frame_rate": "mean",
            "first_brake_distance_m": "mean",
            "minimum_distance_m": "min",
            "braking_rate": "mean",
            "collision_rate": "mean",
        })
    )

    summary["weather"] = pd.Categorical(
        summary["weather"],
        categories=WEATHER_ORDER,
        ordered=True,
    )

    summary["model"] = pd.Categorical(
        summary["model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    summary = summary.sort_values(["model", "weather"])
    summary = summary[FINAL_COLUMNS]

    rate_cols = [
        "pedestrian_detection_rate",
        "pedestrian_miss_rate",
        "average_detection_confidence",
        "extra_false_pedestrian_frame_rate",
        "false_positive_non_relevant_frame_rate",
        "first_brake_distance_m",
        "minimum_distance_m",
        "braking_rate",
        "collision_rate",
    ]

    for col in rate_cols:
        summary[col] = summary[col].round(4)

    final_path = os.path.join("logs", "FINAL_COMPARISON.csv")
    summary.to_csv(final_path, index=False)

    print("📊 FINAL COMPARISON GENERATED")
    print(summary)


if __name__ == "__main__":
    build_final_summary()