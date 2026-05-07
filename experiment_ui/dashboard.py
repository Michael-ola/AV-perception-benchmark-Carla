from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import pandas as pd

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "logs" / "FINAL_COMPARISON.csv"

METRICS = [
    ("pedestrian_detection_rate", "Pedestrian Detection Rate"),
    ("pedestrian_miss_rate", "Pedestrian Miss Rate"),
    ("extra_false_pedestrian_frame_rate", "Extra False Pedestrian Frame Rate"),
    ("false_positive_non_relevant_frame_rate", "False Positive Non-Relevant Frame Rate"),
    ("first_brake_distance_m", "First Brake Distance (m)"),
    ("minimum_distance_m", "Minimum Distance (m)"),
    ("braking_rate", "Braking Rate"),
    ("collision_rate", "Collision Rate"),
]

WEATHER_ORDER = ["ClearNoon", "HeavyRain", "DenseFog", "Night", "RainyNight"]
MODEL_ORDER = ["yolo", "detr", "faster_rcnn"]


MODEL_ROW_COLORS = {
    "yolo": "#e8f5e9",
    "detr": "#e3f2fd",
    "faster_rcnn": "#fff3e0",
}


class ResultsDashboard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self.title("CARLA Model Comparison Results")
        self.geometry("1280x800")
        self.minsize(1080, 700)

        self.df = self.load_results()
        self.selected_metric = tk.StringVar(value=METRICS[0][0])

        self._configure_styles()
        self._build_ui()
        self.refresh_chart()
        self.populate_table()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Treeview",
            rowheight=30,
            font=("Segoe UI", 10),
            background="white",
            fieldbackground="white",
        )

        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
            padding=(6, 8),
            background="#1f2937",
            foreground="white",
        )

        style.map(
            "Treeview.Heading",
            background=[("active", "#374151")],
        )

    def load_results(self) -> pd.DataFrame:
        if not RESULTS_PATH.exists():
            messagebox.showerror(
                "Missing results",
                f"Could not find results file:\n{RESULTS_PATH}\n\nRun experiments and build the final summary first.",
            )
            return pd.DataFrame()

        df = pd.read_csv(RESULTS_PATH)

        if "model" in df.columns:
            df = df[df["model"] != "no_model"].copy()

        if "weather" in df.columns:
            df["weather"] = pd.Categorical(
                df["weather"],
                categories=WEATHER_ORDER,
                ordered=True,
            )

        if "model" in df.columns:
            df["model"] = pd.Categorical(
                df["model"],
                categories=MODEL_ORDER,
                ordered=True,
            )

        df = df.sort_values(["model", "weather"])
        return df

    def _build_ui(self) -> None:
        main = ttk.Frame(self, padding=12)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x", pady=(0, 12))

        ttk.Label(
            header,
            text="CARLA Model Comparison Dashboard",
            font=("Segoe UI", 18, "bold"),
        ).pack(side="left")

        button_frame = ttk.Frame(header)
        button_frame.pack(side="right")

        ttk.Button(
            button_frame,
            text="Reload results",
            command=self.reload_results,
        ).pack(side="left", padx=4)

        ttk.Button(
            button_frame,
            text="Export chart PNG",
            command=self.export_chart,
        ).pack(side="left", padx=4)

        ttk.Button(
            button_frame,
            text="Export table CSV",
            command=self.export_table_csv,
        ).pack(side="left", padx=4)

        ttk.Button(
            button_frame,
            text="Close",
            command=self.destroy,
        ).pack(side="left", padx=4)

        controls = ttk.LabelFrame(main, text="Chart Controls", padding=10)
        controls.pack(fill="x", pady=(0, 12))

        ttk.Label(controls, text="Metric").pack(side="left", padx=(0, 8))

        metric_combo = ttk.Combobox(
            controls,
            textvariable=self.selected_metric,
            values=[m[0] for m in METRICS],
            state="readonly",
            width=48,
        )
        metric_combo.pack(side="left")
        metric_combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh_chart())

        content = ttk.PanedWindow(main, orient="vertical")
        content.pack(fill="both", expand=True)

        chart_frame = ttk.LabelFrame(content, text="Visualization", padding=8)
        table_frame = ttk.LabelFrame(content, text="Final Comparison Table", padding=8)

        content.add(chart_frame, weight=3)
        content.add(table_frame, weight=2)

        self.figure = Figure(figsize=(11, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        table_container = ttk.Frame(table_frame)
        table_container.pack(fill="both", expand=True)

        self.tree = ttk.Treeview(
            table_container,
            show="headings",
            selectmode="browse",
        )

        y_scroll = ttk.Scrollbar(
            table_container,
            orient="vertical",
            command=self.tree.yview,
        )

        x_scroll = ttk.Scrollbar(
            table_container,
            orient="horizontal",
            command=self.tree.xview,
        )

        self.tree.configure(
            yscrollcommand=y_scroll.set,
            xscrollcommand=x_scroll.set,
        )

        self.tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

        table_container.rowconfigure(0, weight=1)
        table_container.columnconfigure(0, weight=1)

        legend = ttk.Frame(table_frame)
        legend.pack(fill="x", pady=(8, 0))

        ttk.Label(legend, text="Row colors:").pack(side="left", padx=(0, 8))

        ttk.Label(
            legend,
            text="YOLO",
            background=MODEL_ROW_COLORS["yolo"],
        ).pack(side="left", padx=4)

        ttk.Label(
            legend,
            text="DETR",
            background=MODEL_ROW_COLORS["detr"],
        ).pack(side="left", padx=4)

        ttk.Label(
            legend,
            text="Faster R-CNN",
            background=MODEL_ROW_COLORS["faster_rcnn"],
        ).pack(side="left", padx=4)

    def metric_title(self, metric: str) -> str:
        for key, title in METRICS:
            if key == metric:
                return title
        return metric

    def refresh_chart(self) -> None:
        self.ax.clear()

        if self.df.empty:
            self.ax.set_title("No results available")
            self.canvas.draw()
            return

        metric = self.selected_metric.get()

        if metric not in self.df.columns:
            self.ax.set_title(f"Metric not found: {metric}")
            self.canvas.draw()
            return

        pivot = self.df.pivot_table(
            index="weather",
            columns="model",
            values=metric,
            aggfunc="mean",
        )

        pivot = pivot.reindex(WEATHER_ORDER)

        pivot.plot(kind="bar", ax=self.ax)

        self.ax.set_title(self.metric_title(metric))
        self.ax.set_xlabel("Weather Condition")
        self.ax.set_ylabel(metric)
        self.ax.legend(title="Model")
        self.ax.grid(axis="y", alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

    def readable_column_width(self, column_name: str) -> int:
        widths = {
            "model": 130,
            "weather": 140,
            "relevant_frame_count": 170,
            "pedestrian_detection_rate": 220,
            "pedestrian_miss_rate": 190,
            "average_detection_confidence": 240,
            "extra_false_pedestrian_frame_rate": 260,
            "false_positive_non_relevant_frame_rate": 300,
            "first_brake_distance_m": 210,
            "minimum_distance_m": 190,
            "braking_rate": 140,
            "collision_rate": 140,
        }

        return widths.get(column_name, max(150, len(column_name) * 12))

    def format_value(self, value):
        if pd.isna(value):
            return ""

        if isinstance(value, float):
            return f"{value:.4f}"

        return str(value)

    def row_tag_for_model(self, model: str) -> str:
        model = str(model)

        if model == "yolo":
            return "model_yolo"

        if model == "detr":
            return "model_detr"

        if model == "faster_rcnn":
            return "model_faster_rcnn"

        return "model_default"

    def populate_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        if self.df.empty:
            return

        columns = list(self.df.columns)
        self.tree["columns"] = columns

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(
                col,
                width=self.readable_column_width(col),
                minwidth=100,
                anchor="center",
                stretch=True,
            )

        self.tree.tag_configure("model_yolo", background=MODEL_ROW_COLORS["yolo"])
        self.tree.tag_configure("model_detr", background=MODEL_ROW_COLORS["detr"])
        self.tree.tag_configure(
            "model_faster_rcnn",
            background=MODEL_ROW_COLORS["faster_rcnn"],
        )
        self.tree.tag_configure("model_default", background="white")

        for _, row in self.df.iterrows():
            values = [self.format_value(row[col]) for col in columns]

            model = row["model"] if "model" in row else ""
            tag = self.row_tag_for_model(model)

            self.tree.insert("", "end", values=values, tags=(tag,))

    def reload_results(self) -> None:
        self.df = self.load_results()
        self.refresh_chart()
        self.populate_table()

    def export_chart(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export chart",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )

        if not path:
            return

        self.figure.savefig(path, dpi=180, bbox_inches="tight")
        messagebox.showinfo("Exported", f"Chart exported to:\n{path}")

    def export_table_csv(self) -> None:
        if self.df.empty:
            messagebox.showwarning("No data", "There is no table data to export.")
            return

        path = filedialog.asksaveasfilename(
            title="Export table",
            defaultextension=".csv",
            filetypes=[("CSV file", "*.csv")],
        )

        if not path:
            return

        self.df.to_csv(path, index=False)
        messagebox.showinfo("Exported", f"Table exported to:\n{path}")


if __name__ == "__main__":
    app = ResultsDashboard()
    app.mainloop()