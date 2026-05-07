#!/usr/bin/env bash

set -e

echo "Creating Tkinter experiment UI files..."

mkdir -p experiment_ui
mkdir -p scripts

cat > experiment_ui/launcher.py <<'EOF'
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "YOLO": "yolo",
    "DETR": "detr",
    "Faster R-CNN": "faster_rcnn",
    "Run all models": "all",
}


class ExperimentLauncher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self.title("CARLA Model Comparison Launcher")
        self.geometry("760x520")
        self.minsize(720, 480)

        self.selected_model = tk.StringVar(value="Run all models")
        self.is_running = False

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self, padding=18)
        main.pack(fill="both", expand=True)

        title = ttk.Label(
            main,
            text="CARLA Object Detection Model Comparison",
            font=("Segoe UI", 18, "bold"),
        )
        title.pack(anchor="w")

        subtitle = ttk.Label(
            main,
            text=(
                "Select a model to run in the existing CARLA/OpenCV scenario window. "
                "After the run finishes, the results dashboard can be opened."
            ),
            wraplength=700,
        )
        subtitle.pack(anchor="w", pady=(6, 18))

        control_frame = ttk.LabelFrame(main, text="Experiment Control", padding=14)
        control_frame.pack(fill="x")

        model_label = ttk.Label(control_frame, text="Model selection")
        model_label.grid(row=0, column=0, sticky="w", padx=(0, 12), pady=6)

        model_combo = ttk.Combobox(
            control_frame,
            textvariable=self.selected_model,
            values=list(MODELS.keys()),
            state="readonly",
            width=28,
        )
        model_combo.grid(row=0, column=1, sticky="w", pady=6)

        self.run_button = ttk.Button(
            control_frame,
            text="Run experiment",
            command=self.run_experiment,
        )
        self.run_button.grid(row=1, column=0, sticky="w", pady=(14, 0))

        self.summary_button = ttk.Button(
            control_frame,
            text="Build final summary",
            command=self.build_summary,
        )
        self.summary_button.grid(row=1, column=1, sticky="w", pady=(14, 0))

        self.dashboard_button = ttk.Button(
            control_frame,
            text="Open results dashboard",
            command=self.open_dashboard,
        )
        self.dashboard_button.grid(row=1, column=2, sticky="w", padx=(12, 0), pady=(14, 0))

        info_frame = ttk.LabelFrame(main, text="Required background services", padding=14)
        info_frame.pack(fill="x", pady=(18, 12))

        info = (
            "Before running an experiment, make sure these are already running:\n"
            "1. CARLA simulator\n"
            "2. Detector server: python detector_server/server.py\n\n"
            "The scenario visualization will still appear in the OpenCV window from main.py."
        )
        ttk.Label(info_frame, text=info, justify="left").pack(anchor="w")

        log_frame = ttk.LabelFrame(main, text="Run Log", padding=10)
        log_frame.pack(fill="both", expand=True, pady=(8, 0))

        self.log_text = tk.Text(log_frame, height=12, wrap="word")
        self.log_text.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.configure(yscrollcommand=scrollbar.set)

    def log(self, message: str) -> None:
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.update_idletasks()

    def set_running_state(self, running: bool) -> None:
        self.is_running = running

        state = "disabled" if running else "normal"
        self.run_button.configure(state=state)
        self.summary_button.configure(state=state)
        self.dashboard_button.configure(state=state)

    def run_experiment(self) -> None:
        if self.is_running:
            return

        label = self.selected_model.get()
        model = MODELS[label]

        thread = threading.Thread(
            target=self._run_experiment_thread,
            args=(model,),
            daemon=True,
        )
        thread.start()

    def _run_experiment_thread(self, model: str) -> None:
        self.after(0, lambda: self.set_running_state(True))

        try:
            if model == "all":
                run_list = ["yolo", "detr", "faster_rcnn"]
            else:
                run_list = [model]

            for selected in run_list:
                self.after(0, lambda m=selected: self.log(f"Starting model run: {m}"))

                cmd = [sys.executable, "main.py", "--model", selected]
                result = subprocess.run(
                    cmd,
                    cwd=PROJECT_ROOT,
                    text=True,
                )

                if result.returncode != 0:
                    self.after(
                        0,
                        lambda m=selected: messagebox.showerror(
                            "Experiment failed",
                            f"The run for {m} failed. Check the terminal output.",
                        ),
                    )
                    return

                self.after(0, lambda m=selected: self.log(f"Finished model run: {m}"))

            self.after(0, self.log, "Building final comparison summary...")
            subprocess.run(
                [sys.executable, "build_final_summary.py"],
                cwd=PROJECT_ROOT,
                check=False,
                text=True,
            )

            self.after(0, self.log, "Experiment sequence completed.")
            self.after(0, self.open_dashboard)

        finally:
            self.after(0, lambda: self.set_running_state(False))

    def build_summary(self) -> None:
        if self.is_running:
            return

        try:
            self.log("Building final comparison summary...")
            subprocess.run(
                [sys.executable, "build_final_summary.py"],
                cwd=PROJECT_ROOT,
                check=True,
                text=True,
            )
            self.log("Final comparison summary generated.")
            messagebox.showinfo("Done", "FINAL_COMPARISON.csv has been generated.")
        except subprocess.CalledProcessError:
            messagebox.showerror("Error", "Failed to build final summary.")

    def open_dashboard(self) -> None:
        dashboard_path = PROJECT_ROOT / "experiment_ui" / "dashboard.py"

        if not dashboard_path.exists():
            messagebox.showerror("Missing file", "experiment_ui/dashboard.py was not found.")
            return

        subprocess.Popen(
            [sys.executable, str(dashboard_path)],
            cwd=PROJECT_ROOT,
        )


if __name__ == "__main__":
    app = ExperimentLauncher()
    app.mainloop()
EOF

cat > experiment_ui/dashboard.py <<'EOF'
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


class ResultsDashboard(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        self.title("CARLA Model Comparison Results")
        self.geometry("1180x760")
        self.minsize(1000, 680)

        self.df = self.load_results()
        self.selected_metric = tk.StringVar(value=METRICS[0][0])

        self._build_ui()
        self.refresh_chart()
        self.populate_table()

    def load_results(self) -> pd.DataFrame:
        if not RESULTS_PATH.exists():
            messagebox.showerror(
                "Missing results",
                f"Could not find results file:\n{RESULTS_PATH}\n\nRun experiments and build the final summary first.",
            )
            return pd.DataFrame()

        df = pd.read_csv(RESULTS_PATH)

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
            width=42,
        )
        metric_combo.pack(side="left")
        metric_combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh_chart())

        content = ttk.PanedWindow(main, orient="vertical")
        content.pack(fill="both", expand=True)

        chart_frame = ttk.LabelFrame(content, text="Visualization", padding=8)
        table_frame = ttk.LabelFrame(content, text="Final Comparison Table", padding=8)

        content.add(chart_frame, weight=3)
        content.add(table_frame, weight=2)

        self.figure = Figure(figsize=(10, 4), dpi=100)
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=chart_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self.tree = ttk.Treeview(table_frame, show="headings")
        self.tree.pack(side="left", fill="both", expand=True)

        y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        y_scroll.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=y_scroll.set)

        x_scroll = ttk.Scrollbar(main, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=x_scroll.set)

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

    def populate_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)

        if self.df.empty:
            return

        columns = list(self.df.columns)
        self.tree["columns"] = columns

        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=160, anchor="center")

        for _, row in self.df.iterrows():
            values = []
            for col in columns:
                value = row[col]
                if isinstance(value, float):
                    values.append(round(value, 4))
                else:
                    values.append(value)
            self.tree.insert("", "end", values=values)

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


if __name__ == "__main__":
    app = ResultsDashboard()
    app.mainloop()
EOF

cat > scripts/run_experiment_ui.sh <<'EOF'
#!/usr/bin/env bash

set -e

python experiment_ui/launcher.py
EOF

chmod +x scripts/run_experiment_ui.sh

echo "Experiment UI files created."
echo ""
echo "Before running, install matplotlib if needed:"
echo "  pip install matplotlib"
echo ""
echo "Run the Tkinter experiment launcher with:"
echo "  ./scripts/run_experiment_ui.sh"
EOF