from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "Demo": "no_model",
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
