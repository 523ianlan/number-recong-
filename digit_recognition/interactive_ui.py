from __future__ import annotations

import tkinter as tk

import numpy as np
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from .config import AppConfig, NUM_CLASSES
from .data_processing import preprocess_pil_digit
from .model_loader import ModelSuite


def predict_neural_distribution(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(tensor.to(device))
        return torch.softmax(logits, dim=1)[0].cpu().numpy()


class InteractiveDigitRecognizerUI:
    def __init__(self, config: AppConfig, models: ModelSuite, device: torch.device) -> None:
        self.config = config
        self.models = models
        self.device = device

    def launch(self) -> None:
        ui = self.config.ui
        chart_methods = ["Mean", "SVD", "HOSVD", "MLP", "CNN"]
        base_colors = {
            "Mean": "#4c78a8",
            "SVD": "#f58518",
            "HOSVD": "#54a24b",
            "MLP": "#e45756",
            "CNN": "#72b7b2",
        }
        highlight_color = "#1f1f1f"

        root = tk.Tk()
        root.title("USPS Digit Recognizer")
        root.geometry(f"{ui.window_width}x{ui.window_height}")
        root.minsize(ui.min_window_width, ui.min_window_height)
        root.resizable(True, True)

        main_frame = tk.Frame(root, padx=18, pady=18)
        main_frame.pack(fill="both", expand=True)

        left_frame = tk.Frame(main_frame)
        left_frame.pack(side="left", fill="y")

        tk.Label(left_frame, text="Draw a digit (0-9)", font=("Arial", 20, "bold")).pack(anchor="w", pady=(0, 8))
        tk.Label(
            left_frame,
            text="The canvas is converted into a USPS-style 16x16 image before every prediction.",
            justify="left",
            wraplength=max(360, ui.canvas_size - 20),
            font=("Arial", 11),
        ).pack(anchor="w", pady=(0, 10))

        canvas = tk.Canvas(
            left_frame,
            width=ui.canvas_size,
            height=ui.canvas_size,
            bg="white",
            cursor="cross",
            highlightthickness=1,
        )
        canvas.pack()

        button_frame = tk.Frame(left_frame, pady=12)
        button_frame.pack(fill="x")

        right_frame = tk.Frame(main_frame, padx=22)
        right_frame.pack(side="left", fill="both", expand=True)

        prediction_var = tk.StringVar(value="CNN Prediction: draw something")
        detail_var = tk.StringVar(value="Predictions will appear here.")
        auto_predict_var = tk.BooleanVar(value=True)

        tk.Label(right_frame, textvariable=prediction_var, font=("Arial", 22, "bold"), justify="left").pack(anchor="w")
        tk.Label(
            right_frame,
            textvariable=detail_var,
            justify="left",
            anchor="w",
            font=("Consolas", 14),
            wraplength=980,
            pady=10,
        ).pack(anchor="w", fill="x")
        tk.Checkbutton(right_frame, text="Auto predict after each stroke", variable=auto_predict_var, font=("Arial", 11)).pack(
            anchor="w", pady=(0, 8)
        )

        chart_frame = tk.Frame(right_frame)
        chart_frame.pack(fill="both", expand=True)

        figure = Figure(figsize=(10.8, 8.8), dpi=100)
        axes = figure.subplots(3, 2)
        figure.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.08, hspace=0.52, wspace=0.26)
        axes_flat = axes.flatten()

        chart_artists: dict[str, dict[str, object]] = {}
        for idx, method in enumerate(chart_methods):
            ax = axes_flat[idx]
            bars = ax.bar(np.arange(NUM_CLASSES), np.zeros(NUM_CLASSES), color=base_colors[method], edgecolor="black", linewidth=0.6)
            texts = [
                ax.text(x, 0.02, "0.00", ha="center", va="bottom", fontsize=7, rotation=90, clip_on=True)
                for x in range(NUM_CLASSES)
            ]
            ax.set_title(f"{method}: waiting", fontsize=11, fontweight="bold")
            ax.set_xlabel("Label", fontsize=9)
            ax.set_ylabel("Prob.", fontsize=9)
            ax.set_xticks(np.arange(NUM_CLASSES))
            ax.set_xticklabels([str(i) for i in range(NUM_CLASSES)], fontsize=8)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(axis="y", alpha=0.25)
            chart_artists[method] = {"ax": ax, "bars": bars, "texts": texts}

        axes_flat[-1].axis("off")

        figure_canvas = FigureCanvasTkAgg(figure, master=chart_frame)
        figure_canvas.get_tk_widget().pack(fill="both", expand=True)
        figure_canvas.draw_idle()

        backing_image = Image.new("L", (ui.canvas_size, ui.canvas_size), color=ui.background_value)
        backing_draw = ImageDraw.Draw(backing_image)
        stroke_history: list[list[tuple[str, tuple[int, ...]]]] = []
        current_stroke: list[tuple[str, tuple[int, ...]]] = []
        state = {"last_x": None, "last_y": None, "after_id": None}

        def draw_command(target_canvas: tk.Canvas, target_draw: ImageDraw.ImageDraw, command: tuple[str, tuple[int, ...]]) -> None:
            kind, values = command
            if kind == "oval":
                x0, y0, x1, y1 = values
                target_canvas.create_oval(x0, y0, x1, y1, fill="black", outline="black")
                target_draw.ellipse((x0, y0, x1, y1), fill=ui.foreground_value)
            elif kind == "line":
                x0, y0, x1, y1 = values
                target_canvas.create_line(x0, y0, x1, y1, fill="black", width=ui.brush_size, capstyle=tk.ROUND, smooth=True)
                target_draw.line((x0, y0, x1, y1), fill=ui.foreground_value, width=ui.brush_size)

        def redraw_from_history() -> None:
            nonlocal backing_image, backing_draw
            canvas.delete("all")
            backing_image = Image.new("L", (ui.canvas_size, ui.canvas_size), color=ui.background_value)
            backing_draw = ImageDraw.Draw(backing_image)
            for stroke in stroke_history:
                for command in stroke:
                    draw_command(canvas, backing_draw, command)

        def update_probability_charts(probability_map: dict[str, np.ndarray]) -> None:
            for method, probs in probability_map.items():
                chart = chart_artists[method]
                ax = chart["ax"]
                bars = chart["bars"]
                texts = chart["texts"]
                pred = int(np.argmax(probs))
                conf = float(probs[pred])
                ax.set_title(f"{method}: {pred} ({conf * 100:.1f}%)", fontsize=11, fontweight="bold")
                for label_idx, (bar, text_artist) in enumerate(zip(bars, texts)):
                    value = float(probs[label_idx])
                    bar.set_height(value)
                    bar.set_color(highlight_color if label_idx == pred else base_colors[method])
                    text_artist.set_text(f"{value:.2f}")
                    text_artist.set_position((bar.get_x() + bar.get_width() / 2.0, min(value + 0.025, 0.97)))
                ax.set_ylim(0.0, 1.0)
            figure_canvas.draw_idle()

        def reset_probability_charts() -> None:
            zero_map = {method: np.zeros(NUM_CLASSES, dtype=np.float32) for method in chart_methods}
            update_probability_charts(zero_map)
            for method in chart_methods:
                chart_artists[method]["ax"].set_title(f"{method}: waiting", fontsize=11, fontweight="bold")
            figure_canvas.draw_idle()

        def clear_canvas() -> None:
            stroke_history.clear()
            current_stroke.clear()
            if state["after_id"] is not None:
                root.after_cancel(state["after_id"])
                state["after_id"] = None
            canvas.delete("all")
            backing_draw.rectangle((0, 0, ui.canvas_size, ui.canvas_size), fill=ui.background_value)
            prediction_var.set("CNN Prediction: draw something")
            detail_var.set("Predictions will appear here.")
            reset_probability_charts()

        def undo_last_stroke() -> None:
            if not stroke_history:
                return
            stroke_history.pop()
            current_stroke.clear()
            redraw_from_history()
            if auto_predict_var.get():
                schedule_prediction()
            else:
                prediction_var.set("CNN Prediction: draw something")
                detail_var.set("Predictions will appear here.")
                reset_probability_charts()

        def run_prediction() -> None:
            state["after_id"] = None
            processed = preprocess_pil_digit(backing_image, invert=True)
            if processed.max() < 0.05:
                prediction_var.set("CNN Prediction: draw something")
                detail_var.set("Predictions will appear here.")
                reset_probability_charts()
                return

            vec_2d = processed.reshape(1, -1)
            mean_probs = self.models.mean.predict_proba(vec_2d)[0]
            svd_probs = self.models.svd.predict_proba(vec_2d)[0]
            hosvd_probs = self.models.hosvd.predict_proba(processed[None, :, :])[0]
            mlp_probs = predict_neural_distribution(self.models.mlp, torch.tensor(vec_2d, dtype=torch.float32), self.device)
            cnn_probs = predict_neural_distribution(
                self.models.cnn,
                torch.tensor(processed[None, None, :, :], dtype=torch.float32),
                self.device,
            )

            probability_map = {
                "Mean": mean_probs,
                "SVD": svd_probs,
                "HOSVD": hosvd_probs,
                "MLP": mlp_probs,
                "CNN": cnn_probs,
            }
            update_probability_charts(probability_map)

            cnn_pred = int(np.argmax(cnn_probs))
            cnn_conf = float(cnn_probs[cnn_pred])
            prediction_var.set(f"CNN Prediction: {cnn_pred} ({cnn_conf * 100:.1f}%)")
            detail_var.set(
                "\n".join(
                    [
                        f"Mean  : {int(np.argmax(mean_probs))} ({float(np.max(mean_probs)) * 100:.1f}%)",
                        f"SVD   : {int(np.argmax(svd_probs))} ({float(np.max(svd_probs)) * 100:.1f}%)",
                        f"HOSVD : {int(np.argmax(hosvd_probs))} ({float(np.max(hosvd_probs)) * 100:.1f}%)",
                        f"MLP   : {int(np.argmax(mlp_probs))} ({float(np.max(mlp_probs)) * 100:.1f}%)",
                        f"CNN   : {cnn_pred} ({cnn_conf * 100:.1f}%)",
                    ]
                )
            )

        def schedule_prediction() -> None:
            if state["after_id"] is not None:
                root.after_cancel(state["after_id"])
            state["after_id"] = root.after(ui.auto_predict_delay_ms, run_prediction)

        def start_stroke(event: tk.Event) -> None:
            state["last_x"] = event.x
            state["last_y"] = event.y
            radius = ui.brush_size // 2
            current_stroke.clear()
            oval_cmd = ("oval", (event.x - radius, event.y - radius, event.x + radius, event.y + radius))
            current_stroke.append(oval_cmd)
            draw_command(canvas, backing_draw, oval_cmd)

        def draw_stroke(event: tk.Event) -> None:
            last_x = state["last_x"]
            last_y = state["last_y"]
            if last_x is None or last_y is None:
                state["last_x"] = event.x
                state["last_y"] = event.y
                return

            line_cmd = ("line", (last_x, last_y, event.x, event.y))
            current_stroke.append(line_cmd)
            draw_command(canvas, backing_draw, line_cmd)
            state["last_x"] = event.x
            state["last_y"] = event.y

            if auto_predict_var.get():
                schedule_prediction()

        def end_stroke(_: tk.Event) -> None:
            if current_stroke:
                stroke_history.append(current_stroke.copy())
                current_stroke.clear()
            state["last_x"] = None
            state["last_y"] = None
            if auto_predict_var.get():
                schedule_prediction()

        tk.Button(button_frame, text="Predict", command=run_prediction, width=14, font=("Arial", 11)).pack(side="left", padx=(0, 10))
        tk.Button(button_frame, text="Undo Stroke", command=undo_last_stroke, width=14, font=("Arial", 11)).pack(
            side="left", padx=(0, 10)
        )
        tk.Button(button_frame, text="Clear", command=clear_canvas, width=14, font=("Arial", 11)).pack(side="left")

        canvas.bind("<Button-1>", start_stroke)
        canvas.bind("<B1-Motion>", draw_stroke)
        canvas.bind("<ButtonRelease-1>", end_stroke)

        clear_canvas()
        root.mainloop()
