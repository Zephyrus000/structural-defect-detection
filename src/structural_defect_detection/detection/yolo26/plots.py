"""Headless plots for committed YOLO26 epoch history."""

import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

type Points = list[tuple[int, float]]
type Lines = dict[str, Points]
type Panel = tuple[str, str, Lines]


def _points(history: list[dict], *keys: str, divisor: float = 1) -> Points:
    points = []
    for row in history:
        value = row
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        epoch = row.get("epoch")
        if type(epoch) is int and type(value) in (float, int) and math.isfinite(value):
            points.append((epoch, value / divisor))
    return points


def _write_chart(path: Path, panels: list[Panel]) -> None:
    populated = []
    for title, unit, lines in panels:
        lines = {label: points for label, points in lines.items() if points}
        if lines:
            populated.append((title, unit, lines))
    if not populated:
        return

    columns = min(2, len(populated))
    rows = (len(populated) + columns - 1) // columns
    figure = Figure(figsize=(6 * columns, 3.3 * rows), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    for index, (title, unit, lines) in enumerate(populated, 1):
        axis = figure.add_subplot(rows, columns, index)
        for label, points in lines.items():
            epochs, values = zip(*points, strict=True)
            axis.plot(
                epochs, values, label=label, linewidth=1.7, marker="o" if len(epochs) < 16 else None
            )
        axis.set_title(title, loc="left")
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if unit == "%":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        elif unit:
            axis.set_ylabel(unit)
        axis.grid(True, alpha=0.25)
        if len(lines) > 1:
            axis.legend()

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    try:
        canvas.print_png(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        figure.clear()


def save_plots(output: Path, history: list[dict]) -> None:
    """Render available loss, validation and resource trends from saved history."""
    folder = output / "plots"
    training: list[Panel] = [
        (
            "Training loss",
            "",
            {
                "Total": _points(history, "losses", "total"),
                "Native detection": _points(history, "losses", "native"),
            },
        ),
        (
            "Distillation losses",
            "",
            {
                "Feature": _points(history, "losses", "kd_feature"),
                "CrossKD classification": _points(history, "losses", "kd_classification"),
                "CrossKD localization": _points(history, "losses", "kd_box"),
                "Weighted KD": _points(history, "losses", "kd_total"),
            },
        ),
        ("Learning rate", "", {"Learning rate": _points(history, "learning_rate")}),
        ("Gradient norm", "", {"Gradient norm": _points(history, "gradient_norm")}),
    ]

    validation = [
        {
            "epoch": row.get("epoch"),
            "map_50_95": row.get("validation_map"),
            **(row.get("validation_metrics") or {}),
        }
        for row in history
    ]
    classes = dict.fromkeys(
        name for report in validation for name in (report.get("per_class") or {})
    )
    metrics: list[Panel] = [
        (
            "Validation mAP",
            "%",
            {
                "mAP@50–95": _points(validation, "map_50_95"),
                "mAP@50": _points(validation, "map_50"),
                "mAP@75": _points(validation, "map_75"),
            },
        ),
        (
            "False positives per image",
            "FP / image",
            {"FP / image": _points(validation, "false_positives_per_image")},
        ),
    ]
    for title, unit, key in (
        ("AP@50–95 by class", "%", "ap_50_95"),
        ("Recall by class", "%", "recall"),
        ("False positives by class", "Count", "false_positives"),
    ):
        metrics.append(
            (title, unit, {name: _points(validation, "per_class", name, key) for name in classes})
        )

    runtime: list[Panel] = [
        (
            "Epoch duration",
            "Seconds",
            {
                "Training": _points(history, "training_seconds"),
                "Validation": _points(history, "validation_seconds"),
            },
        ),
        (
            "Peak GPU memory",
            "MiB",
            {"VRAM": _points(history, "peak_vram_bytes", divisor=1024**2)},
        ),
    ]
    _write_chart(folder / "training.png", training)
    _write_chart(folder / "validation.png", metrics)
    _write_chart(folder / "runtime.png", runtime)
