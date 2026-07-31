import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from clear_weighted_visualization.style import (
    BLUE,
    GREEN,
    ORANGE,
    RED,
    TEAL,
    configure,
    finish,
    read_rows,
    require_fields,
)

STYLES: dict[str, tuple[str, str, Any, float, float]] = {
    "Clear-weighted": (RED, "o", "-", 1.0, 2.7),
    "Cloud-agnostic": (BLUE, "o", (0, (2.6, 1.2)), 0.95, 2.7),
    "ELIC": (TEAL, "^", (0, (2.4, 1.2, 0.7, 1.2)), 0.9, 3.0),
    "Minnen 2018": (ORANGE, "s", (0, (0.9, 1.1)), 1.0, 2.5),
    "JPEG 2000": (GREEN, "x", "-", 0.8, 3.0),
}

ENGINE_NAMES = {
    "improved-checkerboard cloud-agnostic": "Cloud-agnostic",
    "ELIC cloud-agnostic": "ELIC",
    "Minnen 2018 mean cloud-agnostic": "Minnen 2018",
    "JPEG2000": "JPEG 2000",
}

EXPECTED_SETTINGS = {
    "Clear-weighted": {"100", "300", "550", "1000", "3000"},
    "Cloud-agnostic": {
        "rate_weight 100",
        "rate_weight 300",
        "rate_weight 550",
        "rate_weight 1000",
        "rate_weight 3000",
    },
    "ELIC": {
        "rate_weight 75",
        "rate_weight 150",
        "rate_weight 300",
        "rate_weight 600",
        "rate_weight 1200",
    },
    "Minnen 2018": {
        "rate_weight 75",
        "rate_weight 150",
        "rate_weight 300",
        "rate_weight 600",
        "rate_weight 1200",
    },
    "JPEG 2000": {
        "ratio 850",
        "ratio 700",
        "ratio 600",
        "ratio 500",
        "ratio 400",
        "ratio 320",
        "ratio 250",
        "ratio 200",
    },
}


def _point(row: dict[str, str], setting: str) -> dict[str, float | str]:
    bpp = float(row["bpp_real"])
    clear = float(row["psnr_clear_db"])
    cloud = float(row["psnr_cloud_db"])
    if not all(math.isfinite(value) for value in (bpp, clear, cloud)) or bpp <= 0:
        raise ValueError("RD values must be finite and coded rate must be positive")
    return {"setting": setting, "bpp": bpp, "clear": clear, "cloud": cloud}


def _load(root: Path) -> dict[str, list[dict[str, float | str]]]:
    headline_path = root / "results" / "compression_headline.csv"
    baseline_path = root / "results" / "baseline_rd.csv"
    headline = read_rows(headline_path)
    baseline = read_rows(baseline_path)
    fields = {"bpp_real", "psnr_clear_db", "psnr_cloud_db"}
    require_fields(headline, fields | {"rate_weight"}, headline_path)
    require_fields(baseline, fields | {"engine", "setting"}, baseline_path)
    points: dict[str, list[dict[str, float | str]]] = {name: [] for name in STYLES}
    for row in headline:
        points["Clear-weighted"].append(_point(row, row["rate_weight"]))
    for row in baseline:
        name = ENGINE_NAMES.get(row["engine"])
        if name is None:
            raise ValueError(f"unexpected RD engine {row['engine']}")
        if name == "JPEG 2000" and row["setting"] == "ratio 2500":
            continue
        points[name].append(_point(row, row["setting"]))
    for name, rows in points.items():
        settings = [str(row["setting"]) for row in rows]
        if set(settings) != EXPECTED_SETTINGS[name] or len(settings) != len(set(settings)):
            raise ValueError(f"{name} RD settings differ from the paper")
        rows.sort(key=lambda row: float(row["bpp"]))
    return points


def _draw_panel(
    ax: plt.Axes,
    points: dict[str, list[dict[str, float | str]]],
    metric: str,
    title: str,
) -> None:
    for name in reversed(tuple(STYLES)):
        color, marker, line_style, width, marker_size = STYLES[name]
        rows = points[name]
        marker_face = "none" if name in {"Cloud-agnostic", "Minnen 2018", "JPEG 2000"} else color
        marker_edge = "white" if name == "ELIC" else color
        ax.plot(
            [float(row["bpp"]) for row in rows],
            [float(row[metric]) for row in rows],
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=width,
            markersize=marker_size,
            markerfacecolor=marker_face,
            markeredgecolor=marker_edge,
            markeredgewidth=0.7,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.008, 0.13)
    ax.set_ylim(25.5, 46.6)
    ax.set_xticks([0.01, 0.02, 0.05, 0.1], ["0.01", "0.02", "0.05", "0.1"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([30, 35, 40, 45])
    ax.text(0.045, 0.96, title, transform=ax.transAxes, fontsize=6.2, ha="left", va="top")
    ax.tick_params(width=0.6, length=2.6, pad=2)


def _legend_handle(name: str) -> Line2D:
    color, marker, line_style, width, marker_size = STYLES[name]
    marker_face = "none" if name in {"Cloud-agnostic", "Minnen 2018", "JPEG2000"} else color
    return Line2D(
        [],
        [],
        color=color,
        marker=marker,
        linestyle=line_style,
        linewidth=width,
        markersize=marker_size,
        markerfacecolor=marker_face,
        markeredgecolor=color,
        label=name,
    )


def create(root: Path, output: Path) -> Path:
    points = _load(root)
    configure(7)
    fig = plt.figure()
    left = fig.add_axes((0.055, 0.22, 0.475, 0.64))
    right = fig.add_axes((0.545, 0.22, 0.445, 0.64), sharey=left)
    _draw_panel(left, points, "clear", "Clear-region PSNR (dB)")
    _draw_panel(right, points, "cloud", "Cloud-region PSNR (dB)")
    right.tick_params(axis="y", which="both", left=False, labelleft=False)
    order = ("Clear-weighted", "Cloud-agnostic", "ELIC", "Minnen 2018", "JPEG 2000")
    fig.legend(
        handles=[_legend_handle(name) for name in order],
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=5,
        frameon=False,
        fontsize=6.1,
        handlelength=1.4,
        handletextpad=0.3,
        columnspacing=0.65,
        borderpad=0,
    )
    fig.text(0.52, 0.035, "Real coded bits per pixel", ha="center", va="bottom", fontsize=8)
    return finish(fig, output / "fig_c1_rd3.pdf", 251.04, 91.12)
