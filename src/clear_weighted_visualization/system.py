import math
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from clear_weighted_visualization.style import (
    BLUE,
    NEUTRAL,
    TEAL,
    clean_axes,
    configure,
    finish,
    read_rows,
    require_fields,
)


def _survivor_rows(root: Path) -> list[dict[str, str]]:
    path = root / "results" / "figures" / "survivor.csv"
    rows = read_rows(path)
    require_fields(
        rows,
        {"device", "power_mode", "survivor_fraction", "keep_and_grade_ms", "detect_then_drop_ms"},
        path,
    )
    expected = {
        (device, mode, survivor)
        for device, mode in (("nano1", "15W"), ("agx1", "MAXN"))
        for survivor in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    }
    cells = {(row["device"], row["power_mode"], float(row["survivor_fraction"])) for row in rows}
    if cells != expected or len(rows) != len(cells):
        raise ValueError("survivor points differ from the paper")
    for row in rows:
        values = (float(row["keep_and_grade_ms"]), float(row["detect_then_drop_ms"]))
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("survivor timing must be finite and positive")
    return rows


def create_survivor(root: Path, output: Path) -> Path:
    rows = _survivor_rows(root)
    configure()
    fig = plt.figure()
    ax = fig.add_axes((0.155, 0.35, 0.835, 0.63))
    devices = (
        ("nano1", "15W", "Nano 15 W", TEAL, "o"),
        ("agx1", "MAXN", "AGX max", BLUE, "^"),
    )
    values = []
    for device, mode, _, color, marker in devices:
        selected = sorted(
            (row for row in rows if row["device"] == device and row["power_mode"] == mode),
            key=lambda row: float(row["survivor_fraction"]),
        )
        xs = [float(row["survivor_fraction"]) for row in selected]
        keep = [float(row["keep_and_grade_ms"]) for row in selected]
        drop = [float(row["detect_then_drop_ms"]) for row in selected]
        values.extend(keep)
        values.extend(drop)
        ax.plot(xs, keep, color=color, marker=marker, linewidth=1.1, markersize=3.4)
        ax.plot(
            xs,
            drop,
            color=color,
            marker=marker,
            linestyle=(0, (4.2, 2.2)),
            linewidth=1.1,
            markersize=3.4,
        )
    ax.set_xlabel("Survivor fraction", labelpad=2)
    ax.set_ylabel("Per-frame median\ndemand (ms)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_ylim(min(values) - 3, max(values) * 1.035)
    ax.set_yticks([10, 20, 30, 40, 50])
    clean_axes(ax)
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", markersize=3.8, label=label)
        for _, _, label, color, marker in devices
    ]
    handles.extend(
        [
            Line2D([], [], color=NEUTRAL, linestyle="-", linewidth=1.1, label="Clear-weighted"),
            Line2D(
                [],
                [],
                color=NEUTRAL,
                linestyle=(0, (4.2, 2.2)),
                linewidth=1.1,
                label="Detect-then-drop",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.005),
        ncol=4,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.9,
        borderpad=0,
    )
    return finish(fig, output / "fig_survivor_v3.pdf", 251.04, 92.08)


def _energy_rows(root: Path) -> list[dict[str, str]]:
    path = root / "results" / "system_energy_trace.csv"
    rows = read_rows(path)
    require_fields(
        rows,
        {
            "device",
            "power_mode",
            "clock_policy",
            "encoder_size",
            "execution",
            "keep_and_grade_j_net",
            "detector_j_net",
        },
        path,
    )
    groups = (
        ("nano1", "15W"),
        ("nano1", "MAXN_SUPER"),
        ("agx1", "MODE_50W"),
        ("agx1", "MAXN"),
    )
    expected = {(device, mode, size) for device, mode in groups for size in ("full", "half", "quarter")}
    cells = {(row["device"], row["power_mode"], row["encoder_size"]) for row in rows}
    if cells != expected or len(rows) != len(cells):
        raise ValueError("energy rows differ from the paper")
    if any(row["execution"] != "optimized" or row["clock_policy"] != "max" for row in rows):
        raise ValueError("energy rows differ from the paper")
    for row in rows:
        values = (float(row["keep_and_grade_j_net"]), float(row["detector_j_net"]))
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("energy measurements must be finite and positive")
    return rows


def _energy_patch(label: str, hatch: str) -> Patch:
    patch = Patch(facecolor=BLUE, edgecolor=NEUTRAL, linewidth=0.5, hatch=hatch, label=label)
    patch.set_hatchcolor(mcolors.to_rgba("white"))
    return patch


def create_energy(root: Path, output: Path) -> Path:
    rows = _energy_rows(root)
    configure()
    fig = plt.figure()
    ax = fig.add_axes((0.145, 0.20, 0.845, 0.56))
    groups = (
        ("nano1", "15W", "Nano 15 W"),
        ("nano1", "MAXN_SUPER", "Nano max"),
        ("agx1", "MODE_50W", "AGX 50 W"),
        ("agx1", "MAXN", "AGX max"),
    )
    series = (("Full", "full", ""), ("Half", "half", "///"), ("Quarter", "quarter", "..."))
    index = {(row["device"], row["power_mode"], row["encoder_size"]): row for row in rows}
    width = 0.26
    for center, (device, mode, _) in enumerate(groups):
        for offset, (_, size, hatch) in zip((-width, 0.0, width), series):
            row = index[(device, mode, size)]
            ratio = float(row["detector_j_net"]) / float(row["keep_and_grade_j_net"])
            bars = ax.bar(
                center + offset,
                ratio,
                width=width,
                facecolor=BLUE,
                edgecolor=NEUTRAL,
                linewidth=0.5,
                hatch=hatch,
                zorder=2,
            )
            for bar in bars:
                bar.set_hatchcolor(mcolors.to_rgba("white"))
    ax.axhline(1, color="white", linewidth=2, linestyle=(0, (4, 2)), zorder=3)
    ax.axhline(1, color=NEUTRAL, linewidth=1.1, linestyle=(0, (4, 2)), zorder=3)
    ax.set_xticks(range(len(groups)), [label for _, _, label in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 7.2)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_ylabel("Detector energy /\nencode energy")
    clean_axes(ax)
    handles: list[Any] = [_energy_patch(label, hatch) for label, _, hatch in series]
    handles.append(Line2D([], [], color=NEUTRAL, linewidth=1.1, linestyle=(0, (4, 2)), label="Detector = encode"))
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        handlelength=1.3,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.1,
    )
    return finish(fig, output / "fig_energy_v3.pdf", 251.28, 77.44)
