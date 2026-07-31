import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from clear_weighted_visualization.style import (
    BLUE,
    GREEN,
    NEUTRAL,
    ORANGE,
    RED,
    clean_axes,
    configure,
    finish,
    read_rows,
    require_fields,
)

METHODS = (
    ("keep-and-grade", "Clear-weighted", RED),
    ("CloudScout Rule", "CloudScout Rule", BLUE),
    ("Wang 2024", "Wang adaptation", ORANGE),
    ("Earth+ Rule", "Earth+ Rule", GREEN),
)


def _load(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    method_path = root / "results" / "capture_deletion.csv"
    ceiling_path = root / "results" / "figures" / "deletion_ceiling.csv"
    methods = read_rows(method_path)
    ceilings = read_rows(ceiling_path)
    require_fields(
        methods,
        {"method", "deleted_clear_fraction", "false_positive_component", "designed_component"},
        method_path,
    )
    require_fields(
        ceilings,
        {"rule_label", "global_cloud_cover", "deleted_clear_frac_mean"},
        ceiling_path,
    )
    if {row["method"] for row in methods} != {key for key, _, _ in METHODS} or len(methods) != len(METHODS):
        raise ValueError("capture deletion methods differ from the paper")
    expected_cover = {0.1, 0.3, 0.5, 0.67, 0.8, 0.9}
    cells = {(row["rule_label"], float(row["global_cloud_cover"])) for row in ceilings}
    expected_cells = {(rule, cover) for rule in ("CloudScout Rule", "Earth+ Rule") for cover in expected_cover}
    if cells != expected_cells or len(ceilings) != len(cells):
        raise ValueError("deletion ceiling points differ from the paper")
    for row in ceilings:
        value = float(row["deleted_clear_frac_mean"])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("deletion ceiling must be finite and between zero and one")
    for row in methods:
        total = float(row["deleted_clear_fraction"])
        false_positive = float(row["false_positive_component"])
        designed = float(row["designed_component"])
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in (total, false_positive, designed)):
            raise ValueError(f"invalid deletion result for {row['method']}")
        if not math.isclose(total, false_positive + designed, abs_tol=1e-12):
            raise ValueError(f"deletion components do not sum for {row['method']}")
    return methods, ceilings


def create(root: Path, output: Path) -> Path:
    methods, ceilings = _load(root)
    configure()
    fig = plt.figure()
    left = fig.add_axes([0.15, 0.29, 0.375, 0.66])
    right = fig.add_axes([0.60, 0.29, 0.39, 0.66])
    by_method = {row["method"]: row for row in methods}
    for index, (key, label, color) in enumerate(METHODS):
        row = by_method[key]
        false_positive = float(row["false_positive_component"]) * 100.0
        designed = float(row["designed_component"]) * 100.0
        left.bar(index, false_positive, width=0.72, color=color, edgecolor=NEUTRAL, linewidth=0.5)
        left.bar(
            index,
            designed,
            width=0.72,
            bottom=false_positive,
            color=color,
            edgecolor=NEUTRAL,
            linewidth=0.5,
            hatch="///",
        )
    left.text(0, 0.35, "0", ha="center", va="bottom", color=NEUTRAL, fontsize=7)
    left.set_ylabel("Captured clear pixels\ndeleted (%)", labelpad=2)
    left.set_ylim(0, 14)
    left.set_yticks([0, 3, 6, 9, 12])
    left.set_xticks(range(len(METHODS)), [label for _, label, _ in METHODS], rotation=28, ha="right")
    left.margins(x=0.06)
    clean_axes(left)
    left.legend(
        handles=[
            Patch(facecolor=NEUTRAL, edgecolor=NEUTRAL, label="False positive"),
            Patch(facecolor="white", edgecolor=NEUTRAL, hatch="///", label="Clear sliver"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.02),
        frameon=False,
        handlelength=1.1,
        labelspacing=0.25,
        borderpad=0.15,
    )
    line_style = {
        "CloudScout Rule": (BLUE, "v"),
        "Earth+ Rule": (GREEN, "P"),
    }
    for rule in ("CloudScout Rule", "Earth+ Rule"):
        rows = sorted(
            (row for row in ceilings if row["rule_label"] == rule),
            key=lambda row: float(row["global_cloud_cover"]),
        )
        right.plot(
            [float(row["global_cloud_cover"]) for row in rows],
            [float(row["deleted_clear_frac_mean"]) * 100.0 for row in rows],
            color=line_style[rule][0],
            marker=line_style[rule][1],
            linestyle=(0, (4.2, 2.2)),
            markersize=3.4,
            linewidth=1.0,
            markeredgewidth=0.5,
            label=rule,
        )
    right.axhline(0, color=NEUTRAL, linewidth=1.1, linestyle=(0, (4, 2)))
    right.text(0.92, 0.9, "Clear-weighted", ha="right", va="bottom", fontsize=7, color=NEUTRAL)
    right.set_xlabel("Global cloud cover", labelpad=2)
    right.set_xlim(0.06, 0.94)
    right.set_ylim(-2.5, 35.5)
    right.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    right.set_yticks([0, 10, 20, 30])
    clean_axes(right)
    right.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="v", linestyle=(0, (4.2, 2.2)), label="CloudScout Rule"),
            Line2D([], [], color=GREEN, marker="P", linestyle=(0, (4.2, 2.2)), label="Earth+ Rule"),
        ],
        loc="upper left",
        frameon=False,
        handlelength=1.8,
        labelspacing=0.3,
        borderpad=0.2,
    )
    left.text(-0.14, 0.96, "(a)", transform=left.transAxes, ha="left", va="bottom", fontsize=7)
    right.text(-0.14, 0.96, "(b)", transform=right.transAxes, ha="left", va="bottom", fontsize=7)
    return finish(fig, output / "fig_deletion_v3.pdf", 251.04, 122.56)
