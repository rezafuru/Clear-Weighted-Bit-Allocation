from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from clear_weighted_visualization.style import BLUE, NEUTRAL, RED, TEAL, configure, finish, read_rows, require_fields


def create_progressive(root: Path, output: Path) -> Path:
    path = root / "results" / "network" / "progressive_capacity.csv"
    rows = read_rows(path)
    require_fields(rows, {"series_key", "capacity_fraction", "mean_clear_fraction"}, path)
    styles = {
        "ca_native": (BLUE, "o", "-", "white"),
        "cw_native": (RED, "o", "-", RED),
        "ca_common": (BLUE, "s", "--", "white"),
        "cw_common": (RED, "s", "--", RED),
        "cw_uniform": (RED, "D", ":", RED),
    }
    if len(rows) != 35 or set(row["series_key"] for row in rows) != set(styles):
        raise ValueError("progressive capacity inputs differ from the paper")
    configure(7)
    fig, ax = plt.subplots()
    for key, (color, marker, line_style, face) in styles.items():
        series = sorted(
            (row for row in rows if row["series_key"] == key), key=lambda row: float(row["capacity_fraction"])
        )
        ax.plot(
            [float(row["capacity_fraction"]) for row in series],
            [100.0 * float(row["mean_clear_fraction"]) for row in series],
            color=color,
            marker=marker,
            linestyle=line_style,
            markerfacecolor=face,
            markeredgewidth=0.7,
            linewidth=1.0,
            markersize=3.2,
        )
    ax.set_xlim(0.18, 1.27)
    ax.set_ylim(0, 103)
    ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25], [".20", ".30", ".40", ".50", ".75", "1.00", "1.25"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Capacity / CA capture", labelpad=2)
    ax.set_ylabel("Full delivery (%)", labelpad=2)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Line2D([], [], color=RED, marker="o", linestyle="none", markerfacecolor=RED, label="CW"),
        Line2D([], [], color=BLUE, marker="o", linestyle="none", markerfacecolor="white", label="CA"),
        Line2D([], [], color=NEUTRAL, marker="o", linestyle="-", markerfacecolor="white", label="Native"),
        Line2D([], [], color=NEUTRAL, marker="s", linestyle="--", markerfacecolor="white", label="Shared"),
        Line2D([], [], color=NEUTRAL, marker="D", linestyle=":", markerfacecolor="white", label="Uniform"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=5,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.25,
        columnspacing=0.55,
    )
    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.31, top=0.78)
    return finish(fig, output / "fig_progressive_capacity.pdf", 251.04, 75.48)


def create_dpmw(root: Path, output: Path) -> Path:
    path = root / "results" / "network" / "dpmw_capacity.csv"
    rows = read_rows(path)
    require_fields(rows, {"profile", "capacity_fraction", "scheduler", "deadline_full_fraction"}, path)
    if len(rows) != 12:
        raise ValueError("DPMW capacity inputs differ from the paper")
    schedulers = ("dpmw", "fixed_two_stage", "deadline_interleave")
    labels = {"dpmw": "DPMW", "fixed_two_stage": "Fixed two-stage", "deadline_interleave": "Deadline interleave"}
    styles = {"dpmw": (RED, ""), "fixed_two_stage": (BLUE, "///"), "deadline_interleave": (TEAL, "...")}
    configure(7)
    fig, axes = plt.subplots(1, 2, sharey=True)
    width = 0.24
    for ax, profile, title in zip(
        axes, ("matched_control", "interrupted"), ("(a) Matched control", "(b) Interrupted"), strict=True
    ):
        for offset, scheduler in enumerate(schedulers):
            series = sorted(
                (row for row in rows if row["profile"] == profile and row["scheduler"] == scheduler),
                key=lambda row: float(row["capacity_fraction"]),
            )
            color, hatch = styles[scheduler]
            ax.bar(
                np.arange(2) + (offset - 1) * width,
                [100.0 * float(row["deadline_full_fraction"]) for row in series],
                width,
                color=color,
                hatch=hatch,
                edgecolor=NEUTRAL,
                linewidth=0.5,
            )
        ax.set_title(title, fontsize=7, pad=1)
        ax.set_xticks([0, 1], ["0.25", "0.35"])
        ax.set_xlabel("Capacity fraction", labelpad=1)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Full delivery (%)", labelpad=2)
    fig.legend(
        handles=[
            Patch(facecolor=styles[key][0], hatch=styles[key][1], edgecolor=NEUTRAL, label=labels[key])
            for key in schedulers
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        handletextpad=0.3,
        columnspacing=0.65,
    )
    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.30, top=0.72, wspace=0.14)
    return finish(fig, output / "fig_dpmw_capacity.pdf", 251.04, 80.4)


def create_dpmw_mechanism(root: Path, output: Path) -> Path:
    path = root / "results" / "network" / "dpmw_mechanism.csv"
    rows = read_rows(path)
    require_fields(rows, {"view", "aggregate", "scheduler", "x", "value", "layer"}, path)
    mean_rows = [row for row in rows if row["aggregate"] == "four_seed_mean"]
    service = [row for row in mean_rows if row["view"] == "dpmw_service_mix"]
    deadline = [row for row in mean_rows if row["view"] == "deadline_yield"]
    if len(service) != 6 or len(deadline) != 6:
        raise ValueError("DPMW mechanism inputs differ from the paper")
    configure(7)
    fig = plt.figure()
    grid = fig.add_gridspec(1, 2, width_ratios=(0.70, 1.30), wspace=0.28)
    left = fig.add_subplot(grid[0, 0])
    deadline_grid = grid[0, 1].subgridspec(1, 2, width_ratios=(0.55, 0.45), wspace=0.04)
    right = fig.add_subplot(deadline_grid[0, 0])
    legend_axis = fig.add_subplot(deadline_grid[0, 1])
    legend_axis.set_axis_off()
    x = np.arange(1, 7)
    base = [
        float(next(row["value"] for row in service if int(row["x"]) == contact and row["layer"] == "base")) * 100
        for contact in x
    ]
    refinement = [100.0 - value for value in base]
    left.bar(x, base, color="#B8B4B0", edgecolor=NEUTRAL, linewidth=0.6)
    left.bar(x, refinement, bottom=base, color="#77726D", edgecolor=NEUTRAL, linewidth=0.6)
    left.set_xlim(0.5, 6.5)
    left.set_ylim(0, 103)
    left.set_xticks(x)
    left.set_yticks([0, 50, 100])
    left.set_xlabel("Contact after interruption", labelpad=1)
    left.set_ylabel("Mean cell share (%)", labelpad=1)
    left.text(3.55, 36, "Base", ha="center", va="center", color=NEUTRAL)
    left.text(3.55, 86, "Refinement", ha="center", va="center", color="white")
    left.spines[["top", "right"]].set_visible(False)
    line_styles = {
        "dpmw": (RED, "o", "-", "DPMW"),
        "fixed": (BLUE, "s", "--", "Fixed two-stage"),
        "interleave": (TEAL, "^", ":", "Deadline\ninterleave"),
    }
    handles = []
    for scheduler, (color, marker, line_style, label) in line_styles.items():
        values = [
            100.0 * float(next(row["value"] for row in deadline if row["scheduler"] == scheduler and row["x"] == layer))
            for layer in ("base", "full")
        ]
        (line,) = right.plot(
            [0, 1],
            values,
            color=color,
            marker=marker,
            linestyle=line_style,
            markerfacecolor="white" if scheduler != "dpmw" else color,
            label=label,
        )
        handles.append(line)
    right.set_xlim(-0.15, 1.15)
    right.set_ylim(0, 103)
    right.set_xticks([0, 1], ["Usable\n1 contact", "Full\n3 contacts"])
    right.set_yticks([0, 50, 100])
    right.set_ylabel("Clear delivery (%)", labelpad=1)
    right.spines[["top", "right"]].set_visible(False)
    legend_axis.legend(
        handles=handles,
        loc="center",
        frameon=False,
        handlelength=1.15,
        handletextpad=0.3,
        labelspacing=0.32,
        borderaxespad=0,
        borderpad=0,
    )
    fig.subplots_adjust(left=0.105, right=0.992, bottom=0.36, top=0.86)
    left_position = left.get_position()
    right_position = right.get_position()
    legend_position = legend_axis.get_position()
    fig.text(
        0.5 * (left_position.x0 + left_position.x1),
        0.895,
        "(a) DPMW service mix",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.text(
        0.5 * (right_position.x0 + legend_position.x1),
        0.895,
        "(b) Separate deadline metrics",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    return finish(fig, output / "fig_dpmw_mechanism.pdf", 251.064, 79.856)
