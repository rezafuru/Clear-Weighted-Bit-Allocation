from pathlib import Path

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.path import Path as MatplotlibPath

from clear_weighted_visualization.style import (
    COOL,
    NEUTRAL,
    ORANGE,
    RED,
    TEAL,
    clean_axes,
    configure,
    finish,
    read_rows,
    require_fields,
)

X_LIMIT = (-100.0, 115.0)
Y_LIMIT = (-4.0, 2.5)
X_GRID = (-100.0, 125.0)
Y_GRID = (-13.0, 7.0)
TERCILES = (
    ("cloudy", "Mostly cloudy", ORANGE, (0, (4.2, 1.4, 1.0, 1.4)), "^", (0.5,), 0.9),
    ("mid", "Mixed", TEAL, (0, (3.0, 1.6)), "s", (0.9, 0.5), 0.72),
    ("clear", "Mostly clear", RED, "-", "o", (0.9, 0.5), 1.8),
)


def _shade(color: str, target: str, fraction: float) -> str:
    source = np.asarray(colors.to_rgb(color))
    destination = np.asarray(colors.to_rgb(target))
    return colors.to_hex((1 - fraction) * source + fraction * destination)


def _load(
    root: Path,
) -> tuple[list[dict[str, float | int | str | None]], np.ndarray, np.ndarray]:
    contour_path = root / "results" / "figures" / "per_image_contours.csv"
    byte_path = root / "results" / "figures" / "per_image_bytes.csv"
    contour_rows = read_rows(contour_path)
    byte_rows = read_rows(byte_path)
    require_fields(
        contour_rows,
        {"image_id", "rate_weight", "tercile", "byte_change_pct", "clear_psnr_change_db"},
        contour_path,
    )
    require_fields(
        byte_rows,
        {"image_id", "seed", "cloud_fraction_gt", "byte_change_pct"},
        byte_path,
    )
    if len(contour_rows) != 8104 or len(byte_rows) != 16208:
        raise ValueError("per-image row counts differ from the paper")
    contours = []
    contour_keys = set()
    contour_ids = {300: set(), 3000: set()}
    contour_terciles: dict[str, str] = {}
    contour_scoreable = {300: {}, 3000: {}}
    for row in contour_rows:
        image_id = row["image_id"]
        rate = int(row["rate_weight"])
        tercile = row["tercile"]
        key = (image_id, rate)
        if not image_id or key in contour_keys or rate not in contour_ids or tercile not in {"clear", "mid", "cloudy"}:
            raise ValueError("per-image contour key differs from the paper")
        x = float(row["byte_change_pct"])
        y_value = row["clear_psnr_change_db"]
        y = float(y_value) if y_value else None
        if not np.isfinite(x) or x < -100 or (y is not None and not np.isfinite(y)):
            raise ValueError("per-image contour input is outside its construction bounds")
        prior_tercile = contour_terciles.setdefault(image_id, tercile)
        if prior_tercile != tercile:
            raise ValueError("per-image tercile differs between rate weights")
        contour_keys.add(key)
        contour_ids[rate].add(image_id)
        contour_scoreable[rate][image_id] = y is not None
        contours.append(
            {
                "rate": rate,
                "tercile": tercile,
                "x": x,
                "y": y,
            }
        )
    if len(contour_ids[300]) != 4052 or contour_ids[300] != contour_ids[3000]:
        raise ValueError("per-image contour coverage differs between rate weights")
    byte_keys = set()
    byte_ids = {42: set(), 43: set(), 44: set(), 45: set()}
    cloud_by_image: dict[str, float] = {}
    cloud_values = []
    change_values = []
    for row in byte_rows:
        image_id = row["image_id"]
        seed = int(row["seed"])
        key = (image_id, seed)
        if not image_id or seed not in byte_ids or key in byte_keys:
            raise ValueError("per-image byte key differs from the paper")
        cloud_value = float(row["cloud_fraction_gt"])
        change_value = float(row["byte_change_pct"])
        if not np.isfinite(cloud_value) or not np.isfinite(change_value):
            raise ValueError("per-image byte input contains non-finite values")
        if not 0 <= cloud_value <= 1 or change_value < -100:
            raise ValueError("per-image byte input is outside its construction bounds")
        prior_cloud = cloud_by_image.setdefault(image_id, cloud_value)
        if prior_cloud != cloud_value:
            raise ValueError("cloud fraction differs between seeds")
        byte_keys.add(key)
        byte_ids[seed].add(image_id)
        cloud_values.append(cloud_value)
        change_values.append(change_value)
    expected_ids = contour_ids[300]
    if any(ids != expected_ids for ids in byte_ids.values()):
        raise ValueError("per-image byte coverage differs between seeds")
    for image_id, tercile in contour_terciles.items():
        cloud_value = cloud_by_image[image_id]
        expected_tercile = "clear" if cloud_value < 1 / 3 else "cloudy" if cloud_value > 2 / 3 else "mid"
        if tercile != expected_tercile:
            raise ValueError("per-image tercile differs from retained cloud fraction")
    if contour_scoreable[300] != contour_scoreable[3000]:
        raise ValueError("per-image PSNR availability differs between rate weights")
    cloud = np.asarray(cloud_values)
    change = np.asarray(change_values)
    if not np.isfinite(cloud).all() or not np.isfinite(change).all():
        raise ValueError("per-image byte input contains non-finite values")
    return contours, cloud, change


def _density(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth_scale: float,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> np.ndarray:
    count = len(x)
    factor = count ** (-1 / 6) * bandwidth_scale
    bandwidth_x = np.std(x, ddof=1) * factor
    bandwidth_y = np.std(y, ddof=1) * factor
    reflected_x = np.concatenate((x, -200 - x))
    reflected_y = np.concatenate((y, y))
    kernel_x = np.exp(-0.5 * ((grid_x[:, None] - reflected_x[None, :]) / bandwidth_x) ** 2)
    kernel_y = np.exp(-0.5 * ((grid_y[:, None] - reflected_y[None, :]) / bandwidth_y) ** 2)
    with np.errstate(all="ignore"):
        density = (kernel_y @ kernel_x.T) / (count * 2 * np.pi * bandwidth_x * bandwidth_y)
    if not np.isfinite(density).all():
        raise ValueError("per-image density evaluation failed")
    return density


def _largest_path(
    scratch: plt.Axes,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    density: np.ndarray,
    level: float,
    points: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    contour = scratch.contour(grid_x, grid_y, density, levels=[level], linewidths=0)
    segments = [np.asarray(segment) for segment in contour.allsegs[0] if len(segment) >= 3]
    contour.remove()
    if not segments:
        return None
    scored = [(segment, float(np.mean(MatplotlibPath(segment).contains_points(points)))) for segment in segments]
    return max(scored, key=lambda item: item[1])


def _paths(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth_scale: float,
    fractions: tuple[float, ...],
) -> list[np.ndarray]:
    grid_x = np.linspace(X_GRID[0], X_GRID[1], 800)
    grid_y = np.linspace(Y_GRID[0], Y_GRID[1], 540)
    density = _density(x, y, bandwidth_scale, grid_x, grid_y)
    points = np.column_stack((x, y))
    scratch_figure, scratch = plt.subplots()
    result = []
    positive = density[density > 0]
    for fraction in fractions:
        low = float(positive.min())
        high = float(density.max()) * 0.999
        best: tuple[np.ndarray, float] | None = None
        for _ in range(48):
            level = 0.5 * (low + high)
            candidate = _largest_path(scratch, grid_x, grid_y, density, level, points)
            if candidate is None:
                high = level
                continue
            segment, enclosed = candidate
            if best is None or abs(enclosed - fraction) < abs(best[1] - fraction):
                best = segment, enclosed
            if abs(enclosed - fraction) <= 0.004:
                break
            if enclosed > fraction:
                low = level
            else:
                high = level
        if best is None or abs(best[1] - fraction) > 0.015:
            raise ValueError(f"contour calibration failed for {fraction}")
        result.append(best[0])
    plt.close(scratch_figure)
    return result


def _bin_stats(cloud: np.ndarray, change: np.ndarray) -> np.ndarray:
    edges = np.linspace(0, 1, 11)
    indices = np.clip(np.searchsorted(edges, cloud, side="right") - 1, 0, 9)
    result = []
    for index in range(10):
        selected = indices == index
        if int(selected.sum()) < 300:
            raise ValueError(f"cloud fraction bin {index} has too few values")
        lower, median, upper = np.percentile(change[selected], [25, 50, 75])
        result.append((np.median(cloud[selected]), median, lower, upper))
    return np.asarray(result)


def _dash(line_style: str | tuple[int, tuple[float, ...]], width: float) -> str | tuple[float, tuple[float, ...]]:
    if isinstance(line_style, str):
        return line_style
    offset, pattern = line_style
    scale = 0.8 / width
    return offset * scale, tuple(value * scale for value in pattern)


def create(root: Path, output: Path) -> Path:
    contour_rows, cloud, change = _load(root)
    bins = _bin_stats(cloud, change)
    configure(7)
    fig = plt.figure()
    contour_left = fig.add_axes([0.17, 0.50, 0.355, 0.36])
    contour_right = fig.add_axes([0.56, 0.50, 0.425, 0.36], sharey=contour_left)
    byte_axis = fig.add_axes([0.17, 0.135, 0.815, 0.25])
    for axis, rate in zip((contour_left, contour_right), (300, 3000)):
        selected = [row for row in contour_rows if row["rate"] == rate and row["y"] is not None]
        for key, _, color, line_style, marker, fractions, bandwidth in TERCILES:
            x = np.asarray([float(row["x"]) for row in selected if row["tercile"] == key])
            y = np.asarray([float(row["y"]) for row in selected if row["tercile"] == key])
            paths = _paths(x, y, bandwidth, fractions)
            axis.plot(
                paths[0][:, 0],
                paths[0][:, 1],
                color=color,
                linestyle=line_style,
                linewidth=0.8,
                solid_capstyle="butt",
                dash_capstyle="round",
            )
            for segment in paths[1:]:
                axis.plot(
                    segment[:, 0],
                    segment[:, 1],
                    color=color,
                    linestyle=_dash(line_style, 0.45),
                    linewidth=0.45,
                    solid_capstyle="butt",
                    dash_capstyle="round",
                )
            axis.plot(
                float(np.median(x)),
                float(np.median(y)),
                marker=marker,
                markersize=3.6,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.5,
                linestyle="none",
                zorder=5,
            )
        axis.axvline(0, color="#D9D8D2", linewidth=0.5, zorder=0)
        axis.axhline(0, color="#D9D8D2", linewidth=0.5, zorder=0)
        axis.text(
            0.02,
            0.98,
            f"Rate weight {rate}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            color=NEUTRAL,
        )
        axis.set_xlim(*X_LIMIT)
        axis.set_ylim(*Y_LIMIT)
        axis.set_xticks([-100, -50, 0, 50, 100])
        clean_axes(axis)
    contour_left.set_yticks([-4, -2, 0, 2])
    contour_left.set_ylabel("Clear-region PSNR\nchange (dB)", labelpad=2)
    contour_right.tick_params(axis="y", which="both", left=False, labelleft=False)
    fig.text(0.55, 0.415, "Byte change (%)", ha="center", va="center", fontsize=8)
    handles = []
    for index in (2, 1, 0):
        _, label, color, line_style, marker, _, _ = TERCILES[index]
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linestyle=line_style,
                linewidth=0.8,
                marker=marker,
                markersize=3.6,
                markeredgecolor="white",
                markeredgewidth=0.5,
                label=label,
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.985),
        ncol=3,
        frameon=False,
        handlelength=3.2,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0,
    )
    line_color = _shade(COOL, "black", 0.38)
    scatter_color = _shade(COOL, "white", 0.55)
    byte_axis.axhline(0, color="#D9D8D2", linewidth=0.5, zorder=0)
    byte_axis.scatter(
        cloud,
        change,
        s=1.5,
        c=scatter_color,
        alpha=0.16,
        linewidths=0,
        zorder=1,
    )
    x = bins[:, 0]
    median = bins[:, 1]
    lower = bins[:, 2]
    upper = bins[:, 3]
    byte_axis.fill_between(x, lower, upper, color=COOL, alpha=0.30, linewidth=0, zorder=2)
    byte_axis.plot(x, lower, color=COOL, linewidth=0.5, zorder=2.1)
    byte_axis.plot(x, upper, color=COOL, linewidth=0.5, zorder=2.1)
    byte_axis.plot(
        x,
        median,
        color=line_color,
        linewidth=1.1,
        marker="o",
        markersize=2.6,
        markeredgecolor="white",
        markeredgewidth=0.4,
        zorder=3,
    )
    byte_axis.set_xlim(-0.02, 1.02)
    byte_axis.set_ylim(*X_LIMIT)
    byte_axis.set_xticks([0, 1 / 3, 2 / 3, 1], ["0", "0.33", "0.66", "1"])
    byte_axis.set_yticks([-100, -50, 0, 50, 100])
    byte_axis.set_xlabel("Ground-truth cloud fraction", labelpad=1.5)
    byte_axis.set_ylabel("Byte\nchange (%)", labelpad=-3)
    clean_axes(byte_axis)
    return finish(fig, output / "fig_c3_perimage3.pdf", 251.04, 170.08)
