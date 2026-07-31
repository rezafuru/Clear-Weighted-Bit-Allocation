from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from scipy import ndimage

from clear_weighted_visualization.style import NEUTRAL, configure, finish

WIDTH_POINTS = 251.059
HEIGHT_POINTS = 98.2775
TILE_IDS = (
    "roi991173_s2_toa_2022_5_31_median",
    "roi830462_s2_toa_2022_7_18_median",
    "roi701583_s2_toa_2022_7_29_median",
    "roi238697_s2_toa_2022_10_19_median",
)


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    result = mask.copy()
    for polarity in (True, False):
        selected = result if polarity else ~result
        labels, _ = ndimage.label(selected)
        sizes = np.bincount(labels.ravel())
        small = sizes < 32
        small[0] = False
        result = np.where(small[labels], not polarity, result).astype(bool)
    return result


def _scene(rgb: np.ndarray) -> np.ndarray:
    low = np.percentile(rgb, 0.5, axis=(1, 2))[:, None, None]
    high = np.percentile(rgb, 99.5, axis=(1, 2))[:, None, None]
    value = np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1)
    value = np.arcsinh(value / 0.04) / np.arcsinh(1 / 0.04)
    return np.transpose(np.clip(value, 0, 1), (1, 2, 0))


def _pool(field: np.ndarray) -> np.ndarray:
    padded = np.pad(field, 1, mode="edge")
    pooled = 0.5 * field + 0.125 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])
    return np.repeat(np.repeat(pooled, 16, axis=0), 16, axis=1)


def _relative(field: np.ndarray) -> np.ndarray:
    value = np.asarray(field, dtype=np.float64)
    total = float(value.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("codelength field has invalid mass")
    value /= total
    if not np.isclose(value.sum(), 1, atol=1e-12):
        raise ValueError("codelength field normalization failed")
    return value


def _load(root: Path) -> list[dict[str, np.ndarray | float]]:
    path = root / "assets" / "figures" / "codelength_maps.npz"
    with np.load(path, allow_pickle=False) as archive:
        required = {"tile_ids", "rgb", "cloud", "agnostic", "aware"}
        if set(archive.files) != required:
            raise ValueError("codelength map keys differ from the paper")
        tile_ids = tuple(str(value) for value in archive["tile_ids"])
        if tile_ids != TILE_IDS:
            raise ValueError("codelength map scenes differ from the paper")
        rgb = archive["rgb"]
        cloud = archive["cloud"]
        agnostic = archive["agnostic"]
        aware = archive["aware"]
    if rgb.shape != (4, 3, 256, 256):
        raise ValueError("scene array shape differs from the paper")
    if cloud.shape != (4, 256, 256) or agnostic.shape != (4, 16, 16) or aware.shape != (4, 16, 16):
        raise ValueError("codelength map shape differs from the paper")
    if cloud.dtype != np.bool_:
        raise ValueError("cloud masks must use boolean values")
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("scene values must be finite and between zero and one")
    if not np.isfinite(agnostic).all() or not np.isfinite(aware).all():
        raise ValueError("codelength fields must be finite")
    if agnostic.min() < 0 or aware.min() < 0:
        raise ValueError("codelength fields must be nonnegative")
    if any(mask.all() or not mask.any() for mask in cloud):
        raise ValueError("each scene must contain clear and cloudy pixels")
    tiles = []
    for index in range(4):
        agnostic_relative = _relative(_pool(agnostic[index]))
        aware_relative = _relative(_pool(aware[index]))
        maximum = float(
            np.percentile(
                np.concatenate((agnostic_relative.ravel(), aware_relative.ravel())),
                99,
            )
        )
        tiles.append(
            {
                "scene": _scene(rgb[index]),
                "cloud": _clean_mask(cloud[index].astype(bool)),
                "agnostic": agnostic_relative,
                "aware": aware_relative,
                "maximum": maximum,
            }
        )
    return tiles


def _outline(ax: plt.Axes, cloud: np.ndarray, on_map: bool) -> None:
    if on_map:
        contour = ax.contour(cloud.astype(float), levels=[0.5], colors="white", linewidths=0.35, zorder=3)
        contour.set_path_effects(
            [
                path_effects.Stroke(linewidth=0.7, foreground="black"),
                path_effects.Normal(),
            ]
        )
        contour.set_alpha(0.85)
    else:
        contour = ax.contour(cloud.astype(float), levels=[0.5], colors="black", linewidths=0.7, zorder=3)
        contour.set_path_effects(
            [
                path_effects.Stroke(linewidth=1.15, foreground="white"),
                path_effects.Normal(),
            ]
        )


def create(root: Path, output: Path) -> Path:
    tiles = _load(root)
    configure()
    width = WIDTH_POINTS / 72
    height = HEIGHT_POINTS / 72
    margin = (0.5 / 2) / 72 + 0.002
    gap = 0.03
    block_gap = 0.10
    row_gap = 0.015
    panel = (width - 2 * margin - 4 * gap - block_gap) / 6
    key_band = 0.085 * 7 / 6
    key_gap = 0.04
    grid_y = margin + key_band + key_gap
    block_x = (
        margin,
        margin + 3 * panel + 2 * gap + block_gap,
    )
    fig = plt.figure()
    headers = ("Scene", "Cloud-agnostic", "Clear-weighted")
    top = grid_y + 2 * panel + row_gap
    for start in block_x:
        for column, label in enumerate(headers):
            fig.text(
                (start + column * (panel + gap) + panel / 2) / width,
                (top + 0.035) / height,
                label,
                ha="center",
                va="baseline",
                fontsize=6.25,
                color=NEUTRAL,
            )
    for block, start in enumerate(block_x):
        for row in range(2):
            tile = tiles[2 * block + row]
            norm = PowerNorm(gamma=0.5, vmin=0, vmax=float(tile["maximum"]), clip=True)
            y = grid_y + (1 - row) * (panel + row_gap)
            for column, field in enumerate(("scene", "agnostic", "aware")):
                ax = fig.add_axes(
                    [
                        (start + column * (panel + gap)) / width,
                        y / height,
                        panel / width,
                        panel / height,
                    ]
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(0.5)
                    spine.set_color(NEUTRAL)
                    spine.set_zorder(6)
                if field == "scene":
                    ax.imshow(tile["scene"], interpolation="none")
                    _outline(ax, tile["cloud"], False)
                else:
                    ax.imshow(tile[field], cmap="inferno", norm=norm, interpolation="none")
                    _outline(ax, tile["cloud"], True)
    bar_x = 0.34
    bar_width = 0.32
    bar_height = 0.04 / height
    bar_y = (margin + (key_band - 0.04) / 2) / height
    key = fig.add_axes([bar_x, bar_y, bar_width, bar_height])
    key.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="inferno", interpolation="none")
    key.set_xticks([])
    key.set_yticks([])
    for spine in key.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color(NEUTRAL)
    fig.text(
        bar_x - 0.012,
        (margin + key_band / 2) / height,
        "Low codelength share",
        ha="right",
        va="center",
        fontsize=7,
        color=NEUTRAL,
    )
    fig.text(
        bar_x + bar_width + 0.012,
        (margin + key_band / 2) / height,
        "High codelength share",
        ha="left",
        va="center",
        fontsize=7,
        color=NEUTRAL,
    )
    return finish(fig, output / "fig_c2_maps_final.pdf", WIDTH_POINTS, HEIGHT_POINTS)
