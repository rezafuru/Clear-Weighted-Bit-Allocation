import csv
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RED = "#8D182C"
BLUE = "#1256A3"
TEAL = "#009C92"
ORANGE = "#C26000"
GREEN = "#1E871E"
AMBER = "#E99355"
NEUTRAL = "#3A3532"
COOL = "#5385B4"
BUNDLED_FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "STIXGeneral.ttf"


def configure(font_size: float = 8.0) -> None:
    resolved_font = Path(font_manager.findfont("STIXGeneral", fallback_to_default=False))
    if resolved_font.resolve() != BUNDLED_FONT.resolve():
        raise RuntimeError(f"expected Matplotlib's bundled STIXGeneral font, found {resolved_font}")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": font_size,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "hatch.linewidth": 0.6,
        }
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_fields(rows: list[dict[str, str]], fields: set[str], path: Path) -> None:
    if not rows:
        raise ValueError(f"{path} is empty")
    missing = fields - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")


def finish(fig: plt.Figure, path: Path, width_points: float, height_points: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_points / 72.0, height_points / 72.0, forward=True)
    fig.savefig(
        path,
        format="pdf",
        dpi=300,
        metadata={
            "Creator": None,
            "Producer": None,
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return path


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.6, pad=2)
