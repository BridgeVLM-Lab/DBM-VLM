"""Self-contained publication Matplotlib styling (Times New Roman + STIX + 600 DPI)."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

DBM_PALETTE = {
    "con": "#7E4F6F",      # Muted plum
    "stl": "#C85A7C",      # Dusty rose
    "comp": "#E68A6E",     # Warm coral
    "conseg": "#6D597A",   # Deep slate plum
    "stlseg": "#8B5FBF",   # Soft royal violet
    "accent": "#2B5C8F",   # Academic navy
    "gray": "#4D4D4D",
}

CAT_PALETTE = ["#7E4F6F", "#C85A7C", "#E68A6E", "#6D597A", "#9E7B9B"]


def apply_paper_style(base_size: float = 9.0) -> None:
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.sans-serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.labelsize": base_size + 1.0,
        "axes.titlesize": base_size + 1.0,
        "xtick.labelsize": base_size - 0.5,
        "ytick.labelsize": base_size - 0.5,
        "legend.fontsize": base_size + 0.5,
        "axes.linewidth": 0.85,
        "axes.facecolor": "white",
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "lines.linewidth": 1.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": "0.86",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.65,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "0.80",
        "legend.framealpha": 0.88,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def panel_label(ax, label: str, y: float = 1.04, size: float | None = None) -> None:
    """Centered bold lowercase panel tag e.g. '(a)' above subplot, with no descriptive subplot title."""
    if size is None:
        size = float(mpl.rcParams.get("font.size", 9.0)) + 2.5
    ax.text(
        0.5,
        y,
        label.strip(),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=size,
    )


def style_axes(ax, grid: bool = True) -> None:
    ax.tick_params(direction="in", top=False, right=False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, linestyle="--", color="0.86", linewidth=0.45, alpha=0.65, zorder=0)


def save_paper_figure(fig, stem: str, out_dir: Path, formats=("png",), dpi: int = 600):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    saved = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi if fmt == "png" else None, bbox_inches="tight", pad_inches=0.05)
        saved.append(p)
    return saved
