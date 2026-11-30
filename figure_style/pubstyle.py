"""Shared publication figure style for the Lablab research papers.

Journal-ready defaults: 7 pt text, Okabe-Ito colour-blind-safe palette, bold lowercase panel letters on black discs,
editable text in PDF (fonttype 42), 600 dpi PNG for raster previews, no chart junk.
Import with: sys.path.insert(0, <repo>/figure_style); import pubstyle as ps
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

# Okabe-Ito (colour-blind safe)
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
INK, MUTED, GRID, PAPER = "#1b1f24", "#6b7280", "#e5e7eb", "#ffffff"
GOOD, BAD, NEUTRAL = OI["blue"], OI["vermillion"], "#9ca3af"

MM = 1 / 25.4
W1, W15, W2 = 89 * MM, 140 * MM, 183 * MM  # single, 1.5, double column widths (inches)


def apply() -> None:
    for p in ("/opt/conda/fonts/Ubuntu-R.ttf", "/opt/conda/fonts/Ubuntu-B.ttf", "/opt/conda/fonts/Ubuntu-RI.ttf"):
        if Path(p).exists():
            fm.fontManager.addfont(p)
    fam = "Ubuntu" if any(f.name == "Ubuntu" for f in fm.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": [fam, "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600, "figure.dpi": 150,
        "axes.titleweight": "regular", "axes.titlelocation": "left", "lines.solid_capstyle": "round",
    })


def panel(ax, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    """Panel label: white bold lower-case letter on a black disc, so it stays readable on any background.
    (dx, dy) is the old text anchor in axes coordinates; the disc is centred just up and to the left of it."""
    ax.text(dx - 0.015, dy + 0.025, letter, transform=ax.transAxes, fontsize=7, fontweight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.28", fc="black", ec="none"), zorder=10, clip_on=False)


def panel_badge(ax, letter: str, dx: float = -0.02, dy: float = 1.06) -> None:
    """Same disc, positioned by its centre (dx, dy) in axes coordinates."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=7, fontweight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.28", fc="black", ec="none"), zorder=10, clip_on=False)


def title(ax, text: str, x: float = 0.1, **kw) -> None:
    """Left-aligned panel title that starts to the right of the panel badge so the two never touch."""
    ax.set_title(text, loc="left", x=x, **kw)


def wrap_label(label: str) -> str:
    """Axis or tick labels of more than two words are broken into two balanced lines; one- and two-word labels stay on one line."""
    w = label.split()
    if len(w) <= 2:
        return label
    k = min(range(1, len(w)), key=lambda c: abs(len(" ".join(w[:c])) - len(" ".join(w[c:]))))
    return " ".join(w[:k]) + "\n" + " ".join(w[k:])


def grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, out_dir: Path, name: str, png_dpi: int = 450) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=png_dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def lighten(hex_color: str, f: float = 0.6) -> str:
    c = matplotlib.colors.to_rgb(hex_color)
    return matplotlib.colors.to_hex([1 - (1 - x) * (1 - f) for x in c])


# ---------------------------------------------------------------- label helpers and glycan symbols
def two_line(label: str, max_chars: int = 16) -> str:
    """Break a label into two balanced lines only when it is longer than `max_chars` and has 3+ words
    (or 2 words that are both long). Short labels stay on one line, so wrapping is applied where space is tight."""
    words = label.split(" ")
    if len(label) <= max_chars or len(words) < 2:
        return label
    best, best_gap = None, 10 ** 9
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        gap = abs(len(a) - len(b))
        if gap < best_gap:
            best, best_gap = (a, b), gap
    return f"{best[0]}\n{best[1]}"


# Symbol Nomenclature for Glycans (SNFG) colours
SNFG = {"Glc": ("circle", "#0090BC"), "Gal": ("circle", "#FFD400"), "Man": ("circle", "#00A651"),
        "GlcNAc": ("square", "#0090BC"), "GalNAc": ("square", "#FFD400"), "ManNAc": ("square", "#00A651"),
        "Fuc": ("triangle", "#ED1C24"), "Neu5Ac": ("diamond", "#A54399"), "Xyl": ("star", "#F47920")}


def snfg(ax, x: float, y: float, sugar: str, r: float = 0.5, **kw) -> None:
    """Draw one SNFG monosaccharide symbol centred at (x, y) in data units; `r` is the half-size in data units.
    Use on an axes with equal aspect (e.g. an inset axes with set_aspect('equal'))."""
    from matplotlib.patches import Circle, Polygon, Rectangle
    shape, col = SNFG[sugar]
    ec = kw.pop("ec", "#1b1f24")
    lw = kw.pop("lw", 0.6)
    if shape == "circle":
        p = Circle((x, y), r, fc=col, ec=ec, lw=lw, **kw)
    elif shape == "square":
        p = Rectangle((x - r, y - r), 2 * r, 2 * r, fc=col, ec=ec, lw=lw, **kw)
    elif shape == "triangle":
        p = Polygon([(x, y + r * 1.1), (x - r, y - r * 0.9), (x + r, y - r * 0.9)], closed=True, fc=col, ec=ec, lw=lw, **kw)
    elif shape == "diamond":
        p = Polygon([(x, y + r * 1.15), (x + r * 1.15, y), (x, y - r * 1.15), (x - r * 1.15, y)], closed=True, fc=col, ec=ec, lw=lw, **kw)
    else:
        p = Circle((x, y), r, fc=col, ec=ec, lw=lw, **kw)
    ax.add_patch(p)


def snfg_chip(fig, ax, xdisp: float, ydata: float, sugars: list, size_px: float = 9.0, gap: float = 1.5) -> None:
    """Place a short row of SNFG symbols to the left of an axis at data y `ydata`, `xdisp` axes-fraction x (negative = outside).
    Draws in a tiny transparent overlay so symbols stay round regardless of the data aspect."""
    import matplotlib.transforms as mt
    from matplotlib.patches import Circle, Polygon, Rectangle
    trans_y = ax.get_yaxis_transform()
    for i, s in enumerate(sugars):
        shape, col = SNFG[s]
        cx = xdisp + i * (2 * size_px + gap) / (ax.get_window_extent().width)
        off = mt.ScaledTranslation(0, 0, fig.dpi_scale_trans)
        # use a marker so the symbol size is fixed in points
        mk = {"circle": "o", "square": "s", "triangle": "^", "diamond": "D", "star": "*"}[shape]
        ax.plot([cx], [ydata], marker=mk, ms=size_px / 1.35, mfc=col, mec="#1b1f24", mew=0.6, transform=trans_y, clip_on=False, ls="")
