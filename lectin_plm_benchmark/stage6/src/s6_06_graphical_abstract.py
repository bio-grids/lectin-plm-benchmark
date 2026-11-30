"""Graphical abstract (three panels, 13 cm wide): benchmark design, equivalence with shared errors, and recovery after removing the kinase region.
All values are those reported in the manuscript tables (full-length benchmark; clade ablation with G-type receptor kinases only in training).
Run with python inside the analysis container, project root mounted as the working directory."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "figure_style"))
import pubstyle as ps  # noqa: E402
ps.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OI = ps.OI
FIG = ROOT / "lectin_plm_benchmark/stage6/outputs/figures/publication"; FIG.mkdir(parents=True, exist_ok=True)
METHODS = ["ESM-2 650M", "MMseqs2 1-NN", "HMMER3"]; COLS = [OI["blue"], OI["orange"], OI["vermillion"]]


def vlabel(ax, x, v, w):
    """Value printed along the bar: inside (white) for tall bars, above (dark) for short ones."""
    if v >= 0.45: ax.text(x, v - 0.025, f"{v:.2f}", rotation=90, ha="center", va="top", color="white", fontsize=6.3, fontweight="bold")
    else: ax.text(x, v + 0.025, f"{v:.2f}", rotation=90, ha="center", va="bottom", color="#1b1f24", fontsize=6.3, fontweight="bold")


def design(ax):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.02, "Cluster-disjoint benchmark", fontsize=7.4, fontweight="bold", va="top")
    rows = [("411 plant lectins", "611 non-lectin decoys"), ("30% identity cut-off", "80% bidirectional coverage"), ("8 language models", "vs homology baselines")]
    for i, (a, b) in enumerate(rows):
        y = 0.72 - i * 0.27
        ax.add_patch(FancyBboxPatch((0.02, y - 0.11), 0.94, 0.22, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#f3f4f6", ec="#d1d5db", lw=0.6))
        ax.text(0.49, y + 0.045, a, ha="center", va="center", fontsize=6.8); ax.text(0.49, y - 0.05, b, ha="center", va="center", fontsize=6.4, color=ps.MUTED)


def equivalence(ax):
    ax.set_title("Equivalent, shared errors", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    full = [0.893, 0.893, 0.894]; rk = [0.35, 0.33, 0.33]; w = 0.24
    for j, (m, c) in enumerate(zip(METHODS, COLS)):
        ax.bar(0 + (j - 1) * w, full[j], w * 0.92, color=c); vlabel(ax, (j - 1) * w, full[j], w)
        ax.bar(1 + (j - 1) * w, rk[j], w * 0.92, color=c); vlabel(ax, 1 + (j - 1) * w, rk[j], w)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["All\nproteins", "46 receptor\nkinases"], fontsize=6.5)
    ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.5, 1.0]); ax.set_xlabel("Macro-F1 (left), accuracy (right)", fontsize=6.2, labelpad=2, color=ps.MUTED); ps.grid(ax); ax.set_xlim(-0.55, 1.55)


def recovery(ax):
    ax.set_title("Kinase region misleads", fontsize=7.4, fontweight="bold", loc="left", pad=4)
    groups = ["Full\nlength", "Kinase\ndeleted", "Lectin\nregion"]
    vals = [[0.20, 0.17, 0.17], [0.86, 0.95, 0.97], [0.99, 0.99, 1.00]]; w = 0.26
    for g, v in enumerate(vals):
        for j, c in enumerate(COLS):
            ax.bar(g + (j - 1) * w, v[j], w * 0.92, color=c); vlabel(ax, g + (j - 1) * w, v[j], w)
    ax.set_xticks(range(3)); ax.set_xticklabels(groups, fontsize=6.5); ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Accuracy, 197 external L-type clusters", fontsize=6.2, labelpad=2, color=ps.MUTED); ps.grid(ax); ax.set_xlim(-0.55, 2.55)


def main():
    fig = plt.figure(figsize=(5.12, 2.05))
    design(fig.add_axes([0.02, 0.24, 0.26, 0.66])); equivalence(fig.add_axes([0.37, 0.37, 0.26, 0.47])); recovery(fig.add_axes([0.73, 0.37, 0.26, 0.47]))
    for x in (0.315, 0.675): fig.add_artist(plt.Line2D([x, x], [0.20, 0.93], color="#d1d5db", lw=0.6))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLS]
    fig.legend(handles, METHODS, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=6.8, frameon=False, columnspacing=2.2)
    ps.save(fig, FIG, "graphical_abstract", png_dpi=520)
    print("graphical abstract saved")


if __name__ == "__main__":
    main()
