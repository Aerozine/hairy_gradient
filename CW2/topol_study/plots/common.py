"""Shared plotting style and helpers (one palette, one way to draw a topology / a history)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from .. import config as C  # noqa: E402

# categorical series colours, always used in this order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
VOID = "#ececec"                      # empty heat-map cells
# single-hue sequential ramp (light = low, dark = high) for the heat maps
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": TEXT_2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=SERIES)})


def save(fig, folder: str, name: str) -> Path:
    """Write the figure as <name>.png and <name>.pdf (vector text and lines for the report)."""
    path = C.PLOTS_DIR / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def label(r: dict) -> str:
    """'C = 102.1, gray 12 %' for a finished case."""
    if not r or r.get("final_objective") is None:
        return ""
    gray = r.get("final_gray_pct")
    return f"C = {r['final_objective']:.4g}" + (f", gray {gray:.0f} %" if gray is not None else "")


def duration(r: dict) -> str:
    """'run time 1 min 22 s' (TOPOL wall-clock time of the case), '' if not run."""
    s = (r or {}).get("wall_s")
    if s is None:
        return ""
    m, s = divmod(round(s), 60)
    return f"run time {m} min {s:02d} s" if m else f"run time {s} s"


def draw_topology(ax, r: dict, title: str = ""):
    """Final design: every element in its density, white = void (0) to black = solid (1),
    so the intermediate (gray) densities stay visible."""
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    design = (r or {}).get("design")
    if not design:
        ax.text(0.5, 0.5, (r or {}).get("status", "not run"), ha="center", va="center",
                transform=ax.transAxes, color=TEXT_2)
        return None
    polys, rho = design
    cells = PolyCollection(polys, array=rho, cmap="gray_r", clim=(0, 1), edgecolor="face",
                           linewidth=0.05, rasterized=True)   # thousands of cells: an image in the PDF
    ax.add_collection(cells)
    pts = np.array([p for poly in polys for p in poly])
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((pts[:, 0].min(), pts[:, 1].min()), np.ptp(pts[:, 0]),
                               np.ptp(pts[:, 1]), fill=False, edgecolor=GRID, linewidth=0.6))
    return cells


def density_bar(fig, axs) -> None:
    """One gray scale for all the designs of a figure."""
    sm = matplotlib.cm.ScalarMappable(cmap="gray_r", norm=matplotlib.colors.Normalize(0, 1))
    bar = fig.colorbar(sm, ax=axs, shrink=0.8, aspect=25, pad=0.02, ticks=[0, 0.5, 1])
    bar.set_label("density", fontsize=8)
    bar.outline.set_visible(False)


def history(ax, curves: list[tuple[str, list[float]]]) -> None:
    """Objective histories, every point in the frame. Log axis: iteration 1 (full design) and the
    jump after the volume cut are far from the converged values."""
    values = []
    for name, y in curves:
        if y:
            ax.plot(range(1, len(y) + 1), y, label=name)
            values += [v for v in y if v > 0]
    if not values:
        ax.text(0.5, 0.5, "not run yet", ha="center", va="center", transform=ax.transAxes,
                color=TEXT_2)
        return
    ax.set_yscale("log")
    ax.set_ylim(min(values) / 1.12, max(values) * 1.12)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("iteration")
    ax.set_ylabel("compliance, worst load case")
    ax.text(0.99, 0.02, "iteration 1 = full design (V = 100 %)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color=TEXT_2)
    if len(curves) > 1:
        ax.legend(fontsize=7.5)


def heat_map(ax, values, rows: list[str], cols: list[str], fmt: str = "{:.4g}", log: bool = False):
    """Single-hue heat map with the value written in each cell (empty cells = not run)."""
    data = np.array(values, dtype=float)
    ok = data[np.isfinite(data)]
    norm = None
    if log and ok.size:
        norm = matplotlib.colors.LogNorm(vmin=ok.min(), vmax=ok.max())
    im = ax.imshow(np.ma.masked_invalid(data), cmap=BLUES, norm=norm, aspect="auto")
    ax.set_facecolor(VOID)
    ax.grid(False)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                dark = im.norm(v) > 0.55
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if dark else TEXT)
            else:
                ax.text(j, i, "-", ha="center", va="center", color=TEXT_2)
    return im
