"""Overview of the dense mesh x filter sweeps (plots/overview/, NOT used in the report):
filter size as a radius, and as a number of element layers (prefix layers_)."""
from .. import config as C
from ..cases import all_mesh_sizes
from ..utils import fmt
from .common import density_bar, draw_topology, heat_map, plt, save

FOLDER = "overview"


def sweep(by: dict, sizes: list, case_id, col_name, axis: str, inactive, prefix: str = "") -> None:
    """Meshes (rows) x filter sizes (columns). case_id(h, s) -> case id; col_name(s) -> column
    label; inactive(h, s) -> True where the filter cannot act (cell hatched)."""
    hs = all_mesh_sizes()
    grid = {(h, s): by.get(case_id(h, s), {}) for h in hs for s in sizes}
    if not any(res.get("final_objective") for res in grid.values()):
        return
    rows = [f"h = {h:g} mm ({int(1200 / h)}x{int(400 / h)})" for h in hs]
    cols = [col_name(s) for s in sizes]
    what = f"element size (rows) x {axis} (columns), p = {C.GRID_PENALTY:g}"

    for key, name, title, fmt_, log in (
            ("final_objective", "compliance_map.png", "final compliance (lower = stiffer)", "{:.4g}", True),
            ("final_gray_pct", "gray_map.png", "gray elements, 0.1 < density < 0.9 [%] (lower = crisper)", "{:.0f}", False)):
        fig, ax = plt.subplots(figsize=(1.0 * len(sizes) + 2.6, 0.55 * len(hs) + 1.4))
        values = [[grid[h, s].get(key) or float("nan") for s in sizes] for h in hs]
        im = heat_map(ax, values, rows, cols, fmt=fmt_, log=log)
        ax.set_xlabel(axis)
        ax.set_title(f"Mesh x {axis}: {title}, p = {C.GRID_PENALTY:g}", fontsize=9)
        for i, h in enumerate(hs):
            for j, s in enumerate(sizes):
                if inactive(h, s):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                                               edgecolor="#ffffff", linewidth=0))
        fig.colorbar(im, ax=ax)
        if any(inactive(h, s) for h in hs for s in sizes):
            fig.text(0.01, 0.005, "hatched: radius smaller than one element (filter inactive)",
                     fontsize=7, color="#666666")
        save(fig, FOLDER, prefix + name)

    fig, axs = plt.subplots(len(hs), len(sizes), figsize=(2.1 * len(sizes), 0.95 * len(hs) + 0.6),
                            squeeze=False)
    for i, h in enumerate(hs):
        for j, s in enumerate(sizes):
            res = grid[h, s]
            c = res.get("final_objective")
            draw_topology(axs[i][j], res, f"h {h:g} / {cols[j]}" + (f"\nC = {c:.4g}" if c else ""))
    density_bar(fig, axs)
    fig.suptitle(f"Topologies: {what}")
    save(fig, FOLDER, prefix + "topologies.png")


def overview(by: dict) -> None:
    radii = sorted(set(C.FILTER_RADII_MM) | set(C.OVERVIEW_RADII_MM))
    sweep(by, radii, lambda h, r: f"p1_grid_h{fmt(h)}_r{fmt(r)}",
          lambda r: "no filter" if r == 0 else f"r = {r:g}", "filter radius [mm]",
          inactive=lambda h, r: 0 < r < h)          # r / h < 1: the filter does nothing
    # 0 layers = the unfiltered run of the radius sweep
    layers = [0] + sorted(set(C.FILTER_LAYERS) | set(C.OVERVIEW_LAYERS))
    sweep(by, layers, lambda h, n: f"p1_layers_h{fmt(h)}_n{n}" if n else f"p1_grid_h{fmt(h)}_r0",
          lambda n: "no filter" if n == 0 else f"{n} layer{'s' if n > 1 else ''}",
          "filter size [element layers]", inactive=lambda h, n: False, prefix="layers_")
