"""Figures used in the report, one folder per feature (plots/<feature>/...)."""
from .. import config as C
from ..utils import fmt
from .common import TEXT_2, density_bar, draw_topology, duration, heat_map, history, label, plt, save

F = C.FEATURES


def mesh_sweep(by: dict, sizes: list, case_id, name, axis: str, prefix: str = "") -> None:
    """Meshes (rows) x filter sizes (columns): designs, histories and compliance map.
    case_id(h, s) -> case id; name(s) -> 'r = 25 mm' / '2 layers'."""
    hs = C.MESH_SIZES_MM
    grid = {(h, s): by.get(case_id(h, s), {}) for h in hs for s in sizes}

    fig, axs = plt.subplots(len(hs), len(sizes), figsize=(9.6, 1.55 * len(hs) + 0.5),
                            squeeze=False)
    for i, h in enumerate(hs):
        for j, s in enumerate(sizes):
            res = grid[h, s]
            mesh = f"h = {h:g} mm" + (f" ({res['nx']}x{res['ny']})" if res.get("nx") else "")
            draw_topology(axs[i][j], res, f"{mesh}, {name(s)}\n{label(res)}\n{duration(res)}")
    density_bar(fig, axs)
    save(fig, F["grid"], prefix + "topologies.png")

    fig, axs = plt.subplots(1, len(hs), figsize=(10, 3.1), sharey=True, squeeze=False)
    for i, h in enumerate(hs):
        history(axs[0][i], [(name(s), grid[h, s].get("objective")) for s in sizes])
        axs[0][i].set_title(f"element size {h:g} mm")
        if i:
            axs[0][i].set_ylabel("")
    save(fig, F["grid"], prefix + "convergence.png")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    values = [[grid[h, s].get("final_objective") or float("nan") for s in sizes] for h in hs]
    im = heat_map(ax, values, [f"{h:g} mm" for h in hs], [name(s) for s in sizes])
    ax.set_xlabel(axis)
    ax.set_ylabel("element size")
    fig.colorbar(im, ax=ax, label="final compliance")
    save(fig, F["grid"], prefix + "compliance_map.png")


def mesh_filter(by: dict) -> None:
    mesh_sweep(by, C.FILTER_RADII_MM, lambda h, r: f"p1_grid_h{fmt(h)}_r{fmt(r)}",
               lambda r: f"r = {r:g} mm", "filter radius")
    mesh_sweep(by, C.FILTER_LAYERS, lambda h, n: f"p1_layers_h{fmt(h)}_n{n}",
               lambda n: f"{n} layer{'s' if n > 1 else ''}", "filter size (element layers)",
               prefix="layers_")


def filter_type(by: dict) -> None:
    runs = [(name, by.get(f"p1_filter_{name.lower()}", {})) for name in C.FILTER_TYPES]
    fig, axs = plt.subplots(1, len(runs), figsize=(2.5 * len(runs), 1.5), squeeze=False)
    for j, (name, r) in enumerate(runs):
        beta = C.FILTER_BETA.get(name)
        title = name + (f" (beta = {beta:g})" if beta else "")
        draw_topology(axs[0][j], r, f"{title}\n{label(r)}")
    density_bar(fig, axs)
    save(fig, F["filtertype"], "topologies.png")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    history(ax, [(name, r.get("objective")) for name, r in runs])
    save(fig, F["filtertype"], "convergence.png")


def penalty(by: dict) -> None:
    runs = [(p, by.get(f"p1_pen_p{fmt(p)}", {})) for p in C.PENALTIES]
    fig, axs = plt.subplots(1, len(runs), figsize=(2.5 * len(runs), 1.5), squeeze=False)
    for j, (p, r) in enumerate(runs):
        draw_topology(axs[0][j], r, f"p = {p:g}\n{label(r)}")
    density_bar(fig, axs)
    save(fig, F["penalty"], "topologies.png")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    history(ax, [(f"p = {p:g}", r.get("objective")) for p, r in runs])
    save(fig, F["penalty"], "convergence.png")


def continuation(by: dict) -> None:
    c = C.CONTINUATION
    cont = by.get(f"p1_cont_p{fmt(c['p_start'])}to{fmt(c['p_end'])}", {})
    fixed = by.get(f"p1_nocont_p{fmt(c['p_end'])}", {})

    # two stacked panels sharing the iteration axis (compliance, then the p schedule)
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    history(ax, [("continuation", cont.get("objective")), (f"fixed p = {c['p_end']:g}",
                                                           fixed.get("objective"))])
    ax.set_xlabel("")
    k = cont.get("iter_of_min")
    if k:
        ax.plot(k, cont["min_objective"], "v", ms=7, color="#257de0")
        ax.annotate(f"lowest C = {cont['min_objective']:.4g} at iteration {k}",
                    (k, cont["min_objective"]), textcoords="offset points", xytext=(8, -12),
                    fontsize=8, color=TEXT_2)
    p = cont.get("penalty")
    if p:
        axp.step(range(1, len(p) + 1), p, where="post", color="#257de0")
    axp.set_ylabel("p")
    axp.set_xlabel("iteration")
    save(fig, F["continuation"], "convergence.png")

    fig, axs = plt.subplots(1, 2, figsize=(7, 1.7), squeeze=False)
    draw_topology(axs[0][0], cont, f"continuation\n{label(cont)}")
    draw_topology(axs[0][1], fixed, f"fixed p = {c['p_end']:g}\n{label(fixed)}")
    density_bar(fig, axs)
    save(fig, F["continuation"], "topologies.png")


def aspect_ratio(by: dict) -> None:
    base = by.get(f"p1_grid_h{fmt(C.CHOSEN_MESH_MM)}_r{fmt(C.CHOSEN_RADIUS_MM)}", {})
    runs = [(C.BASE_HEIGHT, base)] + [(h, by.get(f"p1_aspect_H{h.replace('*', '')}", {}))
                                      for h in C.ASPECT_HEIGHTS]
    runs.sort(key=lambda t: float(t[0].split("*")[0]))
    fig, axs = plt.subplots(1, len(runs), figsize=(3.3 * len(runs), 2.1), squeeze=False)
    for j, (height, r) in enumerate(runs):
        ratio = 6 / float(height.split("*")[0])
        draw_topology(axs[0][j], r, f"H = {height.replace('*', '')}  (L/H = {ratio:g})\n{label(r)}")
    density_bar(fig, axs)
    save(fig, F["aspect"], "topologies.png")


def part2(by: dict) -> None:
    runs = [(a, by.get(f"p2_{a.replace(' ', '').lower()}", {})) for a in C.PART2_ALGOS]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    history(ax, [(f"{a}" + (f"  ({r['wall_s'] / 60:.1f} min)" if r.get("wall_s") else ""),
                  r.get("objective")) for a, r in runs])
    save(fig, F["part2"], "convergence.png")

    fig, axs = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 1.7), squeeze=False)
    for j, (a, r) in enumerate(runs):
        draw_topology(axs[0][j], r, f"{a}\n{label(r)}")
    density_bar(fig, axs)
    save(fig, F["part2"], "topologies.png")


def all_report_figures(by: dict) -> None:
    for make in (mesh_filter, filter_type, penalty, continuation, aspect_ratio, part2):
        make(by)
