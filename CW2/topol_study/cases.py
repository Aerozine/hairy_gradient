"""Study definition: NX model variants and TOPOL cases (one case = one TOPOL run)."""
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C
from .utils import fmt


@dataclass
class Model:
    """One NX model variant (mesh size and/or beam height) -> one SAMCEF deck."""
    id: str
    part: int
    element_size_mm: float
    expressions: dict = field(default_factory=dict)

    @property
    def sim(self) -> str:
        return C.PART1_SIM if self.part == 1 else C.PART2_SIM

    @property
    def dir(self) -> Path:
        return C.DATA_DIR / "models" / self.id


@dataclass
class Case:
    """One TOPOL run: a model + TOPOL keywords."""
    id: str
    group: str                  # a key of config.FEATURES
    model_id: str
    params: dict                # TOPOL keywords; _RADIUS_MM is converted to deck units
    meta: dict = field(default_factory=dict)
    in_report: bool = True      # False = overview-only case

    @property
    def feature(self) -> str:
        return C.FEATURES[self.group]

    @property
    def dir(self) -> Path:
        return C.DATA_DIR / "runs" / self.feature / self.id

    @property
    def mxiter(self) -> int:
        return int(self.params["MXITER"])


def mesh_model_id(h: float) -> str:
    return f"p1_mesh_h{fmt(h)}"


def aspect_model_id(height: str) -> str:
    return f"p1_aspect_H{height.replace('*', '')}_h{fmt(C.CHOSEN_MESH_MM)}"


def all_mesh_sizes() -> list[float]:
    return sorted(set(C.MESH_SIZES_MM) | set(C.OVERVIEW_MESH_SIZES_MM), reverse=True)


def models() -> list[Model]:
    base = {C.HEIGHT_EXPR: C.BASE_HEIGHT, C.LENGTH_EXPR: C.BASE_LENGTH}
    out = [Model(mesh_model_id(h), 1, h, base) for h in all_mesh_sizes()]
    for height in C.ASPECT_HEIGHTS:
        out.append(Model(aspect_model_id(height), 1, C.CHOSEN_MESH_MM,
                         {C.HEIGHT_EXPR: height, C.LENGTH_EXPR: C.BASE_LENGTH}))
    out.append(Model(f"p2_gravity_h{fmt(C.CHOSEN_MESH_MM)}", 2, C.CHOSEN_MESH_MM))
    return out


def topol_params(penalty: float, radius_mm: float, mxiter: int) -> dict:
    """TOPOL keywords common to every case (SIMP, SPOT, all load cases, radius filter)."""
    return {
        "ASEF": 1, "INITIAL": 1, "RESTART": 0, "LCCOMP": -1,          # all load cases
        "FRACTION": C.VOLUME_FRACTION, "FRACTIONBLOCDENS": 1, "MXITER": mxiter,
        "PENALTYLAW": "SIMP", "PENALTY": penalty,
        "OPTALGO": "SPOT", **C.SPOT_SETTINGS,
        "FILTERMETHOD": C.FILTER_METHOD, "_RADIUS_MM": radius_mm,
        "EXPORT3D": "VRML/STL", "SHOWVRML": 0, "JPEG2D": 1,
        "NPROC": 1, "MUMPS": 0,                                       # threads, no MPI
    }


def cases() -> list[Case]:
    out = []
    chosen = mesh_model_id(C.CHOSEN_MESH_MM)
    r0, p3 = C.CHOSEN_RADIUS_MM, C.GRID_PENALTY

    # 1. mesh x filter radius (3x3 in the report, the denser rest only in the overview)
    radii = sorted(set(C.FILTER_RADII_MM) | set(C.OVERVIEW_RADII_MM))
    for h in all_mesh_sizes():
        for r in radii:
            in_report = h in C.MESH_SIZES_MM and r in C.FILTER_RADII_MM
            out.append(Case(f"p1_grid_h{fmt(h)}_r{fmt(r)}", "grid", mesh_model_id(h),
                            topol_params(p3, r, C.MXITER), {"h_mm": h, "r_mm": r, "p": p3},
                            in_report))

    # 1b. same meshes, filter size given as a number of element layers instead of a radius
    for h in all_mesh_sizes():
        for n in sorted(set(C.FILTER_LAYERS) | set(C.OVERVIEW_LAYERS)):
            pl = topol_params(p3, 0.0, C.MXITER)
            pl["_LAYERS"] = n
            in_report = h in C.MESH_SIZES_MM and n in C.FILTER_LAYERS
            out.append(Case(f"p1_layers_h{fmt(h)}_n{n}", "layers", mesh_model_id(h), pl,
                            {"h_mm": h, "layers": n, "p": p3}, in_report))

    # 2. filter type (same mesh, radius and p; only TOPOL's filtering method changes)
    for name, method in C.FILTER_TYPES.items():
        pf = topol_params(p3, r0, C.MXITER)
        pf["FILTERMETHOD"] = method
        if name in C.FILTER_BETA:
            pf["FILTERBETA"] = C.FILTER_BETA[name]
        out.append(Case(f"p1_filter_{name.lower()}", "filtertype", chosen, pf,
                        {"h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": p3, "filter": name}))

    # 3. penalisation
    for p in C.PENALTIES:
        out.append(Case(f"p1_pen_p{fmt(p)}", "penalty", chosen, topol_params(p, r0, C.MXITER),
                        {"h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": p}))

    # 4. continuation: p_start, +step every `every` iterations up to p_end; reference: fixed p_end
    # TOPOL splits CONTITERSTART..CONTITEREND into CONTSTEPS+1 equal plateaus, so the window is
    # (steps + 1) * every (checked on the CSV 'Penalty' series: steps at 31, 61, ..., 181).
    c = C.CONTINUATION
    steps = int(round((c["p_end"] - c["p_start"]) / c["step"]))
    window = (steps + 1) * c["every"]
    mx = steps * c["every"] + c["extra_iters"]
    pc = topol_params(-c["p_end"], r0, mx)                    # negative PENALTY = progressive
    pc.update({"PENALTYSTART": c["p_start"], "CONTITERSTART": 1, "CONTITEREND": window,
               "CONTSTEPS": steps, "CONTAUTO": 0, "PENALTYITERSTART": 1, "PENALTYITER": window,
               "CONVPREC": 0})                                # no early stop during the ramp
    out.append(Case(f"p1_cont_p{fmt(c['p_start'])}to{fmt(c['p_end'])}", "continuation", chosen,
                    pc, {"h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": c["p_end"]}))
    pn = topol_params(c["p_end"], r0, mx)
    pn["CONVPREC"] = 0
    out.append(Case(f"p1_nocont_p{fmt(c['p_end'])}", "continuation", chosen, pn,
                    {"h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": c["p_end"]}))

    # 5. aspect ratio (beam height)
    for height in C.ASPECT_HEIGHTS:
        out.append(Case(f"p1_aspect_H{height.replace('*', '')}", "aspect", aspect_model_id(height),
                        topol_params(p3, r0, C.MXITER),
                        {"height": height, "h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": p3}))

    # 6. Part 2: self-weight, SPOT vs GCM V2
    for algo, settings in C.PART2_ALGOS.items():
        pp = topol_params(p3, r0, C.MXITER)
        pp.update({"OPTALGO": algo, **settings, "IFOTOP": C.SELF_WEIGHT_IFOTOP})
        out.append(Case(f"p2_{algo.replace(' ', '').lower()}", "part2",
                        f"p2_gravity_h{fmt(C.CHOSEN_MESH_MM)}", pp,
                        {"algo": algo, "h_mm": C.CHOSEN_MESH_MM, "r_mm": r0, "p": p3}))
    return out
