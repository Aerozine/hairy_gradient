"""Feature: read the TOPOL outputs of each case and write the summary table.

<case>_to.csv  : one history per quantity, as 3 lines: name / 1;2;3;... / v1;v2;v3;...
<case>_to.his  : element densities of every iteration (binary, Fortran records)
model.dat      : the mesh (to draw each element with its density)
"""
import csv
import re
import struct
from pathlib import Path

import numpy as np

from .. import config as C
from ..samcef_deck import deck_nodes
from ..utils import read_json, read_text

SUMMARY_COLUMNS = ["id", "group", "in_report", "h_mm", "r_mm", "layers", "p", "filter", "height", "algo", "nx", "ny",
                   "n_iter", "final_objective", "min_objective", "iter_of_min",
                   "final_volume_fraction", "final_gray_pct", "wall_s", "status"]


def _float(s: str):
    try:
        return float(s.strip().replace("D", "E"))
    except ValueError:
        return None


def read_histories(path: Path) -> dict[str, list[float]]:
    lines = [ln.strip() for ln in read_text(path).splitlines()]
    series = {}
    for name, index, values in zip(lines, lines[1:], lines[2:]):
        if name and ";" not in name.rstrip(";") and index.startswith("1;"):
            vals = [_float(x) for x in values.split(";") if x.strip()]
            if vals and None not in vals:
                series[name.rstrip(";").strip()] = vals
    return series


def pick(series: dict, word: str, exclude=()) -> list[float]:
    """First history whose name contains `word` (case-insensitive)."""
    for name, values in series.items():
        low = name.lower()
        if word in low and not any(x in low for x in exclude):
            return values
    return []


def read_mesh(deck: Path) -> list[list[tuple]]:
    """Element polygons (x, y of the corner nodes) in the order of the deck's .MAI block."""
    text = read_text(deck)
    nodes = deck_nodes(text)
    mai = re.split(r"(?m)^\s*\.[A-Z]{3}", text.split(".MAI", 1)[-1])[0]    # up to the next block
    # ' I 1 AT 1 0 N 1 120 121 2' = element 1 with corner nodes 1 120 121 2
    return [[nodes[int(n)] for n in m.group(1).split()]
            for m in re.finditer(r"(?m)^\s*I\s+\d+\s.*?\sN\s+([\d ]+?)\s*$", mai)]


def read_densities(his: Path, n_elements: int) -> list:
    """Element densities of every iteration, from the Fortran records of <case>_to.his.
    Each iteration stores a marker field (all 100) and the density twice; the file starts with
    the design of iteration 1 and ends with the update after the last one (never analysed)."""
    data, i, fields = his.read_bytes(), 0, []
    while i + 4 <= len(data):
        n = struct.unpack("<i", data[i:i + 4])[0]
        if n == 8 * n_elements:
            rho = np.frombuffer(data[i + 4:i + 4 + n], "<f8")
            if rho.max() <= 1.0 + 1e-9:
                fields.append(rho)
        i += n + 8
    return fields[::2]                                    # one per iteration (+ the last update)


def read_design(case, n_iter: int):
    """(element polygons, densities) of the LAST ANALYSED iteration, or None."""
    his = next(iter(sorted(case.dir.glob("*_to.his"))), None)
    if his is None or not n_iter or not (case.dir / "model.dat").exists():
        return None
    polys = read_mesh(case.dir / "model.dat")
    designs = read_densities(his, len(polys))
    return (polys, designs[min(n_iter, len(designs)) - 1]) if designs and polys else None


def read_case(case) -> dict:
    """Everything the plots and the report need about one case."""
    state = read_json(case.dir / "case.json", {}) or {}
    deck = (state.get("job") or {}).get("deck_info", {})
    r = {"id": case.id, "group": case.group, "in_report": case.in_report, **case.meta,
         "status": state.get("status", "not run"), "wall_s": state.get("wall_s"),
         "nx": deck.get("nx"), "ny": deck.get("ny")}
    series = {}
    for f in case.dir.glob("*.csv"):
        series.update(read_histories(f))

    # objective: with one compliance objective per load case TOPOL solves a min-max problem,
    # i.e. it minimises the WORST compliance max(C1, C2) -> series "Compliance/MAX"
    obj = pick(series, "compliance/max")
    if not obj:
        load_cases = [v for k, v in series.items() if k.lower().startswith("comp/loadcase")]
        obj = [max(vals) for vals in zip(*load_cases)] if load_cases else []
    volume = pick(series, "volume", exclude=("sens", "estimate", "time", "rj/"))
    vf = [v / volume[0] for v in volume] if volume and volume[0] > 0 else []
    # lowest objective among FEASIBLE iterations (iteration 1 = full design, 100 % volume)
    feasible = [i for i in range(min(len(obj), len(vf))) if vf[i] <= C.VOLUME_FRACTION * 1.01]
    best = min(feasible, key=lambda i: obj[i]) if feasible else None

    design = read_design(case, len(obj))
    # gray = elements neither void nor solid (0.1 < density < 0.9), on the final design
    gray = 100 * float(np.mean((design[1] > 0.1) & (design[1] < 0.9))) if design else None
    r.update({"n_iter": len(obj) or None,
              "final_objective": obj[-1] if obj else None,
              "min_objective": obj[best] if best is not None else None,
              "iter_of_min": best + 1 if best is not None else None,
              "final_volume_fraction": vf[-1] if vf else None,
              "final_gray_pct": gray,
              "objective": obj, "penalty": pick(series, "penalty", exclude=("start", "iter")),
              "design": design})
    return r


def write_summary(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in SUMMARY_COLUMNS})
