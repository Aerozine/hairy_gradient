"""Feature: read and fix the SAMCEF input deck exported by NX.

- deck_info:        size of the mesh (nx, ny, units)
- split_load_cases: the two forces become two load cases (they do not act together)
- reanchor_bcs:     after a change of beam height, put supports/loads back on the real edges
"""
import re
from pathlib import Path

from .. import config as C
from ..utils import log, read_json, read_text

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?"


def deck_info(dat: Path) -> dict:
    """Bounding box, element count and nx/ny of a SAMCEF deck (.NOE / .MAI blocks)."""
    xs, ys, nel, block = [], [], 0, None
    for line in read_text(dat).splitlines():
        s = line.strip()
        if not s or s.startswith("!"):
            continue
        if s.startswith("."):
            block = s.split()[0].upper()[:4]
            s = s[len(s.split()[0]):].strip()
            if not s:
                continue
        if block == ".NOE":
            kx = re.search(r"\bX\s+(" + _NUM + ")", s, re.I)
            ky = re.search(r"\bY\s+(" + _NUM + ")", s, re.I)
            if kx and ky:
                xs.append(float(kx.group(1).replace("D", "E").replace("d", "e")))
                ys.append(float(ky.group(1).replace("D", "E").replace("d", "e")))
            else:
                nums = re.findall(_NUM, s)
                if len(nums) >= 3 and re.fullmatch(r"\d+", nums[0]):
                    xs.append(float(nums[1].replace("D", "E")))
                    ys.append(float(nums[2].replace("D", "E")))
        elif block == ".MAI" and (re.match(r"(?i)I\s+\d+", s) or re.match(r"\d+\s", s)):
            nel += 1
    info = {"dat": str(dat), "n_nodes": len(xs), "n_elements": nel}
    if xs:
        lx, ly = max(xs) - min(xs), max(ys) - min(ys)
        ux = sorted({round(x, 6) for x in xs})
        uy = sorted({round(y, 6) for y in ys})
        info.update({"Lx": lx, "Ly": ly, "nx": len(ux) - 1, "ny": len(uy) - 1,
                     # deck units per mm, from the known beam length 6*l
                     "units_per_mm": lx / (6 * C.L_MM) if lx > 0 else 1.0})
    return info


def deck_dependencies(dat: Path) -> list[Path]:
    deps = []
    for m in re.finditer(r'(?im)^\s*inpu\w*\s+"([^"]+)"', read_text(dat)):
        p = (dat.parent / m.group(1)).resolve()
        if p.exists() and p != dat.resolve():
            deps.append(p)
    return deps


def split_load_cases(text: str) -> tuple[str, int]:
    """In the LOADS '.CLM ADD' block, give each blank-line-separated group of nodal forces
    (one NX force = one group) its own load case number. Returns (text, number of cases)."""
    lines = text.splitlines(keepends=True)
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"\s*!.*Bank File:\s*LOADS", ln, re.I):
            start = i
            break
    if start is None:
        return text, 0
    block, nc, seen_force = 0, 0, False
    for i in range(start + 1, len(lines)):
        s = lines[i].strip()
        if s.startswith(".") and not s.upper().startswith(".CLM"):
            break
        if not s:
            seen_force = False
            continue
        # NX writes either per-node lines (NOEUD n CHA ...) or group lines (GROUP "x" CHA ...)
        if re.match(r'(?i)(NOEUD\s+\d+|GROUP\s+("[^"]*"|\S+))\s+CHA\b', s):
            if not seen_force:
                block += 1
                seen_force = True
            nc = block
            new = re.sub(r"\bNC\s+\d+", f"NC {block}", lines[i])
            new = re.sub(r'NOM\s+"[^"]*"', f'NOM "Load case {block}"', new)
            lines[i] = new
    return "".join(lines), nc


def deck_nodes(text: str) -> dict[int, tuple[float, float]]:
    return {int(m.group(1)): (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r"^\s*I\s+(\d+)\s+X\s+(" + _NUM + r")\s+Y\s+(" + _NUM + ")",
                                 text, re.M)}


def deck_node_groups(text: str) -> dict[str, list[int]]:
    """Node groups of the .SEL blocks ('I a J b K c' ranges and single 'I a' lines)."""
    groups = {}
    for m in re.finditer(r'GROUP\s+\d+\s+NOEUDS\s+NOM\s+"([^"]+)"[^\n]*\n((?:[ \t]*I\s+\d+[^\n]*\n)+)',
                         text):
        ids = []
        for r in re.finditer(r"I\s+(\d+)(?:\s+J\s+(\d+)\s+K\s+(\d+))?", m.group(2)):
            a = int(r.group(1))
            ids += range(a, int(r.group(2) or a) + 1, int(r.group(3) or 1))
        groups[m.group(1)] = ids
    return groups


def reanchor_bcs(text: str, ref_text: str) -> tuple[str, list[str]]:
    """The NX selection recipes of the CAD (clamp/force zones) are boxes in ABSOLUTE
    coordinates, so after a change of beam height they catch the wrong nodes (3*l: interior
    nodes) or none at all (1*l: no support, no load). Rebuild every node group of the
    reference deck (same mesh size, original height) on the new mesh, each zone keeping its
    offset from the nearest edge (clamps stay at the bottom corners, forces on the top edge),
    and copy the reference constraints/loads (nodal force rescaled so the total stays equal)."""
    rn, rg, nn = deck_nodes(ref_text), deck_node_groups(ref_text), deck_nodes(text)
    if not rn or not nn:
        raise ValueError("re-anchoring: could not parse the nodes")

    def bbox(nodes):
        xs, ys = [p[0] for p in nodes.values()], [p[1] for p in nodes.values()]
        return min(xs), max(xs), min(ys), max(ys)
    rx0, rx1, ry0, ry1 = bbox(rn)
    x0, x1, y0, y1 = bbox(nn)
    tol = 1e-6 * max(x1 - x0, y1 - y0)

    def anchor(v, r0, r1, n0, n1):
        return n0 + (v - r0) if abs(v - r0) <= abs(v - r1) else n1 + (v - r1)

    def moved_node(ref_id: int) -> int:
        """Node of the new mesh at the same place relative to the nearest edges."""
        x = anchor(rn[ref_id][0], rx0, rx1, x0, x1)
        y = anchor(rn[ref_id][1], ry0, ry1, y0, y1)
        return min(nn, key=lambda i: (nn[i][0] - x) ** 2 + (nn[i][1] - y) ** 2)

    new_groups, report = {}, []
    for name, ids in rg.items():
        pts = [rn[i] for i in ids if i in rn]
        bx = sorted(anchor(v, rx0, rx1, x0, x1) for v in (min(p[0] for p in pts), max(p[0] for p in pts)))
        by = sorted(anchor(v, ry0, ry1, y0, y1) for v in (min(p[1] for p in pts), max(p[1] for p in pts)))
        sel = sorted(i for i, (x, y) in nn.items()
                     if bx[0] - tol <= x <= bx[1] + tol and by[0] - tol <= y <= by[1] + tol)
        if not sel:                                   # zero-size box between nodes -> nearest
            cx, cy = sum(bx) / 2, sum(by) / 2
            sel = [min(nn, key=lambda i: (nn[i][0] - cx) ** 2 + (nn[i][1] - cy) ** 2)]
        new_groups[name] = (sel, len(ids))
        report.append(f"{name}: {len(sel)} nodes x[{bx[0]:g},{bx[1]:g}] y[{by[0]:g},{by[1]:g}]")

    # reference constraint + load blocks, verbatim except the rescaled nodal force
    out, keep = [], False
    for ln in ref_text.splitlines():
        s = ln.strip()
        if s.upper().startswith(".CLM"):
            keep = True
        elif s.startswith(".") or re.match(r"!.*Bank File\s*:\s*GROUPS", s, re.I):
            keep = False
        if keep:
            m = re.match(r'(\s*GROUP\s+"([^"]+)"\s+CHA\b.*?\bV\s+)(' + _NUM + r")(.*)", ln, re.I)
            if m and m.group(2) in new_groups:
                sel, n_ref = new_groups[m.group(2)]
                ln = m.group(1) + f"{float(m.group(3)) * n_ref / len(sel):.10g}" + m.group(4)
            node = re.match(r"(\s*NOEUD\s+(?:I\s+)?)(\d+)(.*)", ln, re.I)   # single-node BC / load
            if node and int(node.group(2)) in rn:
                new_id = moved_node(int(node.group(2)))
                ln = node.group(1) + str(new_id) + node.group(3)
                report.append(f"node {node.group(2)} -> {new_id} at {nn[new_id]}")
            out.append(ln)
    clm = "\n".join(out)
    if not re.search(r"Bank File\s*:\s*LOADS", clm, re.I):    # split_load_cases needs it
        clm = re.sub(r"(?m)^(\.CLM ADD\n)(?=(?:!.*\n|\s*\n)*\s*(?:GROUP\s+\"[^\"]+\"|NOEUD\s+\d+)\s+CHA\b)",
                     "! Simcenter Samcef Bank File: LOADS.\n\\1", clm, count=1)

    # strip the deck's own node groups and constraint/load blocks
    lines, res, skip_grp, skip_clm = text.splitlines(), [], False, False
    for ln in lines:
        s = ln.strip()
        if skip_grp and re.match(r"I\s+\d+", s):
            continue
        skip_grp = False
        if re.match(r"GROUP\s+\d+\s+NOEUDS\b", s, re.I):
            skip_grp = True
            continue
        if s.upper().startswith(".CLM"):
            skip_clm = True
            continue
        if skip_clm and s.startswith(".") and not s.upper().startswith(".CLM"):
            skip_clm = False
        if skip_clm or re.match(r"!.*Bank File\s*:\s*(CONSTRAINTS|LOADS)", s, re.I):
            continue
        res.append(ln)
    sel_block = ["! Samcef Bank File : GROUPS (re-anchored by launch_topol.py)", ".SEL"]
    for k, (name, (sel, _)) in enumerate(new_groups.items()):
        sel_block.append(f' GROUP {901 + k} NOEUDS NOM "{name}"')
        sel_block += [f" I {i}" for i in sel]
    insert = sel_block + ["! Simcenter Samcef Bank File: CONSTRAINTS."] + clm.splitlines()
    at = next((i for i, ln in enumerate(res) if re.match(r"\s*\.(AEL|ALGO|SAI)\b", ln, re.I)), len(res))
    res[at:at] = insert
    return "\n".join(res) + "\n", report


def reference_model_for(model_id: str) -> str | None:
    """Aspect-ratio variants get their supports/loads from the base-height model, same mesh."""
    m = re.match(r"p1_aspect_.*_h(\d+(?:p\d+)?)$", model_id)
    return f"p1_mesh_h{m.group(1)}" if m else None


def model_deck_text(model_id: str, deck: Path) -> str:
    text = read_text(deck)
    ref_id = reference_model_for(model_id)
    if ref_id:
        ref = find_model_deck(ref_id)
        if ref is None:
            raise FileNotFoundError(f"{model_id}: reference model {ref_id} needed to re-anchor "
                                    f"the supports/loads (run 'models' for it first)")
        text, report = reanchor_bcs(text, read_text(ref))
        rep = deck.parent / "reanchor_report.txt"
        if not rep.exists() or read_text(rep) != "\n".join(report):
            rep.write_text("\n".join(report), encoding="utf-8")
            log(f"[jobs] {model_id}: supports/loads re-anchored from {ref_id}: " + "; ".join(report[:4]))
    return text


def find_model_deck(model_id: str) -> Path | None:
    mdir = C.DATA_DIR / "models" / model_id
    r = read_json(mdir / "nx_result.json", {})
    if r.get("ok") and r.get("dat") and Path(r["dat"]).exists():
        return Path(r["dat"])
    dats = sorted(mdir.glob("*.dat"), key=lambda p: p.stat().st_mtime) if mdir.exists() else []
    return dats[-1] if dats else None
