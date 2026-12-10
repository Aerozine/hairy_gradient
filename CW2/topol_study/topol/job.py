"""Write one TOPOL job (<case>.top + model.dat) per case.

TopolUI -forinit builds the default job for a deck once (cached per deck text); the case's
keywords are then written into it as ABREMTOP '/KEY' 'value' lines.
"""
import hashlib
import json
import re
import shutil
import threading
from collections import defaultdict
from pathlib import Path

from .. import config as C
from ..samcef_deck import (deck_dependencies, deck_info, find_model_deck, model_deck_text,
                           split_load_cases)
from ..utils import log, read_json, read_text, topol_num, write_json
from .hidden import run_hidden

SAMCEF_EXEC, TOPOL_BAT = C.SAMCEF_EXEC, C.TOPOL_BAT
_default_job_locks = defaultdict(threading.Lock)     # one -forinit at a time per model


def topol_cmd(run_dir: Path, args: str, threads: int) -> str:
    return (
        "@echo off\r\n"
        f'set "SAM_EXE={SAMCEF_EXEC}"\r\n'
        f'set "UGII_SAMCEF={SAMCEF_EXEC}"\r\n'
        f"set TOPOL_NTHREAD={threads}\r\nset TOPOL_NPROC=1\r\n"
        f"set OMP_NUM_THREADS={threads}\r\nset MKL_NUM_THREADS={threads}\r\n"
        f'call "{TOPOL_BAT}" -envonly\r\n'
        f'cd /d "{run_dir}"\r\n'
        f'"%TOPOL_BIN%\\TopolUI.exe" {args}\r\n'
        "echo TOPOLUI_EXIT=%ERRORLEVEL%\r\n")


def default_job(key: str, deck: Path, deck_text: str) -> tuple[str, str]:
    """(default .top, default _to.for) made by TopolUI -forinit for this exact deck text."""
    with _default_job_locks[key]:
        return _default_job(key, deck, deck_text)


def _default_job(key: str, deck: Path, deck_text: str) -> tuple[str, str]:
    tdir = C.DATA_DIR / "templates" / key
    top, form = tdir / "model.top", tdir / "model_to.for"
    sig = hashlib.md5(deck_text.encode("latin-1", "replace")).hexdigest()
    if top.exists() and form.exists() and read_json(tdir / "sig.json", {}).get("md5") == sig:
        return read_text(top), read_text(form)
    tdir.mkdir(parents=True, exist_ok=True)
    for f in tdir.glob("*"):
        if f.is_file():
            f.unlink()
    (tdir / "model.dat").write_text(deck_text, encoding="latin-1")
    for d in deck_dependencies(deck):
        shutil.copy2(d, tdir / d.name)
    cmd = tdir / "forinit.cmd"
    cmd.write_text(topol_cmd(tdir, f'"{tdir / "model.dat"}" -forinit -nogui -stdoutfile', 1))
    run_hidden(["cmd.exe", "/d", "/c", str(cmd)], tdir, timeout=600)
    if top.exists() and "ABREMTOP" in read_text(top) and form.exists():
        write_json(tdir / "sig.json", {"md5": sig})
        log(f"[jobs] {key}: default TOPOL job built")
        return read_text(top), read_text(form)
    if "...Rejected" in read_text(tdir / "model.stdout"):
        raise RuntimeError(f"{key}: TOPOL licence refused (VPN on?)")
    raise RuntimeError(f"{key}: TopolUI -forinit failed, see {tdir}")


def set_formulation_bounds(form: str, fraction: float) -> str:
    """Volume (family 1) and Mass (family 11) functions: upper bound = fraction."""
    def fix(m):
        blk = m.group(0)
        if re.search(r"FAMILY\s*=\s*(1|11)\s*$", blk, re.M):
            blk = re.sub(r"(UBOUND\s*=\s*)\S+", lambda k: k.group(1) + f"{fraction:.6E}", blk)
            blk = re.sub(r"<\s*[\d.]+%", f"< {fraction * 100:g}.%", blk)
        return blk
    return re.sub(r"BEGIN_FUNCTION#\d+.*?END_FUNCTION#\d+", fix, form, flags=re.S)


def set_abre(text: str, key: str, value) -> str:
    """Set (or add) the TOPOL keyword line  ABREMTOP '/KEY' 'value'."""
    val = topol_num(value)
    pat = re.compile(r"^(\s*ABREMTOP\s+'/" + re.escape(key) + r"'\s+)'[^']*'", re.M)
    new, n = pat.subn(lambda m: m.group(1) + "'" + val + "'", text)
    if n:
        return new
    line = f"ABREMTOP '/{key}' '{val}'"
    i = text.find("! END OF ADDED BY TOPOL")          # insert inside the first TOPOL block
    if i < 0:
        return line + "\n" + text
    i = text.rfind("\n", 0, i) + 1                    # start of the END line
    prev = text.rfind("\n", 0, i - 1) + 1             # start of the line before it
    if text[prev:i].lstrip().startswith("! ===="):
        i = prev
    return text[:i] + line + "\n" + text[i:]


def write_job(case, threads: int, zone_words: int) -> dict:
    """Write model.dat and <case>.top in the case folder. Returns the job info and its signature
    (signature = physics only: keywords + model + deck, not threads/memory -> rerun if changed)."""
    deck = find_model_deck(case.model_id)
    if deck is None:
        raise FileNotFoundError(f"no SAMCEF deck for {case.model_id} (run 'models' first)")
    info = read_json(deck.parent / "deck_info.json") or deck_info(deck)
    rdir = case.dir
    rdir.mkdir(parents=True, exist_ok=True)

    deck_text = model_deck_text(case.model_id, deck)
    n_lc = None
    split = case.group != "part2"                     # Part 2 = gravity only, one load case
    if split:
        deck_text, n_lc = split_load_cases(deck_text)
    text, form = default_job(case.model_id + ("_lc" if split else ""), deck, deck_text)
    (rdir / f"{case.id}_to.for").write_text(set_formulation_bounds(form, C.VOLUME_FRACTION),
                                             encoding="latin-1")
    (rdir / "model.dat").write_text(deck_text, encoding="latin-1")
    for d in deck_dependencies(deck):
        shutil.copy2(d, rdir / d.name)
    text = re.sub(r'(?im)^(\s*input\s+)"[^"]*"', lambda m: m.group(1) + '"model.dat"', text)

    params = dict(case.params)
    r = params.pop("_RADIUS_MM", 0.0) * (info.get("units_per_mm") or 1.0)
    layers = params.pop("_LAYERS", 0)
    if r > 0 or layers:   # type 2 = per layer: n layers around the element (0 = unlimited),
        #                    cut by the radius (0 = no cut) -> radius filter OR layer filter
        params.update({"FILTERTYPE": 2, "RADIUSFILTER": r, "FILTER": layers,
                       "NEIGHBORHOODTYPE": 2, "NEIGHBORHOODRADIUS": r, "NEIGHBORHOODVAL": layers})
    else:         # no filter at all
        params.update({"FILTERTYPE": 0, "RADIUSFILTER": 0, "NEIGHBORHOODTYPE": 0,
                       "NEIGHBORHOODRADIUS": 0, "FILTERMETHOD": 0})
    params.update({"NTHREADS": threads, "CLIB_GLOBA_I_NTHREADS": threads, "ZONE": zone_words})
    # TOPOL 30: the real volume constraint is the explicit formulation (FON_* keywords);
    # FRACTION alone is ignored -> set the bound of every Volume (1) / Mass (11) function
    for m in re.finditer(r"ABREMTOP\s+'/FON_I_(\d+)_FAMILY'\s+'(\d+)'", text):
        if m.group(2) in ("1", "11"):
            params[f"FON_R_{m.group(1)}_UBOUND"] = f"{C.VOLUME_FRACTION:.6E}"
    for k, v in params.items():
        text = set_abre(text, k, v)
    (rdir / f"{case.id}.top").write_text(text, encoding="latin-1")

    deck_md5 = hashlib.md5(deck_text.encode("latin-1", "replace")).hexdigest()
    sig = hashlib.md5((json.dumps(case.params, sort_keys=True, default=str) + case.model_id +
                       deck_md5).encode()).hexdigest()
    return {"deck": str(deck), "deck_info": info, "radius_deck_units": r, "topol_params": params,
            "load_cases": n_lc, "signature": sig}
