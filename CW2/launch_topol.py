#!/usr/bin/env python3
"""

    python launch_topol.py all              models -> runs -> plots (main cases)
    python launch_topol.py all --overview   same + the dense mesh x filter sweep (overview plots)

    python launch_topol.py check            software, licence (VPN!) and machine
    python launch_topol.py models           NX: mesh / height variants -> SAMCEF decks
    python launch_topol.py run              TOPOL runs (only new or changed cases)
    python launch_topol.py post             summary table + figures (plots/<feature>/, plots/overview/)
    python launch_topol.py status           one line per case (status, run time)
    python launch_topol.py package          Part_1 / Part_2 folders with .prt/.fem/.sim only

Options: --overview  include the overview cases     --only REGEX  select cases by id
         --force     rerun even if already done     --jobs N / --threads T  parallelism
Settings (meshes, radii, p values, ...) are in topol_study/config.py.
"""
import argparse
import re
import shutil
import sys

from topol_study import config as C
from topol_study.cases import cases, mesh_model_id, models
from topol_study.nx_models import build_models
from topol_study.plots import make_plots
from topol_study.topol import run_cases
from topol_study.topol.hidden import run_hidden
from topol_study.topol.job import topol_cmd
from topol_study.utils import cpu_counts, log, read_json, read_text, total_ram_mb


def select_cases(args) -> list:
    chosen = [c for c in cases() if c.in_report or args.overview]
    if args.only:
        chosen = [c for c in chosen if re.search(args.only, c.id)]
    return chosen


def needed_models(selected) -> list:
    ids = {c.model_id for c in selected}
    if any(c.group == "aspect" for c in selected):           # supports are re-anchored from it
        ids.add(mesh_model_id(C.CHOSEN_MESH_MM))
    return [m for m in models() if m.id in ids]


def check() -> None:
    physical, logical = cpu_counts()
    log(f"[check] {physical} cores / {logical} threads, {total_ram_mb() / 1024:.0f} GB RAM")
    for path in (C.RUN_JOURNAL, C.TOPOL_BAT, C.SOURCE_DIR / C.PART1_SIM, C.SOURCE_DIR / C.PART2_SIM):
        log(f"[check] {'OK     ' if path.exists() else 'MISSING'} {path}")
    tdir = C.DATA_DIR / "check"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "mini.dat").write_text(
        ".NOE I 1 X 0 Y 0\n     I 2 X 1 Y 0\n     I 3 X 1 Y 1\n     I 4 X 0 Y 1\n"
        ".MAI I 1 N 1 2 3 4\n.HYP CONTRAINTE PLANE\n.MAT I 1 YT 210000 NT 0.3 M 7.8E-9\n"
        ".AEL GROUP 1 MAT 1\nRETURN\n")
    (tdir / "forinit.cmd").write_text(topol_cmd(tdir, f'"{tdir / "mini.dat"}" -forinit -nogui -stdoutfile', 1))
    run_hidden(["cmd.exe", "/d", "/c", str(tdir / "forinit.cmd")], tdir, timeout=600)
    out = read_text(tdir / "mini.stdout")
    licence = "GRANTED" if "...Grabbed" in out else "REFUSED (VPN off?)" if "...Rejected" in out else "?"
    log(f"[check] TOPOL licence: {licence}")


def status(selected) -> None:
    for c in selected:
        s = read_json(c.dir / "case.json", {}) or {}
        minutes = f"{s['wall_s'] / 60:5.1f} min" if s.get("wall_s") else ""
        print(f"{c.feature:16} {c.id:24} {s.get('status', 'not run'):10} {minutes}")


def package() -> None:
    for m in models():
        if m.dir.exists():
            dst = C.DATA_DIR / "submission" / f"Part_{m.part}" / m.id
            dst.mkdir(parents=True, exist_ok=True)
            for f in m.dir.iterdir():
                if f.suffix.lower() in (".prt", ".fem", ".sim"):
                    shutil.copy2(f, dst / f.name)
    log(f"[package] .prt/.fem/.sim copied to {C.DATA_DIR / 'submission'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["all", "check", "models", "run", "post", "status", "package"])
    ap.add_argument("--overview", action="store_true", help="include the dense mesh x filter sweep")
    ap.add_argument("--only", help="regex on case ids")
    ap.add_argument("--force", action="store_true", help="rerun cases already done")
    ap.add_argument("--jobs", type=int, help="TOPOL jobs at once (default: one per core)")
    ap.add_argument("--threads", type=int, help="threads per job (default: all threads / jobs)")
    args = ap.parse_args()

    selected = select_cases(args)
    physical, logical = cpu_counts()
    # one TOPOL job is mostly start-up + file I/O: many jobs with few threads beat one big job
    jobs = args.jobs or max(1, min(physical, len(selected)))
    threads = args.threads or max(1, logical // jobs)
    zone_mb = min(C.MAX_ZONE_MB_PER_JOB, int(0.6 * total_ram_mb() / jobs))

    if args.stage == "check":
        check()
    if args.stage in ("models", "all"):
        build_models(needed_models(selected), args.force and args.stage == "models")
    if args.stage in ("run", "all"):
        run_cases(selected, jobs, threads, zone_mb * 2**20 // 8, args.force)
    if args.stage in ("post", "all"):
        make_plots([c for c in cases() if c.in_report or args.overview or c.dir.exists()])
    if args.stage == "status":
        status(selected)
    if args.stage == "package":
        package()


if __name__ == "__main__":
    sys.exit(main())
