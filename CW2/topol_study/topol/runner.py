"""Run the TOPOL jobs: several at once (one job alone leaves most cores idle), invisible, with
progress bars. Measured: 8 jobs x 2 threads beats 16 x 1; the disk is never the limit."""
import concurrent.futures as cf
import re
import shutil
import subprocess
import sys
import time

from .. import config as C
from .. import utils
from ..utils import log, read_json, read_text, write_json
from .hidden import kill_tree, spawn
from .job import topol_cmd, write_job

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

_running: dict = {}            # case id -> (stdout file, max iterations, start time)


def has_results(rdir) -> bool:
    """TOPOL leaves an EMPTY <job>_to.csv when the licence is refused -> require real content."""
    return any(f.stat().st_size > 200 for g in ("*_to.his", "*_to.wrl", "*.csv") for f in rdir.glob(g))


def crashed(rdir) -> bool:
    """SAMCEF stopped on an error (e.g. out of memory) -> results are only partial."""
    log_text = "".join(read_text(f) for f in rdir.glob("*_to.res"))
    return "terminated on fatal error" in log_text or "%%%ERROR : ASEF" in log_text


def clean_outputs(rdir, keep: set) -> None:
    for f in rdir.iterdir():
        if f.name in keep:
            continue
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            try:
                f.unlink()
            except OSError:
                pass


def wait_until_ended(stdout_file, t0: float) -> None:
    """TopolUI may hand the solve to a child process: wait for 'Ended at' (or 60 s of silence)."""
    last_size, quiet_since = -1, time.time()
    while time.time() - t0 < C.JOB_TIMEOUT_S:
        txt = read_text(stdout_file)
        if "Ended at" in txt:
            return
        if len(txt) != last_size:
            last_size, quiet_since = len(txt), time.time()
        elif time.time() - quiet_since > 60:
            return
        time.sleep(5)


def run_case(case, threads: int, zone_words: int, force: bool) -> str:
    job = write_job(case, threads, zone_words)
    state = read_json(case.dir / "case.json", {}) or {}
    if not force and state.get("status") == "done" and state.get("job_signature") == job["signature"]:
        return "done"                                               # same physics: keep result

    stdout_file = case.dir / f"{case.id}.stdout"
    cmd = case.dir / "run.cmd"
    # -mkexcel writes the histories (_to.csv); no -mkjpeg: the pictures cost ~20 % of a run
    # and the plots draw the densities themselves
    cmd.write_text(topol_cmd(case.dir, f'"{case.dir / (case.id + ".top")}" -nogui -batch -mkexcel '
                                       f'-stdoutfile', threads))
    keep = {"model.dat", f"{case.id}.top", f"{case.id}_to.for", "run.cmd", "case.json"}
    for attempt in range(C.RETRIES + 1):
        clean_outputs(case.dir, keep)
        state.update({"status": "running", "threads": threads, "attempt": attempt + 1,
                      "started": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job})
        write_json(case.dir / "case.json", state)
        log(f"[run] {case.id}: start")
        t0 = time.time()
        _running[case.id] = (stdout_file, case.mxiter, t0)
        timed_out = False
        try:
            with open(case.dir / "console.log", "w", encoding="utf-8", errors="replace") as out:
                proc = spawn(["cmd.exe", "/d", "/c", str(cmd)], case.dir, stdout=out)
                try:
                    proc.wait(timeout=C.JOB_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    kill_tree(proc.pid)
                    timed_out = True
            if not timed_out:
                wait_until_ended(stdout_file, t0)
        finally:
            _running.pop(case.id, None)
        wall = time.time() - t0

        output = "".join(read_text(f) for f in (stdout_file, case.dir / "console.log",
                                                    *case.dir.glob("*_to.res")))
        # transient: licence busy, or not enough memory while other jobs start -> retry later
        busy = ("licence refused" if "...Rejected" in output else
                "out of memory at start" if "Not enough space" in output and wall < 120 else None)
        if busy:
            log(f"[run] {case.id}: {busy}, retry in {C.RETRY_WAIT_S} s")
            time.sleep(C.RETRY_WAIT_S)
            continue
        ok = has_results(case.dir) and not crashed(case.dir)
        status = "timeout" if timed_out else ("done" if ok else "failed")
        state.update({"status": status, "wall_s": round(wall, 1), "job_signature": job["signature"],
                      "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        write_json(case.dir / "case.json", state)
        log(f"[run] {case.id}: {status} in {wall / 60:.1f} min")
        return status
    state["status"] = "gave_up"
    write_json(case.dir / "case.json", state)
    return "gave_up"


def current_iteration(stdout_file) -> int:
    its = re.findall(r"ITERATION\s+(\d+)", read_text(stdout_file)[-4000:])
    return int(its[-1]) if its else 0


class Progress:
    """Top bar: all cases (in iterations, so the ETA makes sense). One line per running job."""

    def __init__(self, cases, jobs: int):
        self.max_it = {c.id: c.mxiter for c in cases}
        self.total = tqdm(total=sum(self.max_it.values()), unit="it", dynamic_ncols=True,
                          desc="all cases", bar_format="{desc} |{bar}| {percentage:3.0f}% "
                                                       "[{elapsed}<{remaining}]{postfix}")
        self.lines = [tqdm(total=1, position=i + 1, leave=False, bar_format="  {desc}")
                      for i in range(jobs)]
        utils.console_writer = tqdm.write

    def update(self, finished: dict) -> None:
        running = dict(_running)
        its = {cid: min(current_iteration(f), mx) for cid, (f, mx, _) in running.items()}
        self.total.n = sum(self.max_it[c] for c in finished) + sum(its.values())
        self.total.set_postfix_str(f"{len(finished)}/{len(self.max_it)} cases finished", refresh=False)
        self.total.refresh()
        rows = sorted(running.items(), key=lambda kv: kv[1][2])
        for i, line in enumerate(self.lines):
            if i < len(rows):
                cid, (_, mx, t0) = rows[i]
                filled = int(20 * its[cid] / mx)
                line.set_description_str(f"{cid:<22} [{'#' * filled}{'.' * (20 - filled)}] "
                                         f"it {its[cid]:>3}/{mx}  {(time.time() - t0) / 60:4.1f} min")
            else:
                line.set_description_str("")

    def close(self) -> None:
        for line in self.lines:
            line.close()
        self.total.close()
        utils.console_writer = None


def run_cases(cases, jobs: int, threads: int, zone_words: int, force: bool = False) -> None:
    # longest jobs first (fine meshes, long runs) so the pool stays busy until the end
    cases = sorted(cases, key=lambda c: -c.mxiter / c.meta.get("h_mm", 10) ** 2)
    log(f"[run] {len(cases)} case(s): {jobs} at once x {threads} threads, "
        f"{zone_words * 8 / 2**20:.0f} MB per job")
    # write every job first, one by one: cases sharing a model must not build its default
    # TOPOL job (-forinit) at the same time
    for c in cases:
        try:
            write_job(c, threads, zone_words)
        except Exception as e:
            log(f"[jobs] {c.id}: {e}")
    show_bars = tqdm is not None and sys.stderr.isatty()
    finished = {}
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_case, c, threads, zone_words, force): c for c in cases}
        bars = Progress(cases, jobs) if show_bars else None
        pending = set(futures)
        try:
            while pending:
                done, pending = cf.wait(pending, timeout=2, return_when=cf.FIRST_COMPLETED)
                for f in done:
                    case = futures[f]
                    try:
                        finished[case.id] = f.result()
                    except Exception as e:
                        finished[case.id] = "error"
                        log(f"[run] {case.id}: ERROR {e}")
                if bars:
                    bars.update(finished)
        finally:
            if bars:
                bars.close()
    ok = sum(1 for s in finished.values() if s == "done")
    log(f"[run] finished: {ok}/{len(finished)} done")
