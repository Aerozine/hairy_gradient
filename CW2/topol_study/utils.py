"""Small helpers shared by all features: logging, files, number formatting, machine size."""
import ctypes
import json
import os
import threading
import time
from pathlib import Path

from . import config as C

_lock = threading.Lock()
console_writer = None        # set to tqdm.write while progress bars are on screen


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    with _lock:
        if console_writer:
            console_writer(line)
        else:
            print(line, flush=True)
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(C.DATA_DIR / "study.log", "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d ") + line + "\n")


def read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="latin-1", errors="replace")
    except OSError:
        return ""


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def fmt(x: float) -> str:
    """Number for ids: 12.5 -> '12p5', 10.0 -> '10'."""
    return f"{x:g}".replace(".", "p").replace("-", "m")


def topol_num(x) -> str:
    """Value as TOPOL expects it (integers never in exponent form)."""
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() and abs(x) < 1e15 else f"{x:.10g}"
    return str(x)


def cpu_counts() -> tuple[int, int]:
    """(physical cores, logical threads) - assumes 2 threads per core (Ryzen / Intel HT)."""
    logical = os.cpu_count() or 2
    return max(1, logical // 2), logical


def total_ram_mb() -> int:
    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "ae")]
    m = MemStatus()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.total / 2**20)
