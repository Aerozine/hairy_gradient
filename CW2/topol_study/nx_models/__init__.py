"""Feature: build the NX model variants.

For each variant the 3 NX files are copied into data/models/<id>/ (originals are never touched),
then journal.py runs in one NX batch session: it changes the beam height / mesh size and exports
the SAMCEF input deck (.dat).
"""
import os
import shutil
import subprocess
from pathlib import Path

from .. import config as C
from ..samcef_deck import deck_info, find_model_deck
from ..utils import log, read_json, write_json

JOURNAL = Path(__file__).with_name("journal.py")
CREATE_NO_WINDOW = 0x08000000


def build_models(models, force: bool = False) -> None:
    todo = []
    for m in models:
        if not (C.SOURCE_DIR / m.sim).exists():
            log(f"[models] {m.id}: {C.SOURCE_DIR / m.sim} not found -> skipped")
            continue
        if find_model_deck(m.id) and not force:
            continue                                        # deck already exported
        m.dir.mkdir(parents=True, exist_ok=True)
        for f in C.SOURCE_DIR.iterdir():
            if f.is_file() and f.suffix.lower() in (".prt", ".fem", ".sim", ".afm"):
                shutil.copy2(f, m.dir / f.name)
        todo.append(m)
    if not todo:
        log("[models] every model deck is ready")
        return

    nx_dir = C.DATA_DIR / "nx"
    nx_dir.mkdir(parents=True, exist_ok=True)
    write_json(nx_dir / "nx_config.json", {"log": str(nx_dir / "nx_journal.log"), "variants": [
        {"id": m.id, "dir": str(m.dir), "prt": C.PRT_NAME, "sim": m.sim,
         "solution": None, "element_size_mm": m.element_size_mm,
         "mesh_property": C.MESH_PROPERTY, "expressions": m.expressions} for m in todo]})
    env = dict(os.environ, TOPOL_STUDY_NX_CONFIG=str(nx_dir / "nx_config.json"),
               UGII_BASE_DIR=str(C.NX_ROOT), UGII_ROOT_DIR=str(C.NX_ROOT / "ugii"),
               UGII_SAMCEF=str(C.SAMCEF_EXEC), UGII_LANG="english")
    log(f"[models] NX batch session for {len(todo)} model(s): {', '.join(m.id for m in todo)}")
    with open(nx_dir / "run_journal_console.log", "w", encoding="utf-8", errors="replace") as out:
        subprocess.run([str(C.RUN_JOURNAL), str(JOURNAL)], stdout=out, stderr=subprocess.STDOUT,
                       env=env, cwd=str(nx_dir), creationflags=CREATE_NO_WINDOW)

    for m in todo:
        result = read_json(m.dir / "nx_result.json", {})
        if result.get("ok"):
            info = deck_info(Path(result["dat"]))
            write_json(m.dir / "deck_info.json", info)
            log(f"[models] {m.id}: OK, {info.get('nx')} x {info.get('ny')} elements")
        else:
            log(f"[models] {m.id}: FAILED, see {nx_dir / 'nx_journal.log'}")
