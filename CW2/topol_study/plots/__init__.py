"""Feature: figures. plots/<feature>/ for the report, plots/overview/ for the dense sweep."""
from .. import config as C
from ..results import read_case, write_summary
from ..utils import log
from .overview import overview
from .report_figures import all_report_figures


def make_plots(cases) -> list[dict]:
    results = [read_case(c) for c in cases]
    write_summary(results, C.DATA_DIR / "results" / "summary.csv")
    by = {r["id"]: r for r in results}
    all_report_figures(by)
    overview(by)
    done = sum(r["status"] == "done" for r in results)
    log(f"[post] {done}/{len(results)} cases done; figures in {C.PLOTS_DIR}")
    return results
