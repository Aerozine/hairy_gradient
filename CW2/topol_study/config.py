"""Every path and study parameter lives here. Edit this file, nothing else."""
import os
from pathlib import Path

# --- folders ------------------------------------------------------------------------------------
CAD_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("TOPOL_STUDY_DATA", CAD_DIR / "data")).resolve()  # models, runs, results
PLOTS_DIR = CAD_DIR / "plots"          # one sub-folder per feature + "overview"

# --- software -----------------------------------------------------------------------------------
NX_ROOT = Path(r"C:\Program Files\Siemens\NX2406")
RUN_JOURNAL = NX_ROOT / "NXBIN" / "run_journal.exe"
SAMCEF_EXEC = Path(r"C:\Program Files\Siemens\SCSamcef\2406.5000_i8\Exec")
TOPOL_BAT = SAMCEF_EXEC / "topol.dir" / "topol.bat"

# --- NX source model (made by hand) ---------------------------------------------------------------
SOURCE_DIR = CAD_DIR                   # original files, never modified (copied per variant)
PRT_NAME = "beam.prt"
PART1_FEM, PART1_SIM = "beam_fem1.fem", "beam_sim1.sim"     # MBB beam, two forces
PART2_FEM, PART2_SIM = "beam_fem2.fem", "beam_sim2.sim"     # self-weight, both ends pinned
L_MM = 200.0                           # beam.prt: l = 200 mm, p0 = height (2*l), p1 = length (6*l)
HEIGHT_EXPR, LENGTH_EXPR = "p0", "p1"
BASE_HEIGHT, BASE_LENGTH = "2*l", "6*l"
MESH_PROPERTY = ["quad mesh overall edge size", "overall element size", "element size"]

# --- optimisation problem -----------------------------------------------------------------------
VOLUME_FRACTION = 0.35
MXITER = 150                           # TOPOL default is only 20
FILTER_METHOD = 1                      # TOPOL FILTERMETHOD (see FILTER_TYPES), used everywhere
SPOT_SETTINGS = {"SCALE": "0", "ALGTOL": "1.e-4", "ALGPREC": "0.0", "ALGPDS": "0.0"}
GCM_SETTINGS = {"SCALE": "1", "ALGTOL": "1.e-6", "ALGPREC": "1.e-12", "ALGPDS": "2500",
                "ALGCHECK": "1"}            # >0 = GcmV2 (monotone + non-monotone); -1 = plain MMA

# --- Part 1 (report) ----------------------------------------------------------------------------
MESH_SIZES_MM = [20.0, 10.0, 5.0]      # 60x20, 120x40, 240x80 elements (nx/ny = 3)
FILTER_RADII_MM = [12.5, 25.0, 50.0]
FILTER_LAYERS = [1, 2, 4]              # same study with the size as a number of element layers
GRID_PENALTY = 3.0
CHOSEN_MESH_MM = 10.0                  # kept for penalisation, continuation, aspect ratio, Part 2
CHOSEN_RADIUS_MM = 25.0
PENALTIES = [1.0, 1.5, 3.0, 4.0, 8.0]
CONTINUATION = dict(p_start=1.0, p_end=4.0, step=0.5, every=30, extra_iters=60)
ASPECT_HEIGHTS = ["1*l", "3*l"]        # base height 2*l is the grid case
# filter type study (chosen mesh and radius): TOPOL FILTERMETHOD, and beta for the projections
FILTER_TYPES = {"none": 0, "checkerboard": 1, "linear": 2, "dilate": 3, "Heaviside": 4}
FILTER_BETA = {"dilate": 20.0, "Heaviside": 10.0}   # values advised by TOPOL

# --- overview (NOT in the report): denser mesh x filter sweep -----------------------------------
OVERVIEW_MESH_SIZES_MM = [20.0, 16.0, 12.5, 10.0, 8.0, 5.0]   # all keep nx/ny = 3
OVERVIEW_RADII_MM = [0.0, 8.0, 12.5, 18.0, 25.0, 35.0, 50.0, 75.0]   # 0 = no filter
OVERVIEW_LAYERS = [1, 2, 3, 4, 6]        # same overview with the filter size in element layers

# --- Part 2 -------------------------------------------------------------------------------------
PART2_ALGOS = {"SPOT": SPOT_SETTINGS, "GCM V2": GCM_SETTINGS}
SELF_WEIGHT_IFOTOP = 1                 # loads follow the density (self-weight)

# --- running ------------------------------------------------------------------------------------
JOB_TIMEOUT_S = 3 * 3600
RETRIES = 20                           # licence busy or memory short at start -> wait and retry
RETRY_WAIT_S = 60
MAX_ZONE_MB_PER_JOB = 4000             # SAMCEF memory per job
HIDE_WINDOWS = True                    # run TOPOL on an invisible desktop (no pop-up consoles)

# one folder per feature (runs and plots)
FEATURES = {"grid": "1_mesh_filter", "layers": "1_mesh_filter", "filtertype": "2_filter_type",
            "penalty": "3_penalty", "continuation": "4_continuation", "aspect": "5_aspect_ratio",
            "part2": "6_part2_solvers"}
