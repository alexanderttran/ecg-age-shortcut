"""Central configuration for the ECG age-shortcut auditing project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
PTBXL_DIR = DATA_DIR / "ptb-xl"
PTBXL_PLUS_DIR = DATA_DIR / "ptb-xl-plus"
CACHE_DIR = DATA_DIR / "cache"

# Output directories
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
DEMO_ASSETS_DIR = PROJECT_ROOT / "demo_assets"

# PTB-XL constants
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
DISEASE_CLASSES = ["MI", "STTC", "CD", "HYP"]
TRAIN_FOLDS = list(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

SAMPLING_RATE = 100
SIGNAL_LENGTH = 1000
NUM_LEADS = 12
LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# De-identified age handling (PTB-XL encodes ages > 89 as 300)
DEIDENTIFIED_AGE_VALUE = 300.0
DEIDENTIFIED_AGE_REPLACEMENT = 90.0

# Modeling & reproducibility
SEEDS = [42, 123, 456]

# Evaluation constants
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 2026
DEFAULT_MATCH_TOL = 2.0
SENSITIVITY_MATCH_TOLS = [0.0, 1.0, 2.0, 5.0]

# Age groups: [low, high)
AGE_BINS = [
    (0.0, 50.0, "<50"),
    (50.0, 65.0, "50-64"),
    (65.0, 80.0, "65-79"),
    (80.0, 150.0, "80+"),
]

ALT_AGE_BINS = [
    (0.0, 45.0, "<45"),
    (45.0, 60.0, "45-59"),
    (60.0, 75.0, "60-74"),
    (75.0, 150.0, "75+"),
]


def ensure_dirs() -> None:
    """Create all project output/cache directories if they do not exist."""
    for d in [
        DATA_DIR,
        PTBXL_DIR,
        PTBXL_PLUS_DIR,
        CACHE_DIR,
        CHECKPOINTS_DIR,
        ARTIFACTS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        DEMO_ASSETS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
