from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
DOCS_DIR = PROJECT_ROOT / "docs"

# Raw dataset paths
COMPLAINTS_FILE = (
    RAW_DIR / "complaints" /
    "COMPLAINTS_RECEIVED_2020-2024.txt"
)

RECALLS_FILE = (
    RAW_DIR / "recalls" /
    "FLAT_RCL_POST_2010.txt"
)

RECALL_DOCUMENTS_FILE = (
    RAW_DIR / "recalls" /
    "RCL_FROM_2020_2024.csv"
)

INVESTIGATIONS_FILE = (
    RAW_DIR / "investigations" /
    "FLAT_INV.txt"
)

# Proposed study period
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"

# Processing configuration
CHUNK_SIZE = 25000
RANDOM_STATE = 42
DATE_FORMAT = "%Y%m%d"

# Documented schema sizes
EXPECTED_COLUMNS = {
    "complaints": 51,
    "recalls": 29,
    "investigations": 11,
    "recall_documents": 6,
}