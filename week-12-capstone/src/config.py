"""Central configuration for the churn prediction project."""

import logging
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
SCREENSHOT_DIR = REPORT_DIR / "screenshots"

# Dataset configuration
DATASET_NAME = "customer_churn.csv"
RAW_DATA_PATH = RAW_DATA_DIR / DATASET_NAME

TARGET_COLUMN = "Churn"
ID_COLUMN = "CustomerID"

EXPECTED_COLUMNS = (
    "CustomerID",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "PaperlessBilling",
    "SeniorCitizen",
    "Churn",
)

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Classification
CLASSIFICATION_THRESHOLD = 0.50
TOP_RISK_PERCENTAGES = (0.10, 0.20)

# Logging
LOG_LEVEL = logging.INFO
LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | "
    "%(name)s | %(message)s"
)


def configure_logging() -> None:
    """Configure consistent application logging."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def validate_configuration() -> None:
    """Validate project paths and configuration settings."""

    required_directories = (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODEL_DIR,
        REPORT_DIR,
        FIGURE_DIR,
        SCREENSHOT_DIR,
    )

    missing = [
        path for path in required_directories
        if not path.is_dir()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing project directories: {missing}"
        )

    if not 0 < TEST_SIZE < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1.")

    if CV_FOLDS < 2:
        raise ValueError("CV_FOLDS must be at least 2.")

    if not 0 < CLASSIFICATION_THRESHOLD < 1:
        raise ValueError("Invalid classification threshold.")

    if TARGET_COLUMN not in EXPECTED_COLUMNS:
        raise ValueError("Target column missing from schema.")

    if ID_COLUMN not in EXPECTED_COLUMNS:
        raise ValueError("Identifier column missing from schema.")

    if not DATASET_NAME.endswith(".csv"):
        raise ValueError("Dataset must be a CSV file.")