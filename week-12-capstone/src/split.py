"""Create and reuse a reproducible stratified dataset split."""

import json
import logging
from math import ceil
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    configure_logging,
)
from src.data import (
    load_dataset,
    save_profile,
    validate_schema,
)
from src.quality import calculate_file_hash

logger = logging.getLogger(__name__)

SPLIT_MANIFEST_PATH = PROCESSED_DATA_DIR / "split_manifest.json"


def build_split_manifest(
    data: pd.DataFrame,
    dataset_hash: str,
) -> dict[str, Any]:
    """Create a deterministic stratified split assignment."""
    train_ids, test_ids = train_test_split(
        data[ID_COLUMN].tolist(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET_COLUMN],
    )

    return {
        "version": 1,
        "dataset_sha256": dataset_hash,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "total_rows": len(data),
        "train_ids": train_ids,
        "test_ids": test_ids,
    }


def validate_split_manifest(
    data: pd.DataFrame,
    manifest: dict[str, Any],
    dataset_hash: str,
) -> None:
    """Validate split configuration and partition integrity."""
    if manifest.get("version") != 1:
        raise ValueError("Unsupported split manifest version.")

    if manifest.get("dataset_sha256") != dataset_hash:
        raise ValueError("Dataset fingerprint mismatch.")

    if manifest.get("random_state") != RANDOM_STATE:
        raise ValueError("Random state mismatch.")

    if manifest.get("test_size") != TEST_SIZE:
        raise ValueError("Test size configuration mismatch.")

    if manifest.get("total_rows") != len(data):
        raise ValueError("Dataset row count mismatch.")

    train_ids = manifest.get("train_ids")
    test_ids = manifest.get("test_ids")

    for partition in (train_ids, test_ids):
        if not isinstance(partition, list) or not partition:
            raise ValueError("Invalid or empty split partition.")

        if not all(isinstance(value, str) for value in partition):
            raise ValueError("Invalid customer identifiers in split.")

    train_set = set(train_ids)
    test_set = set(test_ids)

    if len(train_set) != len(train_ids):
        raise ValueError("Duplicate training identifiers detected.")

    if len(test_set) != len(test_ids):
        raise ValueError("Duplicate testing identifiers detected.")

    if train_set.intersection(test_set):
        raise ValueError("Training and testing partitions overlap.")

    expected_ids = set(data[ID_COLUMN])

    if train_set.union(test_set) != expected_ids:
        raise ValueError("Split does not cover the complete dataset.")

    expected_test_rows = ceil(len(data) * TEST_SIZE)

    if len(test_ids) != expected_test_rows:
        raise ValueError("Unexpected holdout partition size.")


def read_split_manifest(data: pd.DataFrame) -> dict[str, Any]:
    """Load and validate the previously saved split assignment."""
    if not SPLIT_MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            "Split manifest not found. Run python -m src.split first."
        )

    manifest = json.loads(
        SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")
    )

    dataset_hash = calculate_file_hash(RAW_DATA_PATH)

    validate_split_manifest(data, manifest, dataset_hash)

    return manifest


def select_partition(
    data: pd.DataFrame,
    customer_ids: list[str],
) -> pd.DataFrame:
    """Select customer records in the stored partition order."""
    return (
        data.set_index(ID_COLUMN, drop=False)
        .loc[customer_ids]
        .reset_index(drop=True)
    )


def load_training_data() -> pd.DataFrame:
    """Load the fixed training partition for EDA and modelling."""
    data = load_dataset()
    validate_schema(data)

    manifest = read_split_manifest(data)

    return select_partition(data, manifest["train_ids"])


def load_holdout_data() -> pd.DataFrame:
    """Load the fixed holdout partition for final evaluation only."""
    data = load_dataset()
    validate_schema(data)

    manifest = read_split_manifest(data)

    return select_partition(data, manifest["test_ids"])


def run_split() -> dict[str, Any]:
    """Create or reuse the verified train/test split."""
    configure_logging()

    data = load_dataset()
    validate_schema(data)

    dataset_hash = calculate_file_hash(RAW_DATA_PATH)

    if SPLIT_MANIFEST_PATH.exists():
        manifest = read_split_manifest(data)

        logger.info("Existing split assignment reused.")
    else:
        manifest = build_split_manifest(data, dataset_hash)

        validate_split_manifest(data, manifest, dataset_hash)

        save_profile(manifest, SPLIT_MANIFEST_PATH)

        logger.info("New stratified split created.")

    training_data = select_partition(
        data,
        manifest["train_ids"],
    )

    logger.info("Total records: %s", len(data))
    logger.info("Training records: %s", len(training_data))
    logger.info("Holdout records: %s", len(manifest["test_ids"]))
    logger.info(
        "Training class distribution: %s",
        training_data[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .to_dict(),
    )

    logger.info("Split integrity verified.")

    return manifest


if __name__ == "__main__":
    run_split()