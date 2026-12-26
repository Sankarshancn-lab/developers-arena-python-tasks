"""Test reproducibility and integrity of dataset partitions."""

import pandas as pd
import pytest

from src.config import (
    ID_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.split import (
    build_split_manifest,
    load_training_data,
    validate_split_manifest,
)


@pytest.fixture
def split_sample() -> pd.DataFrame:
    """Create a small imbalanced dataset for split testing."""
    return pd.DataFrame(
        {
            ID_COLUMN: [f"C{i:03d}" for i in range(20)],
            TARGET_COLUMN: [0] * 16 + [1] * 4,
        }
    )


def test_split_reproducibility(split_sample: pd.DataFrame) -> None:
    """Verify that identical inputs produce identical assignments."""
    first = build_split_manifest(split_sample, "sample-hash")
    second = build_split_manifest(split_sample, "sample-hash")

    assert first == second


def test_partition_sizes(split_sample: pd.DataFrame) -> None:
    """Verify the expected proportions of both partitions."""
    manifest = build_split_manifest(split_sample, "sample-hash")

    assert len(manifest["train_ids"]) == 16
    assert len(manifest["test_ids"]) == 4


def test_partition_integrity(split_sample: pd.DataFrame) -> None:
    """Verify complete coverage without overlapping customers."""
    manifest = build_split_manifest(split_sample, "sample-hash")

    train_ids = set(manifest["train_ids"])
    test_ids = set(manifest["test_ids"])

    assert not train_ids.intersection(test_ids)
    assert train_ids.union(test_ids) == set(split_sample[ID_COLUMN])

    validate_split_manifest(split_sample, manifest, "sample-hash")


def test_changed_dataset_fingerprint(
    split_sample: pd.DataFrame,
) -> None:
    """Reject a split associated with a different dataset."""
    manifest = build_split_manifest(split_sample, "sample-hash")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_split_manifest(split_sample, manifest, "changed-hash")


def test_overlapping_partitions(split_sample: pd.DataFrame) -> None:
    """Reject overlap between training and testing identifiers."""
    manifest = build_split_manifest(split_sample, "sample-hash")

    manifest["test_ids"][0] = manifest["train_ids"][0]

    with pytest.raises(ValueError, match="partitions overlap"):
        validate_split_manifest(split_sample, manifest, "sample-hash")


def test_random_state_mismatch(split_sample: pd.DataFrame) -> None:
    """Reject a split created with a different random state."""
    manifest = build_split_manifest(split_sample, "sample-hash")

    manifest["random_state"] = RANDOM_STATE + 1

    with pytest.raises(ValueError, match="Random state mismatch"):
        validate_split_manifest(split_sample, manifest, "sample-hash")


def test_actual_training_partition() -> None:
    """Verify the saved training partition of the actual dataset."""
    training_data = load_training_data()

    assert len(training_data) == 400
    assert training_data[ID_COLUMN].nunique() == 400
    assert training_data[TARGET_COLUMN].nunique() == 2