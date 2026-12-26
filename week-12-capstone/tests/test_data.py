"""Unit and regression tests for customer churn data validation."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import (
    EXPECTED_COLUMNS,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
)
from src.data import (
    load_dataset,
    profile_dataset,
    save_profile,
    validate_schema,
)
from src.quality import (
    calculate_file_hash,
    inspect_feature_duplicates,
    inspect_total_charges,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small valid dataset for isolated unit tests."""
    return pd.DataFrame(
        {
            "CustomerID": ["C001", "C002", "C003", "C004"],
            "Tenure": [1, 2, 3, 4],
            "MonthlyCharges": [60, 100, 75, 80],
            "TotalCharges": [60, 240, 225, 350],
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
            ],
            "PaymentMethod": [
                "Credit Card",
                "Bank Transfer",
                "Electronic Check",
                "Credit Card",
            ],
            "PaperlessBilling": ["Yes", "No", "Yes", "No"],
            "SeniorCitizen": [0, 1, 0, 1],
            "Churn": [0, 1, 0, 1],
        }
    )


def test_valid_schema(sample_data: pd.DataFrame) -> None:
    """Accept a valid customer churn dataset."""
    validate_schema(sample_data)


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_supported_string_types(
    sample_data: pd.DataFrame,
    dtype: str,
) -> None:
    """Accept supported Pandas text representations."""
    sample_data["Contract"] = sample_data["Contract"].astype(dtype)

    validate_schema(sample_data)


def test_empty_dataset(sample_data: pd.DataFrame) -> None:
    """Reject an empty dataset."""
    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_schema(sample_data.iloc[:0])


def test_missing_required_column(sample_data: pd.DataFrame) -> None:
    """Reject a dataset missing a required attribute."""
    invalid_data = sample_data.drop(columns=["Tenure"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(invalid_data)


def test_unexpected_column(sample_data: pd.DataFrame) -> None:
    """Reject unexpected attributes."""
    sample_data["UnknownColumn"] = 1

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_schema(sample_data)


def test_duplicate_columns(sample_data: pd.DataFrame) -> None:
    """Reject duplicate column names."""
    invalid_data = sample_data.rename(
        columns={"MonthlyCharges": "Tenure"}
    )

    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_schema(invalid_data)


def test_duplicate_customer_ids(sample_data: pd.DataFrame) -> None:
    """Reject repeated customer identifiers."""
    sample_data.loc[1, "CustomerID"] = "C001"

    with pytest.raises(ValueError, match="Duplicate CustomerIDs"):
        validate_schema(sample_data)


@pytest.mark.parametrize("column", ["Churn", "Contract"])
def test_missing_values(
    sample_data: pd.DataFrame,
    column: str,
) -> None:
    """Reject missing numerical or categorical values."""
    sample_data[column] = sample_data[column].astype(object)
    sample_data.loc[0, column] = None

    with pytest.raises(ValueError, match="Missing values detected"):
        validate_schema(sample_data)


def test_invalid_numeric_dtype(sample_data: pd.DataFrame) -> None:
    """Reject a numerical attribute containing text."""
    sample_data["Tenure"] = ["a", "b", "c", "d"]

    with pytest.raises(TypeError, match="Tenure must contain numeric"):
        validate_schema(sample_data)


def test_non_finite_numeric_values(sample_data: pd.DataFrame) -> None:
    """Reject infinite numerical values."""
    sample_data["MonthlyCharges"] = sample_data[
        "MonthlyCharges"
    ].astype(float)

    sample_data.loc[0, "MonthlyCharges"] = float("inf")

    with pytest.raises(ValueError, match="non-finite values"):
        validate_schema(sample_data)


@pytest.mark.parametrize("value", [" ", 123])
def test_invalid_categorical_values(
    sample_data: pd.DataFrame,
    value: str | int,
) -> None:
    """Reject blank or non-string categorical values."""
    sample_data["Contract"] = [value] * len(sample_data)

    with pytest.raises(
        TypeError,
        match="Contract must contain non-empty string values",
    ):
        validate_schema(sample_data)


def test_invalid_churn_label(sample_data: pd.DataFrame) -> None:
    """Reject a target value outside the binary domain."""
    sample_data.loc[0, "Churn"] = 2

    with pytest.raises(ValueError, match="Churn must contain binary"):
        validate_schema(sample_data)


def test_invalid_senior_citizen_label(
    sample_data: pd.DataFrame,
) -> None:
    """Reject an invalid senior citizen indicator."""
    sample_data.loc[0, "SeniorCitizen"] = 2

    with pytest.raises(
        ValueError,
        match="SeniorCitizen must contain binary",
    ):
        validate_schema(sample_data)


def test_single_target_class(sample_data: pd.DataFrame) -> None:
    """Reject a dataset containing only one target class."""
    sample_data["Churn"] = 0

    with pytest.raises(ValueError, match="both churn classes"):
        validate_schema(sample_data)


def test_missing_dataset_file(tmp_path: Path) -> None:
    """Reject a missing dataset file."""
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(missing_path)


def test_load_csv_file(
    sample_data: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Load and validate a temporary CSV dataset."""
    path = tmp_path / "sample.csv"

    sample_data.to_csv(path, index=False)

    loaded_data = load_dataset(path)

    validate_schema(loaded_data)

    assert len(loaded_data) == len(sample_data)
    assert tuple(loaded_data.columns) == tuple(EXPECTED_COLUMNS)


def test_dataset_profile(sample_data: pd.DataFrame) -> None:
    """Verify that profiling calculates expected summary statistics."""
    profile = profile_dataset(sample_data)

    assert profile["rows"] == 4
    assert profile["columns"] == 9
    assert profile["total_missing_values"] == 0
    assert profile["duplicate_rows"] == 0
    assert profile["duplicate_customer_ids"] == 0
    assert profile["churn_distribution"] == {"0": 2, "1": 2}
    assert profile["churn_rate"] == pytest.approx(0.5)


def test_save_profile(
    sample_data: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Verify that generated profiles can be saved and loaded."""
    profile = profile_dataset(sample_data)

    output_path = tmp_path / "reports" / "profile.json"

    save_profile(profile, output_path)

    assert output_path.is_file()

    saved_profile = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved_profile == profile


def test_total_charges_investigation(
    sample_data: pd.DataFrame,
) -> None:
    """Verify the arithmetic charge comparison."""
    profile = profile_dataset(sample_data)

    result = inspect_total_charges(
        sample_data,
        profile["total_charges_product_correlation"],
    )

    assert result["exact_matches"] == 2
    assert result["mismatches"] == 2
    assert result["mismatch_percentage"] == pytest.approx(50.0)
    assert result["mean_absolute_difference"] == pytest.approx(17.5)
    assert result["median_absolute_difference"] == pytest.approx(15.0)
    assert result["maximum_absolute_difference"] == pytest.approx(40.0)


def test_repeated_feature_patterns(
    sample_data: pd.DataFrame,
) -> None:
    """Detect repeated features independently of IDs and target labels."""
    repeated_customer = sample_data.iloc[[0]].assign(
        CustomerID="C005",
        Churn=1,
    )

    data = pd.concat(
        [sample_data, repeated_customer],
        ignore_index=True,
    )

    result = inspect_feature_duplicates(data)

    assert result["unique_feature_patterns"] == 4
    assert result["rows_in_repeated_patterns"] == 2
    assert result["repeated_feature_patterns"] == 1


def test_actual_dataset_regression() -> None:
    """Protect verified properties of the supplied dataset."""
    data = load_dataset()

    validate_schema(data)

    assert data.shape == (500, 9)
    assert data.isna().sum().sum() == 0
    assert data.duplicated().sum() == 0
    assert data["CustomerID"].nunique() == 500
    assert data["Churn"].value_counts().to_dict() == {
        0: 447,
        1: 53,
    }


def test_quality_report_integrity() -> None:
    """Verify the audit report against the original dataset."""
    report_path = PROCESSED_DATA_DIR / "data_quality.json"

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    expected_hash = calculate_file_hash(RAW_DATA_PATH)

    assert report["sha256"] == expected_hash
    assert report["rows"] == 500
    assert report["churn_rate"] == pytest.approx(0.106)
    assert report["total_charges_analysis"]["mismatches"] == 500

    assert report["total_charges_analysis"]["correlation"] == (
        pytest.approx(-0.03668145154034032)
    )