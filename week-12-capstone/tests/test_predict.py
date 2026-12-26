"""Test customer prediction validation and explanation behavior."""

import json
from typing import Any

import pandas as pd
import pytest

from src.predict import (
    EXPLANATION_REFERENCE_PATH,
    assign_risk_band,
    load_explanation_reference,
    load_model_bundle,
    predict_customer,
    rank_customers,
)


@pytest.fixture
def example_customer() -> dict[str, Any]:
    """Provide a synthetic customer for isolated prediction tests."""
    return {
        "Tenure": 6,
        "MonthlyCharges": 150.0,
        "Contract": "Month-to-month",
        "PaymentMethod": "Credit Card",
        "PaperlessBilling": "Yes",
    }


@pytest.fixture(scope="module")
def model_bundle() -> tuple[Any, ...]:
    """Load the verified model and its explanation reference."""
    pipeline, metadata = load_model_bundle()

    reference = load_explanation_reference(metadata)

    return pipeline, metadata, reference


def test_customer_prediction(
    example_customer: dict[str, Any],
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify prediction output and individual explanations."""
    result = predict_customer(
        example_customer,
        *model_bundle,
    )

    assert 0 <= result["churn_probability"] <= 1
    assert result["probability_calibrated"] is False
    assert result["predicted_churn"] in (0, 1)
    assert result["risk_band"] in ("Low", "Medium", "High")
    assert len(result["drivers"]) == 5

    for driver in result["drivers"]:
        assert driver["score_difference"] == pytest.approx(
            result["churn_probability"]
            - driver["reference_score"]
        )


@pytest.mark.parametrize(
    "value",
    [-1, 1.5, True, float("nan")],
)
def test_invalid_tenure(
    example_customer: dict[str, Any],
    model_bundle: tuple[Any, ...],
    value: Any,
) -> None:
    """Reject invalid tenure values."""
    example_customer["Tenure"] = value

    with pytest.raises(ValueError, match="Tenure"):
        predict_customer(
            example_customer,
            *model_bundle,
        )


@pytest.mark.parametrize(
    "change",
    ["missing", "unexpected"],
)
def test_invalid_customer_schema(
    example_customer: dict[str, Any],
    model_bundle: tuple[Any, ...],
    change: str,
) -> None:
    """Reject missing or unexpected prediction attributes."""
    if change == "missing":
        example_customer.pop("Contract")
    else:
        example_customer["UnknownAttribute"] = 1

    with pytest.raises(ValueError, match="customer attributes"):
        predict_customer(
            example_customer,
            *model_bundle,
        )


def test_unknown_category(
    example_customer: dict[str, Any],
    model_bundle: tuple[Any, ...],
) -> None:
    """Flag unseen categories without silently failing inference."""
    example_customer["Contract"] = "Unseen contract"

    result = predict_customer(
        example_customer,
        *model_bundle,
    )

    assert result["input_warnings"]
    assert 0 <= result["churn_probability"] <= 1


def test_risk_bands() -> None:
    """Verify risk-band boundaries."""
    assert assign_risk_band(0.2, 0.6) == "Low"
    assert assign_risk_band(0.4, 0.6) == "Medium"
    assert assign_risk_band(0.6, 0.6) == "High"


def test_customer_ranking(
    example_customer: dict[str, Any],
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify customer ranking without exposing historical labels."""
    data = pd.DataFrame(
        [
            {
                **example_customer,
                "CustomerID": "TEST001",
                "Churn": 1,
            },
            {
                **example_customer,
                "CustomerID": "TEST002",
                "Tenure": 60,
                "Churn": 0,
            },
        ]
    )

    ranked = rank_customers(
        data,
        *model_bundle,
        contact_threshold=0.5,
    )

    assert ranked["risk_rank"].tolist() == [1, 2]

    assert ranked["churn_probability"].is_monotonic_decreasing

    assert "Churn" not in ranked.columns

    assert ranked["contact_priority"].eq(
        ranked["churn_probability"] >= 0.5
    ).all()


def test_explanation_reference_integrity() -> None:
    """Verify the training explanation artifact."""
    report = json.loads(
        EXPLANATION_REFERENCE_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert report["scope"] == "training_only"
    assert report["training_rows"] == 400
    assert len(report["global_importance"]) == 5

    assert {
        item["feature"]
        for item in report["global_importance"]
    } == set(report["features"])