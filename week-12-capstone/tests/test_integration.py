"""End-to-end integration tests for the churn intelligence platform."""

import json
from importlib.metadata import version
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from deployment.app import calculate_roi
from src.config import (
    PROJECT_ROOT,
    RAW_DATA_PATH,
)
from src.holdout import HOLDOUT_REPORT_PATH
from src.predict import (
    MODEL_PATH,
    load_explanation_reference,
    load_model_bundle,
    predict_customer,
    rank_customers,
)
from src.quality import calculate_file_hash
from src.split import (
    SPLIT_MANIFEST_PATH,
    load_training_data,
)
from src.tune import TUNING_REPORT_PATH
from tests.test_api import api_url as api_url
from tests.test_api import request_json

APP_PATH = PROJECT_ROOT / "deployment" / "app.py"

DEMONSTRATION_CUSTOMER = {
    "Tenure": 6,
    "MonthlyCharges": 150.0,
    "Contract": "Month-to-month",
    "PaymentMethod": "Credit Card",
    "PaperlessBilling": "Yes",
}


@pytest.fixture(scope="module")
def model_bundle() -> tuple[Any, ...]:
    """Load the verified model and explanation artifacts."""
    pipeline, metadata = load_model_bundle()

    reference = load_explanation_reference(metadata)

    return pipeline, metadata, reference


def start_dashboard() -> AppTest:
    """Start an isolated dashboard test session."""
    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=45,
    ).run()


def metric_value(
    app: AppTest,
    label: str,
) -> str:
    """Extract a dashboard metric by its displayed label."""
    return next(
        str(metric.value)
        for metric in app.metric
        if metric.label == label
    )


def test_api_prediction_parity(
    api_url: str,
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify that API predictions match the shared service."""
    expected = predict_customer(
        DEMONSTRATION_CUSTOMER,
        *model_bundle,
    )

    status, actual = request_json(
        f"{api_url}/predict",
        DEMONSTRATION_CUSTOMER,
    )

    assert status == 200

    assert actual["churn_probability"] == pytest.approx(
        expected["churn_probability"]
    )

    assert actual["risk_band"] == expected["risk_band"]

    assert actual["predicted_churn"] == (
        expected["predicted_churn"]
    )

    assert actual["classification_threshold"] == (
        expected["classification_threshold"]
    )

    for actual_driver, expected_driver in zip(
        actual["drivers"],
        expected["drivers"],
        strict=True,
    ):
        assert actual_driver["feature"] == (
            expected_driver["feature"]
        )

        assert actual_driver["score_difference"] == (
            pytest.approx(
                expected_driver["score_difference"]
            )
        )


def test_api_batch_ranking_parity(
    api_url: str,
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify API and shared-service customer rankings agree."""
    customers = [
        {
            **DEMONSTRATION_CUSTOMER,
            "CustomerID": "QA001",
        },
        {
            **DEMONSTRATION_CUSTOMER,
            "CustomerID": "QA002",
            "Tenure": 60,
        },
    ]

    expected = rank_customers(
        pd.DataFrame(customers),
        *model_bundle,
        contact_threshold=0.5,
    )

    status, response = request_json(
        f"{api_url}/rank",
        {
            "customers": customers,
            "contact_threshold": 0.5,
        },
    )

    assert status == 200

    actual = pd.DataFrame(
        response["customers"]
    )

    assert actual["CustomerID"].tolist() == (
        expected["CustomerID"].tolist()
    )

    assert actual["risk_rank"].tolist() == (
        expected["risk_rank"].tolist()
    )

    assert actual["churn_probability"].tolist() == (
        pytest.approx(
            expected["churn_probability"].tolist()
        )
    )

    assert actual["contact_priority"].tolist() == (
        expected["contact_priority"].tolist()
    )


def test_dashboard_filtered_kpi_parity() -> None:
    """Verify dashboard KPIs against the same filtered records."""
    data = load_training_data()

    filtered = data.loc[
        data["Contract"].eq("Month-to-month")
    ]

    app = start_dashboard()

    app.sidebar.multiselect[0].set_value(
        ["Month-to-month"]
    ).run()

    assert not app.exception

    assert metric_value(app, "Customers") == (
        f"{len(filtered):,}"
    )

    assert metric_value(app, "Observed churners") == (
        f"{int(filtered['Churn'].sum()):,}"
    )

    assert metric_value(app, "Observed churn rate") == (
        f"{filtered['Churn'].mean():.1%}"
    )


def test_dashboard_prediction_parity(
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify that the prediction form matches the shared service."""
    expected = predict_customer(
        DEMONSTRATION_CUSTOMER,
        *model_bundle,
    )

    app = start_dashboard()

    app.sidebar.radio[0].set_value("Predict").run()

    numeric_values = {
        "Tenure": DEMONSTRATION_CUSTOMER["Tenure"],
        "Monthly charges": DEMONSTRATION_CUSTOMER[
            "MonthlyCharges"
        ],
    }

    categorical_values = {
        "Contract": DEMONSTRATION_CUSTOMER["Contract"],
        "Payment method": DEMONSTRATION_CUSTOMER[
            "PaymentMethod"
        ],
        "Paperless billing": DEMONSTRATION_CUSTOMER[
            "PaperlessBilling"
        ],
    }

    for widget in app.number_input:
        if widget.label in numeric_values:
            widget.set_value(
                numeric_values[widget.label]
            )

    for widget in app.selectbox:
        if widget.label in categorical_values:
            widget.set_value(
                categorical_values[widget.label]
            )

    button = next(
        item
        for item in app.button
        if item.label == "Analyze customer"
    )

    button.click().run()

    assert not app.exception

    expected_score = expected["churn_probability"]

    assert metric_value(app, "Estimated churn score") == (
        f"{expected_score:.1%}"
    )

    assert metric_value(app, "Risk band") == (
        expected["risk_band"]
    )

    classification = (
        "Churn"
        if expected["predicted_churn"]
        else "Retained"
    )

    assert metric_value(app, "Model classification") == (
        classification
    )


def test_frozen_holdout_dashboard_metrics() -> None:
    """Verify that cohort filters never change final model metrics."""
    before_hash = calculate_file_hash(
        HOLDOUT_REPORT_PATH
    )

    report = json.loads(
        HOLDOUT_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    expected_ap = report["metrics"][
        "average_precision"
    ]

    app = start_dashboard()

    app.sidebar.radio[0].set_value(
        "Model & ROI"
    ).run()

    assert not app.exception

    assert metric_value(app, "Average Precision") == (
        f"{expected_ap:.4f}"
    )

    app.sidebar.multiselect[0].set_value(
        ["Month-to-month"]
    ).run()

    assert not app.exception

    assert metric_value(app, "Average Precision") == (
        f"{expected_ap:.4f}"
    )

    assert calculate_file_hash(
        HOLDOUT_REPORT_PATH
    ) == before_hash


def test_roi_calculation() -> None:
    """Verify the illustrative ROI formula and zero-cost handling."""
    result = calculate_roi(
        customers=40,
        contact_cost=10.0,
        customer_value=200.0,
        churn_share=0.30,
        save_rate=0.20,
    )

    assert result["expected_saves"] == pytest.approx(2.4)
    assert result["campaign_cost"] == pytest.approx(400.0)
    assert result["retained_value"] == pytest.approx(480.0)
    assert result["net_value"] == pytest.approx(80.0)
    assert result["roi"] == pytest.approx(0.20)

    zero_cost = calculate_roi(
        customers=40,
        contact_cost=0.0,
        customer_value=200.0,
        churn_share=0.30,
        save_rate=0.20,
    )

    assert zero_cost["roi"] is None


def test_release_artifact_integrity(
    model_bundle: tuple[Any, ...],
) -> None:
    """Verify linked model, data, explanation and evaluation artifacts."""
    _, metadata, reference = model_bundle

    report = json.loads(
        HOLDOUT_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    expected_sources = {
        "dataset_sha256": calculate_file_hash(
            RAW_DATA_PATH
        ),
        "split_manifest_sha256": calculate_file_hash(
            SPLIT_MANIFEST_PATH
        ),
        "tuning_report_sha256": calculate_file_hash(
            TUNING_REPORT_PATH
        ),
    }

    assert metadata["source_fingerprints"] == (
        expected_sources
    )

    assert report["source_fingerprints"] == (
        expected_sources
    )

    model_hash = calculate_file_hash(MODEL_PATH)

    assert metadata["model_sha256"] == model_hash
    assert report["model_sha256"] == model_hash
    assert reference["model_sha256"] == model_hash

    assert report["fixed_threshold"] == (
        metadata["threshold"]
    )

    assert report["holdout_evaluated"] is True


def test_deployment_requirements() -> None:
    """Verify installed versions against deployment requirements."""
    requirements_path = (
        PROJECT_ROOT
        / "deployment"
        / "requirements.txt"
    )

    requirements = requirements_path.read_text(
        encoding="utf-8"
    )

    for line in requirements.splitlines():
        package = line.strip()

        if not package or package.startswith("#"):
            continue

        name, expected_version = package.split(
            "==",
            maxsplit=1,
        )

        assert version(name) == expected_version