"""Smoke tests for the interactive Streamlit dashboard."""

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT

APP_PATH = PROJECT_ROOT / "deployment" / "app.py"


def start_dashboard() -> AppTest:
    """Execute the dashboard using Streamlit's testing framework."""
    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=45,
    ).run()


def test_overview_page() -> None:
    """Verify the initial customer overview."""
    app = start_dashboard()

    assert not app.exception

    assert any(
        metric.label == "Customers"
        for metric in app.metric
    )


def test_customer_risk_page() -> None:
    """Verify navigation to the customer ranking page."""
    app = start_dashboard()

    app.sidebar.radio[0].set_value(
        "Customer Risk"
    ).run()

    assert not app.exception

    assert any(
        metric.label == "Customers ranked"
        for metric in app.metric
    )


def test_empty_cohort_filters() -> None:
    """Verify that empty filter selections are handled safely."""
    app = start_dashboard()

    app.sidebar.multiselect[0].set_value([]).run()

    assert not app.exception

    assert any(
        "No customers match" in message.value
        for message in app.info
    )


def test_individual_prediction() -> None:
    """Verify execution of the individual prediction form."""
    app = start_dashboard()

    app.sidebar.radio[0].set_value("Predict").run()

    assert not app.exception

    button = next(
        item
        for item in app.button
        if item.label == "Analyze customer"
    )

    button.click().run()

    assert not app.exception

    assert any(
        metric.label == "Estimated churn score"
        for metric in app.metric
    )


def test_model_and_roi_page() -> None:
    """Verify final evaluation and ROI calculator rendering."""
    app = start_dashboard()

    app.sidebar.radio[0].set_value(
        "Model & ROI"
    ).run()

    assert not app.exception

    labels = [
        metric.label
        for metric in app.metric
    ]

    assert "Average Precision" in labels
    assert "Illustrative ROI" in labels