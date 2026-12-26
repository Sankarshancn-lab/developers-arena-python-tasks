"""Integration tests for the locally deployed FastAPI service."""

import json
import socket
import subprocess
import sys
from collections.abc import Iterator
from tempfile import TemporaryFile
from time import monotonic, sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from src.config import PROJECT_ROOT


@pytest.fixture(scope="module")
def api_url() -> Iterator[str]:
    """Start and stop a temporary local API server."""
    with socket.socket() as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        port = server_socket.getsockname()[1]

    url = f"http://127.0.0.1:{port}"

    command = [
        sys.executable,
        "-B",
        "-m",
        "uvicorn",
        "deployment.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]

    with TemporaryFile() as logs:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=logs,
            stderr=subprocess.STDOUT,
        )

        try:
            deadline = monotonic() + 30
            ready = False

            while monotonic() < deadline:
                if process.poll() is not None:
                    break

                try:
                    with urlopen(
                        f"{url}/health",
                        timeout=1,
                    ) as response:
                        ready = response.status == 200

                    if ready:
                        break

                except (URLError, TimeoutError):
                    sleep(0.2)

            if not ready:
                logs.seek(0)

                raise RuntimeError(
                    "API startup failed:\n"
                    + logs.read().decode(errors="replace")
                )

            yield url

        finally:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=5)

                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@pytest.fixture
def customer() -> dict[str, Any]:
    """Provide a synthetic customer for API integration tests."""
    return {
        "Tenure": 6,
        "MonthlyCharges": 150.0,
        "Contract": "Month-to-month",
        "PaymentMethod": "Credit Card",
        "PaperlessBilling": "Yes",
    }


def request_json(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute an HTTP request and decode its JSON response."""
    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None
        else None
    )

    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )

    try:
        with urlopen(request, timeout=10) as response:
            return (
                response.status,
                json.loads(response.read()),
            )

    except HTTPError as error:
        with error:
            return (
                error.code,
                json.loads(error.read()),
            )


def test_health(api_url: str) -> None:
    """Verify that the model service starts successfully."""
    status, body = request_json(
        f"{api_url}/health"
    )

    assert status == 200
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_model_info(api_url: str) -> None:
    """Verify the published model configuration."""
    status, body = request_json(
        f"{api_url}/model-info"
    )

    assert status == 200
    assert len(body["features"]) == 5
    assert body["training_rows"] == 400
    assert body["probabilities_calibrated"] is False


def test_predict(
    api_url: str,
    customer: dict[str, Any],
) -> None:
    """Verify individual customer prediction responses."""
    status, body = request_json(
        f"{api_url}/predict",
        customer,
    )

    assert status == 200
    assert 0 <= body["churn_probability"] <= 1
    assert body["predicted_churn"] in (0, 1)
    assert body["risk_band"] in ("Low", "Medium", "High")
    assert len(body["drivers"]) == 5


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("Tenure", -1),
        ("UnexpectedAttribute", 123),
    ],
)
def test_invalid_prediction_requests(
    api_url: str,
    customer: dict[str, Any],
    attribute: str,
    value: Any,
) -> None:
    """Reject invalid request values and unexpected attributes."""
    customer[attribute] = value

    status, _ = request_json(
        f"{api_url}/predict",
        customer,
    )

    assert status == 422


def test_unknown_category(
    api_url: str,
    customer: dict[str, Any],
) -> None:
    """Return a warning for a previously unseen category."""
    customer["Contract"] = "Unseen contract"

    status, body = request_json(
        f"{api_url}/predict",
        customer,
    )

    assert status == 200
    assert body["input_warnings"]


def test_batch_ranking(
    api_url: str,
    customer: dict[str, Any],
) -> None:
    """Verify batch scoring and customer prioritization."""
    payload = {
        "customers": [
            {
                **customer,
                "CustomerID": "TEST001",
            },
            {
                **customer,
                "CustomerID": "TEST002",
                "Tenure": 60,
            },
        ],
        "contact_threshold": 0.5,
    }

    status, body = request_json(
        f"{api_url}/rank",
        payload,
    )

    assert status == 200
    assert body["customer_count"] == 2

    ranked = body["customers"]

    assert ranked[0]["risk_rank"] == 1

    assert (
        ranked[0]["churn_probability"]
        >= ranked[1]["churn_probability"]
    )


def test_duplicate_batch_ids(
    api_url: str,
    customer: dict[str, Any],
) -> None:
    """Reject repeated identifiers in ranking requests."""
    payload = {
        "customers": [
            {
                **customer,
                "CustomerID": "DUP001",
            },
            {
                **customer,
                "CustomerID": "DUP001",
            },
        ]
    }

    status, _ = request_json(
        f"{api_url}/rank",
        payload,
    )

    assert status == 422