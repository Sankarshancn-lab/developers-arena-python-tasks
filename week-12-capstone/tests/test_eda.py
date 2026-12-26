"""Test EDA statistics and generated report artifacts."""

import json

import pandas as pd
import pytest

from src.config import REPORT_DIR
from src.eda import (
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    summarize_groups,
)


def test_group_churn_calculation() -> None:
    """Verify exact group counts and churn rates."""
    data = pd.DataFrame(
        {"Churn": [0, 1, 1, 1]}
    )

    groups = pd.Series(["A", "A", "B", "B"])

    results = summarize_groups(data, groups).set_index("group")

    assert results.loc["A", "customers"] == 2
    assert results.loc["A", "churners"] == 1
    assert results.loc["A", "churn_rate"] == pytest.approx(0.5)

    assert results.loc["B", "customers"] == 2
    assert results.loc["B", "churners"] == 2
    assert results.loc["B", "churn_rate"] == pytest.approx(1.0)


def test_eda_training_scope() -> None:
    """Verify that saved EDA results use training records only."""
    report = json.loads(
        EDA_SUMMARY_PATH.read_text(encoding="utf-8")
    )

    assert report["analysis_scope"] == "training_only"
    assert report["rows"] == 400
    assert report["churn_rate"] == pytest.approx(0.105)
    assert report["chart_count"] == 8


def test_eda_artifacts() -> None:
    """Verify that all chart files and takeaways exist."""
    report = json.loads(
        EDA_SUMMARY_PATH.read_text(encoding="utf-8")
    )

    markdown = EDA_REPORT_PATH.read_text(encoding="utf-8")

    assert len(report["charts"]) == 8

    for chart in report["charts"]:
        path = REPORT_DIR / chart["figure"]

        assert path.is_file()
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert chart["takeaway"]
        assert chart["takeaway"] in markdown
        assert chart["figure"] in markdown