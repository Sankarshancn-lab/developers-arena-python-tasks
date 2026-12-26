"""Generate release QA evidence from actual automated test results."""

from datetime import UTC, datetime
from xml.etree import ElementTree

from src.config import PROJECT_ROOT, REPORT_DIR
from src.data import save_profile
from src.holdout import HOLDOUT_REPORT_PATH
from src.predict import (
    EXPLANATION_REFERENCE_PATH,
    METADATA_PATH,
    MODEL_PATH,
)
from src.quality import calculate_file_hash

JUNIT_PATH = (
    PROJECT_ROOT
    / ".pytest_cache"
    / "release_junit.xml"
)

QA_REPORT_PATH = REPORT_DIR / "qa_summary.json"


def build_qa_summary() -> dict:
    """Summarize actual test outcomes and artifact fingerprints."""
    root = ElementTree.parse(JUNIT_PATH).getroot()

    suites = (
        [root]
        if root.tag == "testsuite"
        else root.findall("./testsuite")
    )

    counts = {
        name: sum(
            int(suite.get(name, "0"))
            for suite in suites
        )
        for name in (
            "tests",
            "failures",
            "errors",
            "skipped",
        )
    }

    if (
        counts["tests"] < 104
        or counts["failures"]
        or counts["errors"]
        or counts["skipped"]
    ):
        raise RuntimeError(
            f"Release test requirements not satisfied: {counts}"
        )

    screenshots_dir = REPORT_DIR / "screenshots"

    screenshots = sorted(
        path.name
        for path in screenshots_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".webp",
        }
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "test_status": "passed",
        "total_tests": counts["tests"],
        "passed": (
            counts["tests"]
            - counts["failures"]
            - counts["errors"]
            - counts["skipped"]
        ),
        "failures": counts["failures"],
        "errors": counts["errors"],
        "skipped": counts["skipped"],
        "artifact_fingerprints": {
            path.name: calculate_file_hash(path)
            for path in (
                MODEL_PATH,
                METADATA_PATH,
                EXPLANATION_REFERENCE_PATH,
                HOLDOUT_REPORT_PATH,
            )
        },
        "screenshots_present": screenshots,
        "screenshot_count": len(screenshots),
        "verification_scope": "local automated QA",
        "cloud_deployment_verified": False,
        "production_readiness_claimed": False,
        "limitations": [
            "Dataset provenance remains unverified.",
            "Possible synthetic or rule-generated churn labels.",
            "Model-estimated probabilities are uncalibrated.",
            "Local QA does not establish production readiness.",
        ],
    }

    save_profile(report, QA_REPORT_PATH)

    return report


if __name__ == "__main__":
    summary = build_qa_summary()

    print(
        f"[PASS] Release QA: {summary['passed']} tests passed"
    )
    print("[PASS] Artifact fingerprints recorded")
    print("Screenshots present:", summary["screenshot_count"])