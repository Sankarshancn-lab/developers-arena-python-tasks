"""Prepare a data-minimal public release without changing frozen evidence."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import nbformat

from scripts.build_documentation import evidence, markdown_table, verify

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"

PUBLIC_NOTEBOOK = ROOT / "capstone_public.ipynb"

SAFE_SHOTS = (
    "01_customer_overview",
    "02_cohort_filters_and_patterns",
    "04_individual_prediction_form",
    "07_holdout_performance",
    "08_precision_recall_and_confusion",
    "09_global_feature_importance",
    "10_retention_roi_scenario",
)

FIGURES = (
    "eda/01_class_distribution.png",
    "eda/02_churn_by_contract.png",
    "eda/03_churn_by_tenure.png",
    "eda/04_churn_by_monthly_charges.png",
    "eda/05_churn_by_payment_method.png",
    "eda/06_churn_by_paperless_billing.png",
    "eda/07_churn_by_senior_status.png",
    "eda/08_numeric_distributions.png",
    "evaluation/holdout_precision_recall.png",
    "evaluation/holdout_confusion_matrix.png",
    "evaluation/feature_importance.png",
)

MARKER = "# CAPSTONE PUBLIC RELEASE"

RULES = (
    "/.venv/",
    "/venv/",
    "/.pytest_cache/",
    "/.ruff_cache/",
    "/.mypy_cache/",
    "__pycache__/",
    "*.py[cod]",
    ".ipynb_checkpoints/",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "/data/raw/",
    "/data/processed/",
    "/models/",
    "/capstone_project.ipynb",
    "/reports/*",
    "!/reports/business_report.pdf",
    "!/reports/project_tracker.md",
    "!/reports/weekly_report.md",
    "!/reports/public_results.json",
    "!/reports/figures/",
    "/reports/figures/*",
    "!/reports/figures/eda/",
    "!/reports/figures/evaluation/",
    "/reports/figures/eda/*",
    "/reports/figures/evaluation/*",
    *(
        "!/reports/figures/" + name
        for name in FIGURES
    ),
    "!/reports/screenshots/",
    "/reports/screenshots/*",
    *(
        "!/reports/screenshots/" + name + ".*"
        for name in SAFE_SHOTS
    ),
)


def git(*args: str) -> str:
    """Run a read-only Git query."""
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    ).strip()


def write(path: Path, content: str) -> None:
    """Write UTF-8 content."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        content.rstrip() + "\n",
        encoding="utf-8",
    )


def safe_images(e: dict) -> list[Path]:
    """Select screenshots without customer-level rankings."""
    return [
        p
        for p in e["images"]
        if p.stem in SAFE_SHOTS
    ]


def prepare() -> None:
    """Prepare public documentation and ignore restricted artifacts."""
    verify()

    e = evidence()

    for name in FIGURES:
        if not (REPORTS / "figures" / name).is_file():
            raise FileNotFoundError(name)

    config = ROOT / ".gitignore"

    previous = (
        config.read_text(encoding="utf-8")
        if config.exists()
        else ""
    )

    if MARKER in previous:
        previous = previous.split(
            MARKER,
            1,
        )[0]

    write(
        config,
        previous.rstrip()
        + "\n\n"
        + MARKER
        + "\n"
        + "\n".join(RULES),
    )

    info = {
        "evaluation_scope": "100-record internal frozen holdout",
        "model": e["meta"]["candidate_id"],
        "features": e["meta"]["features"],
        "threshold": e["meta"]["threshold"],
        "metrics": {
            key: e["metrics"][key]
            for key in (
                "average_precision",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "accuracy",
                "confusion_matrix",
            )
        },
        "top10_capture": e["capture10"],
        "top20_capture": e["capture20"],
        "local_tests_passed": e["tests"],
    }

    write(
        REPORTS / "public_results.json",
        json.dumps(
            info,
            indent=2,
        ),
    )

    # Preserve the complete original executed notebook locally.
    nb = nbformat.v4.new_notebook()

    nb.cells = [
        nbformat.v4.new_markdown_cell(
            "# Customer Churn Risk and Retention Intelligence\n\n"
            "Public aggregate-results notebook. The complete development "
            "notebook and customer-level artifacts are retained locally."
        ),

        nbformat.v4.new_markdown_cell(
            "## Methodology\n\n"
            "500 records; stratified 400/100 split. Training-only EDA, "
            "cross-validation, ablation and threshold optimization. "
            "Frozen random forest evaluated once on the internal holdout.\n\n"
            + markdown_table(e)
        ),

        nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "from IPython.display import Image, display\n\n"
            f"figures = {list(FIGURES)!r}\n"
            "for name in figures:\n"
            "    display(Image(filename=str(Path('reports/figures') / name)))"
        ),

        nbformat.v4.new_markdown_cell(
            "## Limitations\n\nUnverified provenance; possible synthetic "
            "data; uncalibrated scores; no established external performance "
            "or measured financial return."
        ),
    ]

    nbformat.validate(nb)

    nbformat.write(
        nb,
        PUBLIC_NOTEBOOK,
    )

    backup = REPORTS / "private_release/README_local.md"

    if not backup.exists():
        backup.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            ROOT / "README.md",
            backup,
        )

    original = backup.read_text(
        encoding="utf-8"
    )

    paths = {
        p.relative_to(ROOT).as_posix()
        for p in safe_images(e)
    }

    lines = [
        line
        for line in original.splitlines()
        if not (
            "reports/screenshots/" in line
            and line.startswith("![")
            and not any(path in line for path in paths)
        )
    ]

    public = "\n".join(lines).replace(
        "capstone_project.ipynb",
        "capstone_public.ipynb",
    ).replace(
        "reports/qa_summary.json",
        "reports/public_results.json",
    ).replace(
        "[Final notebook]",
        "[Public aggregate notebook]",
    )

    write(
        ROOT / "README.md",
        public + """

## Public release and reproducibility

Customer-level data, partition identifiers, processed artifacts,
serialized models, customer-ranking screenshots and the full local
executed notebook are withheld because redistribution rights are
unverified. The original files are retained locally.

The published notebook contains aggregate results and visualizations.

The full application and artifact-dependent tests require the authorized
dataset and corresponding local artifacts. Reported test results are
from the complete local project, not a fresh public clone.
""",
    )

    print(
        "[PASS] Public release prepared; original private artifacts retained."
    )


def stage() -> None:
    """Stage only explicitly approved public files."""
    if git(
        "diff",
        "--cached",
        "--name-only",
        "--no-relative",
    ):
        raise ValueError(
            "Existing staged files; review them before proceeding."
        )

    e = evidence()

    nb = nbformat.read(
        PUBLIC_NOTEBOOK,
        as_version=4,
    )

    code = [
        c
        for c in nb.cells
        if c.cell_type == "code"
    ]

    if not code or any(
        c.execution_count is None
        for c in code
    ):
        raise ValueError(
            "Execute capstone_public.ipynb first."
        )

    count = sum(
        "image/png" in o.get("data", {})
        for c in code
        for o in c.outputs
    )

    if count != len(FIGURES):
        raise ValueError(
            f"Expected 11 aggregate figures: {count}"
        )

    files = [
        ".gitignore",
        "README.md",
        "pyproject.toml",
        "capstone_public.ipynb",
        "data/data_dictionary.md",
        "docs/technical_documentation.md",
        "reports/business_report.pdf",
        "presentation/capstone_presentation.pptx",
        "reports/project_tracker.md",
        "reports/weekly_report.md",
        "reports/public_results.json",
    ]

    for optional in (
        "requirements.txt",
        "deployment/requirements.txt",
        ".streamlit/config.toml",
    ):
        if (ROOT / optional).is_file():
            files.append(optional)

    for folder in (
        "src",
        "tests",
        "scripts",
        "deployment",
    ):
        files.extend(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / folder).rglob("*.py")
            if "__pycache__" not in p.parts
            and not p.name.startswith(".")
        )

    files.extend(
        "reports/figures/" + name
        for name in FIGURES
    )

    files.extend(
        p.relative_to(ROOT).as_posix()
        for p in safe_images(e)
    )

    for name in files:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)

    subprocess.run(
        ["git", "add", "--", *files],
        cwd=ROOT,
        check=True,
    )

    repo = Path(
        git(
            "rev-parse",
            "--show-toplevel",
        )
    )

    allowed = {
        (ROOT / name).relative_to(repo).as_posix()
        for name in files
    }

    staged = set(
        git(
            "diff",
            "--cached",
            "--name-only",
            "--no-relative",
        ).splitlines()
    )

    if not staged or not staged.issubset(allowed):
        raise ValueError(
            "Unexpected staged paths; do not commit."
        )

    print(
        "[PASS] Staged allowlisted public files:",
        len(staged),
    )


def main() -> None:
    """Prepare files or stage the verified public package."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        action="store_true",
    )

    args = parser.parse_args()

    if args.stage:
        stage()

    else:
        prepare()


if __name__ == "__main__":
    main()