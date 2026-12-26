"""Generate and verify capstone documentation without retraining."""

import argparse
import hashlib
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from html import escape
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import nbformat
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed"
REPORTS = ROOT / "reports"
SHOTS = REPORTS / "screenshots"
DOCS = ROOT / "docs"
DECK = ROOT / "presentation/capstone_presentation.pptx"
PDF = REPORTS / "business_report.pdf"
NB = ROOT / "capstone_project.ipynb"

TITLE = "Customer Churn Risk and Retention Intelligence"
TAG = "phase6_final_results"

LIMIT = (
    "Dataset provenance and prediction horizon are unverified. "
    "The data may be synthetic or rule-generated. Scores are uncalibrated. "
    "Internal holdout results do not establish real-world performance."
)

FIGURES = {
    "tenure": REPORTS / "figures/eda/03_churn_by_tenure.png",
    "pr": REPORTS / "figures/evaluation/holdout_precision_recall.png",
    "matrix": REPORTS / "figures/evaluation/holdout_confusion_matrix.png",
    "importance": REPORTS / "figures/evaluation/feature_importance.png",
}

PROTECTED = (
    ROOT / "data/raw/customer_churn.csv",
    DATA / "split_manifest.json",
    DATA / "holdout_results.json",
    ROOT / "models/churn_pipeline.joblib",
    ROOT / "models/metadata.json",
    ROOT / "models/explanation_reference.json",
)

# New timestamps take precedence over older captures.
SCREENSHOTS = (
    ("01_customer_overview", ("035943", "032726"), True, False),
    ("02_cohort_filters_and_patterns", ("035948", "032735"), True, False),
    ("03_customer_risk_ranking", ("035955", "032742"), True, False),
    ("04_individual_prediction_form", ("040000", "032829"), True, False),
    ("07_holdout_performance", ("040005", "032858"), True, False),
    ("08_precision_recall_and_confusion", ("040010", "032903"), True, False),
    ("09_global_feature_importance", ("040014", "032910"), True, False),
    ("10_retention_roi_scenario", ("032916",), False, False),
    ("05_explanation_before_fix", ("032837",), False, True),
    ("06_reference_table_before_fix", ("032842",), False, True),
)

FORMATS = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
}

EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def read_json(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        value.strip() + "\n",
        encoding="utf-8",
    )


def digest(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def fingerprints() -> dict:
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in PROTECTED
    }


def image_info(path: Path) -> tuple[str, int, int]:
    with PILImage.open(path) as img:
        extension = FORMATS.get(img.format or "")
        w, h = img.size
        img.verify()

    if extension is None:
        raise ValueError(
            f"Unsupported image: {path}"
        )

    return extension, w, h


def find_images(explicit: Path | None) -> list[Path]:
    home = Path.home()

    folders = [
        SHOTS,
        home / "Pictures",
        home / "Downloads",
        home / "Desktop",
        home / "OneDrive/Pictures",
        home / "OneDrive/Desktop",
    ]

    for key in ("OneDrive", "OneDriveConsumer"):
        if value := os.environ.get(key):
            folders.extend([
                Path(value) / "Pictures",
                Path(value) / "Desktop",
            ])

    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(explicit)

        folders = [explicit]

    found = set()

    for folder in folders:
        if not folder.is_dir():
            continue

        files = (
            folder.rglob("*") if explicit is not None else
            list(folder.iterdir())
            + list((folder / "Screenshots").glob("*"))
        )

        found.update(
            p.resolve()
            for p in files
            if p.is_file()
            and p.suffix.lower() in EXTS
        )

    return sorted(found)


def find_source(
    candidates: list[Path],
    stamps: tuple,
) -> Path | None:
    for stamp in stamps:
        pattern = re.compile(
            rf"Screenshot 2026-12-27 {stamp}(?:\s*\(\d+\))?",
            re.IGNORECASE,
        )

        matches = [
            p
            for p in candidates
            if pattern.fullmatch(p.stem)
        ]

        originals = [
            p
            for p in matches
            if p.stem.lower()
            == f"screenshot 2026-12-27 {stamp}"
        ]

        matches = originals or matches

        if not matches:
            continue

        if len({digest(p) for p in matches}) > 1:
            raise ValueError(
                f"Ambiguous screenshot {stamp}; specify its folder."
            )

        return matches[0]

    return None


def archive(explicit: Path | None = None) -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)

    history = SHOTS / "historical"
    history.mkdir(exist_ok=True)

    candidates = find_images(explicit)

    records = []
    missing = []

    for name, stamps, required, historical in SCREENSHOTS:
        folder = history if historical else SHOTS

        existing = [
            p
            for p in folder.glob(f"{name}.*")
            if p.suffix.lower() in EXTS
        ]

        if len(existing) > 1:
            raise ValueError(
                f"Multiple archived versions of {name}"
            )

        if existing:
            target = existing[0]

        else:
            source = find_source(
                candidates,
                stamps,
            )

            if source is None:
                if required:
                    missing.append(name)
                else:
                    print(
                        "[OPTIONAL NOT FOUND]",
                        name,
                    )

                continue

            ext, _, _ = image_info(source)

            target = folder / f"{name}{ext}"

            shutil.copy2(source, target)

            if digest(source) != digest(target):
                raise RuntimeError(
                    f"Copy integrity failure: {target.name}"
                )

        _, w, h = image_info(target)

        records.append({
            "path": target.relative_to(ROOT).as_posix(),
            "sha256": digest(target),
            "width": w,
            "height": h,
            "historical": historical,
        })

        print("[PASS]", target.name)

    for p in sorted(
        SHOTS.glob("05_prediction_explanation_updated.*")
    ):
        if p.suffix.lower() in EXTS:
            _, w, h = image_info(p)

            records.append({
                "path": p.relative_to(ROOT).as_posix(),
                "sha256": digest(p),
                "width": w,
                "height": h,
                "historical": False,
            })

    write(
        REPORTS / "screenshot_manifest.json",
        json.dumps(
            {
                "images": records,
                "missing_required": missing,
            },
            indent=2,
        ),
    )

    if missing:
        raise FileNotFoundError(
            "Missing required screenshots: "
            + ", ".join(missing)
        )

    print(
        "[PASS] Required screenshots archived."
    )


def release_images() -> list[Path]:
    manifest = read_json(
        REPORTS / "screenshot_manifest.json"
    )

    if manifest["missing_required"]:
        raise ValueError(
            "Missing required screenshots."
        )

    for row in manifest["images"]:
        path = ROOT / row["path"]

        if digest(path) != row["sha256"]:
            raise ValueError(
                f"Screenshot changed: {path.name}"
            )

        image_info(path)

    return [
        ROOT / row["path"]
        for row in manifest["images"]
        if not row["historical"]
    ]


def test_count() -> int:
    root = ET.parse(
        ROOT / ".pytest_cache/release_junit.xml"
    ).getroot()

    suites = (
        [root]
        if root.tag == "testsuite"
        else root.findall("testsuite")
    )

    values = {
        k: sum(
            int(s.get(k, "0"))
            for s in suites
        )
        for k in (
            "tests",
            "failures",
            "errors",
            "skipped",
        )
    }

    if values["tests"] < 104 or any(
        values[k]
        for k in (
            "failures",
            "errors",
            "skipped",
        )
    ):
        raise ValueError(
            f"Test gate failed: {values}"
        )

    return values["tests"]


def evidence() -> dict:
    meta = read_json(
        ROOT / "models/metadata.json"
    )

    report = read_json(
        DATA / "holdout_results.json"
    )

    sha = digest(
        ROOT / "models/churn_pipeline.joblib"
    )

    if (
        meta["model_sha256"] != sha
        or report["model_sha256"] != sha
        or report["status"] != "completed"
        or report["fixed_threshold"] != meta["threshold"]
    ):
        raise ValueError(
            "Frozen model and evaluation do not match."
        )

    m = report["metrics"]

    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]

    capture = m["churn_capture"]

    for figure in FIGURES.values():
        if not figure.is_file():
            raise FileNotFoundError(figure)

    return {
        "meta": meta,
        "metrics": m,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "rows": tn + fp + fn + tp,
        "capture10": capture["top_10_percent"]["capture_rate"],
        "capture20": capture["top_20_percent"]["capture_rate"],
        "tests": test_count(),
        "images": release_images(),
    }


def metric_rows(e: dict) -> list[tuple[str, str]]:
    m = e["metrics"]

    return [
        ("Average Precision", f"{m['average_precision']:.4f}"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}"),
        ("Precision", f"{m['precision']:.4f}"),
        ("Recall", f"{m['recall']:.4f}"),
        ("F1-score", f"{m['f1']:.4f}"),
        ("Accuracy", f"{m['accuracy']:.1%}"),
        ("Top 10% capture", f"{e['capture10']:.1%}"),
        ("Top 20% capture", f"{e['capture20']:.1%}"),
    ]


def markdown_table(e: dict) -> str:
    return "\n".join([
        "| Metric | Final holdout |",
        "|---|---:|",
        *(
            f"| {k} | {v} |"
            for k, v in metric_rows(e)
        ),
    ])


def markdown(e: dict) -> None:
    m = e["meta"]
    table = markdown_table(e)

    links = "\n".join(
        f"![{p.stem}]({p.relative_to(ROOT).as_posix()})"
        for p in e["images"]
    )

    setup = (
        "    python -m pip install -r requirements.txt\n"
        if (ROOT / "requirements.txt").is_file()
        else ""
    )

    write(ROOT / "README.md", f"""
# {TITLE}

## Business problem

Identify customers at risk of leaving, explain model behavior, and
prioritize limited retention resources in a subscription business.

## Results

{table}

Selected model: {m['candidate_id']}.

Frozen threshold: {m['threshold']:.6f}.

{LIMIT}

## Installation and execution

From the project directory in Windows CMD:

    python -m venv .venv
    call .venv\\Scripts\\activate.bat
{setup}    python -m pip install -r deployment/requirements.txt
    python -m pip install pytest ruff httpx
    python -m uvicorn deployment.api:app --host 127.0.0.1 --port 8000

In a second activated CMD:

    python -m streamlit run deployment\\app.py --server.address 127.0.0.1

API: http://127.0.0.1:8000/docs

Dashboard: http://127.0.0.1:8501

Compatible saved model artifacts and the supplied dataset are required.

## Structure

- src/: data validation, EDA, model development and prediction.
- deployment/: FastAPI service and Streamlit user interface.
- tests/: unit, integration and dashboard tests.
- data/: dataset and data-quality evidence.
- models/: frozen pipeline and metadata.
- reports/: figures, documentation and screenshots.

## Quality assurance

{e['tests']} recorded tests passed with no failures, errors or skips.

## Deliverables

- [Technical documentation](docs/technical_documentation.md)
- [Business report](reports/business_report.pdf)
- [Final notebook](capstone_project.ipynb)
- [Presentation](presentation/capstone_presentation.pptx)
- [QA evidence](reports/qa_summary.json)
- [Progress tracker](reports/project_tracker.md)

## Working application

{links}

Do not publish raw data or customer-level evidence without confirming
redistribution rights. Historical screenshots are excluded above.
""")

    write(DOCS / "technical_documentation.md", f"""
# Technical documentation

## Objectives

Binary churn classification, descriptive explanation and risk ranking.
Average Precision is the primary ranking metric.

## Dataset and data quality

500 records, nine columns, 53 churners. Training: 400 records, 42 churners.
Holdout: {e['rows']} records, {e['tp'] + e['fn']} churners.

The data dictionary and quality reports document TotalCharges inconsistency.

## Model development

A fixed stratified 80/20 split preceded feature selection and tuning.
Preprocessing was fitted inside five-fold training cross-validation.

Baseline comparison, feature ablation, hyperparameter tuning and
threshold optimization used training data only.

Candidate: {m['candidate_id']}

Features: {", ".join(m['features'])}

Tuned parameters: {json.dumps(m['selected_parameters'])}

Mean CV AP: {m['selection_mean_average_precision']:.6f}

Frozen threshold: {m['threshold']:.12f}

CustomerID and Churn are excluded. TotalCharges and SeniorCitizen are
excluded from the final candidate. Strong tenure association warrants
investigation of data generation and availability at prediction time.

## Final holdout evidence

{table}

| Actual / predicted | Retained | Churned |
|---|---:|---:|
| Retained | {e['tn']} | {e['fp']} |
| Churned | {e['fn']} | {e['tp']} |

No new holdout evaluation was performed by the documentation generator.

## Deployment

A shared prediction service validates the frozen model and returns
individual scores and rankings.

FastAPI exposes /health, /model-info, /predict and /rank.

Streamlit provides four interactive pages. Historical cohort ranking and
ROI are illustrative.

## Quality

Recorded tests passed: {e['tests']}.

Model SHA-256: {m['model_sha256']}

## Requirements mapping

| Requirement | Evidence |
|---|---|
| Business objectives | README and business report |
| Data validation | Data dictionary and quality reports |
| EDA | Executed notebook and figures |
| Model selection | Baseline and model-comparison reports |
| Final evaluation | Frozen holdout report and model metadata |
| Deployment | FastAPI and Streamlit |
| Testing | Test suite and QA evidence |
| Screenshots | reports/screenshots |
| Recommendations | Business report and presentation |

## Limitations

{LIMIT}

Feature explanations are descriptive, not causal. The ROI calculation
uses assumptions, not measured financial impact. Production hosting and
external validation remain unverified.
""")


def pdf(e: dict) -> None:
    styles = getSampleStyleSheet()

    def p(value, style="BodyText"):
        return Paragraph(
            escape(value),
            styles[style],
        )

    def pic(path, w, h):
        with PILImage.open(path) as source:
            iw, ih = source.size

        scale = min(w / iw, h / ih)

        return Image(
            str(path),
            width=iw * scale,
            height=ih * scale,
        )

    table = Table(
        [
            ["Metric", "Result"],
            *metric_rows(e),
        ],
        colWidths=[280, 160],
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#EAF4F3"),
        ]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    story = [
        p(TITLE, "Title"),

        p("Business report", "Heading2"),

        p(
            "Identify churn risk and prioritize limited retention resources."
        ),

        p(
            "Early-tenure and contract patterns",
            "Heading2",
        ),

        p(
            "42 of 66 training customers with tenure <=12 churned. "
            "No observed training churners had longer tenure. "
            "Month-to-month churn rate was 22.0%."
        ),

        pic(FIGURES["tenure"], 480, 245),

        p(
            "Investigate onboarding and contract experience as hypotheses."
        ),

        PageBreak(),

        p("Final holdout evaluation", "Title"),

        table,

        Spacer(1, 12),

        p(
            f"Identified {e['tp']} of {e['tp'] + e['fn']} churners "
            f"among {e['rows']} holdout customers."
        ),

        pic(FIGURES["matrix"], 410, 290),

        PageBreak(),

        p(
            "Retention scenario and recommendations",
            "Title",
        ),

        p(
            "Illustrative assumptions: 40 contacts, cost 10 CU per contact, "
            "30% assumed churn share, 20% save rate, 200 CU retained value."
        ),

        Spacer(1, 12),

        p(
            "Expected saves: 2.4. Campaign cost: 400 CU."
        ),

        p(
            "Expected retained value: 480 CU. Net value: 80 CU. ROI: 20%."
        ),

        p("Next steps", "Heading2"),

        p(
            "Validate feature timing and pilot outreach with a comparison group."
        ),

        p("Limitations", "Heading2"),

        p(LIMIT),

        p(
            "Currency is unspecified; no measured financial return is claimed."
        ),
    ]

    SimpleDocTemplate(
        str(PDF),
        pagesize=A4,
        title=TITLE,
        leftMargin=48,
        rightMargin=48,
        topMargin=48,
        bottomMargin=48,
    ).build(story)


def presentation(e: dict) -> None:
    prs = Presentation()

    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    def text(
        slide,
        value,
        x,
        y,
        w,
        h,
        size=22,
        bold=False,
    ):
        box = slide.shapes.add_textbox(
            Inches(x),
            Inches(y),
            Inches(w),
            Inches(h),
        )

        box.text_frame.word_wrap = True

        p = box.text_frame.paragraphs[0]

        p.text = value
        p.font.name = "Calibri"
        p.font.size = Pt(size)
        p.font.bold = bold

        p.font.color.rgb = RGBColor.from_string(
            "18313D"
        )

    def page(title, items, chart=None):
        slide = prs.slides.add_slide(
            prs.slide_layouts[6]
        )

        text(
            slide,
            title,
            0.65,
            0.35,
            12,
            1.0,
            30,
            True,
        )

        text(
            slide,
            "Customer Churn Intelligence",
            0.65,
            7.02,
            10,
            0.3,
            11,
        )

        if chart is not None:
            with PILImage.open(chart) as img:
                iw, ih = img.size

                buf = BytesIO()

                img.convert("RGB").save(
                    buf,
                    "PNG",
                )

                buf.seek(0)

            scale = min(7.8 / iw, 5.25 / ih)

            sw = iw * scale
            sh = ih * scale

            slide.shapes.add_picture(
                buf,
                Inches(0.6 + (7.8 - sw) / 2),
                Inches(1.4 + (5.25 - sh) / 2),
                width=Inches(sw),
                height=Inches(sh),
            )

            x, w, size = 8.7, 4.0, 20

        else:
            x, w, size = 0.8, 11.6, 23

        spacing = min(
            1.35 if chart else 1.05,
            5.0 / len(items),
        )

        for i, item in enumerate(items):
            text(
                slide,
                item,
                x,
                1.55 + i * spacing,
                w,
                spacing,
                size,
            )

    meta = e["meta"]

    m = e["metrics"]

    overview = next(
        p
        for p in e["images"]
        if p.stem == "01_customer_overview"
    )

    page(TITLE, [
        "End-to-end data science capstone",
        "Risk prediction, explainability and contact prioritization",
        "Local FastAPI and Streamlit deployment",
    ])

    page("Business problem", [
        "Customer churn threatens recurring revenue.",
        "Retention resources are limited.",
        "Rank risk to support human-reviewed outreach decisions.",
    ])

    page("Data and validation", [
        "500 records; 53 observed churners (10.6%).",
        "400 training and 100 frozen holdout customers.",
        "TotalCharges inconsistency and unverified provenance.",
    ])

    page("Early tenure and observed churn", [
        "42 of 66 early-tenure customers churned.",
        "No observed training churners had tenure greater than 12.",
        "Association is not causation.",
    ], FIGURES["tenure"])

    page("Model development", [
        "Freeze stratified holdout before selection.",
        "Fit preprocessing within cross-validation.",
        "Compare, ablate and tune on training data.",
        "Optimize threshold and persist model.",
        "Evaluate the final model on the frozen holdout.",
    ])

    page("Selected random forest", [
        "Features: " + ", ".join(meta["features"]),
        f"Training CV AP: {meta['selection_mean_average_precision']:.4f}",
        f"Frozen threshold: {meta['threshold']:.4f}",
    ])

    page("Final holdout performance", [
        f"Average Precision: {m['average_precision']:.4f}",
        f"ROC-AUC: {m['roc_auc']:.4f}",
        f"F1: {m['f1']:.4f}",
        f"Accuracy: {m['accuracy']:.1%}",
        f"Detected {e['tp']} of {e['tp'] + e['fn']} churners",
    ], FIGURES["matrix"])

    page("Prioritization", [
        f"Top 10% capture: {e['capture10']:.1%}",
        f"Top 20% capture: {e['capture20']:.1%}",
        "Internal holdout only.",
    ], FIGURES["pr"])

    page("Explainability", [
        "Tenure and contract dominate training importance.",
        "Descriptions of model behavior, not causal effects.",
    ], FIGURES["importance"])

    page("Deployment", [
        "FastAPI for prediction and ranking.",
        "Four-page Streamlit dashboard.",
        "Shared frozen prediction service.",
    ], overview)

    page("Illustrative retention scenario", [
        "40 contacts x 10 CU = 400 CU cost.",
        "40 x 30% x 20% = 2.4 expected saves.",
        "2.4 x 200 CU = 480 CU expected retained value.",
        "Net value 80 CU; illustrative ROI 20%.",
        "Assumptions only; no measured return.",
    ])

    page("Quality, limitations and next steps", [
        f"{e['tests']} recorded tests passed.",
        "Validate provenance, feature timing and external performance.",
        "Use risk scores with human oversight.",
        "Pilot outreach and measure incremental retention.",
    ])

    DECK.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    prs.save(str(DECK))


def notebook(e: dict) -> None:
    nb = nbformat.read(
        NB,
        as_version=4,
    )

    nb.cells = [
        c
        for c in nb.cells
        if TAG not in c.metadata.get("tags", [])
    ]

    meta = {
        "tags": [TAG]
    }

    nb.cells.extend([
        nbformat.v4.new_markdown_cell(
            "## Final frozen holdout results\n\n"
            + markdown_table(e)
            + "\n\n"
            + LIMIT,
            metadata=meta,
        ),

        nbformat.v4.new_code_cell(
            """import json
from pathlib import Path
from IPython.display import Image, display

report = json.loads(
    Path("data/processed/holdout_results.json").read_text(encoding="utf-8")
)
assert report["status"] == "completed"
display(report["metrics"]["confusion_matrix"])
for name in (
    "holdout_precision_recall.png",
    "holdout_confusion_matrix.png",
    "feature_importance.png",
):
    display(Image(filename=str(Path("reports/figures/evaluation") / name)))
""",
            metadata=meta,
        ),

        nbformat.v4.new_markdown_cell(
            "## Deployment and business recommendations\n\n"
            "The frozen model is shared by FastAPI and Streamlit. "
            "Investigate early-tenure outreach and validate intervention effects.",
            metadata=meta,
        ),
    ])

    nbformat.validate(nb)

    nbformat.write(nb, NB)


def tracker() -> None:
    write(
        REPORTS / "project_tracker.md",
        """
# Capstone progress tracker

| Phase | Status |
|---|---|
| 1. Project setup | 100% |
| 2. Data collection | 100% |
| 3. Exploratory analysis | 100% |
| 4. Model development | 100% |
| 5. Deployment preparation | 100% |
| 6. Documentation | Generated; visual verification pending |
| 7. Career preparation | 0% |

Overall verified progress: **71.4%**.
""",
    )


def build(explicit: Path | None) -> None:
    archive(explicit)

    before = fingerprints()

    e = evidence()

    markdown(e)
    pdf(e)
    presentation(e)
    notebook(e)
    tracker()

    if fingerprints() != before:
        raise RuntimeError(
            "Frozen source artifacts changed."
        )

    write(
        REPORTS / "documentation_manifest.json",
        json.dumps(
            {
                "protected_sha256": before,
            },
            indent=2,
        ),
    )

    print(
        "[PASS] README, technical documentation, PDF, PPTX and notebook."
    )

    print(
        "[PASS] Model and holdout report unchanged."
    )


def verify() -> None:
    e = evidence()

    saved = read_json(
        REPORTS / "documentation_manifest.json"
    )

    if fingerprints() != saved["protected_sha256"]:
        raise ValueError(
            "Frozen source artifacts changed."
        )

    for path in (
        ROOT / "README.md",
        DOCS / "technical_documentation.md",
        PDF,
        DECK,
        NB,
        REPORTS / "qa_summary.json",
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    if not PDF.read_bytes().startswith(b"%PDF-"):
        raise ValueError(
            "Invalid PDF header."
        )

    with ZipFile(DECK) as archive_file:
        if archive_file.testzip() is not None:
            raise ValueError(
                "Corrupt PowerPoint archive."
            )

    slides = len(
        Presentation(str(DECK)).slides
    )

    if slides != 12:
        raise ValueError(
            f"Unexpected slide count: {slides}"
        )

    nb = nbformat.read(
        NB,
        as_version=4,
    )

    nbformat.validate(nb)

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
            "Execute the complete notebook first."
        )

    if any(
        o.output_type == "error"
        for c in code
        for o in c.outputs
    ):
        raise ValueError(
            "Notebook has execution errors."
        )

    images = sum(
        "image/png" in o.get("data", {})
        for c in code
        for o in c.outputs
    )

    if images < 11:
        raise ValueError(
            f"Expected at least 11 embedded figures: {images}"
        )

    print(
        "[PASS] Frozen artifact fingerprints"
    )

    print(
        "[PASS] Release screenshots:",
        len(e["images"]),
    )

    print(
        "[PASS] Presentation slides:",
        slides,
    )

    print(
        "[PASS] Executed notebook cells:",
        len(code),
    )

    print(
        "[PASS] Embedded PNG figures:",
        images,
    )

    print(
        "[PASS] Recorded tests:",
        e["tests"],
    )

    print(
        "[PASS] Documentation structural verification complete."
    )

    print(
        "[PENDING] Visually review PDF, slides and screenshots."
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--screenshots-dir",
        type=Path,
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--screenshots-only",
        action="store_true",
    )

    group.add_argument(
        "--verify",
        action="store_true",
    )

    args = parser.parse_args()

    if args.screenshots_only:
        archive(
            args.screenshots_dir
        )

    elif args.verify:
        verify()

    else:
        build(
            args.screenshots_dir
        )


if __name__ == "__main__":
    main()