from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SCREENSHOTS = ROOT / "screenshots"

DOCS.mkdir(exist_ok=True)

# =====================================================
# VERIFY REQUIRED DELIVERABLES
# =====================================================

required = [
    "README.md",
    "requirements.txt",
    "capstone_analysis.ipynb",
    "data/README.md",
    "notebooks/1_data_cleaning.ipynb",
    "notebooks/2_eda.ipynb",
    "notebooks/3_analysis.ipynb",
    "reports/executive_summary.pdf",
    "reports/technical_report.pdf",
    "presentations/business_presentation.pptx",
    "dashboard/app.py",
    "portfolio/index.html",
    "docs/business_recommendations.md",
    "docs/business_implementation_plan.md",
    "docs/project_methodology.md",
    "docs/reproducibility.md"
]

missing = []

for filename in required:
    path = ROOT / filename

    if path.is_file() and path.stat().st_size > 0:
        print("[PASS]", filename)
    else:
        print("[MISSING]", filename)
        missing.append(filename)

if missing:
    raise FileNotFoundError(
        "Required deliverables are missing:\n"
        + "\n".join(missing)
    )

# =====================================================
# UPDATE PRESENTATION REFERENCES
# =====================================================

reference_files = [
    ROOT / "README.md",
    ROOT / "portfolio/index.html",
    ROOT / "docs/submission_checklist.md",
    ROOT / "docs/reproducibility.md",
    ROOT / "src/generate_final_reports.py",
    ROOT / "src/finalize_project.py"
]

for path in reference_files:

    if not path.exists():
        continue

    original = path.read_text(encoding="utf-8")

    updated = original.replace(
        "presentation/business_presentation.pptx",
        "presentations/business_presentation.pptx"
    )

    updated = updated.replace(
        '"presentation"',
        '"presentations"'
    )

    updated = updated.replace(
        "presentation/",
        "presentations/"
    )

    if updated != original:

        path.write_text(
            updated,
            encoding="utf-8"
        )

        print(
            "[UPDATED]",
            path.relative_to(ROOT)
        )

# =====================================================
# SCREENSHOT DOCUMENTATION
# =====================================================

images = sorted(
    SCREENSHOTS.glob("*.png")
)

if not images:
    raise FileNotFoundError(
        "No application screenshots found."
    )

screenshot_document = [
    "# AQRI Application Screenshots",
    "",
    "Screenshots captured from the working Streamlit "
    "application using the historical NHTSA analytical data.",
    "",
    "The application includes four analytical sections:",
    "",
    "- Executive Command Center",
    "- Vehicle Quality Intelligence",
    "- Emerging Risk Intelligence",
    "- Recall Validation and Strategy",
    ""
]

for index, image in enumerate(images, start=1):

    title = re.sub(
        r"^\d+[_-]?",
        "",
        image.stem
    ).replace("_", " ")

    title = title.strip().title()

    screenshot_document.extend([
        f"## Screenshot {index:02d}: {title}",
        "",
        f"![{title}]"
        f"(../screenshots/{quote(image.name)})",
        ""
    ])

(DOCS / "application_screenshots.md").write_text(
    "\n".join(screenshot_document),
    encoding="utf-8"
)

print("[CREATED] Screenshot gallery")

# =====================================================
# TECHNICAL REQUIREMENTS COMPLIANCE
# =====================================================

compliance = """
# Technical Requirements and Submission Compliance

## Project

Automotive Quality Risk Intelligence (AQRI)

The Developers Arena - Week 8 Capstone

## Business Objective

Identify emerging vehicle-component complaint patterns
and prioritize quality investigations using historical
NHTSA data.

## Requirements Mapping

| Requirement | Project Evidence |
|---|---|
| Real business problem | Automotive quality investigation prioritization |
| End-to-end business analysis | Modular Python analytical pipeline |
| Minimum 500 dataset rows | 290,950 cleaned vehicle complaints |
| At least three analytical techniques | Descriptive analysis, Pareto analysis, statistical hypothesis testing, temporal anomaly detection and supplementary NLP |
| Five or more visualizations | 25 analytical visualizations |
| Data-driven recommendations | Business recommendations document |
| Implementation plan | Proposed 12-week pilot roadmap |
| Project overview and objectives | README and technical report |
| Setup and installation | README and reproducibility guide |
| Code structure explanation | README and project methodology |
| Working application screenshots | screenshots directory and screenshot gallery |
| Comprehensive README | README.md |
| Consolidated notebook | capstone_analysis.ipynb |
| Data directory | data/README.md and separately retained CSV exports |

## Additional Deliverables

- One-page executive summary.
- Ten-page technical report.
- Fifteen-slide business presentation.
- Three supporting analytical notebooks.
- Four-section interactive Streamlit dashboard.
- Portfolio case study.
- Six statistical hypothesis tests.
- 247 passed automated tests in the original environment.

## Dataset Availability

The original project includes:

- raw_data.csv: 413,239 selected vehicle complaint records.
- cleaned_data.csv: 290,950 deduplicated complaints.

These CSV exports are retained locally for separate
submission pending public-distribution review.

The GitHub repository includes data source documentation
and reproducibility instructions.

The CSV exports exclude narrative descriptions, VIN
fields and dealer contact fields.

## Dataset Selection

The supplied submission instructions require a real
business problem and a dataset containing at least
500 rows.

The visible instructions do not explicitly restrict
students to the supplied sample datasets.

AQRI uses official NHTSA public datasets.

## Important Limitations

- Complaint counts are not confirmed defect counts.
- Vehicle exposure denominators are unavailable.
- Recall matching does not establish identical defects.
- Risk scores are not calibrated recall probabilities.
- Holdout performance was mixed.
- Prospective operational effectiveness is unverified.

## Outstanding Submission Checks

- Confirm any requirements hidden by the portal.
- Confirm whether local CSV submission is acceptable.
- Complete visual and privacy review of screenshots.
- Confirm evaluator access to the GitHub repository.

This document maps the visible requirements to project
deliverables. It does not represent official evaluator
approval.
"""

(DOCS / "technical_requirements.md").write_text(
    compliance.strip() + "\n",
    encoding="utf-8"
)

print("[CREATED] Technical requirements mapping")

# =====================================================
# UPDATE README
# =====================================================

readme_path = ROOT / "README.md"

readme = readme_path.read_text(
    encoding="utf-8"
)

START = "<!-- AQRI_FINAL_SUBMISSION_START -->"
END = "<!-- AQRI_FINAL_SUBMISSION_END -->"

# Remove previously generated section if rerun.

readme = re.sub(
    re.escape(START) + r".*?" + re.escape(END),
    "",
    readme,
    flags=re.DOTALL
)

section = [
    START,
    "",
    "## Week 8 Submission Deliverables",
    "",
    "| Deliverable | File |",
    "|---|---|",
    "| Consolidated analysis | [Notebook](capstone_analysis.ipynb) |",
    "| Executive summary | [PDF](reports/executive_summary.pdf) |",
    "| Technical report | [PDF](reports/technical_report.pdf) |",
    "| Business presentation | [PowerPoint](presentations/business_presentation.pptx) |",
    "| Dataset documentation | [Data directory](data/README.md) |",
    "| Technical compliance | [Requirements mapping](docs/technical_requirements.md) |",
    "| Application screenshots | [Screenshot gallery](docs/application_screenshots.md) |",
    "| Business recommendations | [Documentation](docs/business_recommendations.md) |",
    "| Implementation plan | [Roadmap](docs/business_implementation_plan.md) |",
    "| Reproducibility | [Setup guide](docs/reproducibility.md) |",
    "| Portfolio | [Case study](portfolio/index.html) |",
    "",
    "## Working Application Screenshots",
    "",
    f"The project includes {len(images)} captured "
    "application screenshots.",
    "",
    "View the [complete application screenshot gallery]"
    "(docs/application_screenshots.md).",
    ""
]

# Show a limited selection in README.

for image in images[:4]:

    title = image.stem.replace("_", " ")

    section.extend([
        f"![{title}](screenshots/{quote(image.name)})",
        ""
    ])

section.extend([
    "## Technical Requirements Summary",
    "",
    "| Requirement | Achievement |",
    "|---|---|",
    "| Minimum dataset size | 290,950 cleaned complaints |",
    "| At least 3 analytical techniques | More than 3 implemented |",
    "| At least 5 visualizations | 25 visualizations |",
    "| Statistical analysis | 6 exploratory hypotheses |",
    "| Business recommendations | Completed |",
    "| Implementation plan | Completed |",
    "| Working application screenshots | Included |",
    "| Consolidated notebook | Included |",
    "| Automated tests | 247 passed |",
    "",
    "**Dataset note:** The two submission CSV exports "
    "are retained locally pending public-distribution "
    "review. See [dataset documentation](data/README.md).",
    "",
    END
])

# Insert the submission navigation near the top.

first_heading_end = readme.find("\n")

if first_heading_end == -1:
    first_heading_end = len(readme)

readme = (
    readme[:first_heading_end]
    + "\n\n"
    + "\n".join(section)
    + "\n\n"
    + readme[first_heading_end:].strip()
    + "\n"
)

readme_path.write_text(
    readme,
    encoding="utf-8"
)

print("[UPDATED] README.md")

# =====================================================
# VERIFY IMPORTANT LOCAL LINKS
# =====================================================

broken_links = []

for path in [
    ROOT / "README.md",
    DOCS / "application_screenshots.md"
]:

    content = path.read_text(encoding="utf-8")

    links = re.findall(
        r"\]\(([^)]+)\)",
        content
    )

    from urllib.parse import unquote

    for link in links:

        if link.startswith(
            ("https://", "http://", "#", "mailto:")
        ):
            continue

        target = (
            path.parent / unquote(link)
        )

        if not target.exists():

            broken_links.append(
                (path.name, link)
            )

# =====================================================
# FINAL VERIFICATION
# =====================================================

print("\n" + "=" * 60)
print("AQRI FINAL SUBMISSION VERIFICATION")
print("=" * 60)

print("Required files:", len(required))
print("Missing required files:", len(missing))
print("Application screenshots:", len(images))

print(
    "Analytical visualizations:",
    len(list(
        (ROOT / "visualizations").rglob("*.png")
    ))
)

print("Broken local links:", len(broken_links))

for filename, link in broken_links:
    print("[BROKEN LINK]", filename, link)

if broken_links:
    raise RuntimeError(
        "Correct broken documentation links."
    )

print("[PASS] Presentation folder verified")
print("[PASS] Screenshot gallery created")
print("[PASS] Requirements mapping created")
print("[PASS] README updated")
print("[PASS] Local documentation links verified")

print("\nFINAL DOCUMENTATION UPDATE COMPLETED")