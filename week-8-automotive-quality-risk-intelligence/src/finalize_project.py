from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PORTFOLIO = ROOT / "portfolio"
ASSETS = PORTFOLIO / "assets"

for folder in [DOCS, PORTFOLIO, ASSETS]:
    folder.mkdir(parents=True, exist_ok=True)

# =====================================================
# README
# =====================================================

readme = """
# Automotive Quality Risk Intelligence (AQRI)

Historical complaint analytics for emerging vehicle quality
concerns and explainable investigation prioritization.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-blue)
![Status](https://img.shields.io/badge/Status-Capstone-green)

## Overview

AQRI is an end-to-end business analytics project developed
for The Developers Arena Week 8 Capstone.

It investigates whether historical vehicle complaints
provide useful investigation signals before subsequent
recall report receipt.

## Business Problem

Automotive quality teams need to distinguish isolated
consumer complaints from emerging and recurring quality
concerns while prioritizing limited investigation resources.

## Key Results

| Metric | Result |
|---|---:|
| Parsed source records | 1,038,278 |
| Unique vehicle complaints | 290,950 |
| Primary recall campaigns | 4,547 |
| Extended validation campaigns | 13,045 |
| Monthly analytical observations | 2,196,860 |
| Vehicle-component groups | 58,199 |
| Statistical hypotheses evaluated | 6 |
| Quality alerts | 10,900 |
| Alerted groups | 3,121 |
| Alert episodes | 6,591 |
| Recall-associated alerts within 180 days | 577 |
| Unique matched campaigns | 191 |
| Median earliest matching alert lead | 125 days |
| Recall association rate | 5.29% |
| Analytical visualizations | 25 |

## Dataset

Source: National Highway Traffic Safety Administration (NHTSA).

https://www.nhtsa.gov/nhtsa-datasets-and-apis

- Consumer complaints
- Recall campaigns
- Investigations
- Recall supporting documents

Primary study period: 2020-2024.

Extended recall validation: 2010-2025.

Market: United States.

Raw records are not equivalent to independent incidents.

## Analytical Methodology

1. Source validation and profiling.
2. Data cleaning and relational deduplication.
3. Component-family harmonization.
4. Exploratory and Pareto analysis.
5. Statistical hypothesis testing.
6. TF-IDF and rule-based symptom extraction.
7. Monthly temporal feature engineering.
8. Emerging quality alert detection.
9. Explainable investigation scoring.
10. Retrospective recall validation.
11. Equal-budget baseline comparison.
12. Business recommendations.

## Baseline Evaluation

### Alert Selection

| Method | Overall | 2024 Holdout |
|---|---:|---:|
| Current complaint volume | 4.83% | 5.66% |
| Recent complaint volume | 4.93% | 5.20% |
| Proposed quality alerts | 5.29% | 4.78% |

The proposed method covered 191 campaigns compared
with 156 for current-volume selection at equal workload.

However, its holdout association rate was lower.

### Investigation Ranking

| Method | Overall | 2024 Holdout |
|---|---:|---:|
| Current volume | 8.08% | 7.50% |
| Priority score | 6.92% | 5.83% |
| Safety first | 6.42% | 8.33% |

Simple volume-based methods remain competitive.

## Interactive Dashboard

Four analytical sections:

- Executive Command Center
- Vehicle Quality Intelligence
- Emerging Risk Intelligence
- Recall Validation and Strategy

Features include dynamic filters, interactive charts,
investigation queues, explainable priority scores,
historical drill-down and CSV exports.

Run the application after preparing the processed data:

    streamlit run dashboard/app.py

## Selected Visualizations

### Annual Complaint Trends

![Annual trends](visualizations/eda/01_annual_complaint_trend.png)

### Component Severity

![Severity](visualizations/eda/05_component_severity.png)

### Recall Association

![Recall association](visualizations/risk_validation/21_recall_horizon_association.png)

### Baseline Comparison

![Baseline](visualizations/risk_validation/24_alert_selection_baseline_comparison.png)

## Technology Stack

Python, Pandas, NumPy, SciPy, Statsmodels,
Scikit-learn, PyArrow, Matplotlib, Seaborn,
Streamlit, Plotly, Jupyter and Pytest.

## Project Structure

| Directory | Purpose |
|---|---|
| src/ | Modular analytical pipeline |
| dashboard/ | Interactive application |
| data/ | Local source and processed data |
| notebooks/ | Executed analytical notebooks |
| reports/ | Results and PDF reports |
| presentations/ | Business presentation |
| visualizations/ | Analytical charts |
| docs/ | Methodology and business documentation |
| portfolio/ | Project case study |
| tests/ | Automated tests |

## Installation

For a new installation:

    python -m venv .venv
    .venv/Scripts/activate
    pip install -r requirements.txt

Existing environments do not need to be recreated.

See [Reproducibility Guide](docs/reproducibility.md).

## Deliverables

- [Capstone Notebook](capstone_analysis.ipynb)
- [Data Cleaning](notebooks/1_data_cleaning.ipynb)
- [Exploratory Analysis](notebooks/2_eda.ipynb)
- [Advanced Analysis](notebooks/3_analysis.ipynb)
- [Executive Summary](reports/executive_summary.pdf)
- [Technical Report](reports/technical_report.pdf)
- [Business Presentation](presentations/business_presentation.pptx)
- [Business Recommendations](docs/business_recommendations.md)
- [Implementation Plan](docs/business_implementation_plan.md)
- [Methodology](docs/project_methodology.md)
- [Portfolio Case Study](portfolio/index.html)

## Business Recommendations

- Retain complaint-volume benchmarks.
- Monitor emerging complaint clusters.
- Preserve independent safety review.
- Use risk scores as decision support.
- Consolidate repeated investigation alerts.
- Conduct prospective validation before deployment.

## Limitations

- Complaints do not establish confirmed defects.
- Vehicle exposure denominators are unavailable.
- Component memberships may overlap.
- Recall matching does not establish identical defects.
- Recall receipt is not first defect discovery.
- Historical records may contain retrospective revisions.
- NLP evaluation used a small reused development pilot.
- Holdout aggregates were previously examined during EDA.
- Unmatched alerts are not confirmed false positives.
- Risk scores are not calibrated recall probabilities.
- Prospective business effectiveness is unverified.

## Conclusion

AQRI demonstrates interpretable automotive quality
investigation decision support.

The proposed alerts achieved broader historical campaign
coverage but did not consistently outperform simpler
complaint-volume benchmarks.

No operational savings or defect prevention have been
established.
"""

readme_path = ROOT / "README.md"
backup = ROOT / "README_original.md.bak"

if readme_path.exists() and not backup.exists():
    shutil.copy2(readme_path, backup)

readme_path.write_text(
    readme.strip() + "\n",
    encoding="utf-8"
)

print("[CREATED] README.md")

# =====================================================
# REPRODUCIBILITY GUIDE
# =====================================================

guide = """
# AQRI Reproducibility Guide

## Environment

Use Python 3.10 and requirements.txt.

Official data source:

https://www.nhtsa.gov/nhtsa-datasets-and-apis

Consult src/config.py for expected input file locations.

## Core processing order

Run the scripts from the project root in this order.
Use a fresh working copy for full regeneration.

"""

scripts = [
    "data_validator.py",
    "data_profiler.py",
    "complaint_consistency.py",
    "recall_consistency.py",
    "investigation_consistency.py",
    "clean_complaints.py",
    "clean_recalls.py",
    "clean_investigations.py",
    "clean_recall_documents.py",
    "component_audit.py",
    "harmonize_components.py",
    "matching_feasibility.py",
    "prepare_analytics.py",
    "eda_visualizations.py",
    "statistical_analysis.py",
    "narrative_profiler.py",
    "nlp_preprocessing.py",
    "tfidf_features.py",
    "component_terminology.py",
    "automotive_term_audit.py",
    "extract_dataset_symptoms.py",
    "symptom_analysis_visualizations.py",
    "monthly_complaint_aggregation.py",
    "temporal_feature_engineering.py",
    "quality_alert_detection.py",
    "quality_risk_scoring.py",
    "prepare_recall_validation_data.py",
    "retrospective_recall_validation.py",
    "recall_baseline_comparison.py",
    "final_risk_visualizations.py"
]

guide += "\n".join(
    "    python src/" + script
    for script in scripts
)

guide += """

## Execution Notes

Several scripts protect existing outputs against overwriting
and verify upstream file fingerprints.

Exact reproduction requires the original source snapshots,
mapping files and script versions.

The original symptom evaluation additionally requires
local pilot annotations and historical dictionary versions.

Updated NHTSA downloads may contain revised records.

## Dashboard

    streamlit run dashboard/app.py

## Privacy

Do not publish unreviewed narratives, VINs, phone numbers
or private annotation artifacts.

Published notebooks and aggregate reports support review
of existing results without distributing raw narratives.
"""

(DOCS / "reproducibility.md").write_text(
    guide.strip() + "\n",
    encoding="utf-8"
)

print("[CREATED] docs/reproducibility.md")

# =====================================================
# PORTFOLIO VISUALIZATIONS
# =====================================================

charts = {
    "01_annual_complaint_trend.png":
        "Annual Complaint Trends",
    "05_component_severity.png":
        "Component Safety Intelligence",
    "21_recall_horizon_association.png":
        "Recall Association",
    "24_alert_selection_baseline_comparison.png":
        "Baseline Comparison"
}

chart_html = ""

for filename, title in charts.items():

    matches = list(
        (ROOT / "visualizations").rglob(filename)
    )

    if len(matches) == 1:

        shutil.copy2(matches[0], ASSETS / filename)

        chart_html += (
            f'<article class="panel">'
            f'<h3>{title}</h3>'
            f'<a href="assets/{filename}" target="_blank">'
            f'<img src="assets/{filename}" alt="{title}">'
            f'</a></article>'
        )

    else:
        print("[WARNING] Missing chart:", filename)

# =====================================================
# PORTFOLIO KPI CARDS
# =====================================================

metrics = [
    ("290,950", "Unique vehicle complaints"),
    ("2.20M", "Monthly group observations"),
    ("10,900", "Quality alerts"),
    ("191", "Matched recall campaigns"),
    ("125 days", "Median earliest matching lead"),
    ("5.29%", "180-day recall association"),
    ("25", "Analytical visualizations"),
    ("4", "Interactive dashboard sections")
]

cards = "".join(
    f'<article class="card">'
    f'<div class="value">{value}</div>'
    f'<div>{label}</div></article>'
    for value, label in metrics
)

# =====================================================
# PORTFOLIO WEBSITE
# =====================================================

website = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport"
content="width=device-width,initial-scale=1">
<title>AQRI | Analytics Portfolio</title>

<style>
* {box-sizing:border-box}
body {
    margin:0;
    background:#0b1120;
    color:#f1f5f9;
    font-family:Arial,sans-serif;
    line-height:1.7
}
main {
    max-width:1200px;
    margin:auto;
    padding:30px 24px
}
nav {
    position:sticky;
    top:0;
    background:#101b2d;
    padding:18px 5%;
    border-bottom:1px solid #334155
}
nav a {
    color:#22d3ee;
    margin-right:20px;
    text-decoration:none
}
.hero {
    padding:50px 35px;
    border-radius:20px;
    border:1px solid #334155;
    background:linear-gradient(120deg,#142238,#103544)
}
h1 {
    font-size:clamp(32px,5vw,55px);
    line-height:1.15
}
h2 {font-size:28px}
p {color:#b6c4d8}
section {
    margin:45px 0;
    scroll-margin-top:90px
}
.grid {
    display:grid;
    grid-template-columns:
    repeat(auto-fit,minmax(220px,1fr));
    gap:16px
}
.card,.panel {
    background:#142238;
    border:1px solid #334155;
    border-radius:12px;
    padding:22px
}
.card {border-top:3px solid #22d3ee}
.value {
    color:#22d3ee;
    font-size:34px;
    font-weight:bold
}
.charts {
    display:grid;
    grid-template-columns:
    repeat(auto-fit,minmax(300px,1fr));
    gap:18px
}
img {
    width:100%;
    border-radius:8px
}
.button {
    display:inline-block;
    padding:12px 18px;
    background:#22d3ee;
    color:#0b1120;
    font-weight:bold;
    border-radius:8px;
    text-decoration:none;
    margin:5px
}
table {
    border-collapse:collapse;
    width:100%
}
td,th {
    padding:12px;
    text-align:left;
    border-bottom:1px solid #334155
}
th {color:#22d3ee}
.warning {
    background:#30281b;
    border-left:4px solid #fbbf24;
    padding:18px;
    margin-top:20px
}
footer {
    text-align:center;
    padding:24px;
    color:#94a3b8
}
@media(max-width:600px) {
    .hero {padding:25px}
    .charts {grid-template-columns:1fr}
}
</style>
</head>

<body>

<nav>
<a href="#">AQRI</a>
<a href="#results">Results</a>
<a href="#charts">Visualizations</a>
<a href="#strategy">Strategy</a>
</nav>

<main>

<div class="hero">
    <small>AUTOMOTIVE ANALYTICS | WEEK 8 CAPSTONE</small>
    <h1>Automotive Quality Risk Intelligence</h1>

    <p>
    Historical complaint analytics for emerging quality
    concerns and explainable investigation prioritization.
    </p>

    <a class="button"
    href="../reports/executive_summary.pdf">
    Executive Summary</a>

    <a class="button"
    href="../reports/technical_report.pdf">
    Technical Report</a>

    <a class="button"
    href="../presentations/business_presentation.pptx">
    Presentation</a>
</div>

<section>
<h2>Business Problem</h2>
<div class="panel">
<p>
Automotive quality teams require structured methods
to identify emerging complaint patterns and allocate
investigation resources effectively.
</p>
<p>
AQRI evaluates historical complaint patterns against
subsequent recall report receipt.
</p>
</div>
</section>

<section id="results">
<h2>Analysis at Scale</h2>
<div class="grid">KPI_PLACEHOLDER</div>
</section>

<section>
<h2>Analytical Methodology</h2>
<div class="grid">

<article class="panel">
<h3>Data Engineering</h3>
<p>Validation, deduplication and component harmonization.</p>
</article>

<article class="panel">
<h3>Statistical Analysis</h3>
<p>EDA, Pareto analysis, hypothesis tests and effect sizes.</p>
</article>

<article class="panel">
<h3>Risk Intelligence</h3>
<p>Temporal features, alert detection and explainable scores.</p>
</article>

<article class="panel">
<h3>Validation</h3>
<p>Retrospective recall matching and equal-budget benchmarks.</p>
</article>

</div>
</section>

<section id="charts">
<h2>Analytical Visualizations</h2>
<div class="charts">CHART_PLACEHOLDER</div>
</section>

<section>
<h2>Baseline Performance</h2>
<div class="panel" style="overflow-x:auto">

<table>
<tr>
<th>Method</th>
<th>Overall</th>
<th>2024 Holdout</th>
<th>Campaigns</th>
</tr>
<tr>
<td>Current volume</td>
<td>4.83%</td>
<td>5.66%</td>
<td>156</td>
</tr>
<tr>
<td>Recent volume</td>
<td>4.93%</td>
<td>5.20%</td>
<td>112</td>
</tr>
<tr>
<td>Proposed alerts</td>
<td>5.29%</td>
<td>4.78%</td>
<td>191</td>
</tr>
</table>

<div class="warning">
The proposed alerts covered more campaigns overall,
but did not outperform current-volume selection in
the 2024 holdout association rate.
</div>

</div>
</section>

<section id="strategy">
<h2>Business Recommendations</h2>
<div class="grid">

<article class="panel">
<h3>Volume Benchmarks</h3>
<p>Retain competitive simple investigation methods.</p>
</article>

<article class="panel">
<h3>Emerging Clusters</h3>
<p>Monitor newly developing complaint patterns.</p>
</article>

<article class="panel">
<h3>Safety Review</h3>
<p>Preserve independent serious-outcome investigation.</p>
</article>

<article class="panel">
<h3>Prospective Validation</h3>
<p>Evaluate usefulness through a controlled pilot.</p>
</article>

</div>
</section>

<section>
<h2>Conclusion and Limitations</h2>
<div class="panel">
<p>
AQRI is an interpretable historical investigation
decision-support prototype, not a validated recall predictor.
</p>
<p>
Complaint counts lack vehicle-exposure denominators.
Recall matches do not establish identical mechanical defects.
No operational savings or defect prevention have been
demonstrated.
</p>

<a class="button" href="../capstone_analysis.ipynb">
Capstone Notebook</a>
</div>
</section>

</main>

<footer>
AQRI | NHTSA Historical Data | The Developers Arena
</footer>

</body>
</html>
"""

website = website.replace("KPI_PLACEHOLDER", cards)
website = website.replace("CHART_PLACEHOLDER", chart_html)

(PORTFOLIO / "index.html").write_text(
    website,
    encoding="utf-8"
)

print("[CREATED] portfolio/index.html")

# =====================================================
# SUBMISSION CHECKLIST
# =====================================================

required = [
    "README.md",
    "requirements.txt",
    "dashboard/app.py",
    "docs/business_recommendations.md",
    "docs/business_implementation_plan.md",
    "docs/project_methodology.md",
    "docs/reproducibility.md",
    "notebooks/1_data_cleaning.ipynb",
    "notebooks/2_eda.ipynb",
    "notebooks/3_analysis.ipynb",
    "capstone_analysis.ipynb",
    "reports/executive_summary.pdf",
    "reports/technical_report.pdf",
    "presentations/business_presentation.pptx",
    "portfolio/index.html"
]

lines = [
    "# AQRI Submission Checklist",
    "",
    "## File presence verification",
    ""
]

missing = []

for filename in required:

    path = ROOT / filename

    if path.is_file() and path.stat().st_size > 0:
        lines.append(f"- [x] {filename}")
        print("[PASS]", filename)
    else:
        lines.append(f"- [ ] {filename}")
        missing.append(filename)
        print("[MISSING]", filename)

lines += [
    "",
    "## Manual verification",
    "",
    "- [ ] Executive summary contains one page.",
    "- [ ] Technical report contains 5-10 pages.",
    "- [ ] Presentation contains 10-15 slides.",
    "- [ ] Inspect document formatting.",
    "- [ ] Review notebook output privacy.",
    "- [ ] Confirm required CSV dataset exports.",
    "- [ ] Review Git staging.",
    "- [ ] Publish repository.",
    "- [ ] Submit final project."
]

(DOCS / "submission_checklist.md").write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("[CREATED] docs/submission_checklist.md")

print("\n" + "=" * 50)
print("FINAL PROJECT PACKAGING")
print("=" * 50)

print(
    "Visualizations:",
    len(list((ROOT / "visualizations").rglob("*.png")))
)

print(
    "Portfolio charts:",
    len(list(ASSETS.glob("*.png")))
)

print("Missing deliverables:", len(missing))
print("Analytical datasets remain unchanged.")
print("FINAL PACKAGING COMPLETED")