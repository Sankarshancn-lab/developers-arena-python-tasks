"""
AQRI - Final Business Submission Generator

Generates:
    1. Executive summary PDF
    2. Technical report PDF
    3. Business presentation PPTX

Uses existing validated project results.
Does not modify analytical datasets or risk scores.
"""

from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)
from reportlab.lib.utils import ImageReader

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
PRESENTATION = ROOT / "presentations"
VISUALIZATIONS = ROOT / "visualizations"
DATA = ROOT / "data" / "processed"

REPORTS.mkdir(exist_ok=True)
PRESENTATION.mkdir(exist_ok=True)

TITLE = "Automotive Quality Risk Intelligence"

SUBTITLE = (
    "Early Detection of Vehicle Defect Trends "
    "and Recall Risk Prioritization Using "
    "Historical Complaint Analytics"
)

PROGRAM = "The Developers Arena | Week 8 Capstone"

NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
CYAN = "#22D3EE"
GRAY = "#475569"
LIGHT = "#F1F5F9"
WHITE = "#FFFFFF"
RED = "#BE123C"


# ==========================================================
# LOAD VALIDATED RESULTS
# ==========================================================

complaints = pd.read_parquet(
    DATA / "complaints_cleaned.parquet",
    columns=[
        "complaint_id",
        "complaint_year",
        "reported_severe_outcome",
    ],
)

recalls = pd.read_parquet(
    DATA / "recall_campaigns.parquet",
    columns=["recall_campaign_id"],
)

alerts = pd.read_parquet(
    DATA / "alert_validation_results.parquet",
    columns=[
        "alert_id",
        "group_id",
        "priority_level",
        "complete_followup_180d",
        "matched_recall_180d",
        "safety_review_required",
    ],
)

matches = pd.read_parquet(
    DATA / "alert_recall_matches.parquet"
)

baseline = pd.read_csv(
    REPORTS / "baseline_comparison_metrics.csv"
)

episodes = pd.read_parquet(
    DATA / "alert_episodes.parquet",
    columns=["episode_id"],
)

eligible = alerts.loc[
    alerts["complete_followup_180d"].fillna(False)
]

primary_matches = matches.loc[
    matches["matching_level"].eq("COMPONENT_FAMILY")
    & matches["lead_days"].between(1, 180)
    & matches["alert_id"].isin(eligible["alert_id"])
]

campaign_leads = primary_matches.groupby(
    "recall_campaign_id"
)["lead_days"].max()

N_COMPLAINTS = complaints["complaint_id"].nunique()
N_RECALLS = recalls["recall_campaign_id"].nunique()
N_ALERTS = len(alerts)
N_GROUPS = alerts["group_id"].nunique()
N_ASSOCIATED = int(eligible["matched_recall_180d"].sum())
N_CAMPAIGNS = len(campaign_leads)
N_EPISODES = episodes["episode_id"].nunique()

ASSOCIATION_RATE = (
    100 * N_ASSOCIATED / len(eligible)
)

MEDIAN_LEAD = float(campaign_leads.median())

N_VISUALIZATIONS = len(
    list(VISUALIZATIONS.rglob("*.png"))
)

assert N_COMPLAINTS == 290950
assert N_RECALLS == 4547
assert N_ALERTS == 10900
assert N_ASSOCIATED == 577
assert N_CAMPAIGNS == 191
assert MEDIAN_LEAD == 125

print("[PASS] Core analytical results reconciled")


def metric(experiment, method, split, column):

    rows = baseline.loc[
        baseline["experiment"].eq(experiment)
        & baseline["method"].eq(method)
        & baseline["temporal_split"].eq(split)
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Unexpected baseline result: "
            f"{experiment}, {method}, {split}"
        )

    return rows.iloc[0][column]


overall_volume = float(metric(
    "ALERT_SELECTION",
    "CURRENT_VOLUME_BASELINE",
    "ALL",
    "association_rate_pct",
))

overall_proposed = float(metric(
    "ALERT_SELECTION",
    "PROPOSED_QUALITY_ALERTS",
    "ALL",
    "association_rate_pct",
))

holdout_volume = float(metric(
    "ALERT_SELECTION",
    "CURRENT_VOLUME_BASELINE",
    "HOLDOUT",
    "association_rate_pct",
))

holdout_proposed = float(metric(
    "ALERT_SELECTION",
    "PROPOSED_QUALITY_ALERTS",
    "HOLDOUT",
    "association_rate_pct",
))

relative_lift = (
    overall_proposed / overall_volume - 1
) * 100

holdout_difference = (
    holdout_proposed - holdout_volume
)


# ==========================================================
# PDF DESIGN
# ==========================================================

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="AQTitle",
    fontName="Helvetica-Bold",
    fontSize=23,
    leading=28,
    textColor=colors.HexColor(NAVY),
    spaceAfter=10,
))

styles.add(ParagraphStyle(
    name="AQSubtitle",
    fontName="Helvetica",
    fontSize=12,
    leading=16,
    textColor=colors.HexColor(GRAY),
    spaceAfter=12,
))

styles.add(ParagraphStyle(
    name="AQHeading",
    fontName="Helvetica-Bold",
    fontSize=15,
    leading=19,
    textColor=colors.HexColor(TEAL),
    spaceBefore=9,
    spaceAfter=7,
))

styles.add(ParagraphStyle(
    name="AQBody",
    fontName="Helvetica",
    fontSize=10,
    leading=14,
    textColor=colors.HexColor(NAVY),
    spaceAfter=7,
    alignment=TA_LEFT,
))

styles.add(ParagraphStyle(
    name="AQSmall",
    fontName="Helvetica",
    fontSize=8.5,
    leading=11,
    textColor=colors.HexColor(GRAY),
    spaceAfter=5,
))

styles.add(ParagraphStyle(
    name="AQTable",
    fontName="Helvetica",
    fontSize=8.5,
    leading=11,
    textColor=colors.HexColor(NAVY),
))

styles.add(ParagraphStyle(
    name="AQTableHeader",
    fontName="Helvetica-Bold",
    fontSize=8.5,
    leading=11,
    textColor=colors.white,
))


def p(text, style="AQBody"):
    return Paragraph(escape(str(text)), styles[style])


def heading(text):
    return p(text, "AQHeading")


def table(rows, widths=None):

    formatted = [
        [
            p(
                item,
                "AQTableHeader" if i == 0
                else "AQTable"
            )
            for item in row
        ]
        for i, row in enumerate(rows)
    ]

    t = Table(
        formatted,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor(NAVY)),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor(LIGHT)]),

        ("VALIGN", (0, 0), (-1, -1), "TOP"),

        ("LEFTPADDING", (0, 0), (-1, -1), 8),

        ("RIGHTPADDING", (0, 0), (-1, -1), 8),

        ("TOPPADDING", (0, 0), (-1, -1), 6),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),

        ("LINEBELOW", (0, 0), (-1, 0), 1,
         colors.HexColor(TEAL)),
    ]))

    return t


def find_chart(filename):

    matches = list(VISUALIZATIONS.rglob(filename))

    if len(matches) != 1:

        raise FileNotFoundError(
            f"Expected one chart: {filename}; "
            f"found {len(matches)}"
        )

    return matches[0]


def pdf_chart(filename, max_width=460, max_height=250):

    path = find_chart(filename)

    width, height = ImageReader(str(path)).getSize()

    scale = min(
        max_width / width,
        max_height / height,
    )

    return Image(
        str(path),
        width=width * scale,
        height=height * scale,
    )


def footer(canvas, doc):

    width, height = A4

    canvas.setStrokeColor(colors.HexColor(TEAL))
    canvas.setLineWidth(1.2)

    canvas.line(
        42, height - 35,
        width - 42, height - 35
    )

    canvas.setFont("Helvetica", 8)

    canvas.setFillColor(colors.HexColor(GRAY))

    canvas.drawString(
        42, 27,
        "AQRI | Week 8 Business Analysis Capstone"
    )

    canvas.drawRightString(
        width - 42, 27,
        f"Page {doc.page}"
    )


def build_pdf(filename, story):

    path = REPORTS / filename

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=49,
        bottomMargin=44,
        title=TITLE,
        author="AQRI Capstone Project",
    )

    doc.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    print("[CREATED]", path.relative_to(ROOT))


# ==========================================================
# EXECUTIVE SUMMARY - ONE PAGE
# ==========================================================

executive = [

    p(TITLE, "AQTitle"),

    p(
        "Executive Summary | NHTSA 2020-2024",
        "AQSubtitle",
    ),

    p(PROGRAM, "AQSmall"),

    heading("Business problem"),

    p(
        "Automotive quality teams need a structured way "
        "to distinguish isolated consumer complaints "
        "from emerging recurring vehicle-component concerns "
        "and allocate investigation resources effectively."
    ),

    heading("Project objective"),

    p(
        "Analyze historical complaint patterns, generate "
        "interpretable quality alerts and evaluate their "
        "association with subsequent recall campaigns."
    ),

    table([
        ["Key performance indicator", "Result"],
        ["Unique vehicle complaints", f"{N_COMPLAINTS:,}"],
        ["Primary study recall campaigns", f"{N_RECALLS:,}"],
        ["Quality alerts", f"{N_ALERTS:,}"],
        ["Recall-associated alerts within 180 days",
         f"{N_ASSOCIATED:,}"],
        ["Unique matched recall campaigns", f"{N_CAMPAIGNS:,}"],
        ["Median earliest matching alert lead",
         f"{MEDIAN_LEAD:.0f} days"],
        ["180-day association rate",
         f"{ASSOCIATION_RATE:.2f}%"],
    ], [360, 145]),

    heading("Key business findings"),

    p(
        f"At equal workload, proposed alert selection "
        f"achieved {overall_proposed:.2f}% association "
        f"versus {overall_volume:.2f}% for current-volume "
        f"selection, covering 191 versus 156 campaigns. "
        f"However, 2024 holdout association was lower "
        f"({holdout_proposed:.2f}% versus "
        f"{holdout_volume:.2f}%)."
    ),

    heading("Recommended action"),

    p(
        "Pilot emerging-cluster monitoring while retaining "
        "volume-based benchmarks, independent safety review "
        "and qualified engineering judgment. Evaluate "
        "investigation usefulness prospectively before adoption."
    ),

    heading("Conclusion and limitations"),

    p(
        "AQRI is a historical decision-support prototype, "
        "not a validated recall predictor. Complaint reports "
        "and recall matches do not establish confirmed defects. "
        "No operational savings or defect-prevention benefits "
        "have been demonstrated."
    ),

    p(
        "Source: NHTSA public datasets; "
        "AQRI validated analytical outputs.",
        "AQSmall",
    ),
]

build_pdf(
    "executive_summary.pdf",
    executive,
)


# ==========================================================
# TECHNICAL REPORT - TEN PLANNED PAGES
# ==========================================================

technical = []


def add_page(title, content):

    if technical:
        technical.append(PageBreak())

    technical.append(p(title, "AQTitle"))

    technical.extend(content)


# Page 1

add_page("01 | Project Overview", [

    p(TITLE, "AQSubtitle"),
    p(SUBTITLE, "AQSubtitle"),
    p(PROGRAM, "AQSmall"),

    heading("Abstract"),

    p(
        "This project develops an end-to-end automotive "
        "quality investigation decision-support system using "
        "public NHTSA consumer complaints, recalls, "
        "investigations and supporting documents. "
        "The analysis combines descriptive statistics, "
        "hypothesis testing, supplementary narrative "
        "analysis, temporal signal detection and "
        "retrospective recall matching."
    ),

    heading("Business problem"),

    p(
        "Large complaint collections make manual "
        "identification of emerging vehicle-component "
        "issues difficult. Complaint frequency alone may "
        "not adequately distinguish serious outcomes, "
        "new clusters and recurring concerns."
    ),

    heading("Project objectives"),

    p(
        "1. Build a consistent relational representation "
        "of complaint and recall data."
    ),

    p(
        "2. Identify component concentrations, complaint "
        "trends and reported safety outcomes."
    ),

    p(
        "3. Generate interpretable monthly quality alerts "
        "and prioritize investigation candidates."
    ),

    p(
        "4. Evaluate historical recall associations "
        "against equal-workload volume baselines."
    ),

    p(
        "5. Communicate actionable recommendations through "
        "reports, notebooks, visualizations and an "
        "interactive dashboard."
    ),

    heading("Study scope"),

    table([
        ["Dimension", "Definition"],
        ["Market", "United States"],
        ["Primary study", "2020-2024"],
        ["Extended recall history", "2010-2025"],
        ["Primary evaluation horizon", "180 days"],
        ["Business users", "Quality and product safety teams"],
    ], [160, 345]),

    heading("Principal finding"),

    p(
        "Proposed alert selection identified broader "
        "historical campaign coverage at equal workload, "
        "but did not consistently outperform simpler "
        "volume methods in the later observation period."
    ),
])


# Page 2

add_page("02 | Data Preparation", [

    heading("Source inventory"),

    table([
        ["Source", "Parsed records"],
        ["Consumer complaints", "418,884"],
        ["Recall records", "248,685"],
        ["Investigation records", "154,505"],
        ["Recall supporting documents", "216,204"],
        ["Total", "1,038,278"],
    ], [345, 160]),

    p(
        "Source records are not independent incidents. "
        "Identifiers can repeat across vehicle and "
        "component relationships."
    ),

    heading("Cleaning and transformation"),

    p(
        "Source record widths and field definitions were "
        "validated. Dates, categorical values and model years "
        "were standardized. Invalid or unsuitable matching "
        "identifiers were excluded where appropriate."
    ),

    p(
        "Complaint-level events were separated from "
        "component memberships, and recall campaigns were "
        "separated from vehicle-component relationships. "
        "This prevents repeated source rows from inflating "
        "complaint and campaign totals."
    ),

    heading("Analytical data inventory"),

    table([
        ["Dataset", "Records"],
        ["Unique vehicle complaints", "290,950"],
        ["Complaint-component relationships", "413,239"],
        ["Complaint-family memberships", "405,146"],
        ["Primary recall campaigns", "4,547"],
        ["Extended validation campaigns", "13,045"],
        ["Monthly vehicle-component observations", "2,196,860"],
    ], [345, 160]),

    heading("Component harmonization"),

    p(
        "Deterministic component-family mappings improve "
        "compatibility between complaint and recall "
        "terminology. Harmonized matches do not establish "
        "identical mechanical defects."
    ),

    heading("Privacy and reproducibility"),

    p(
        "Large raw and processed datasets and narrative "
        "artifacts are maintained locally. Narrative "
        "privacy-pattern masking is supplementary and "
        "does not guarantee anonymization. "
        "Processing scripts, aggregate results and "
        "methodology documentation support reproducibility."
    ),
])


# Page 3

add_page("03 | Exploratory Analysis", [

    heading("Annual complaint trend"),

    pdf_chart(
        "01_annual_complaint_trend.png",
        max_height=220,
    ),

    p(
        "Unique complaints increased from 49,044 in 2021 "
        "to 67,445 in 2024, a 37.52% increase. "
        "The reported severe-outcome share declined "
        "from approximately 7.16% to 5.00%."
    ),

    heading("Component concentration"),

    table([
        ["Component family", "Complaints", "Severe share"],
        ["Engine", "65,292", "5.29%"],
        ["Electrical system", "50,813", "6.47%"],
        ["Powertrain", "39,468", "3.55%"],
        ["Braking system", "30,210", "10.08%"],
        ["Air bags", "19,570", "22.53%"],
    ], [245, 120, 140]),

    heading("Business interpretation"),

    p(
        "High complaint volume and high reported severity "
        "are complementary investigation dimensions. "
        "Air bag and braking complaints merit particular "
        "attention to their reported safety outcomes."
    ),

    p(
        "Component memberships overlap. Counts are not "
        "vehicle-exposure-adjusted failure or reliability rates.",
        "AQSmall",
    ),
])


# Page 4

add_page("04 | Statistical Analysis", [

    p(
        "Six exploratory hypotheses were evaluated using "
        "association tests, effect sizes, regression and "
        "non-parametric testing. Holm correction was "
        "applied across the six tests."
    ),

    table([
        ["Hypothesis", "Method", "Observed result"],
        ["Annual severity differences",
         "Chi-square", "Cramer's V = 0.031"],
        ["Air bag severity",
         "Chi-square / relative risk", "RR = 4.45"],
        ["Braking severity",
         "Chi-square / relative risk", "RR = 1.74"],
        ["Electrical fire association",
         "Chi-square / relative risk", "RR = 3.00"],
        ["Annual severity trend",
         "Binomial regression", "OR = 0.928 per year"],
        ["Reporting delay",
         "Mann-Whitney U", "Median 12 vs 11 days"],
    ], [160, 175, 170]),

    p(
        "All six exploratory tests rejected their "
        "respective null hypotheses after Holm adjustment. "
        "Very small p-values are reported without implying "
        "large practical effects."
    ),

    heading("Reported outcome differences"),

    pdf_chart(
        "05_component_severity.png",
        max_height=225,
    ),

    heading("Interpretation"),

    p(
        "Air bag complaints had substantially higher "
        "reported severe-outcome share than complaints "
        "without an air bag membership. Annual severity "
        "differences and reporting-delay differences "
        "showed comparatively small effect sizes."
    ),

    p(
        "These exploratory tests do not establish causal "
        "effects. Reporting bias, dependence between records "
        "and unmeasured confounders remain relevant.",
        "AQSmall",
    ),
])


# Page 5

add_page("05 | Narrative Intelligence", [

    heading("Supplementary text analysis"),

    p(
        "Complaint narratives were normalized and common "
        "privacy patterns masked. TF-IDF features were "
        "fitted on development-period narratives, then "
        "transformed for later periods using the frozen "
        "feature vocabulary."
    ),

    table([
        ["Metric", "Result"],
        ["Eligible narratives", "281,446"],
        ["TF-IDF features", "30,000"],
        ["Symptom categories", "20"],
        ["Complaints with affirmed detected symptoms", "40,075"],
        ["Affirmed symptom relationships", "42,971"],
    ], [345, 160]),

    heading("Most frequently detected symptoms"),

    pdf_chart(
        "16_top_detected_symptoms.png",
        max_height=225,
    ),

    heading("Development-pilot evaluation"),

    table([
        ["Metric", "Original rules", "Revised rules"],
        ["Observed precision", "100%", "100%"],
        ["Recall", "10%", "50%"],
        ["Micro F1", "0.182", "0.667"],
    ], [205, 150, 150]),

    p(
        "The pilot included 30 reviewed narratives and "
        "was reused during dictionary refinement. "
        "Observed precision does not establish generalizable "
        "accuracy, and substantial symptom omissions remain."
    ),
])


# Page 6

add_page("06 | Temporal Risk Intelligence", [

    heading("Monthly observation framework"),

    p(
        "Complaint relationships were aggregated by "
        "vehicle make, model, model year, component family "
        "and availability month. The analytical panel "
        "contained 58,199 groups and 2,196,860 group-months."
    ),

    p(
        "Historical rolling features used preceding "
        "observation windows. Current-month features "
        "became available at the following month's start."
    ),

    heading("Detection signals"),

    table([
        ["Signal", "Triggered observations"],
        ["Volume anomaly", "1,425"],
        ["Sustained growth", "4,495"],
        ["Emerging cluster", "5,122"],
        ["Safety concentration", "988"],
    ], [345, 160]),

    p(
        "Signals overlap. Their sum is not the total "
        "number of distinct alert observations."
    ),

    heading("Explainable priority score"),

    table([
        ["Score contribution", "Weight"],
        ["Current complaint volume", "20%"],
        ["Recent complaint volume", "15%"],
        ["Historical anomaly", "20%"],
        ["Complaint growth", "15%"],
        ["Reported severity", "25%"],
        ["Multiple signals", "5%"],
    ], [345, 160]),

    heading("Investigation workload"),

    table([
        ["Priority", "Alerts"],
        ["P1 Critical review", "25"],
        ["P2 High priority", "251"],
        ["P3 Moderate priority", "1,279"],
        ["P4 Watchlist", "9,345"],
    ], [345, 160]),

    p(
        "Independent safety-review routing is retained. "
        "The composite score is a heuristic evidence "
        "index, not a probability of recall."
    ),
])


# Page 7

add_page("07 | Recall Validation", [

    p(
        "Primary matching uses compatible vehicle make, "
        "model, model year and component family. "
        "Only recall reports received strictly after "
        "alert availability qualify as subsequent outcomes."
    ),

    table([
        ["Follow-up", "Associated alerts", "Association rate"],
        ["30 days", "142 / 10,900", "1.30%"],
        ["90 days", "347 / 10,900", "3.18%"],
        ["180 days", "577 / 10,900", "5.29%"],
        ["365 days", "973 / 10,731", "9.07%"],
    ], [145, 180, 180]),

    p(
        "The 365-day rate excludes 169 observations "
        "without complete follow-up."
    ),

    heading("Matching specificity"),

    pdf_chart(
        "21_recall_horizon_association.png",
        max_height=225,
    ),

    heading("Primary 180-day findings"),

    p(
        f"{N_ASSOCIATED:,} associated alerts covered "
        f"{N_CAMPAIGNS:,} unique recall campaigns. "
        f"The median earliest matching alert lead was "
        f"{MEDIAN_LEAD:.0f} days among matched campaigns."
    ),

    p(
        f"Repeated monthly alerts were consolidated into "
        f"{N_EPISODES:,} consecutive group-level episodes. "
        "The primary matching result is an association "
        "measure, not defect prediction accuracy."
    ),

    p(
        "Recall report receipt is not necessarily the "
        "date of first defect discovery or manufacturer awareness.",
        "AQSmall",
    ),
])


# Page 8

add_page("08 | Baseline Comparison", [

    heading("Equal-budget alert selection"),

    pdf_chart(
        "24_alert_selection_baseline_comparison.png",
        max_height=220,
    ),

    table([
        ["Method", "Overall rate", "2024 holdout"],
        ["Current volume", "4.83%", "5.66%"],
        ["Recent volume", "4.93%", "5.20%"],
        ["Proposed alerts", "5.29%", "4.78%"],
    ], [245, 130, 130]),

    p(
        f"Overall proposed association improved by "
        f"{relative_lift:.2f}% relative to current volume "
        "and covered 35 additional campaigns. "
        f"However, the holdout rate difference was "
        f"{holdout_difference:+.2f} percentage points."
    ),

    heading("Investigation ranking"),

    table([
        ["Method", "Overall rate", "2024 holdout"],
        ["Current volume", "8.08%", "7.50%"],
        ["Priority score", "6.92%", "5.83%"],
        ["Safety first", "6.42%", "8.33%"],
    ], [245, 130, 130]),

    p(
        "Overall ranking used 1,200 observations per method "
        "with an illustrative budget of 20 reviews per month. "
        "Safety-first ranking covered 57 campaigns overall "
        "versus 43 for volume ranking."
    ),

    p(
        "Simple volume methods remain competitive. "
        "The composite score should complement rather "
        "than replace engineering investigation judgment."
    ),
])


# Page 9

add_page("09 | Business Implementation", [

    heading("Actionable recommendations"),

    table([
        ["Action", "Supporting evidence"],
        ["Retain volume benchmarks",
         "Volume ranking achieved 8.08% overall association."],
        ["Monitor emerging clusters",
         "Highest observed signal association: 6.66%."],
        ["Preserve independent safety review",
         "Safety-first holdout association: 8.33%."],
        ["Use scores as decision support",
         "Composite ranking did not outperform volume overall."],
        ["Track recurring issues",
         "10,900 alerts formed 6,591 consecutive episodes."],
    ], [205, 300]),

    heading("Proposed 12-week implementation plan"),

    table([
        ["Period", "Activity", "Responsible team"],
        ["Weeks 1-2",
         "Verify data and approve pilot criteria.",
         "Quality analytics"],
        ["Weeks 3-6",
         "Shadow monitoring and benchmark comparison.",
         "Quality engineering"],
        ["Weeks 7-10",
         "Controlled investigations and documentation.",
         "Product safety"],
        ["Weeks 11-12",
         "Evaluate usefulness and adoption feasibility.",
         "Quality leadership"],
    ], [85, 255, 165]),

    heading("Proposed success measures"),

    p(
        "Track review workload, analyst time per alert, "
        "investigation usefulness, safety response time, "
        "data completeness, campaign coverage and "
        "engineer-confirmed findings."
    ),

    heading("Business governance"),

    p(
        "The proposed schedule and review capacity "
        "require organizational approval. Actual deployment "
        "should preserve existing safety escalation and "
        "regulatory reporting procedures."
    ),

    p(
        "No actual financial savings, prevented defects "
        "or operational performance improvements have "
        "been established."
    ),
])


# Page 10

add_page("10 | Conclusion and Limitations", [

    heading("Conclusion"),

    p(
        "AQRI demonstrates an end-to-end approach to "
        "historical automotive quality analytics. "
        "It combines data engineering, statistical analysis, "
        "interpretable temporal monitoring and retrospective "
        "outcome evaluation in a business-facing dashboard."
    ),

    p(
        "The proposed alert method provided broader "
        "historical campaign coverage at equal workload, "
        "but weaker holdout association than current-volume "
        "selection. Investigation ranking results reinforce "
        "the importance of simple baselines and independent "
        "safety review."
    ),

    heading("Analytical limitations"),

    p("1. Complaints are self-reported observations."),

    p("2. Vehicle exposure denominators are unavailable."),

    p(
        "3. Harmonized matching does not establish "
        "identical underlying mechanical defects."
    ),

    p(
        "4. Retrospective data revisions may affect "
        "historical availability assumptions."
    ),

    p(
        "5. The NLP pilot was small and reused during refinement."
    ),

    p(
        "6. Holdout aggregate data was previously "
        "examined during descriptive analysis."
    ),

    p(
        "7. Unmatched alerts are not confirmed false positives."
    ),

    p(
        "8. Prospective operational effectiveness "
        "remains unverified."
    ),

    heading("Project deliverables"),

    p(
        f"Modular Python pipeline, four analytical notebooks, "
        f"{N_VISUALIZATIONS} visualizations, four-section "
        "Streamlit dashboard, business recommendations "
        "and implementation documentation."
    ),

    heading("References and reproducibility"),

    p(
        "National Highway Traffic Safety Administration. "
        "NHTSA Datasets and APIs. "
        "https://www.nhtsa.gov/nhtsa-datasets-and-apis"
    ),

    p(
        "NHTSA source data dictionaries: "
        "CMPL.txt, RCL.txt and INV.txt."
    ),

    p(
        "Project artifacts: docs/project_methodology.md, "
        "reports/baseline_comparison_metrics.csv, "
        "reports/retrospective_validation_report.json "
        "and capstone_analysis.ipynb.",
        "AQSmall",
    ),
])

build_pdf(
    "technical_report.pdf",
    technical,
)


# ==========================================================
# POWERPOINT DESIGN
# ==========================================================

prs = Presentation()

prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BACKGROUND = RGBColor.from_string("0B1120")
PANEL = RGBColor.from_string("142238")
TEXT = RGBColor.from_string("F1F5F9")
MUTED = RGBColor.from_string("CBD5E1")
ACCENT = RGBColor.from_string("22D3EE")


def textbox(
    slide, text, x, y, w, h,
    size=18, bold=False, color=TEXT
):

    shape = slide.shapes.add_textbox(
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )

    tf = shape.text_frame
    tf.word_wrap = True

    para = tf.paragraphs[0]
    para.text = str(text)

    for run in para.runs:

        run.font.name = "Aptos"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color

    return shape


def rectangle(slide, x, y, w, h, fill):

    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y),
        Inches(w), Inches(h),
    )

    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()

    return shape


def new_slide(title, label="BUSINESS ANALYSIS"):

    slide = prs.slides.add_slide(
        prs.slide_layouts[6]
    )

    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BACKGROUND

    rectangle(
        slide, 0, 0, 13.333, 0.08, ACCENT
    )

    textbox(
        slide, f"AQRI / {label}",
        0.55, 0.23, 12, 0.32,
        11, True, ACCENT,
    )

    textbox(
        slide, title,
        0.55, 0.67, 12.1, 0.8,
        30, True,
    )

    rectangle(
        slide, 0.55, 7.03, 12.2, 0.02,
        RGBColor.from_string("334155"),
    )

    textbox(
        slide, PROGRAM,
        0.55, 7.08, 11, 0.25,
        9, False, MUTED,
    )

    textbox(
        slide, f"{len(prs.slides):02d}",
        12.1, 7.08, 0.6, 0.25,
        9, True, ACCENT,
    )

    return slide


def bullet_panel(
    slide, items,
    x=0.65, y=1.65,
    w=12, h=5.1,
    font_size=20,
):

    rectangle(slide, x, y, w, h, PANEL)

    shape = slide.shapes.add_textbox(
        Inches(x + 0.25),
        Inches(y + 0.2),
        Inches(w - 0.5),
        Inches(h - 0.4),
    )

    tf = shape.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):

        para = (
            tf.paragraphs[0]
            if i == 0
            else tf.add_paragraph()
        )

        para.text = "- " + item
        para.space_after = Pt(14)

        for run in para.runs:
            run.font.name = "Aptos"
            run.font.size = Pt(font_size)
            run.font.color.rgb = TEXT


def picture(slide, filename, x, y, w, h):

    path = find_chart(filename)

    iw, ih = ImageReader(str(path)).getSize()

    scale = min(w / iw, h / ih)

    width = iw * scale
    height = ih * scale

    slide.shapes.add_picture(
        str(path),
        Inches(x + (w - width) / 2),
        Inches(y + (h - height) / 2),
        width=Inches(width),
        height=Inches(height),
    )


def chart_slide(title, filename, findings):

    slide = new_slide(title)

    picture(
        slide, filename,
        0.55, 1.65, 8.0, 5.1
    )

    bullet_panel(
        slide, findings,
        x=8.75, y=1.65,
        w=4.0, h=5.1,
        font_size=17,
    )

    return slide


def kpi(slide, label, value, x, y, w=3.8):

    rectangle(
        slide, x, y, w, 1.55, PANEL
    )

    textbox(
        slide, label,
        x + 0.18, y + 0.16,
        w - 0.36, 0.45,
        13, True, MUTED,
    )

    textbox(
        slide, value,
        x + 0.18, y + 0.72,
        w - 0.36, 0.7,
        30, True, ACCENT,
    )


# Slide 1

slide = new_slide(
    "Automotive Quality Risk Intelligence",
    "WEEK 8 CAPSTONE",
)

textbox(
    slide, SUBTITLE,
    0.7, 1.7, 11.9, 1.5,
    25, False, MUTED,
)

kpi(slide, "Unique complaints",
    f"{N_COMPLAINTS:,}", 0.7, 3.75)

kpi(slide, "Quality alerts",
    f"{N_ALERTS:,}", 4.75, 3.75)

kpi(slide, "Matched campaigns",
    f"{N_CAMPAIGNS:,}", 8.8, 3.75)

textbox(
    slide,
    "NHTSA public data | United States | 2020-2024",
    0.7, 6.0, 11.8, 0.5,
    17, False, MUTED,
)


# Slide 2

slide = new_slide("The Business Problem")

bullet_panel(slide, [
    "Large complaint collections make emerging quality concerns difficult to identify manually.",
    "Complaint frequency alone does not capture reported severity or emerging clusters.",
    "Quality teams need transparent and prioritized investigation queues.",
    "AQRI evaluates whether historical complaint patterns provide useful signals before subsequent recall receipt.",
])


# Slide 3

slide = new_slide("Project Objectives")

bullet_panel(slide, [
    "Prepare consistent complaint and recall analytical datasets.",
    "Identify component concentrations and reported safety outcomes.",
    "Detect emerging monthly vehicle-component complaint patterns.",
    "Evaluate interpretable alerts against equal-budget alternatives.",
    "Translate findings into actionable business recommendations.",
])


# Slide 4

slide = new_slide("Data Sources and Scale")

kpi(slide, "Parsed source records",
    "1,038,278", 0.7, 1.7)

kpi(slide, "Unique complaints",
    "290,950", 4.75, 1.7)

kpi(slide, "Study recall campaigns",
    "4,547", 8.8, 1.7)

kpi(slide, "Monthly observations",
    "2,196,860", 0.7, 3.6)

kpi(slide, "Validation campaigns",
    "13,045", 4.75, 3.6)

kpi(slide, "Visualizations",
    str(N_VISUALIZATIONS), 8.8, 3.6)

textbox(
    slide,
    "Sources: NHTSA complaints, recalls, investigations "
    "and supporting documents. Raw records are not "
    "independent incidents.",
    0.75, 5.7, 11.9, 0.9,
    17, False, MUTED,
)


# Slide 5

slide = new_slide("End-to-End Analytical Workflow")

bullet_panel(slide, [
    "Source validation, profiling and relational cleaning.",
    "Component-family harmonization and analytical preparation.",
    "Exploratory analysis, statistical tests and supplementary NLP.",
    "Monthly aggregation, temporal feature engineering and alert detection.",
    "Explainable risk scoring and retrospective recall validation.",
    "Equal-budget baseline evaluation and interactive business delivery.",
], font_size=19)


# Slide 6

chart_slide(
    "Vehicle Complaint Trends",
    "01_annual_complaint_trend.png",
    [
        "49,044 complaints in 2021.",
        "67,445 complaints in 2024.",
        "37.52% increase over that period.",
        "Counts do not measure exposure-adjusted reliability.",
    ],
)


# Slide 7

chart_slide(
    "Component and Safety Intelligence",
    "05_component_severity.png",
    [
        "Engine complaints represent the largest named component concentration.",
        "Air bag severe-outcome share: 22.53%.",
        "Braking severe-outcome share: 10.08%.",
        "Reported outcomes require engineering review.",
    ],
)


# Slide 8

slide = new_slide("Statistical Findings")

bullet_panel(slide, [
    "Six exploratory hypotheses evaluated with Holm adjustment.",
    "Air bag complaint severe-outcome relative risk: 4.45.",
    "Braking complaint severe-outcome relative risk: 1.74.",
    "Electrical-system complaint fire relative risk: 3.00.",
    "Annual severity differences showed a small effect size.",
    "Statistical associations do not establish causation.",
], font_size=19)


# Slide 9

chart_slide(
    "Supplementary Symptom Intelligence",
    "16_top_detected_symptoms.png",
    [
        "281,446 eligible narratives.",
        "30,000 TF-IDF features.",
        "20 rule-based symptom categories.",
        "Revised pilot recall: 50%.",
        "Small reused pilot; independent generalization unverified.",
    ],
)


# Slide 10

slide = new_slide("Emerging Quality Alert Detection")

kpi(slide, "Volume anomalies",
    "1,425", 0.7, 1.7)

kpi(slide, "Sustained growth",
    "4,495", 4.75, 1.7)

kpi(slide, "Emerging clusters",
    "5,122", 8.8, 1.7)

kpi(slide, "Safety concentration",
    "988", 0.7, 3.6)

kpi(slide, "Distinct alerts",
    "10,900", 4.75, 3.6)

kpi(slide, "Alert episodes",
    "6,591", 8.8, 3.6)

textbox(
    slide,
    "Detection signals can overlap. Rules use historical "
    "windows and current-month evidence at alert availability.",
    0.75, 5.7, 11.9, 0.9,
    17, False, MUTED,
)


# Slide 11

slide = new_slide("Explainable Investigation Priorities")

kpi(slide, "P1 Critical review",
    "25", 0.7, 1.7, 2.85)

kpi(slide, "P2 High",
    "251", 3.75, 1.7, 2.85)

kpi(slide, "P3 Moderate",
    "1,279", 6.8, 1.7, 2.85)

kpi(slide, "P4 Watchlist",
    "9,345", 9.85, 1.7, 2.85)

bullet_panel(
    slide,
    [
        "Weighted score combines volume, growth, anomaly, reported severity and multiple signals.",
        "Independent safety-review routing is retained.",
        "The score is an interpretable index, not a recall probability.",
    ],
    y=3.65, h=2.95, font_size=18,
)


# Slide 12

chart_slide(
    "Retrospective Recall Validation",
    "23_recall_lead_time_distribution.png",
    [
        "577 associated alerts within 180 days.",
        "191 unique matched campaigns.",
        "125-day median earliest matching alert lead.",
        "Matching is not confirmation of the same mechanical defect.",
    ],
)


# Slide 13

chart_slide(
    "Equal-Budget Baseline Comparison",
    "24_alert_selection_baseline_comparison.png",
    [
        "Overall proposed association: 5.29%.",
        "Current-volume baseline: 4.83%.",
        "35 additional matched campaigns.",
        "2024 holdout: 4.78% versus 5.66%.",
        "No consistent superiority established.",
    ],
)


# Slide 14

slide = new_slide("Business Recommendations and Roadmap")

bullet_panel(slide, [
    "Retain simple complaint-volume benchmarks.",
    "Monitor emerging clusters and preserve independent safety review.",
    "Weeks 1-2: pilot preparation and review criteria.",
    "Weeks 3-6: shadow monitoring.",
    "Weeks 7-10: controlled investigations.",
    "Weeks 11-12: evaluate usefulness and adoption feasibility.",
], font_size=19)


# Slide 15

slide = new_slide("Conclusion and Limitations")

bullet_panel(slide, [
    "AQRI provides an interpretable quality investigation decision-support prototype.",
    "Broader historical campaign coverage was achieved, but holdout performance was mixed.",
    "Complaint reporting bias, exposure limitations and retrospective revisions remain important.",
    "Recall associations are not validated defect predictions.",
    "Prospective evaluation and qualified engineering review are required before adoption.",
], font_size=19)


assert len(prs.slides) == 15

pptx_path = (
    PRESENTATION / "business_presentation.pptx"
)

prs.save(str(pptx_path))

print("[CREATED]", pptx_path.relative_to(ROOT))


# ==========================================================
# FINAL OUTPUT VERIFICATION
# ==========================================================

expected = [
    REPORTS / "executive_summary.pdf",
    REPORTS / "technical_report.pdf",
    PRESENTATION / "business_presentation.pptx",
]

print("\n" + "=" * 60)
print("FINAL SUBMISSION DOCUMENTS")
print("=" * 60)

for path in expected:

    assert path.exists()

    assert path.stat().st_size > 0

    print(
        "[PASS]",
        path.relative_to(ROOT),
        f"({path.stat().st_size / 1024:,.1f} KiB)",
    )

print("\nPowerPoint slides:", len(prs.slides))

print("Existing analytical datasets remain unchanged.")

print("FINAL REPORT GENERATION COMPLETED")