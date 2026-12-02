"""
Automotive Quality Risk Intelligence
Interactive Business Intelligence Dashboard | V2.0

Run:
    streamlit run dashboard/app.py
"""

from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================================
# APPLICATION CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Automotive Quality Risk Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

CYAN = "#22D3EE"
BLUE = "#3B82F6"
TEAL = "#14B8A6"
ORANGE = "#F97316"
RED = "#F43F5E"
AMBER = "#FBBF24"
MUTED = "#94A3B8"

COLORS = [
    CYAN, BLUE, TEAL, ORANGE,
    AMBER, RED, "#A78BFA", "#EC4899"
]

PRIORITY_COLORS = {
    "P1_CRITICAL_REVIEW": RED,
    "P2_HIGH_PRIORITY": ORANGE,
    "P3_MODERATE_PRIORITY": AMBER,
    "P4_WATCHLIST": TEAL,
}

PRIORITY_LABELS = {
    "P1_CRITICAL_REVIEW": "P1 Critical",
    "P2_HIGH_PRIORITY": "P2 High",
    "P3_MODERATE_PRIORITY": "P3 Moderate",
    "P4_WATCHLIST": "P4 Watchlist",
}

METHOD_LABELS = {
    "CURRENT_VOLUME_BASELINE": "Current volume",
    "RECENT_VOLUME_BASELINE": "Recent volume",
    "PROPOSED_QUALITY_ALERTS": "Proposed alerts",
    "CURRENT_VOLUME_RANKING": "Volume ranking",
    "PROPOSED_PRIORITY_SCORE": "Priority score",
    "PROPOSED_SAFETY_FIRST": "Safety first",
}

SIGNAL_COLUMNS = {
    "volume_anomaly_signal": "Volume anomaly",
    "sustained_growth_signal": "Sustained growth",
    "emerging_cluster_signal": "Emerging cluster",
    "safety_concentration_signal": "Safety concentration",
}

SPLIT_LABELS = {
    "ALL": "All periods",
    "DEVELOPMENT": "2020–2022",
    "VALIDATION": "2023",
    "HOLDOUT": "2024 holdout",
}


# ==========================================================
# CUSTOM VISUAL DESIGN
# ==========================================================

st.markdown("""
<style>

.stApp {
    background: radial-gradient(
        ellipse at top right,
        #14243b 0%,
        #0b1120 45%
    );
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1700px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101b2d,
        #0b1120
    );
    border-right: 1px solid #253449;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2 {
    color: #22d3ee;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #142238,
        #101a2b
    );
    border: 1px solid #26364a;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #26364a;
    border-radius: 12px;
    overflow: hidden;
}

.hero {
    padding: 28px 30px;
    background: linear-gradient(
        110deg,
        #14263f,
        #132039,
        #103544
    );
    border: 1px solid #29445d;
    border-left: 4px solid #22d3ee;
    border-radius: 16px;
    margin-bottom: 24px;
}

.hero-tag {
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
    color: #22d3ee;
    margin-bottom: 10px;
}

.hero-title {
    font-size: 30px;
    font-weight: 750;
    color: #f1f5f9;
    line-height: 1.3;
}

.hero-description {
    color: #94a3b8;
    font-size: 14px;
    margin-top: 10px;
    line-height: 1.7;
}

.kpi-card {
    background: linear-gradient(
        145deg,
        #152238,
        #101928
    );
    border: 1px solid #29394f;
    border-radius: 14px;
    min-height: 125px;
    padding: 19px;
    margin-bottom: 12px;
}

.kpi-label {
    font-size: 11px;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1.3px;
    font-weight: 600;
}

.kpi-value {
    font-size: 30px;
    color: #f8fafc;
    font-weight: 750;
    margin-top: 10px;
}

.kpi-description {
    color: #94a3b8;
    font-size: 11px;
    margin-top: 8px;
}

.insight {
    background: #132136;
    border: 1px solid #29394f;
    border-left: 3px solid #22d3ee;
    padding: 18px;
    border-radius: 10px;
    margin-bottom: 12px;
    line-height: 1.7;
    font-size: 14px;
}

.section-label {
    color: #22d3ee;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-top: 18px;
    margin-bottom: 10px;
}

.stButton > button {
    border-radius: 9px;
    border: 1px solid #334155;
}

.stDownloadButton > button {
    border-radius: 9px;
    background-color: #123147;
    border-color: #22d3ee;
}

.block-container {padding-top: 2.4rem; max-width: 1580px;}
.hero {padding: 20px 24px; margin-bottom: 12px; position:relative; overflow:hidden;}
.hero-title {font-size: 28px; letter-spacing:-.7px;}
.hero-description {margin-top:6px; color:#b0bfd2;}
.kpi-card {height: 122px; min-height:122px; padding:14px 16px; margin-bottom:0; box-sizing:border-box;}
.kpi-label {font-size:10px; letter-spacing:1px;}
.kpi-value {font-size: clamp(22px,2.1vw,32px); margin-top:5px; line-height:1.2; font-variant-numeric:tabular-nums;}
.kpi-description {font-size:11px; margin-top:6px; line-height:1.25;}
.section-label {margin-top:12px; margin-bottom:4px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:10px 9px; border-radius:8px; width:100%; border:1px solid transparent;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#17334a; border-color:#28536a;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#182b40;}
[data-testid="stPlotlyChart"] {background:#101b2b; border:1px solid #26364a; border-radius:12px; padding:5px;}
[data-testid="stTabs"] [role="tab"] {padding: 10px 14px;}
.insight {min-height:110px; padding:14px;}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data(show_spinner=False)
def load_parquet(filename, columns=None):

    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}"
        )

    return pd.read_parquet(
        path,
        columns=columns
    )


@st.cache_data(show_spinner=False)
def load_csv(filename):

    path = REPORTS / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing report: {path}"
        )

    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_complaints():

    return load_parquet(
        "complaints_cleaned.parquet",
        [
            "complaint_id",
            "make",
            "model",
            "model_year",
            "complaint_received_date",
            "complaint_year",
            "reported_severe_outcome",
        ]
    )


@st.cache_data(show_spinner=False)
def load_families():

    return load_parquet(
        "complaint_family_analytics.parquet",
        [
            "complaint_id",
            "make",
            "model",
            "model_year",
            "component_family",
            "complaint_received_date",
            "complaint_year",
            "reported_severe_outcome",
            "reported_crash",
            "reported_fire",
            "reported_injuries",
            "reported_deaths",
        ]
    )


@st.cache_data(show_spinner=False)
def load_alerts():

    return load_parquet(
        "alert_validation_results.parquet"
    )


@st.cache_data(show_spinner=False)
def load_history():

    return load_parquet(
        "temporal_risk_features.parquet",
        [
            "group_id",
            "month_start",
            "complaint_count",
            "severe_complaint_count",
            "prior_12m_mean",
        ]
    )


# ==========================================================
# REUSABLE UI COMPONENTS
# ==========================================================

def hero(tag, title, description):

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-tag">{escape(tag)}</div>
            <div class="hero-title">{escape(title)}</div>
            <div class="hero-description">
                {escape(description)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(text):

    st.markdown(
        f'<div class="section-label">{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def kpi(label, value, description="", color=CYAN):
    # Single-line HTML avoids Markdown treating blank descriptions as code.
    detail = escape(str(description)) if description else "&nbsp;"
    st.markdown(
        f'<div class="kpi-card" style="border-top:3px solid {color}">'
        f'<div class="kpi-label">{escape(str(label))}</div>'
        f'<div class="kpi-value" style="color:{color}">{escape(str(value))}</div>'
        f'<div class="kpi-description">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def insight(title, text):

    st.markdown(
        f"""
        <div class="insight">
            <strong style="color:#22d3ee">
                {escape(title)}
            </strong><br>
            {escape(text)}
        </div>
        """,
        unsafe_allow_html=True,
    )


AXIS_LABELS = {
    "complaints": "Complaints", "component_family": "Component family",
    "severity_pct": "Reported severe share (%)", "month": "Complaint month",
    "month_start": "Observation month", "association_rate_pct": "Association rate (%)",
    "horizon_days": "Follow-up (days)", "lead_days": "Days before recall receipt",
    "count": "Count", "method_label": "Method", "period": "Period",
    "matching_level": "Matching specificity", "priority_level": "Priority",
    "unique_matched_campaigns": "Matched campaigns", "median_earliest_lead_days": "Median lead (days)",
    "vehicle": "Vehicle", "points": "Score points", "driver": "Score driver",
    "occurrences": "Signal occurrences", "signal": "Detection signal",
    "symptom_name": "Reported symptom", "affirmed_complaints": "Complaints with affirmed mentions",
}


def chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Arial", color="#E2E8F0", size=12),
        title_font=dict(size=15), title=dict(y=.98,yanchor="top"), height=height,
        margin=dict(l=35, r=35, t=85, b=65),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.01, x=0, yanchor="bottom"),
        hoverlabel=dict(bgcolor="#142238", font_size=13),
    )
    fig.update_xaxes(gridcolor="#243247", zerolinecolor="#243247", automargin=True)
    fig.update_yaxes(gridcolor="#243247", zerolinecolor="#243247", automargin=True)
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        if axis.title.text in AXIS_LABELS:
            axis.title.text = AXIS_LABELS[axis.title.text]
    for trace in fig.data:
        if trace.name in PRIORITY_LABELS:
            trace.name = PRIORITY_LABELS[trace.name]
        elif trace.name in ("COMPONENT_FAMILY", "VEHICLE_COHORT"):
            trace.name = trace.name.replace("_", " ").title()
        if trace.type == "bar" and trace.orientation == "h":
            fig.update_xaxes(rangemode="tozero")
            fig.update_yaxes(type="category", tickmode="linear", dtick=1)
    if fig.layout.coloraxis.colorbar.title.text in AXIS_LABELS:
        fig.layout.coloraxis.colorbar.title.text = AXIS_LABELS[fig.layout.coloraxis.colorbar.title.text]
    fig.update_layout(legend_title_text="")
    if any(t.type == "indicator" for t in fig.data):
        fig.update_layout(margin=dict(l=45,r=45,t=65,b=40))
    if any(t.type == "pie" for t in fig.data):
        fig.update_layout(legend=dict(y=-0.08,yanchor="top"), margin=dict(b=95))
    st.plotly_chart(fig, theme=None, use_container_width=True, config={
        "displaylogo": False, "scrollZoom": False,
        "toImageButtonOptions": {"format":"png", "scale":2},
    })


def download_table(data, filename):

    st.download_button(
        "Download filtered CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def safe_rate(numerator, denominator):

    return (
        100 * numerator / denominator
        if denominator
        else 0.0
    )


def component_summary(data):

    result = (
        data.groupby(
            "component_family",
            as_index=False,
        )
        .agg(
            complaints=("complaint_id", "nunique"),
            known_outcomes=(
                "reported_severe_outcome", "count"
            ),
            severe_reports=(
                "reported_severe_outcome", "sum"
            ),
        )
    )

    result["severity_pct"] = (
        100 * result["severe_reports"]
        / result["known_outcomes"].replace(0, np.nan)
    )

    return result.sort_values(
        "complaints",
        ascending=False,
    )


def reset_filters(prefix):

    for key in list(st.session_state):

        if key.startswith(prefix):
            del st.session_state[key]


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    st.markdown("## AQRI / 02")
    st.caption("QUALITY INTELLIGENCE • HISTORICAL STUDY")

    st.caption(
        "AUTOMOTIVE QUALITY RISK INTELLIGENCE"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Command Center",
            "Vehicle Quality Intelligence",
            "Emerging Risk Intelligence",
            "Recall Validation & Strategy",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### Study configuration")

    st.markdown(
        "**Complaint period:** 2020–2024"
    )

    st.markdown(
        "**Recall outcomes:** Through 2025"
    )

    st.markdown(
        "**Primary horizon:** 180 days"
    )

    st.markdown(
        "**Market:** United States"
    )

    st.divider()

    st.caption(
        "Data source: NHTSA public datasets"
    )

    st.caption(
        "The Developers Arena · Week 8 Capstone"
    )

    st.caption(
        "Historical analysis · Not a live monitoring system"
    )


# ==========================================================
# PAGE 1: EXECUTIVE COMMAND CENTER
# ==========================================================

def executive_page():

    hero(
        "01 / EXECUTIVE OVERVIEW",
        "Automotive Quality Command Center",
        "Monitor vehicle complaint trends, reported safety "
        "outcomes, emerging quality signals and historical "
        "recall associations.",
    )

    complaints = load_complaints()
    families = load_families()
    alerts = load_alerts()

    matches = load_parquet(
        "alert_recall_matches.parquet"
    )

    recalls = load_parquet(
        "recall_campaigns.parquet"
    )

    years = st.slider(
        "Complaint observation years",
        min_value=2020,
        max_value=2024,
        value=(2020, 2024),
        key="exec_years",
    )

    c = complaints.loc[
        complaints["complaint_year"].between(*years)
    ].copy()

    f = families.loc[
        families["complaint_year"].between(*years)
    ].copy()

    a = alerts.loc[
        alerts["month_start"].dt.year.between(*years)
    ].copy()

    r = recalls.loc[
        recalls["recall_report_received_date"]
        .dt.year.between(*years)
    ]

    matching = matches.loc[
        matches["matching_level"].eq("COMPONENT_FAMILY")
        & matches["lead_days"].between(1, 180)
        & matches["alert_id"].isin(a["alert_id"])
    ]

    campaign_leads = (
        matching.groupby("recall_campaign_id")
        ["lead_days"].max()
    )

    associated = int(
        a["matched_recall_180d"].sum()
    )

    rate = safe_rate(associated, len(a))

    row1 = st.columns(4)

    with row1[0]:
        kpi(
            "Unique complaints",
            f"{len(c):,}",
            "Complaint receipt period",
        )

    with row1[1]:
        kpi(
            "Recall campaigns",
            f"{len(r):,}",
            "Recall receipt period",
            BLUE,
        )

    with row1[2]:
        kpi(
            "Quality alerts",
            f"{len(a):,}",
            "Vehicle-component group-months",
            ORANGE,
        )

    with row1[3]:
        kpi(
            "Alerted groups",
            f"{a['group_id'].nunique():,}",
            "Distinct vehicle-component groups",
            TEAL,
        )

    row2 = st.columns(4)

    with row2[0]:
        kpi(
            "Associated alerts",
            f"{associated:,}",
            "Within 180 days",
            BLUE,
        )

    with row2[1]:
        kpi(
            "Matched campaigns",
            f"{len(campaign_leads):,}",
            "Unique subsequent campaigns",
        )

    with row2[2]:
        kpi(
            "Median earliest lead",
            (
                f"{campaign_leads.median():.0f} days"
                if len(campaign_leads)
                else "N/A"
            ),
            "Among matched campaigns",
            TEAL,
        )

    with row2[3]:
        kpi(
            "Recall association",
            f"{rate:.2f}%" if len(a) else "N/A",
            "Historical association rate",
            AMBER,
        )

    st.caption(f"Selected observation period: {years[0]}–{years[1]} · Subsequent recall outcomes may extend beyond the selected years.")
    section("COMPLAINT TRENDS")

    c["month"] = (
        c["complaint_received_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly = (
        c.groupby("month", as_index=False)
        .agg(
            complaints=("complaint_id", "nunique"),
            severe_reports=("reported_severe_outcome", "sum"),
        )
    )

    left, right = st.columns([2, 1])

    with left:

        trend_metric = st.radio("Trend metric", ["complaints", "severe_reports"], horizontal=True, format_func=lambda x: {"complaints":"All complaints", "severe_reports":"Severe reports"}[x])
        fig = px.area(
            monthly,
            x="month",
            y=trend_metric,
            labels={"severe_reports":"Severe reports"},
            title="Monthly vehicle complaint trends",
            color_discrete_sequence=[CYAN],
        )

        fig.update_traces(
            line=dict(width=2.5),
            fillcolor="rgba(34,211,238,0.12)",
        )

        fig.update_xaxes(
            rangeslider_visible=True
        )

        chart(fig, 420)

    with right:

        severity = (
            c["reported_severe_outcome"]
            .map({
                0: "No severe outcome reported",
                1: "Severe outcome reported",
            })
            .fillna("Unknown")
            .value_counts()
            .rename_axis("outcome")
            .reset_index(name="complaints")
        )

        fig = px.pie(
            severity,
            names="outcome",
            values="complaints",
            hole=0.72,
            title="Reported severity",
            color_discrete_sequence=[
                TEAL, RED, MUTED
            ],
        )

        fig.add_annotation(text=f"<b>{len(c):,}</b><br>Complaints", x=.5,y=.5, showarrow=False, font_size=15)
        chart(fig, 420)

    section("COMPONENT INTELLIGENCE")

    summary = component_summary(f)

    left, right = st.columns(2)

    with left:

        fig = px.treemap(
            summary,
            path=["component_family"],
            values="complaints",
            color="severity_pct",
            color_continuous_scale=[
                "#103E52",
                "#22D3EE",
                "#FBBF24",
                "#F43F5E",
            ],
            title="Complaint concentration by component",
            hover_data=[
                "complaints",
                "severe_reports",
                "severity_pct",
            ],
        )

        chart(fig, 450)

    with right:

        eligible = summary.loc[
            summary["complaints"].ge(1000)
            & ~summary["component_family"].isin(
                ["UNKNOWN", "FIRE RELATED", "ROLLOVER"]
            )
        ]

        fig = px.scatter(
            eligible,
            x="complaints",
            y="severity_pct",
            size="complaints",
            color="severity_pct",
            hover_name="component_family",
            title="Complaint volume versus reported severity",
            color_continuous_scale="Turbo",
            size_max=50,
        )

        fig.update_yaxes(
            ticksuffix="%"
        )

        chart(fig, 450)

    annual = r.assign(year=r["recall_report_received_date"].dt.year).groupby("year").size().reset_index(name="campaigns")
    fig = px.bar(annual, x="year", y="campaigns", text_auto=True, title="Annual recall campaigns by receipt year", labels={"year":"Receipt year","campaigns":"Campaigns"}, color_discrete_sequence=[BLUE])
    fig.update_xaxes(dtick=1)
    chart(fig, 280)
    section("EXECUTIVE FINDINGS · FULL STUDY")

    left, right = st.columns(2)

    with left:

        insight(
            "Early-warning opportunity",
            "191 unique recall campaigns were preceded "
            "by matching quality alerts within 180 days.",
        )

        insight(
            "Broader campaign coverage",
            "The proposed alert selection covered 191 "
            "campaigns versus 156 for current-volume "
            "selection at equal workload.",
        )

    with right:

        insight(
            "Performance trade-off",
            "The proposed system's 2024 association "
            "rate was 4.78%, below the current-volume "
            "baseline of 5.66%.",
        )

        insight(
            "Decision-support role",
            "Safety review, complaint volume and "
            "engineering judgment should complement "
            "the numerical priority score.",
        )

    st.caption(
        "Complaint counts are reported events, not "
        "exposure-adjusted vehicle reliability rates. "
        "Component memberships may overlap."
    )


# ==========================================================
# PAGE 2: VEHICLE QUALITY INTELLIGENCE
# ==========================================================

def vehicle_page():

    hero(
        "02 / VEHICLE QUALITY",
        "Vehicle & Component Intelligence",
        "Explore complaint concentrations and reported "
        "outcomes across vehicle makes, models and "
        "automotive systems.",
    )

    data = load_families()

    st.button(
        "Reset vehicle filters",
        on_click=reset_filters,
        args=("vehicle_",),
    )

    filters = st.columns(3)

    with filters[0]:

        makes = st.multiselect(
            "Vehicle make",
            sorted(data["make"].dropna().unique()),
            key="vehicle_make",
        )

    filtered = (
        data.loc[data["make"].isin(makes)]
        if makes
        else data.copy()
    )

    with filters[1]:

        models = st.multiselect(
            "Vehicle model",
            sorted(
                filtered["model"].dropna().unique()
            ),
            key="vehicle_model",
        )

    if models:

        filtered = filtered.loc[
            filtered["model"].isin(models)
        ]

    with filters[2]:

        model_years = st.multiselect(
            "Model year",
            sorted(
                int(y)
                for y in filtered[
                    "model_year"
                ].dropna().unique()
            ),
            key="vehicle_model_year",
        )

    if model_years:

        filtered = filtered.loc[
            filtered["model_year"].isin(model_years)
        ]

    filters2 = st.columns(3)

    with filters2[0]:

        years = st.slider(
            "Complaint years",
            2020,
            2024,
            (2020, 2024),
            key="vehicle_years",
        )

    with filters2[1]:

        components = st.multiselect(
            "Component family",
            sorted(
                filtered["component_family"]
                .dropna().unique()
            ),
            key="vehicle_components",
        )

    with filters2[2]:

        severity = st.selectbox(
            "Reported severity",
            [
                "All complaints",
                "Severe outcome reported",
                "No severe outcome reported",
            ],
            key="vehicle_severity",
        )

    filtered = filtered.loc[
        filtered["complaint_year"].between(*years)
    ]

    if components:

        filtered = filtered.loc[
            filtered["component_family"].isin(components)
        ]

    if severity == "Severe outcome reported":

        filtered = filtered.loc[
            filtered["reported_severe_outcome"].eq(1)
        ]

    elif severity == "No severe outcome reported":

        filtered = filtered.loc[
            filtered["reported_severe_outcome"].eq(0)
        ]

    if filtered.empty:

        st.warning(
            "No records match the selected filters."
        )

        return

    unique = filtered.drop_duplicates(
        "complaint_id"
    )

    severe = int(
        unique["reported_severe_outcome"].sum()
    )

    known = int(
        unique["reported_severe_outcome"].notna().sum()
    )

    cols = st.columns(4)

    with cols[0]:
        kpi(
            "Unique complaints",
            f"{len(unique):,}"
        )

    with cols[1]:
        kpi(
            "Component memberships",
            f"{len(filtered):,}",
            "Overlapping categories",
            BLUE,
        )

    with cols[2]:
        kpi(
            "Severe reports",
            f"{severe:,}",
            "Unique complaints",
            RED,
        )

    with cols[3]:
        kpi(
            "Reported severe share",
            (
                f"{safe_rate(severe, known):.2f}%"
                if known
                else "N/A"
            ),
            "Known outcome denominator",
            AMBER,
        )

    summary = component_summary(filtered)

    tab1, tab2, tab3 = st.tabs([
        "Component analysis",
        "Vehicle trends",
        "Safety outcomes",
    ])

    with tab1:
        metric = st.radio("Component ranking metric", ["complaints", "severe_reports", "severity_pct"], horizontal=True, format_func=lambda x: {"complaints":"Complaint volume", "severe_reports":"Severe reports", "severity_pct":"Reported severe share"}[x])
        top = summary.dropna(subset=[metric]).nlargest(15, metric).sort_values(metric)
        fig = px.bar(top, x=metric, y="component_family", orientation="h", color_discrete_sequence=[CYAN], text_auto=".2f" if metric=="severity_pct" else ",.0f", hover_data=["complaints","severe_reports","known_outcomes"], title="Top 15 component families")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, max(float(top[metric].max())*1.2,1)] if len(top) else [0,1], ticksuffix="%" if metric=="severity_pct" else "")
        chart(fig, 490)
        pareto = summary[["component_family","complaints"]].head(10).copy()
        if len(summary)>10:
            pareto = pd.concat([pareto, pd.DataFrame({"component_family":["Remaining families"],"complaints":[summary.iloc[10:]["complaints"].sum()]})],ignore_index=True)
        pareto["cumulative_pct"] = 100*pareto["complaints"].cumsum()/pareto["complaints"].sum()
        fig = go.Figure()
        fig.add_bar(x=pareto.component_family,y=pareto.complaints,name="Complaint memberships",marker_color=BLUE)
        fig.add_scatter(x=pareto.component_family,y=pareto.cumulative_pct,name="Cumulative share",yaxis="y2",mode="lines+markers",line=dict(color=AMBER,width=3))
        fig.update_layout(title="Component Pareto • top 10 plus remaining families",yaxis_title="Complaint memberships",yaxis2=dict(overlaying="y",side="right",range=[0,105],ticksuffix="%",showgrid=False))
        fig.update_xaxes(tickangle=-25)
        chart(fig, 420)


    with tab2:

        monthly = unique.copy()

        monthly["month"] = (
            monthly["complaint_received_date"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        trend = (
            monthly.groupby("month", as_index=False)
            ["complaint_id"].nunique()
            .rename(
                columns={"complaint_id": "complaints"}
            )
        )

        fig = px.line(
            trend,
            x="month",
            y="complaints",
            markers=True,
            title="Filtered monthly complaint trend",
            color_discrete_sequence=[CYAN],
        )

        fig.update_xaxes(
            rangeslider_visible=True
        )

        chart(fig, 420)

        vehicle_counts = (
            unique.groupby(
                ["make", "model"],
                as_index=False,
            )["complaint_id"]
            .nunique()
            .rename(
                columns={
                    "complaint_id": "complaints"
                }
            )
            .nlargest(20, "complaints")
        )

        vehicle_counts["vehicle"] = (
            vehicle_counts["make"]
            + " "
            + vehicle_counts["model"]
        )

        fig = px.bar(
            vehicle_counts.sort_values("complaints"),
            x="complaints",
            y="vehicle",
            orientation="h",
            title="Top vehicle make-model combinations",
            color="complaints",
            color_continuous_scale="Blues",
        )

        chart(fig, 550)
        brands = unique.groupby("make")["complaint_id"].nunique().nlargest(5).index.tolist()
        compare = st.multiselect("Compare vehicle makes", sorted(unique["make"].dropna().unique()), default=brands[:3], key="vehicle_compare")
        if compare:
            comp = monthly.loc[monthly.make.isin(compare)].groupby(["month","make"])["complaint_id"].nunique().unstack(fill_value=0).reindex(pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01",freq="MS"),fill_value=0)
            comp.index.name="month"
            chart(px.line(comp.reset_index(),x="month",y=comp.columns.tolist(),title="Complaint volume comparison • selected makes"),380)

    with tab3:

        rows = []

        top_components = summary.head(15)[
            "component_family"
        ]

        for family, group in filtered.loc[
            filtered["component_family"].isin(
                top_components
            )
        ].groupby("component_family"):

            outcomes = {
                "Crash": group["reported_crash"].eq(1),
                "Fire": group["reported_fire"].eq(1),
                "Injury": group["reported_injuries"].gt(0),
                "Fatal outcome": group["reported_deaths"].gt(0),
            }

            for outcome, mask in outcomes.items():

                rows.append({
                    "component": family,
                    "outcome": outcome,
                    "reported_complaints": int(mask.sum()),
                })

        heatmap = pd.DataFrame(rows).pivot(
            index="component",
            columns="outcome",
            values="reported_complaints",
        )

        view = st.radio("Heatmap measure", ["Reported counts", "Share of known reports (%)"], horizontal=True)
        if view != "Reported counts":
            denominator = filtered.groupby("component_family").agg(Crash=("reported_crash","count"), Fire=("reported_fire","count"), Injury=("reported_injuries","count"), **{"Fatal outcome":("reported_deaths","count")})
            heatmap = 100*heatmap/denominator.reindex(index=heatmap.index,columns=heatmap.columns).replace(0,np.nan)
        fig = px.imshow(
            heatmap,
            aspect="auto",
            text_auto=".1f" if view != "Reported counts" else True,
            color_continuous_scale="YlOrRd",
            title="Reported safety outcomes by component",
        )

        chart(fig, 520)

        st.caption(
            "Outcome categories may overlap. Counts "
            "represent complaints reporting an outcome, "
            "not independently verified incidents."
        )

    section("COMPONENT SUMMARY")

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "component_family": "Component family",
            "complaints": st.column_config.NumberColumn("Complaints",format="%d"),
            "known_outcomes": "Known outcomes",
            "severe_reports": "Severe reports",
            "severity_pct": st.column_config.NumberColumn(
                "Reported severe share",
                format="%.2f%%",
            )
        },
    )

    download_table(
        summary,
        "filtered_component_summary.csv",
    )

    symptom_path = REPORTS / "symptom_frequency_summary.csv"

    if symptom_path.exists():

        with st.expander(
            "Supplementary symptom intelligence — full study"
        ):

            symptoms = load_csv(
                "symptom_frequency_summary.csv"
            )

            top = symptoms.nlargest(12,"affirmed_complaints").sort_values("affirmed_complaints")
            chart(px.bar(top,x="affirmed_complaints",y="symptom_name",orientation="h",text_auto=True,title="Most frequently detected affirmed symptoms",color_discrete_sequence=[TEAL]),440)
            st.dataframe(
                symptoms,
                hide_index=True,
                use_container_width=True,
            )

            st.caption(
                "Rule-based symptom extraction is "
                "supplementary. These are full-study "
                "results and do not respond to vehicle "
                "filters. Extraction recall was limited "
                "in the development pilot."
            )


# ==========================================================
# PAGE 3: EMERGING RISK INTELLIGENCE
# ==========================================================

def risk_page():

    hero(
        "03 / RISK INTELLIGENCE",
        "Emerging Quality Risk Command Center",
        "Investigate detected quality alerts, review "
        "risk-score contributions and explore historical "
        "vehicle-component complaint patterns.",
    )

    alerts = load_alerts()

    st.button(
        "Reset investigation filters",
        on_click=reset_filters,
        args=("risk_",),
    )

    cols = st.columns(4)

    with cols[0]:

        years = st.slider(
            "Observation years",
            2020,
            2024,
            (2020, 2024),
            key="risk_years",
        )

    with cols[1]:

        priorities = st.multiselect(
            "Priority",
            list(PRIORITY_COLORS),
            format_func=lambda x: PRIORITY_LABELS[x],
            key="risk_priority",
        )

    with cols[2]:

        makes = st.multiselect(
            "Vehicle make",
            sorted(alerts["make"].unique()),
            key="risk_make",
        )

    with cols[3]:

        score_range = st.slider(
            "Priority score",
            0,
            100,
            (0, 100),
            key="risk_score",
        )

    filtered = alerts.loc[
        alerts["month_start"].dt.year.between(*years)
        & alerts["quality_priority_score"].between(
            *score_range
        )
    ].copy()

    if priorities:

        filtered = filtered.loc[
            filtered["priority_level"].isin(priorities)
        ]

    if makes:

        filtered = filtered.loc[
            filtered["make"].isin(makes)
        ]

    cols2 = st.columns(3)

    with cols2[0]:

        components = st.multiselect(
            "Component family",
            sorted(filtered["component_family"].unique()),
            key="risk_component",
        )

    with cols2[1]:

        search = st.text_input(
            "Search vehicle or component",
            key="risk_search",
            placeholder="e.g. HONDA CIVIC",
        )

    with cols2[2]:

        safety_only = st.checkbox(
            "Safety-review alerts only",
            key="risk_safety",
        )

    if components:

        filtered = filtered.loc[
            filtered["component_family"].isin(components)
        ]

    if search.strip():

        combined = (
            filtered["make"].astype(str)
            + " "
            + filtered["model"].astype(str)
            + " "
            + filtered["component_family"].astype(str)
        )

        filtered = filtered.loc[
            combined.str.contains(
                search.strip(),
                case=False,
                regex=False,
            )
        ]

    if safety_only:

        filtered = filtered.loc[
            filtered["safety_review_required"]
        ]

    if filtered.empty:

        st.warning("No alerts match the filters.")

        return

    cards = st.columns(4)

    for col, priority in zip(cards, PRIORITY_COLORS):

        with col:

            count = int(
                filtered["priority_level"].eq(priority).sum()
            )

            kpi(
                PRIORITY_LABELS[priority],
                f"{count:,}",
                "Filtered alert count",
                PRIORITY_COLORS[priority],
            )

    cards2 = st.columns(4)

    with cards2[0]:
        kpi(
            "Selected alerts",
            f"{len(filtered):,}",
        )

    with cards2[1]:
        kpi(
            "Mean priority score",
            f"{filtered['quality_priority_score'].mean():.1f}",
            "Heuristic index / 100",
            BLUE,
        )

    with cards2[2]:
        kpi(
            "Safety review required",
            f"{filtered['safety_review_required'].sum():,}",
            "Alert group-months",
            RED,
        )

    with cards2[3]:
        kpi(
            "Unique alerted groups",
            f"{filtered['group_id'].nunique():,}",
            color=TEAL,
        )

    st.caption(f"Showing {len(filtered):,} of {len(alerts):,} alerts · {years[0]}–{years[1]} · Scores {score_range[0]}–{score_range[1]}")
    section("RISK MONITORING")
    with st.expander("Priority mix and score distribution", expanded=False):
        l,r = st.columns(2)
        with l:
            mix = filtered.priority_level.value_counts().rename_axis("priority").reset_index(name="alerts")
            mix["label"] = mix.priority.map(PRIORITY_LABELS)
            chart(px.pie(mix,names="label",values="alerts",hole=.65,color="priority",color_discrete_map=PRIORITY_COLORS,title="Priority mix"),320)
        with r:
            chart(px.histogram(filtered,x="quality_priority_score",nbins=25,title="Priority index distribution",labels={"quality_priority_score":"Priority index / 100"},color_discrete_sequence=[CYAN]),320)

    left, right = st.columns(2)

    with left:

        trend = (
            filtered.groupby(
                ["month_start", "priority_level"],
                as_index=False,
            )
            .size()
            .rename(columns={"size": "alerts"})
        )

        fig = px.bar(
            trend,
            x="month_start",
            y="alerts",
            color="priority_level",
            color_discrete_map=PRIORITY_COLORS,
            title="Monthly alerts by investigation priority",
        )

        chart(fig, 420)

    with right:

        signals = pd.DataFrame({
            "signal": list(SIGNAL_COLUMNS.values()),
            "occurrences": [
                int(filtered[column].sum())
                for column in SIGNAL_COLUMNS
            ],
        })

        fig = px.bar(
            signals.sort_values("occurrences"),
            x="occurrences",
            y="signal",
            orientation="h",
            color="occurrences",
            color_continuous_scale="Teal",
            title="Detection signal distribution",
        )

        chart(fig, 420)

    section("INVESTIGATION QUEUE")

    ordering = st.selectbox(
        "Investigation ordering",
        [
            "Latest month — safety first",
            "Highest priority score",
            "Highest complaint volume",
        ],
        key="risk_order",
    )

    if ordering == "Latest month — safety first":

        queue = filtered.sort_values(
            [
                "alert_available_date",
                "monthly_investigation_rank",
            ],
            ascending=[False, True],
        )

    elif ordering == "Highest priority score":

        queue = filtered.sort_values(
            "quality_priority_score",
            ascending=False,
        )

    else:

        queue = filtered.sort_values(
            "complaint_count",
            ascending=False,
        )

    queue_columns = [
        "availability_month",
        "make",
        "model",
        "model_year",
        "component_family",
        "complaint_count",
        "severe_complaint_count",
        "quality_priority_score",
        "priority_level",
        "review_route",
    ]

    display_queue = queue[queue_columns].copy()
    display_queue["priority_level"] = display_queue.priority_level.map(PRIORITY_LABELS)
    display_queue["review_route"] = display_queue.review_route.str.replace("_"," ").str.title()
    st.dataframe(
        display_queue,
        hide_index=True,
        use_container_width=True,
        height=420,
        column_config={
            "availability_month": "Month", "make": "Make", "model": "Model", "model_year": "Model year",
            "component_family": "Component", "complaint_count": "Complaints", "severe_complaint_count": "Severe reports",
            "priority_level": "Priority", "review_route": "Review route",
            "quality_priority_score":
                st.column_config.ProgressColumn(
                    "Priority score",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                )
        },
    )

    download_table(
        queue[queue_columns],
        "quality_investigation_queue.csv",
    )

    section("INDIVIDUAL ALERT INSPECTION")

    options = queue.copy()

    labels = dict(zip(
        options["alert_id"],
        (
            options["make"].astype(str)
            + " "
            + options["model"].astype(str)
            + " | "
            + options["model_year"].astype(str)
            + " | "
            + options["component_family"].astype(str)
            + " | "
            + options["availability_month"].astype(str)
        ),
    ))

    selected_id = st.selectbox(
        "Search and inspect any filtered alert",
        options=list(labels),
        format_func=lambda x: labels[x],
        key="risk_alert_selection",
    )

    row = options.loc[
        options["alert_id"].eq(selected_id)
    ].iloc[0]

    left, right = st.columns([1, 2])

    with left:

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=float(row["quality_priority_score"]),
                number={"suffix": " / 100", "font": {"size": 28}},
                domain={"x":[0.08,0.92],"y":[0.05,0.95]},
                title={"text": "Priority index"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": CYAN},
                    "steps": [
                        {
                            "range": [0, 40],
                            "color": "#164E63",
                        },
                        {
                            "range": [40, 60],
                            "color": "#854D0E",
                        },
                        {
                            "range": [60, 80],
                            "color": "#9A3412",
                        },
                        {
                            "range": [80, 100],
                            "color": "#881337",
                        },
                    ],
                },
            )
        )

        chart(fig, 320)

        st.write(
            "**Priority:**",
            PRIORITY_LABELS.get(
                row["priority_level"],
                row["priority_level"],
            ),
        )

        st.write(
            "**Review route:**",
            str(row["review_route"]).replace("_", " ").title(),
        )

        st.write(
            "**Available scoring weight:**",
            f"{row['available_score_weight_pct']:.1f}%",
        )

    with right:

        contributions = pd.DataFrame({
            "driver": [
                "Current volume",
                "Recent volume",
                "Anomaly",
                "Growth",
                "Reported severity",
                "Multiple signals",
            ],
            "points": [
                row["current_volume_points"],
                row["recent_volume_points"],
                row["anomaly_points"],
                row["growth_points"],
                row["severity_points"],
                row["multiple_signals_points"],
            ],
        })

        fig = px.bar(
            contributions.sort_values("points"),
            x="points",
            y="driver",
            orientation="h",
            color="points",
            color_continuous_scale="Teal",
            title="Explainable priority-score contributions",
        )

        fig.update_traces(texttemplate="%{x:.1f}",textposition="outside",cliponaxis=False)
        chart(fig, 320)

    if not row["complete_scoring_evidence"]:
        st.warning("Some scoring evidence is unavailable. Missing inputs may affect this priority index.")
    insight(
        "Why this alert was generated",
        str(row["score_explanation"]),
    )

    history = load_history()

    group_history = history.loc[
        history["group_id"].eq(row["group_id"])
        & history["month_start"].le(row["month_start"])
    ].sort_values("month_start")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=group_history["month_start"],
            y=group_history["complaint_count"],
            name="Monthly complaints",
            marker_color=BLUE,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=group_history["month_start"],
            y=group_history["prior_12m_mean"],
            name="Prior 12-month mean",
            line=dict(
                color=AMBER,
                width=2.5,
            ),
        )
    )

    fig.update_layout(
        title="Complaint history available at the selected alert"
    )

    chart(fig, 420)

    with st.expander(
        "Retrospective outcome — not available when alert was generated"
    ):

        st.write(
            "180-day matching recall:",
            (
                "Associated"
                if row["matched_recall_180d"]
                else "No matching recall observed"
            ),
        )

        if pd.notna(row["nearest_future_recall_days"]):

            st.write(
                "Nearest subsequent matching recall:",
                f"{int(row['nearest_future_recall_days'])} days",
            )

        st.write(
            "Previous matching recall:",
            (
                "Yes"
                if row["has_previous_matched_recall"]
                else "None observed since 2010"
            ),
        )

    st.caption(
        "The priority index is a heuristic investigation "
        "score, not a probability of recall or vehicle failure."
    )


# ==========================================================
# PAGE 4: RECALL VALIDATION & STRATEGY
# ==========================================================

def validation_page():

    hero(
        "04 / VALIDATION & STRATEGY",
        "Recall Validation & Business Strategy",
        "Evaluate historical early-warning associations, "
        "compare equal-budget alternatives and translate "
        "analytical findings into investigation decisions.",
    )

    horizon_data = load_csv(
        "recall_horizon_metrics.csv"
    )

    baseline = load_csv(
        "baseline_comparison_metrics.csv"
    )

    matches = load_parquet(
        "alert_recall_matches.parquet"
    )

    alerts = load_alerts()

    cols = st.columns(3)

    with cols[0]:

        horizon = st.select_slider(
            "Evaluation horizon",
            options=[30, 90, 180, 365],
            value=180,
            format_func=lambda x: f"{x} days",
        )

    with cols[1]:

        matching_level = st.selectbox(
            "Matching specificity",
            [
                "COMPONENT_FAMILY",
                "VEHICLE_COHORT",
            ],
            format_func=lambda x: (
                "Component-family matching"
                if x == "COMPONENT_FAMILY"
                else "Vehicle-cohort matching"
            ),
        )

    with cols[2]:

        split = st.selectbox(
            "Observation period",
            list(SPLIT_LABELS),
            format_func=lambda x: SPLIT_LABELS[x],
        )

    selected = horizon_data.loc[
        horizon_data["horizon_days"].eq(horizon)
        & horizon_data["matching_level"].eq(
            matching_level
        )
        & horizon_data["temporal_split"].eq(split)
    ].iloc[0]

    prefix = (
        "matched_recall"
        if matching_level == "COMPONENT_FAMILY"
        else "cohort_matched_recall"
    )

    eligible = alerts.loc[
        alerts[f"complete_followup_{horizon}d"]
    ]

    if split != "ALL":

        eligible = eligible.loc[
            eligible["temporal_split"].eq(split)
        ]

    eligible_ids = eligible.loc[
        eligible[f"{prefix}_{horizon}d"]
        .fillna(False),
        "alert_id",
    ]

    selected_matches = matches.loc[
        matches["matching_level"].eq(matching_level)
        & matches["lead_days"].between(1, horizon)
        & matches["alert_id"].isin(eligible_ids)
    ]

    leads = selected_matches.groupby(
        "recall_campaign_id"
    )["lead_days"].max()

    cards = st.columns(4)

    with cards[0]:
        kpi(
            "Evaluated alerts",
            f"{int(selected.complete_followup):,}",
            "Complete follow-up",
        )

    with cards[1]:
        kpi(
            "Associated alerts",
            f"{int(selected.associated_observations):,}",
            color=BLUE,
        )

    with cards[2]:
        kpi(
            "Association rate",
            f"{selected.association_rate_pct:.2f}%",
            color=TEAL,
        )

    with cards[3]:
        kpi(
            "Matched campaigns",
            f"{len(leads):,}",
            "Selected complete-follow-up alerts",
            AMBER,
        )

    if selected.right_censored:

        st.info(
            f"{int(selected.right_censored)} observations "
            "were excluded because their full evaluation "
            "horizon extends beyond the outcome cutoff."
        )

    left, right = st.columns(2)

    with left:

        curve = horizon_data.loc[
            horizon_data["temporal_split"].eq(split)
        ].copy()

        fig = px.line(
            curve,
            x="horizon_days",
            y="association_rate_pct",
            color="matching_level",
            markers=True,
            title="Recall association by follow-up horizon",
            color_discrete_sequence=[CYAN, ORANGE],
        )

        fig.update_yaxes(ticksuffix="%")

        chart(fig, 420)

    with right:

        if len(leads):

            fig = px.histogram(
                leads.rename("lead_days").reset_index(),
                x="lead_days",
                nbins=15,
                title="Campaign-level earliest alert lead time",
                color_discrete_sequence=[BLUE],
            )

            fig.add_vline(
                x=float(leads.median()),
                line_dash="dash",
                line_color=AMBER,
                annotation_text=(
                    f"Median: {leads.median():.0f} days"
                ),
            )

            chart(fig, 420)

        else:

            st.info(
                "No matching campaigns for this selection."
            )

    section("EQUAL-BUDGET PERFORMANCE COMPARISON")
    st.caption("Full-study benchmark findings (fixed 180-day family matching; independent of the filters above).")
    cols = st.columns(4)
    allsel = baseline.loc[baseline.experiment.eq("ALERT_SELECTION")].set_index(["method","temporal_split"])
    p = allsel.loc[("PROPOSED_QUALITY_ALERTS","ALL")]; b = allsel.loc[("CURRENT_VOLUME_BASELINE","ALL")]
    ph = allsel.loc[("PROPOSED_QUALITY_ALERTS","HOLDOUT")]; bh = allsel.loc[("CURRENT_VOLUME_BASELINE","HOLDOUT")]
    with cols[0]: kpi("Overall relative lift",f"{(p.association_rate_pct/b.association_rate_pct-1)*100:+.2f}%","Versus current volume",TEAL)
    with cols[1]: kpi("Additional campaigns",f"{int(p.unique_matched_campaigns-b.unique_matched_campaigns):+d}","Equal selection workload",CYAN)
    with cols[2]: kpi("2024 rate difference",f"{ph.association_rate_pct-bh.association_rate_pct:+.2f} pp","Versus current volume",ORANGE)
    with cols[3]: kpi("Median earliest lead",f"{p.median_earliest_lead_days:g} days","Matched campaigns only",BLUE)

    st.caption(
        "Baseline experiments use the fixed primary "
        "180-day component-family outcome."
    )

    experiment = st.radio(
        "Comparison experiment",
        [
            "ALERT_SELECTION",
            "INVESTIGATION_RANKING",
        ],
        horizontal=True,
        format_func=lambda x: (
            "Alert selection"
            if x == "ALERT_SELECTION"
            else "Investigation ranking"
        ),
    )

    comparison = baseline.loc[
        baseline["experiment"].eq(experiment)
        & baseline["temporal_split"].isin(
            ["ALL", "HOLDOUT"]
        )
    ].copy()

    comparison["method_label"] = (
        comparison["method"].map(METHOD_LABELS)
    )

    comparison["period"] = (
        comparison["temporal_split"].map(SPLIT_LABELS)
    )

    metric = st.radio(
        "Comparison metric",
        [
            "association_rate_pct",
            "unique_matched_campaigns",
            "median_earliest_lead_days",
        ],
        horizontal=True,
        format_func=lambda x: {
            "association_rate_pct": "Association rate",
            "unique_matched_campaigns": "Campaign coverage count",
            "median_earliest_lead_days": "Median lead time",
        }[x],
    )

    fig = px.bar(
        comparison,
        x="method_label",
        y=metric,
        color="period",
        barmode="group",
        text_auto=".2f" if metric == "association_rate_pct"
        else ".0f",
        title="Overall performance versus 2024 holdout",
        color_discrete_sequence=[BLUE, TEAL],
    )

    if metric == "association_rate_pct":

        fig.update_yaxes(
            ticksuffix="%"
        )

    chart(fig, 440)

    st.dataframe(
        comparison[
            [
                "method_label",
                "period",
                "selected_observations",
                "recall_associated_observations",
                "association_rate_pct",
                "unique_matched_campaigns",
                "median_earliest_lead_days",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    section("BUSINESS RECOMMENDATIONS")

    left, right = st.columns(2)

    with left:

        insight(
            "01 — Retain a volume benchmark",
            "Use complaint-volume ranking as a simple "
            "operational reference. Its overall ranking "
            "association rate exceeded the numerical "
            "priority score.",
        )

        insight(
            "02 — Prioritize emerging clusters",
            "The emerging-cluster signal had a 6.66% "
            "historical 180-day association rate, the "
            "highest observed among the four signals.",
        )

    with right:

        insight(
            "03 — Preserve safety-first review",
            "Safety-first ranking covered 57 campaigns "
            "overall and performed well in the 2024 "
            "holdout. Serious reported outcomes deserve "
            "review independently of recall associations.",
        )

        insight(
            "04 — Pilot before deployment",
            "Run prospective evaluation alongside existing "
            "quality operations before adopting thresholds "
            "or claiming operational savings.",
        )

    section("PROPOSED IMPLEMENTATION ROADMAP")

    roadmap = pd.DataFrame([
        {
            "Phase": "1. Pilot preparation",
            "Period": "Weeks 1–2",
            "Owner": "Quality analytics",
            "Action": "Verify inputs and agree review criteria",
            "Success measure": "Data quality and coverage",
        },
        {
            "Phase": "2. Shadow monitoring",
            "Period": "Weeks 3–6",
            "Owner": "Quality engineering",
            "Action": "Compare alerts with existing review queues",
            "Success measure": "Review workload and usefulness",
        },
        {
            "Phase": "3. Controlled review",
            "Period": "Weeks 7–10",
            "Owner": "Product safety team",
            "Action": "Investigate selected alerts",
            "Success measure": "Time to review and findings",
        },
        {
            "Phase": "4. Evaluate and refine",
            "Period": "Weeks 11–12",
            "Owner": "Quality leadership",
            "Action": "Assess results and decide next steps",
            "Success measure": "Prospective business value",
        },
    ])

    for cols, start in [(st.columns(2),0),(st.columns(2),2)]:
        for col, (_, phase) in zip(cols, roadmap.iloc[start:start+2].iterrows()):
            with col:
                insight(f"{phase['Phase']} · {phase['Period']}", f"{phase['Action']} | Owner: {phase['Owner']} | Measure: {phase['Success measure']}")
    with st.expander("Implementation plan table"):
        st.dataframe(roadmap,hide_index=True,use_container_width=True)

    st.caption(
        "Illustrative implementation plan; timelines, "
        "staffing and review capacity require business approval."
    )

    with st.expander(
        "Methodology and analytical limitations"
    ):

        st.markdown("""
- Recall matching requires strict temporal ordering.
- A matching vehicle-component family does not
  establish an identical mechanical defect.
- Recall receipt is not necessarily the date of
  first defect discovery or manufacturer awareness.
- Unmatched alerts are not confirmed false positives.
- Complaint counts lack vehicle-exposure denominators.
- Historical records may contain retrospective revisions.
- Holdout-period aggregate data was previously
  examined during descriptive analysis.
- The risk score is heuristic, not a calibrated
  recall probability.
- No prospective deployment or financial savings
  have been established.
        """)


# ==========================================================
# APPLICATION ROUTING
# ==========================================================

try:

    if page == "Executive Command Center":

        executive_page()

    elif page == "Vehicle Quality Intelligence":

        vehicle_page()

    elif page == "Emerging Risk Intelligence":

        risk_page()

    else:

        validation_page()

except FileNotFoundError as error:

    st.error(str(error))

    st.info(
        "Run the corresponding analytical pipeline "
        "before launching this dashboard."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "Automotive Quality Risk Intelligence · "
    "NHTSA Historical Data · 2020–2024 Study · "
    "The Developers Arena Week 8 Capstone"
)