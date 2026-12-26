"""Interactive customer churn and retention intelligence dashboard."""

import json
import sys
from math import ceil
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.pipeline import Pipeline

APP_ROOT = Path(__file__).resolve().parents[1]

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.config import PROCESSED_DATA_DIR  # noqa: E402
from src.eda import summarize_groups  # noqa: E402
from src.predict import (  # noqa: E402
    load_explanation_reference,
    load_model_bundle,
    predict_customer,
    rank_customers,
)
from src.split import load_training_data  # noqa: E402

TEAL = "#0F766E"
RED = "#DC2626"
SLATE = "#334155"
NEUTRAL = "#64748B"
SCORE_TOLERANCE = 1e-12

PAGES = (
    "Overview",
    "Customer Risk",
    "Predict",
    "Model & ROI",
)


@st.cache_resource(show_spinner=False)
def load_assets() -> tuple[
    Pipeline,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Load the frozen model and previously generated evaluation."""
    pipeline, metadata = load_model_bundle()

    reference = load_explanation_reference(metadata)

    report = json.loads(
        (PROCESSED_DATA_DIR / "holdout_results.json")
        .read_text(encoding="utf-8")
    )

    if report["status"] != "completed":
        raise ValueError("Final evaluation report is incomplete.")

    if report["model_sha256"] != metadata["model_sha256"]:
        raise ValueError("Evaluation and model fingerprints differ.")

    if report["fixed_threshold"] != metadata["threshold"]:
        raise ValueError("Evaluation threshold mismatch.")

    return pipeline, metadata, reference, report


@st.cache_data(show_spinner=False)
def load_cohort() -> pd.DataFrame:
    """Load the historical training cohort for demonstration."""
    return load_training_data()


def style_chart(
    figure: go.Figure,
    title: str,
    height: int = 340,
) -> go.Figure:
    """Apply a consistent Plotly presentation theme."""
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        margin={
            "l": 20,
            "r": 20,
            "t": 55,
            "b": 20,
        },
        font={"color": SLATE},
        title_font={"size": 16},
    )

    return figure


def render_sidebar(
    data: pd.DataFrame,
) -> tuple[str, pd.DataFrame]:
    """Render navigation and persistent cohort filters."""
    st.sidebar.title("Churn Intelligence")

    page = st.sidebar.radio(
        "Navigation",
        PAGES,
        key="navigation",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Cohort filters")

    contracts = sorted(data["Contract"].unique())
    payments = sorted(data["PaymentMethod"].unique())
    paperless = sorted(data["PaperlessBilling"].unique())

    selected_contracts = st.sidebar.multiselect(
        "Contract",
        contracts,
        default=contracts,
    )

    selected_payments = st.sidebar.multiselect(
        "Payment method",
        payments,
        default=payments,
    )

    selected_paperless = st.sidebar.multiselect(
        "Paperless billing",
        paperless,
        default=paperless,
    )

    tenure_min = int(data["Tenure"].min())
    tenure_max = int(data["Tenure"].max())

    tenure_range = st.sidebar.slider(
        "Tenure",
        min_value=tenure_min,
        max_value=tenure_max,
        value=(tenure_min, tenure_max),
    )

    charge_min = float(data["MonthlyCharges"].min())
    charge_max = float(data["MonthlyCharges"].max())

    charge_range = st.sidebar.slider(
        "Monthly charges",
        min_value=charge_min,
        max_value=charge_max,
        value=(charge_min, charge_max),
    )

    filtered = data.loc[
        data["Contract"].isin(selected_contracts)
        & data["PaymentMethod"].isin(selected_payments)
        & data["PaperlessBilling"].isin(selected_paperless)
        & data["Tenure"].between(*tenure_range)
        & data["MonthlyCharges"].between(*charge_range)
    ].copy()

    st.sidebar.metric(
        "Filtered customers",
        f"{len(filtered)} / {len(data)}",
    )

    st.sidebar.caption(
        "Filters apply to cohort analysis, ranking and ROI. "
        "Individual predictions and final holdout metrics "
        "remain independent of cohort filters."
    )

    return page, filtered


def churn_rate_chart(
    data: pd.DataFrame,
    groups: pd.Series,
    title: str,
) -> go.Figure:
    """Create a filtered cohort churn-rate comparison."""
    summary = summarize_groups(data, groups)

    figure = px.bar(
        summary,
        x="churn_rate",
        y="group",
        orientation="h",
        text=[
            f"{rate:.1%}"
            for rate in summary["churn_rate"]
        ],
        custom_data=["customers", "churners"],
        color_discrete_sequence=[TEAL],
    )

    figure.update_traces(
        hovertemplate=(
            "%{y}<br>"
            "Churn rate: %{x:.1%}<br>"
            "Customers: %{customdata[0]}<br>"
            "Churners: %{customdata[1]}"
            "<extra></extra>"
        ),
        textposition="auto",
    )

    figure.add_vline(
        x=float(data["Churn"].mean()),
        line_dash="dash",
        line_color="#64748B",
    )

    figure.update_xaxes(
        tickformat=".0%",
        range=[0, 1],
        title_text="Observed churn rate",
    )

    figure.update_yaxes(
        title_text="",
        autorange="reversed",
    )

    return style_chart(figure, title)


def render_overview(data: pd.DataFrame) -> None:
    """Present historical customer KPIs and filtered patterns."""
    st.title("Customer Overview")

    st.caption(
        "Historical training cohort. "
        "All charts reflect the selected filters."
    )

    if data.empty:
        st.info("No customers match the selected filters.")
        return

    columns = st.columns(4)

    columns[0].metric(
        "Customers",
        f"{len(data):,}",
    )

    columns[1].metric(
        "Observed churners",
        f"{int(data['Churn'].sum()):,}",
    )

    columns[2].metric(
        "Observed churn rate",
        f"{data['Churn'].mean():.1%}",
    )

    columns[3].metric(
        "Average monthly charge",
        f"{data['MonthlyCharges'].mean():.2f}",
    )

    tenure_groups = pd.cut(
        data["Tenure"],
        bins=[-float("inf"), 12, 24, 48, float("inf")],
        labels=["<=12", ">12-24", ">24-48", ">48"],
    )

    charge_groups = pd.cut(
        data["MonthlyCharges"],
        bins=[-float("inf"), 50, 100, 150, float("inf")],
        labels=["<=50", ">50-100", ">100-150", ">150"],
    )

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            churn_rate_chart(
                data,
                data["Contract"],
                "Churn by Contract",
            ),
            width="stretch",
            key="overview_contract",
        )

        st.plotly_chart(
            churn_rate_chart(
                data,
                charge_groups,
                "Churn by Monthly Charge Band",
            ),
            width="stretch",
            key="overview_charges",
        )

    with right:
        st.plotly_chart(
            churn_rate_chart(
                data,
                tenure_groups,
                "Churn by Tenure Band",
            ),
            width="stretch",
            key="overview_tenure",
        )

        st.plotly_chart(
            churn_rate_chart(
                data,
                data["PaymentMethod"],
                "Churn by Payment Method",
            ),
            width="stretch",
            key="overview_payment",
        )

    st.caption(
        "Dashed lines show the filtered cohort's overall churn rate. "
        "Observed associations do not establish causation."
    )


def render_risk(
    data: pd.DataFrame,
    pipeline: Pipeline,
    metadata: dict[str, Any],
    reference: dict[str, Any],
) -> None:
    """Present ranked customers and adjustable contact prioritization."""
    st.title("Customer Risk Prioritization")

    st.caption(
        "Illustrative ranking of historical training customers. "
        "Model-estimated probabilities are not calibrated."
    )

    if data.empty:
        st.info("No customers match the selected filters.")
        return

    contact_threshold = st.slider(
        "Contact threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(metadata["threshold"]),
        step=0.001,
        format="%.3f",
    )

    ranked = rank_customers(
        data,
        pipeline,
        metadata,
        reference,
        contact_threshold,
    )

    columns = st.columns(3)

    columns[0].metric(
        "Customers ranked",
        f"{len(ranked):,}",
    )

    columns[1].metric(
        "Contact candidates",
        f"{int(ranked['contact_priority'].sum()):,}",
    )

    columns[2].metric(
        "High-risk customers",
        f"{int(ranked['risk_band'].eq('High').sum()):,}",
    )

    priority_only = st.checkbox(
        "Show contact candidates only",
        value=False,
    )

    displayed = ranked.loc[
        ranked["contact_priority"]
    ] if priority_only else ranked

    if displayed.empty:
        st.info(
            "No customers meet the selected contact threshold."
        )

    st.dataframe(
        displayed,
        hide_index=True,
        width="stretch",
        column_config={
            "risk_rank": "Rank",
            "CustomerID": "Customer ID",
            "churn_probability": st.column_config.NumberColumn(
                "Estimated churn score",
                format="%.3f",
            ),
            "risk_band": "Risk band",
            "contact_priority": "Contact candidate",
        },
    )

    st.download_button(
        "Download customer ranking CSV",
        data=displayed.to_csv(index=False).encode("utf-8"),
        file_name="customer_risk_ranking.csv",
        mime="text/csv",
        disabled=displayed.empty,
    )

    st.caption(
        "The contact slider changes outreach selection only. "
        "The frozen classification threshold remains "
        f"{metadata['threshold']:.4f}."
    )


def render_prediction(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    reference: dict[str, Any],
) -> None:
    """Provide individual predictions and reference explanations."""
    st.title("Individual Customer Prediction")

    defaults = reference["reference_values"]
    categories = reference["observed_categories"]

    with st.form("customer_prediction"):
        left, right = st.columns(2)

        with left:
            tenure = st.number_input(
                "Tenure",
                min_value=0,
                value=int(defaults["Tenure"]),
                step=1,
            )

            charges = st.number_input(
                "Monthly charges",
                min_value=0.0,
                value=float(defaults["MonthlyCharges"]),
                step=1.0,
            )

        with right:
            contract = st.selectbox(
                "Contract",
                categories["Contract"],
                index=categories["Contract"].index(
                    defaults["Contract"]
                ),
            )

            payment = st.selectbox(
                "Payment method",
                categories["PaymentMethod"],
                index=categories["PaymentMethod"].index(
                    defaults["PaymentMethod"]
                ),
            )

            paperless = st.selectbox(
                "Paperless billing",
                categories["PaperlessBilling"],
                index=categories["PaperlessBilling"].index(
                    defaults["PaperlessBilling"]
                ),
            )

        submitted = st.form_submit_button(
            "Analyze customer"
        )

    if submitted:
        customer = {
            "Tenure": tenure,
            "MonthlyCharges": charges,
            "Contract": contract,
            "PaymentMethod": payment,
            "PaperlessBilling": paperless,
        }

        try:
            st.session_state["prediction_result"] = (
                predict_customer(
                    customer,
                    pipeline,
                    metadata,
                    reference,
                )
            )

        except ValueError as error:
            st.session_state.pop(
                "prediction_result",
                None,
            )

            st.error(str(error))

    result = st.session_state.get(
        "prediction_result"
    )

    if result is None:
        return

    columns = st.columns(3)

    columns[0].metric(
        "Estimated churn score",
        f"{result['churn_probability']:.1%}",
    )

    columns[1].metric(
        "Risk band",
        result["risk_band"],
    )

    columns[2].metric(
        "Model classification",
        (
            "Churn"
            if result["predicted_churn"]
            else "Retained"
        ),
    )

    st.caption(
        "Results reflect the last submitted customer profile. "
        "The score is not a calibrated real-world probability. "
        f"Classification threshold: {result['classification_threshold']:.4f}."
    )

    for warning in result["input_warnings"]:
        st.warning(warning)

    drivers = pd.DataFrame(result["drivers"])
    differences = drivers["score_difference"]
    unchanged = differences.abs().le(SCORE_TOLERANCE)

    drivers["direction"] = "No change"

    drivers.loc[
        differences.gt(SCORE_TOLERANCE), "direction"
    ] = "Higher score"

    drivers.loc[
        differences.lt(-SCORE_TOLERANCE), "direction"
    ] = "Lower score"

    if unchanged.all():
        st.info(
            "No score change was detected for any reference substitution. "
            "This can happen when the submitted values match the "
            "reference profile or the model is insensitive to the changes."
        )

    figure = px.bar(
        drivers,
        x="score_difference",
        y="feature",
        color="direction",
        orientation="h",
        color_discrete_map={
            "Higher score": RED,
            "Lower score": TEAL,
            "No change": NEUTRAL,
        },
        category_orders={
            "feature": drivers["feature"].tolist(),
        },
        hover_data={
            "score_difference": ":+.2%",
            "direction": True,
        },
    )

    # Zero-length bars cannot be seen. Mark zero differences explicitly.
    if unchanged.any():
        figure.add_trace(
            go.Scatter(
                x=[0.0] * int(unchanged.sum()),
                y=drivers.loc[unchanged, "feature"].tolist(),
                mode="markers",
                marker={
                    "color": NEUTRAL,
                    "size": 9,
                },
                name="No change",
                showlegend=False,
                hovertemplate="%{y}<br>No score change<extra></extra>",
            )
        )

    limit = max(
        0.05,
        float(differences.abs().max()) * 1.15,
    )

    figure.update_xaxes(
        tickformat=".1%",
        range=[-limit, limit],
        title_text="Score difference versus reference (percentage points)",
        zeroline=True,
        zerolinecolor=NEUTRAL,
        zerolinewidth=1,
    )

    figure.update_yaxes(
        title_text="",
        autorange="reversed",
    )

    st.plotly_chart(
        style_chart(
            figure,
            "Individual Model Explanation",
            380,
        ),
        width="stretch",
        key="prediction_drivers",
    )

    details = drivers[
        [
            "feature",
            "customer_value",
            "reference_value",
            "score_difference",
            "direction",
        ]
    ].copy()

    details["customer_value"] = (
        details["customer_value"].astype(str)
    )

    details["reference_value"] = (
        details["reference_value"].astype(str)
    )

    st.dataframe(
        details,
        hide_index=True,
        width="stretch",
    )

    st.caption(result["explanation_limitation"])


def calculate_roi(
    customers: int,
    contact_cost: float,
    customer_value: float,
    churn_share: float,
    save_rate: float,
) -> dict[str, float | None]:
    """Calculate an illustrative retention campaign scenario."""
    expected_saves = customers * churn_share * save_rate

    campaign_cost = customers * contact_cost

    retained_value = expected_saves * customer_value

    net_value = retained_value - campaign_cost

    roi = (
        net_value / campaign_cost
        if campaign_cost > 0
        else None
    )

    return {
        "expected_saves": expected_saves,
        "campaign_cost": campaign_cost,
        "retained_value": retained_value,
        "net_value": net_value,
        "roi": roi,
    }


def render_roi(data: pd.DataFrame) -> None:
    """Present an assumption-based retention ROI calculator."""
    st.subheader("Retention Campaign Scenario")

    st.caption(
        "Illustrative assumptions only. Currency units (CU) "
        "are unspecified in the supplied dataset."
    )

    if data.empty:
        st.info("No eligible customers in the filtered cohort.")
        return

    left, right = st.columns(2)

    with left:
        customers = st.number_input(
            "Customers to contact",
            min_value=0,
            max_value=len(data),
            value=ceil(len(data) * 0.10),
            step=1,
        )

        contact_cost = st.number_input(
            "Assumed cost per contacted customer (CU)",
            min_value=0.0,
            value=10.0,
            step=5.0,
        )

        customer_value = st.number_input(
            "Assumed value per retained customer (CU)",
            min_value=0.0,
            value=200.0,
            step=25.0,
        )

    with right:
        churn_share = st.slider(
            "Assumed churn share among contacted (%)",
            min_value=0,
            max_value=100,
            value=30,
        )

        save_rate = st.slider(
            "Assumed retention success rate (%)",
            min_value=0,
            max_value=100,
            value=20,
        )

    scenario = calculate_roi(
        customers,
        contact_cost,
        customer_value,
        churn_share / 100,
        save_rate / 100,
    )

    columns = st.columns(4)

    columns[0].metric(
        "Expected saves",
        f"{scenario['expected_saves']:.1f}",
    )

    columns[1].metric(
        "Campaign cost",
        f"{scenario['campaign_cost']:,.2f} CU",
    )

    columns[2].metric(
        "Net value",
        f"{scenario['net_value']:,.2f} CU",
    )

    roi = scenario["roi"]

    columns[3].metric(
        "Illustrative ROI",
        "N/A" if roi is None else f"{roi:.1%}",
    )

    st.caption(
        "Expected saves = contacted customers x assumed churn share "
        "x assumed save rate. "
        "The calculation does not treat uncalibrated model scores "
        "as verified churn probabilities."
    )


def render_model(
    data: pd.DataFrame,
    report: dict[str, Any],
    reference: dict[str, Any],
) -> None:
    """Present frozen evaluation results and business scenarios."""
    st.title("Model Performance & ROI")

    st.caption(
        "Fixed final holdout evaluation. "
        "Cohort filters do not alter these metrics."
    )

    metrics = report["metrics"]

    for group in (
        (
            ("Average Precision", "average_precision"),
            ("ROC-AUC", "roc_auc"),
            ("F1-score", "f1"),
        ),
        (
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("Accuracy", "accuracy"),
        ),
    ):
        columns = st.columns(3)

        for column, item in zip(
            columns,
            group,
            strict=True,
        ):
            label, name = item

            column.metric(
                label,
                f"{metrics[name]:.4f}",
            )

    capture = metrics["churn_capture"]

    first, second = st.columns(2)

    first.metric(
        "Top 10% churn capture",
        f"{capture['top_10_percent']['capture_rate']:.1%}",
    )

    second.metric(
        "Top 20% churn capture",
        f"{capture['top_20_percent']['capture_rate']:.1%}",
    )

    left, right = st.columns(2)

    curve = report["precision_recall_curve"]

    pr_figure = go.Figure(
        go.Scatter(
            x=curve["recall"],
            y=curve["precision"],
            mode="lines",
            line={
                "shape": "hv",
                "color": TEAL,
                "width": 3,
            },
            name="Model",
        )
    )

    pr_figure.add_hline(
        y=curve["no_skill_average_precision"],
        line_dash="dash",
        line_color="#64748B",
    )

    pr_figure.update_xaxes(title_text="Recall")
    pr_figure.update_yaxes(title_text="Precision")

    with left:
        st.plotly_chart(
            style_chart(
                pr_figure,
                "Precision-Recall Curve",
                360,
            ),
            width="stretch",
            key="holdout_pr_curve",
        )

    matrix = metrics["confusion_matrix"]

    confusion = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Retained", "Churned"],
            y=["Retained", "Churned"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )

    confusion.update_xaxes(
        title_text="Predicted outcome"
    )

    confusion.update_yaxes(
        title_text="Actual outcome",
        autorange="reversed",
    )

    with right:
        st.plotly_chart(
            style_chart(
                confusion,
                "Confusion Matrix",
                360,
            ),
            width="stretch",
            key="holdout_confusion",
        )

    importance = pd.DataFrame(
        reference["global_importance"]
    )

    figure = px.bar(
        importance,
        x="mean_ap_decrease",
        y="feature",
        orientation="h",
        color_discrete_sequence=[TEAL],
    )

    figure.update_yaxes(
        autorange="reversed",
        title_text="",
    )

    figure.update_xaxes(
        title_text="Mean decrease in Average Precision"
    )

    st.plotly_chart(
        style_chart(
            figure,
            "Training Permutation Feature Importance",
        ),
        width="stretch",
        key="global_importance",
    )

    st.caption(
        "Training-based feature importance is descriptive "
        "and does not establish causal effects."
    )

    st.warning(
        "The dataset may be synthetic or rule-generated. "
        "Holdout performance does not establish "
        "real-world predictive performance."
    )

    st.divider()

    render_roi(data)


def main() -> None:
    """Launch the standalone retention intelligence dashboard."""
    st.set_page_config(
        page_title="Customer Churn Intelligence",
        page_icon="📊",
        layout="wide",
    )

    try:
        pipeline, metadata, reference, report = load_assets()

        data = load_cohort()

    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        KeyError,
        OSError,
    ) as error:
        st.error(
            f"Unable to load project artifacts: {error}"
        )
        st.stop()
        return

    page, filtered = render_sidebar(data)

    if page == "Overview":
        render_overview(filtered)

    elif page == "Customer Risk":
        render_risk(
            filtered,
            pipeline,
            metadata,
            reference,
        )

    elif page == "Predict":
        render_prediction(
            pipeline,
            metadata,
            reference,
        )

    else:
        render_model(
            filtered,
            report,
            reference,
        )


if __name__ == "__main__":
    main()