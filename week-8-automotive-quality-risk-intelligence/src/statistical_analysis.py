"""
Automotive Quality Risk Intelligence
Statistical hypothesis testing and effect size analysis.
"""

import json
import numpy as np
import pandas as pd

from scipy.stats import chi2_contingency, mannwhitneyu

import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import Table2x2

from config import PROCESSED_DIR, REPORTS_DIR


ALPHA = 0.05


def load_data():

    complaints = pd.read_parquet(
        PROCESSED_DIR / "complaints_cleaned.parquet",
        columns=[
            "complaint_id",
            "complaint_received_date",
            "reported_severe_outcome",
            "reported_fire",
            "reporting_delay_days",
        ]
    )

    families = pd.read_parquet(
        PROCESSED_DIR /
        "complaint_family_analytics.parquet",
        columns=[
            "complaint_id",
            "component_family",
        ]
    )

    assert complaints["complaint_id"].is_unique

    complaints["year"] = (
        complaints["complaint_received_date"].dt.year
    )

    return complaints, families


def chi_square_test(test_id, description, table):

    values = table.to_numpy()

    if min(values.shape) < 2:
        raise ValueError(
            f"{test_id}: Insufficient contingency categories."
        )

    chi2, p_value, dof, expected = chi2_contingency(
        values,
        correction=False
    )

    n = values.sum()

    cramers_v = np.sqrt(
        chi2 /
        (n * min(values.shape[0] - 1,
                 values.shape[1] - 1))
    )

    assumption_passed = bool(
        (expected >= 5).all()
    )

    result = {
        "test_id": test_id,
        "hypothesis": description,
        "method": "Chi-square test of independence",
        "sample_size": int(n),
        "statistic": float(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": float(p_value),
        "effect_size": float(cramers_v),
        "effect_size_type": "Cramer's V",
        "minimum_expected_frequency": float(expected.min()),
        "assumption_passed": assumption_passed,
    }

    print("\n" + "=" * 70)
    print(test_id, description)
    print("=" * 70)

    print("\nContingency table:")
    print(table)

    print(f"\nChi-square: {chi2:.4f}")
    print(f"Degrees of freedom: {dof}")
    print(f"P-value: {p_value:.6e}")
    print(f"Cramer's V: {cramers_v:.4f}")
    print(f"Expected frequency check: {assumption_passed}")

    return result


def annual_severity_test(complaints):

    data = complaints.dropna(
        subset=["year", "reported_severe_outcome"]
    )

    table = pd.crosstab(
        data["year"],
        data["reported_severe_outcome"]
    )

    result = chi_square_test(
        "H01",
        "Reported severe outcome proportions differ across years",
        table
    )

    annual_rates = []

    for year, group in data.groupby("year"):

        n = len(group)

        severe = int(
            group["reported_severe_outcome"].eq(1).sum()
        )

        lower, upper = proportion_confint(
            severe,
            n,
            alpha=ALPHA,
            method="wilson"
        )

        annual_rates.append({
            "year": int(year),
            "complaints": n,
            "severe_outcomes": severe,
            "severe_percent": severe / n * 100,
            "ci_lower_percent": lower * 100,
            "ci_upper_percent": upper * 100,
        })

    pd.DataFrame(annual_rates).to_csv(
        REPORTS_DIR /
        "annual_severity_confidence_intervals.csv",
        index=False
    )

    return result


def component_outcome_test(
    complaints,
    families,
    family,
    outcome,
    test_id,
    description
):

    family_ids = set(
        families.loc[
            families["component_family"].eq(family),
            "complaint_id"
        ]
    )

    data = complaints[
        ["complaint_id", outcome]
    ].dropna().copy()

    data["family_present"] = (
        data["complaint_id"].isin(family_ids)
    ).astype(int)

    table = pd.crosstab(
        data["family_present"],
        data[outcome]
    ).reindex(
        index=[1, 0],
        columns=[1, 0],
        fill_value=0
    )

    result = chi_square_test(
        test_id,
        description,
        table
    )

    a, b = table.iloc[0].tolist()
    c, d = table.iloc[1].tolist()

    exposed_n = a + b
    comparison_n = c + d

    exposed_rate = a / exposed_n
    comparison_rate = c / comparison_n

    exposed_ci = proportion_confint(
        a, exposed_n,
        alpha=ALPHA,
        method="wilson"
    )

    comparison_ci = proportion_confint(
        c, comparison_n,
        alpha=ALPHA,
        method="wilson"
    )

    association = Table2x2(
        table.to_numpy(),
        shift_zeros=False
    )

    rr_lower, rr_upper = (
        association.riskratio_confint(alpha=ALPHA)
    )

    result.update({
        "component_family": family,
        "outcome": outcome,
        "family_complaints": int(exposed_n),
        "comparison_complaints": int(comparison_n),
        "family_outcome_percent": float(exposed_rate * 100),
        "comparison_outcome_percent": float(comparison_rate * 100),
        "family_ci_lower_percent": float(exposed_ci[0] * 100),
        "family_ci_upper_percent": float(exposed_ci[1] * 100),
        "comparison_ci_lower_percent": float(comparison_ci[0] * 100),
        "comparison_ci_upper_percent": float(comparison_ci[1] * 100),
        "proportion_ratio": float(association.riskratio),
        "ratio_ci_lower": float(rr_lower),
        "ratio_ci_upper": float(rr_upper),
    })

    print(f"\nFamily complaints: {exposed_n:,}")
    print(f"Comparison complaints: {comparison_n:,}")
    print(f"Family outcome proportion: {exposed_rate:.2%}")
    print(f"Comparison outcome proportion: {comparison_rate:.2%}")

    print(
        f"Reported outcome proportion ratio: "
        f"{association.riskratio:.4f}"
    )

    print(
        f"95% confidence interval: "
        f"{rr_lower:.4f} to {rr_upper:.4f}"
    )

    return result


def temporal_trend_test(complaints):

    data = complaints.dropna(
        subset=["year", "reported_severe_outcome"]
    ).copy()

    data["year_index"] = (
        data["year"] - 2020
    ).astype(float)

    x = sm.add_constant(
        data[["year_index"]]
    )

    y = data["reported_severe_outcome"].astype(float)

    model = sm.GLM(
        y,
        x,
        family=sm.families.Binomial()
    ).fit(cov_type="HC1")

    coefficient = model.params["year_index"]

    lower, upper = model.conf_int().loc["year_index"]

    odds_ratio = np.exp(coefficient)

    result = {
        "test_id": "H05",
        "hypothesis": "Reported severe outcome proportions exhibit a temporal trend",
        "method": "Binomial logistic regression",
        "sample_size": int(len(data)),
        "statistic": float(model.tvalues["year_index"]),
        "p_value": float(model.pvalues["year_index"]),
        "effect_size": float(odds_ratio),
        "effect_size_type": "Odds ratio per additional year",
        "ci_lower": float(np.exp(lower)),
        "ci_upper": float(np.exp(upper)),
        "model_converged": bool(model.converged),
    }

    print("\n" + "=" * 70)
    print("H05 TEMPORAL TREND")
    print("=" * 70)

    print(model.summary())

    print(f"\nAnnual odds ratio: {odds_ratio:.4f}")

    print(
        f"95% confidence interval: "
        f"{np.exp(lower):.4f} to {np.exp(upper):.4f}"
    )

    with (
        REPORTS_DIR / "severity_trend_regression.txt"
    ).open("w", encoding="utf-8") as file:

        file.write(model.summary().as_text())

    return result


def reporting_delay_test(complaints):

    data = complaints.dropna(
        subset=[
            "reporting_delay_days",
            "reported_severe_outcome"
        ]
    ).copy()

    data = data.loc[
        data["reporting_delay_days"].ge(0)
    ]

    severe = data.loc[
        data["reported_severe_outcome"].eq(1),
        "reporting_delay_days"
    ].to_numpy(dtype=float)

    non_severe = data.loc[
        data["reported_severe_outcome"].eq(0),
        "reporting_delay_days"
    ].to_numpy(dtype=float)

    statistic, p_value = mannwhitneyu(
        severe,
        non_severe,
        alternative="two-sided",
        method="asymptotic"
    )

    rank_biserial = (
        2 * statistic /
        (len(severe) * len(non_severe)) - 1
    )

    result = {
        "test_id": "H06",
        "hypothesis": "Reporting delay distributions differ between severe and non-severe complaints",
        "method": "Mann-Whitney U test",
        "sample_size": int(len(severe) + len(non_severe)),
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size": float(rank_biserial),
        "effect_size_type": "Rank-biserial correlation",
        "severe_sample_size": int(len(severe)),
        "non_severe_sample_size": int(len(non_severe)),
        "severe_median_delay_days": float(np.median(severe)),
        "non_severe_median_delay_days": float(np.median(non_severe)),
        "severe_q1_days": float(np.percentile(severe, 25)),
        "severe_q3_days": float(np.percentile(severe, 75)),
        "non_severe_q1_days": float(np.percentile(non_severe, 25)),
        "non_severe_q3_days": float(np.percentile(non_severe, 75)),
    }

    print("\n" + "=" * 70)
    print("H06 REPORTING DELAY")
    print("=" * 70)

    print(f"Severe complaints: {len(severe):,}")
    print(f"Non-severe complaints: {len(non_severe):,}")
    print(f"Severe median delay: {np.median(severe):.2f} days")
    print(f"Non-severe median delay: {np.median(non_severe):.2f} days")
    print(f"Mann-Whitney U: {statistic:.4f}")
    print(f"P-value: {p_value:.6e}")
    print(f"Rank-biserial correlation: {rank_biserial:.4f}")

    return result


def main():

    print("=" * 70)
    print("STATISTICAL HYPOTHESIS TESTING")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    complaints, families = load_data()

    print(f"\nUnique complaints: {len(complaints):,}")
    print(f"Significance level: {ALPHA}")

    results = []

    results.append(
        annual_severity_test(complaints)
    )

    results.append(
        component_outcome_test(
            complaints,
            families,
            "AIR BAGS",
            "reported_severe_outcome",
            "H02",
            "Air bag membership is associated with reported severe outcomes"
        )
    )

    results.append(
        component_outcome_test(
            complaints,
            families,
            "BRAKING SYSTEM",
            "reported_severe_outcome",
            "H03",
            "Braking system membership is associated with reported severe outcomes"
        )
    )

    results.append(
        component_outcome_test(
            complaints,
            families,
            "ELECTRICAL SYSTEM",
            "reported_fire",
            "H04",
            "Electrical system membership is associated with reported fire outcomes"
        )
    )

    results.append(
        temporal_trend_test(complaints)
    )

    results.append(
        reporting_delay_test(complaints)
    )

    # Holm correction across all six tests.

    raw_p_values = [
        result["p_value"]
        for result in results
    ]

    assert np.isfinite(raw_p_values).all()

    rejected, adjusted_p, _, _ = multipletests(
        raw_p_values,
        alpha=ALPHA,
        method="holm"
    )

    for i, result in enumerate(results):

        result["holm_adjusted_p_value"] = float(
            adjusted_p[i]
        )

        valid = (
            result.get("assumption_passed", True)
            and result.get("model_converged", True)
        )

        result["statistically_significant"] = (
            bool(rejected[i]) if valid else None
        )

        if not valid:

            result["decision"] = (
                "INCONCLUSIVE: ASSUMPTION CHECK FAILED"
            )

        elif rejected[i]:

            result["decision"] = "REJECT NULL HYPOTHESIS"

        else:

            result["decision"] = "FAIL TO REJECT NULL HYPOTHESIS"

    summary = pd.DataFrame(results)

    summary.to_csv(
        REPORTS_DIR /
        "statistical_hypothesis_results.csv",
        index=False
    )

    report = {
        "significance_level": ALPHA,
        "multiple_testing_correction": "Holm",
        "confidence_interval_level": 0.95,
        "total_hypotheses": len(results),
        "significant_hypotheses": sum(
            result["statistically_significant"] is True
            for result in results
        ),
        "results": results,
    }

    with (
        REPORTS_DIR /
        "statistical_analysis_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 70)
    print("FINAL HYPOTHESIS TESTING SUMMARY")
    print("=" * 70)

    print(
        summary[
            [
                "test_id",
                "p_value",
                "holm_adjusted_p_value",
                "effect_size",
                "effect_size_type",
                "decision",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")

    print("reports/statistical_hypothesis_results.csv")
    print("reports/statistical_analysis_report.json")
    print("reports/annual_severity_confidence_intervals.csv")
    print("reports/severity_trend_regression.txt")

    print("\nSTATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()