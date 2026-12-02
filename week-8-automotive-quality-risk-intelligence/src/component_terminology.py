"""
Automotive Quality Risk Intelligence

Development-period terminology discovery.

All unrestricted vocabulary outputs remain local.
Only aggregate diagnostics are exported to reports.
"""

import json

import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from config import PROCESSED_DIR, REPORTS_DIR


FEATURE_DIR = (
    PROCESSED_DIR / "nlp_features_local"
)

OUTPUT_DIR = (
    PROCESSED_DIR / "terminology_local"
)

TOP_TERMS = 30

MIN_GROUP_DOCUMENTS = 500

MIN_TERM_DOCUMENTS = 30

SMOOTHING = 0.5

EXCLUDED_FAMILIES = {
    "UNKNOWN",
    "UNMAPPED",
    "FIRE RELATED",
    "ROLLOVER",
}


def calculate_statistics(matrix):

    documents = matrix.shape[0]

    if documents == 0:
        raise ValueError("Empty comparison group.")

    document_counts = np.asarray(
        matrix.getnnz(axis=0)
    ).ravel().astype(np.int64)

    tfidf_sums = np.asarray(
        matrix.sum(axis=0)
    ).ravel().astype(np.float64)

    return document_counts, tfidf_sums


def compare_groups(
    matrix,
    group_mask,
    feature_names,
    group_name,
    comparison_type,
    total_counts,
    total_sums,
):

    group_mask = np.asarray(
        group_mask,
        dtype=bool
    )

    assert len(group_mask) == matrix.shape[0]

    group_size = int(group_mask.sum())

    other_size = int(
        matrix.shape[0] - group_size
    )

    if min(group_size, other_size) < MIN_GROUP_DOCUMENTS:
        return None

    group_matrix = matrix[group_mask]

    group_counts, group_sums = (
        calculate_statistics(group_matrix)
    )

    other_counts = total_counts - group_counts

    other_sums = np.maximum(
        total_sums - group_sums,
        0
    )

    assert (other_counts >= 0).all()

    group_prevalence = (
        group_counts / group_size
    )

    other_prevalence = (
        other_counts / other_size
    )

    smoothed_group = (
        (group_counts + SMOOTHING)
        / (group_size + 2 * SMOOTHING)
    )

    smoothed_other = (
        (other_counts + SMOOTHING)
        / (other_size + 2 * SMOOTHING)
    )

    result = pd.DataFrame({

        "comparison_type": comparison_type,

        "group": group_name,

        "term": feature_names,

        "group_documents": group_size,

        "comparison_documents": other_size,

        "group_term_documents": group_counts,

        "comparison_term_documents": other_counts,

        "group_prevalence_percent":
            group_prevalence * 100,

        "comparison_prevalence_percent":
            other_prevalence * 100,

        "prevalence_difference_pp":
            (group_prevalence - other_prevalence) * 100,

        "smoothed_prevalence_ratio":
            smoothed_group / smoothed_other,

        "group_mean_tfidf":
            group_sums / group_size,

        "comparison_mean_tfidf":
            other_sums / other_size,
    })

    result["mean_tfidf_difference"] = (
        result["group_mean_tfidf"]
        - result["comparison_mean_tfidf"]
    )

    result = result.loc[
        result["group_term_documents"]
        .ge(MIN_TERM_DOCUMENTS)
        &
        result["prevalence_difference_pp"]
        .gt(0)
    ].copy()

    result = result.sort_values(
        [
            "mean_tfidf_difference",
            "group_term_documents",
            "term",
        ],
        ascending=[False, False, True]
    )

    result = result.head(TOP_TERMS)

    result.insert(
        0,
        "rank",
        np.arange(1, len(result) + 1)
    )

    return result


def main():

    print("=" * 70)
    print("COMPONENT-SPECIFIC TERMINOLOGY INTELLIGENCE")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    matrix = load_npz(
        FEATURE_DIR / "development_tfidf.npz"
    ).tocsr()

    metadata = pd.read_parquet(
        FEATURE_DIR /
        "development_metadata.parquet"
    )

    vocabulary = pd.read_csv(
        FEATURE_DIR / "tfidf_vocabulary.csv",
        keep_default_na=False
    ).sort_values("feature_index")

    feature_names = (
        vocabulary["term"].to_numpy()
    )

    families = pd.read_parquet(
        PROCESSED_DIR /
        "complaint_family_analytics.parquet",
        columns=[
            "complaint_id",
            "component_family",
        ]
    ).drop_duplicates()

    # Matrix alignment and integrity checks.

    assert matrix.shape[0] == len(metadata)

    assert matrix.shape[1] == len(feature_names)

    assert metadata["complaint_id"].is_unique

    assert vocabulary["term"].is_unique

    assert np.array_equal(
        vocabulary["feature_index"].to_numpy(),
        np.arange(matrix.shape[1])
    )

    assert np.array_equal(
        metadata["matrix_row"].to_numpy(),
        np.arange(len(metadata))
    )

    assert (
        metadata["availability_date"]
        <= pd.Timestamp("2022-12-31")
    ).all()

    assert np.isfinite(matrix.data).all()

    assert (matrix.data >= 0).all()

    print(
        f"\nDevelopment documents: "
        f"{matrix.shape[0]:,}"
    )

    print(
        f"Vocabulary features: "
        f"{matrix.shape[1]:,}"
    )

    print("Matrix alignment checks passed.")

    total_counts, total_sums = (
        calculate_statistics(matrix)
    )

    # Restrict family membership to development data.

    families = families.loc[
        families["complaint_id"].isin(
            metadata["complaint_id"]
        )
    ].copy()

    family_groups = (
        families.groupby("component_family")
        ["complaint_id"]
        .agg(list)
    )

    results = []

    diagnostics = []

    print("\nCOMPONENT FAMILY ANALYSIS")

    for family, complaint_ids in family_groups.items():

        if family in EXCLUDED_FAMILIES:
            continue

        group_mask = (
            metadata["complaint_id"]
            .isin(complaint_ids)
            .to_numpy()
        )

        result = compare_groups(
            matrix=matrix,
            group_mask=group_mask,
            feature_names=feature_names,
            group_name=family,
            comparison_type="COMPONENT_FAMILY",
            total_counts=total_counts,
            total_sums=total_sums,
        )

        if result is None:
            continue

        results.append(result)

        diagnostics.append({
            "comparison_type": "COMPONENT_FAMILY",
            "group": family,
            "group_documents": int(group_mask.sum()),
            "comparison_documents": int(
                (~group_mask).sum()
            ),
            "selected_terms": len(result),
        })

        print(
            f"{family:35} "
            f"documents={group_mask.sum():>7,} "
            f"terms={len(result):>3}"
        )

    # Severity analysis.
    # Exclude unknown severity from both groups.

    known_severity = (
        metadata["reported_severe_outcome"]
        .isin([0, 1])
        .to_numpy()
    )

    severity_matrix = matrix[known_severity]

    severity_metadata = (
        metadata.loc[known_severity]
        .reset_index(drop=True)
    )

    severity_counts, severity_sums = (
        calculate_statistics(severity_matrix)
    )

    print("\nSEVERITY TERMINOLOGY ANALYSIS")

    for severity_value, severity_name in [
        (1, "REPORTED_SEVERE_OUTCOME"),
        (0, "NO_REPORTED_SEVERE_OUTCOME"),
    ]:

        group_mask = (
            severity_metadata[
                "reported_severe_outcome"
            ]
            .eq(severity_value)
            .to_numpy()
        )

        result = compare_groups(
            matrix=severity_matrix,
            group_mask=group_mask,
            feature_names=feature_names,
            group_name=severity_name,
            comparison_type="SEVERITY",
            total_counts=severity_counts,
            total_sums=severity_sums,
        )

        if result is None:
            continue

        results.append(result)

        diagnostics.append({
            "comparison_type": "SEVERITY",
            "group": severity_name,
            "group_documents": int(group_mask.sum()),
            "comparison_documents": int(
                (~group_mask).sum()
            ),
            "selected_terms": len(result),
        })

        print(
            f"{severity_name:35} "
            f"documents={group_mask.sum():>7,} "
            f"terms={len(result):>3}"
        )

    if not results:
        raise RuntimeError(
            "No eligible terminology comparisons."
        )

    terminology = pd.concat(
        results,
        ignore_index=True
    )

    diagnostics_df = pd.DataFrame(diagnostics)

    # Unrestricted terms remain local.

    terminology.to_csv(
        OUTPUT_DIR /
        "development_distinctive_terms.csv",
        index=False
    )

    diagnostics_df.to_csv(
        REPORTS_DIR /
        "terminology_analysis_summary.csv",
        index=False
    )

    # Final integrity checks.

    assert terminology[
        "group_term_documents"
    ].ge(MIN_TERM_DOCUMENTS).all()

    assert terminology[
        "prevalence_difference_pp"
    ].gt(0).all()

    assert terminology[
        "group_prevalence_percent"
    ].between(0, 100).all()

    assert terminology[
        "comparison_prevalence_percent"
    ].between(0, 100).all()

    assert not terminology.duplicated(
        subset=[
            "comparison_type",
            "group",
            "term",
        ]
    ).any()

    report = {

        "analysis_period": "DEVELOPMENT",

        "development_documents":
            int(matrix.shape[0]),

        "vocabulary_size":
            int(matrix.shape[1]),

        "component_families_analyzed": int(
            diagnostics_df[
                "comparison_type"
            ].eq("COMPONENT_FAMILY").sum()
        ),

        "severity_groups_analyzed": int(
            diagnostics_df[
                "comparison_type"
            ].eq("SEVERITY").sum()
        ),

        "selected_term_records":
            int(len(terminology)),

        "distinct_selected_terms": int(
            terminology["term"].nunique()
        ),

        "maximum_terms_per_group": TOP_TERMS,

        "minimum_group_documents":
            MIN_GROUP_DOCUMENTS,

        "minimum_term_documents":
            MIN_TERM_DOCUMENTS,

        "ranking_method":
            "MEAN_TFIDF_DIFFERENCE",

        "prevalence_ratio_smoothing":
            SMOOTHING,

        "unknown_severity_excluded": int(
            (~known_severity).sum()
        ),

        "duplicate_narratives_retained": True,

        "privacy_warning": (
            "Unrestricted extracted terminology "
            "must remain local pending privacy review."
        ),

        "interpretation_warning": (
            "Distinctive terms are descriptive "
            "associations, not confirmed defects "
            "or causal relationships."
        ),
    }

    with (
        REPORTS_DIR /
        "terminology_analysis_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nTERMINOLOGY ANALYSIS SUMMARY")

    for key, value in report.items():

        print(f"{key}: {value}")

    print("\nAll implemented integrity checks passed.")

    print("\nOUTPUT FILES")

    print(
        "data/processed/terminology_local/"
        "development_distinctive_terms.csv"
    )

    print(
        "reports/terminology_analysis_summary.csv"
    )

    print(
        "reports/terminology_analysis_report.json"
    )

    print("\nTERMINOLOGY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()