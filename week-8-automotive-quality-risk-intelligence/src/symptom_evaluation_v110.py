"""
Automotive Quality Risk Intelligence.

Version-aware symptom extraction development evaluation.

Evaluation version: 1.1.0
Dictionary version: 1.1.0
Extraction version: 1.0.0

Preserves the original baseline and frozen reference annotations.

Results represent development-set performance, not independent
holdout accuracy.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src import symptom_evaluation as evaluator

from src.symptom_dictionary import (
    DICTIONARY_VERSION,
    compile_dictionary,
)


REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_DIR = REPORTS_DIR / "baseline_v1"

OUTPUT_DIR = REPORTS_DIR / "evaluation_v110"

LOCAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "symptom_validation_local"
)

LOCAL_OUTPUT_DIR = LOCAL_DIR / "evaluation_v110"

FREEZE_REPORT = (
    BASELINE_DIR / "symptom_pilot_freeze_report.json"
)

BASELINE_REPORT = (
    BASELINE_DIR / "symptom_evaluation_report.json"
)

FROZEN_FILE = (
    LOCAL_DIR / "development_pilot_frozen.csv"
)

REFERENCE_FILE = (
    PROJECT_ROOT
    / "docs"
    / "symptom_annotation_reference.csv"
)

DICTIONARY_FILE = (
    PROJECT_ROOT / "src" / "symptom_dictionary.py"
)

EXTRACTION_FILE = (
    PROJECT_ROOT / "src" / "symptom_extraction.py"
)

BASELINE_DICTIONARY_FILE = (
    PROJECT_ROOT
    / "src"
    / "symptom_dictionary_v102_baseline.py.bak"
)

BASELINE_EXTRACTION_FILE = (
    PROJECT_ROOT
    / "src"
    / "symptom_extraction_v100_baseline.py.bak"
)

EVALUATION_VERSION = "1.1.0"

SYMPTOM_IDS = [
    f"SYM{i:03d}"
    for i in range(1, 21)
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    with path.open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, content):

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )


def verify_inputs():

    required_files = [
        FREEZE_REPORT,
        BASELINE_REPORT,
        FROZEN_FILE,
        REFERENCE_FILE,
        DICTIONARY_FILE,
        EXTRACTION_FILE,
        BASELINE_DICTIONARY_FILE,
        BASELINE_EXTRACTION_FILE,
    ]

    for path in required_files:

        require(
            path.is_file(),
            f"Missing required file: {path}"
        )

    freeze = read_json(FREEZE_REPORT)

    baseline = read_json(BASELINE_REPORT)

    require(
        baseline["freeze_report_sha256"]
        == sha256_file(FREEZE_REPORT),
        "Baseline and freeze report fingerprints differ"
    )

    original_hashes = freeze["file_sha256"]

    dictionary_key = (
        "src/symptom_dictionary.py"
    )

    extraction_key = (
        "src/symptom_extraction.py"
    )

    normalized_hashes = {
        key.replace("\\", "/"): value
        for key, value in original_hashes.items()
    }

    require(
        sha256_file(BASELINE_DICTIONARY_FILE)
        == normalized_hashes[dictionary_key],
        "Original dictionary backup differs from baseline"
    )

    require(
        sha256_file(BASELINE_EXTRACTION_FILE)
        == normalized_hashes[extraction_key],
        "Original extraction backup differs from baseline"
    )

    for relative_path, expected_hash in (
        original_hashes.items()
    ):

        normalized_path = relative_path.replace(
            "\\", "/"
        )

        if normalized_path == dictionary_key:

            continue

        path = PROJECT_ROOT / relative_path

        require(
            path.is_file(),
            f"Frozen input missing: {relative_path}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Frozen input changed: {relative_path}"
        )

    require(
        DICTIONARY_VERSION == "1.1.0",
        "Unexpected upgraded dictionary version"
    )

    require(
        sha256_file(DICTIONARY_FILE)
        != normalized_hashes[dictionary_key],
        "Dictionary has not changed from baseline"
    )

    compiled = compile_dictionary()

    pattern_count = sum(
        len(item["patterns"])
        for item in compiled.values()
    )

    require(
        pattern_count == 175,
        "Unexpected dictionary pattern count"
    )

    require(
        set(compiled) == set(SYMPTOM_IDS),
        "Unexpected symptom categories"
    )

    require(
        baseline["pilot_complaints"] == 30,
        "Unexpected baseline complaint count"
    )

    require(
        baseline["micro_metrics"]["positive_support"] == 20,
        "Unexpected baseline positive support"
    )

    return freeze, baseline, pattern_count


def compare_metrics(
    baseline,
    upgraded,
    metric_group
):

    rows = []

    metrics = [
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "accuracy",
    ]

    for metric in metrics:

        old = baseline[metric]

        new = upgraded[metric]

        change = (
            new - old
            if old is not None
            and new is not None
            else None
        )

        rows.append({
            "metric_group": metric_group,
            "metric": metric,
            "baseline_v102": old,
            "upgraded_v110": new,
            "absolute_change": change,
        })

    return rows


def main():

    print("=" * 65)
    print("VERSION-AWARE SYMPTOM EVALUATION")
    print("=" * 65)

    freeze, baseline, pattern_count = verify_inputs()

    print("[PASS] Original baseline fingerprints verified")

    print("[PASS] Frozen reference inputs unchanged")

    print("[PASS] Upgraded dictionary verified")

    require(
        not OUTPUT_DIR.exists(),
        f"Evaluation output already exists: {OUTPUT_DIR}"
    )

    require(
        not LOCAL_OUTPUT_DIR.exists(),
        f"Local evaluation output already exists: "
        f"{LOCAL_OUTPUT_DIR}"
    )

    pilot = pd.read_csv(
        FROZEN_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        dtype=str,
        encoding="utf-8-sig",
    )

    require(
        len(pilot) == 30,
        "Unexpected pilot size"
    )

    require(
        pilot["annotation_id"].is_unique,
        "Duplicate annotation IDs"
    )

    require(
        pilot["annotation_status"]
        .eq("COMPLETED").all(),
        "Incomplete pilot annotations"
    )

    require(
        pilot["review_required"].eq("NO").all(),
        "Unresolved annotation reviews"
    )

    require(
        reference["symptom_id"].is_unique,
        "Duplicate symptom reference IDs"
    )

    require(
        set(reference["symptom_id"])
        == set(SYMPTOM_IDS),
        "Unexpected symptom reference categories"
    )

    symptom_names = dict(
        zip(
            reference["symptom_id"],
            reference["symptom_name"],
        )
    )

    print("[PASS] Frozen pilot loaded")

    decisions = evaluator.evaluate_pilot(
        pilot,
        symptom_names
    )

    require(
        len(decisions) == 600,
        "Unexpected symptom decision count"
    )

    require(
        not decisions.duplicated(
            ["annotation_id", "symptom_id"]
        ).any(),
        "Duplicate symptom decisions"
    )

    require(
        int(decisions["reference_positive"].sum())
        == freeze["affirmed_symptom_decisions"],
        "Reference positive support changed"
    )

    require(
        int(decisions["reference_candidate"].sum())
        == 26,
        "Reference candidate support changed"
    )

    overall = evaluator.calculate_metrics(
        decisions["reference_positive"],
        decisions["predicted_positive"],
    )

    candidate = evaluator.calculate_metrics(
        decisions["reference_candidate"],
        decisions["predicted_candidate"],
    )

    categories = evaluator.category_metrics(
        decisions,
        symptom_names,
    )

    contexts = evaluator.context_metrics(
        decisions
    )

    supported = categories[
        categories["supported_category"]
    ]

    require(
        len(supported) == 12,
        "Supported category count changed"
    )

    macro_supported = {
        metric: evaluator.mean_defined(
            supported[metric].tolist()
        )
        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]
    }

    macro_all_defined = {
        metric: evaluator.mean_defined(
            categories[metric].tolist()
        )
        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]
    }

    binary_errors = decisions[
        decisions["binary_outcome"].isin(
            ["FP", "FN"]
        )
    ].copy()

    context_errors = decisions[
        decisions["exact_context_match"] == 0
    ].copy()

    relevant_context = decisions[
        (decisions["reference_candidate"] == 1)
        | (decisions["predicted_candidate"] == 1)
    ]

    complaint_matches = (
        decisions
        .assign(
            binary_match=(
                decisions["reference_positive"]
                == decisions["predicted_positive"]
            )
        )
        .groupby("annotation_id")["binary_match"]
        .all()
    )

    relevant_context_accuracy = (
        float(
            relevant_context[
                "exact_context_match"
            ].mean()
        )
        if len(relevant_context)
        else None
    )

    comparison_rows = compare_metrics(
        baseline["micro_metrics"],
        overall,
        "AFFIRMED_SYMPTOMS"
    )

    comparison_rows.extend(
        compare_metrics(
            baseline["candidate_detection_metrics"],
            candidate,
            "CANDIDATE_DETECTION"
        )
    )

    comparison = pd.DataFrame(
        comparison_rows
    )

    baseline_categories = pd.read_csv(
        BASELINE_DIR
        / "symptom_evaluation_metrics.csv"
    )

    category_comparison = baseline_categories.merge(
        categories,
        on=["symptom_id", "symptom_name"],
        suffixes=("_baseline", "_upgraded"),
        validate="one_to_one"
    )

    require(
        len(category_comparison) == 20,
        "Category comparison is incomplete"
    )

    require(
        category_comparison[
            "positive_support_baseline"
        ].eq(
            category_comparison[
                "positive_support_upgraded"
            ]
        ).all(),
        "Category reference support changed"
    )

    category_comparison["recall_change"] = (
        category_comparison["recall_upgraded"]
        - category_comparison["recall_baseline"]
    )

    category_comparison["f1_change"] = (
        category_comparison["f1_score_upgraded"]
        - category_comparison["f1_score_baseline"]
    )

    error_summary = categories[
        [
            "symptom_id",
            "symptom_name",
            "positive_support",
            "false_positive",
            "false_negative",
        ]
    ].copy()

    error_summary["total_binary_errors"] = (
        error_summary["false_positive"]
        + error_summary["false_negative"]
    )

    require(
        overall["true_positive"]
        + overall["false_negative"] == 20,
        "Positive support does not reconcile"
    )

    require(
        overall["true_negative"]
        + overall["false_positive"] == 580,
        "Nonpositive support does not reconcile"
    )

    print("[PASS] All 600 decisions evaluated")

    print("[PASS] Baseline comparison validated")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    LOCAL_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    categories.to_csv(
        OUTPUT_DIR
        / "symptom_evaluation_metrics.csv",
        index=False,
        na_rep="NA",
    )

    contexts.to_csv(
        OUTPUT_DIR
        / "symptom_context_metrics.csv",
        index=False,
        na_rep="NA",
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "baseline_comparison.csv",
        index=False,
        na_rep="NA",
    )

    category_comparison.to_csv(
        OUTPUT_DIR
        / "category_comparison.csv",
        index=False,
        na_rep="NA",
    )

    error_summary.to_csv(
        OUTPUT_DIR
        / "symptom_error_summary.csv",
        index=False,
    )

    decisions.to_csv(
        LOCAL_OUTPUT_DIR
        / "pilot_symptom_predictions.csv",
        index=False,
    )

    binary_errors.to_csv(
        LOCAL_OUTPUT_DIR
        / "pilot_binary_errors.csv",
        index=False,
    )

    context_errors.to_csv(
        LOCAL_OUTPUT_DIR
        / "pilot_context_errors.csv",
        index=False,
    )

    report = {
        "evaluation_version": EVALUATION_VERSION,
        "dictionary_version": DICTIONARY_VERSION,
        "extraction_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_type": (
            "DEVELOPMENT_SET_REEVALUATION"
        ),
        "independent_ground_truth": False,
        "independent_holdout": False,
        "frozen_reference_verified": True,
        "pilot_complaints": len(pilot),
        "symptom_categories": len(SYMPTOM_IDS),
        "supported_categories": len(supported),
        "unsupported_categories": (
            len(SYMPTOM_IDS) - len(supported)
        ),
        "dictionary_pattern_count": pattern_count,
        "micro_metrics": overall,
        "candidate_detection_metrics": candidate,
        "macro_supported_categories": macro_supported,
        "macro_all_defined_categories": macro_all_defined,
        "complaint_exact_binary_match_rate": (
            float(complaint_matches.mean())
        ),
        "exact_context_match_rate_all_decisions": (
            float(
                decisions["exact_context_match"].mean()
            )
        ),
        "exact_context_match_rate_relevant_decisions": (
            relevant_context_accuracy
        ),
        "context_relevant_decisions": len(
            relevant_context
        ),
        "binary_error_count": len(binary_errors),
        "context_error_count": len(context_errors),
        "all_nonpositive_baseline_accuracy": (
            freeze["all_nonpositive_baseline_accuracy"]
        ),
        "baseline_micro_metrics": (
            baseline["micro_metrics"]
        ),
        "baseline_candidate_metrics": (
            baseline["candidate_detection_metrics"]
        ),
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                FROZEN_FILE,
                FREEZE_REPORT,
                BASELINE_REPORT,
                DICTIONARY_FILE,
                EXTRACTION_FILE,
                BASELINE_DICTIONARY_FILE,
                BASELINE_EXTRACTION_FILE,
                Path(evaluator.__file__).resolve(),
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Same development complaints used for diagnostics "
            "and re-evaluation.",
            "Dictionary expansion informed by baseline errors.",
            "No independent generalization estimate.",
            "Only 30 complaints and 20 affirmed decisions.",
            "AI-assisted reference annotations.",
            "Eight categories have no affirmed examples.",
            "Automated regression tests are controlled examples.",
            "Reported symptoms are not confirmed vehicle defects.",
        ],
    }

    write_json(
        OUTPUT_DIR / "symptom_evaluation_report.json",
        report
    )

    print("[PASS] Versioned aggregate reports saved")

    print("[PASS] Local predictions and errors saved")

    print("\n" + "=" * 65)
    print("BASELINE VS UPGRADED PERFORMANCE")
    print("=" * 65)

    print("Complaints:", len(pilot))

    print("Symptom decisions:", len(decisions))

    print("Reference positives:", overall["positive_support"])

    print("Predicted positives:", overall["predicted_positive"])

    print("\nAFFIRMED SYMPTOM PERFORMANCE")

    print(
        comparison[
            comparison["metric_group"]
            == "AFFIRMED_SYMPTOMS"
        ][
            [
                "metric",
                "baseline_v102",
                "upgraded_v110",
                "absolute_change",
            ]
        ].to_string(
            index=False,
            na_rep="NA",
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nCANDIDATE DETECTION PERFORMANCE")

    print(
        comparison[
            comparison["metric_group"]
            == "CANDIDATE_DETECTION"
        ][
            [
                "metric",
                "baseline_v102",
                "upgraded_v110",
                "absolute_change",
            ]
        ].to_string(
            index=False,
            na_rep="NA",
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPER-CATEGORY PERFORMANCE")

    print(
        categories[
            [
                "symptom_id",
                "positive_support",
                "true_positive",
                "false_positive",
                "false_negative",
                "precision",
                "recall",
                "f1_score",
            ]
        ].to_string(
            index=False,
            na_rep="NA",
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nCONTEXT PERFORMANCE")

    print(
        contexts[
            [
                "context_code",
                "positive_support",
                "true_positive",
                "false_positive",
                "false_negative",
                "precision",
                "recall",
                "f1_score",
            ]
        ].to_string(
            index=False,
            na_rep="NA",
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nBinary errors:", len(binary_errors))

    print("Context errors:", len(context_errors))

    print("\nOriginal baseline preserved.")

    print("Frozen annotations unchanged.")

    print("Version-aware evaluation completed.")

    print(
        "Results represent development-set improvements, "
        "not independent test accuracy."
    )


if __name__ == "__main__":

    main()