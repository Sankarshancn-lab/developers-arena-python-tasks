"""
Automotive Quality Risk Intelligence
Preliminary symptom extraction evaluation.

Version: 1.0.0

Evaluates the frozen development pilot without modifying
the reference annotations or extraction algorithm.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.symptom_extraction import extract_complaint_symptoms


LOCAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "symptom_validation_local"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

FROZEN_FILE = LOCAL_DIR / "development_pilot_frozen.csv"

FREEZE_REPORT = (
    REPORTS_DIR / "symptom_pilot_freeze_report.json"
)

REFERENCE_FILE = (
    PROJECT_ROOT
    / "docs"
    / "symptom_annotation_reference.csv"
)

SYMPTOM_IDS = [
    f"SYM{i:03d}"
    for i in range(1, 21)
]

CONTEXT_MAP = {
    "AFFIRMED": "A",
    "NEGATED": "N",
    "UNCERTAIN": "U",
    "HYPOTHETICAL": "H",
    "AMBIGUOUS": "M",
}

CONTEXT_CODES = ["A", "N", "U", "H", "M"]

EVALUATION_VERSION = "1.0.0"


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


def verify_frozen_inputs():

    require(
        FREEZE_REPORT.is_file(),
        "Freeze report is missing"
    )

    with FREEZE_REPORT.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    for relative_path, expected_hash in (
        report["file_sha256"].items()
    ):

        path = PROJECT_ROOT / relative_path

        require(
            path.is_file(),
            f"Frozen input missing: {relative_path}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Frozen input changed: {relative_path}"
        )

    return report


def safe_divide(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    require(
        y_true.shape == y_pred.shape,
        "Prediction and reference shapes differ"
    )

    require(
        np.isin(y_true, [0, 1]).all(),
        "Invalid binary reference labels"
    )

    require(
        np.isin(y_pred, [0, 1]).all(),
        "Invalid binary predictions"
    )

    tp = int(
        ((y_true == 1) & (y_pred == 1)).sum()
    )

    fp = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (y_pred == 0)).sum()
    )

    tn = int(
        ((y_true == 0) & (y_pred == 0)).sum()
    )

    total = tp + fp + fn + tn

    return {
        "decisions": total,
        "positive_support": tp + fn,
        "predicted_positive": tp + fp,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1_score": safe_divide(
            2 * tp,
            2 * tp + fp + fn
        ),
        "specificity": safe_divide(
            tn,
            tn + fp
        ),
        "accuracy": safe_divide(
            tp + tn,
            total
        ),
    }


def parse_reference_label(label):

    if label == "X":
        return set()

    codes = label.split(";")

    require(
        all(
            code in CONTEXT_CODES
            for code in codes
        ),
        f"Invalid reference label: {label}"
    )

    require(
        len(codes) == len(set(codes)),
        "Duplicate reference context codes"
    )

    return set(codes)


def extract_prediction_contexts(text):

    result = extract_complaint_symptoms(text)

    contexts = {
        symptom_id: set()
        for symptom_id in SYMPTOM_IDS
    }

    require(
        isinstance(result, dict),
        "Unexpected extraction output"
    )

    require(
        "mentions" in result,
        "Extraction output has no mentions field"
    )

    for mention in result["mentions"]:

        symptom_id = mention["symptom_id"]

        status = mention["context_status"]

        require(
            symptom_id in contexts,
            f"Unknown predicted symptom: {symptom_id}"
        )

        require(
            status in CONTEXT_MAP,
            f"Unknown prediction context: {status}"
        )

        contexts[symptom_id].add(
            CONTEXT_MAP[status]
        )

    derived_affirmed = {
        symptom_id
        for symptom_id, codes in contexts.items()
        if "A" in codes
    }

    reported_affirmed = set(
        result["affirmed_symptom_ids"]
    )

    require(
        derived_affirmed == reported_affirmed,
        "Extraction summary and mentions disagree"
    )

    return contexts


def encode_contexts(codes):

    if not codes:
        return "X"

    return ";".join(
        code
        for code in CONTEXT_CODES
        if code in codes
    )


def classify_binary_outcome(reference, prediction):

    if reference == 1 and prediction == 1:
        return "TP"

    if reference == 0 and prediction == 1:
        return "FP"

    if reference == 1 and prediction == 0:
        return "FN"

    return "TN"


def mean_defined(values):

    defined = [
        value
        for value in values
        if value is not None
        and not pd.isna(value)
    ]

    return {
        "value": (
            float(np.mean(defined))
            if defined else None
        ),
        "defined_categories": len(defined),
    }


def evaluate_pilot(pilot, symptom_names):

    records = []

    for row in pilot.to_dict("records"):

        predicted_contexts = (
            extract_prediction_contexts(
                row["masked_text"]
            )
        )

        for symptom_id in SYMPTOM_IDS:

            reference_codes = (
                parse_reference_label(
                    row[symptom_id]
                )
            )

            prediction_codes = (
                predicted_contexts[symptom_id]
            )

            reference_positive = int(
                "A" in reference_codes
            )

            prediction_positive = int(
                "A" in prediction_codes
            )

            records.append({
                "annotation_id": row["annotation_id"],
                "symptom_id": symptom_id,
                "symptom_name": symptom_names[symptom_id],
                "reference_context": encode_contexts(
                    reference_codes
                ),
                "predicted_context": encode_contexts(
                    prediction_codes
                ),
                "reference_positive": reference_positive,
                "predicted_positive": prediction_positive,
                "reference_candidate": int(
                    bool(reference_codes)
                ),
                "predicted_candidate": int(
                    bool(prediction_codes)
                ),
                "binary_outcome": (
                    classify_binary_outcome(
                        reference_positive,
                        prediction_positive
                    )
                ),
                "exact_context_match": int(
                    reference_codes == prediction_codes
                ),
            })

    return pd.DataFrame(records)


def category_metrics(decisions, symptom_names):

    rows = []

    for symptom_id in SYMPTOM_IDS:

        subset = decisions[
            decisions["symptom_id"] == symptom_id
        ]

        metrics = calculate_metrics(
            subset["reference_positive"],
            subset["predicted_positive"]
        )

        rows.append({
            "symptom_id": symptom_id,
            "symptom_name": symptom_names[symptom_id],
            **metrics,
            "supported_category": (
                metrics["positive_support"] > 0
            ),
        })

    return pd.DataFrame(rows)


def context_metrics(decisions):

    rows = []

    for context_code in CONTEXT_CODES:

        reference = decisions[
            "reference_context"
        ].map(
            lambda value: int(
                context_code in value.split(";")
            )
        )

        prediction = decisions[
            "predicted_context"
        ].map(
            lambda value: int(
                context_code in value.split(";")
            )
        )

        rows.append({
            "context_code": context_code,
            **calculate_metrics(
                reference,
                prediction
            )
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 65)
    print("SYMPTOM EXTRACTION PILOT EVALUATION")
    print("=" * 65)

    freeze = verify_frozen_inputs()

    print("[PASS] Frozen input fingerprints verified")

    pilot = pd.read_csv(
        FROZEN_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    reference = pd.read_csv(
        REFERENCE_FILE,
        dtype=str,
        encoding="utf-8-sig"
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
        pilot["review_required"]
        .eq("NO").all(),
        "Unresolved annotation reviews"
    )

    require(
        reference["symptom_id"].is_unique,
        "Duplicate reference symptom IDs"
    )

    require(
        set(reference["symptom_id"])
        == set(SYMPTOM_IDS),
        "Unexpected symptom reference categories"
    )

    symptom_names = dict(
        zip(
            reference["symptom_id"],
            reference["symptom_name"]
        )
    )

    print("[PASS] Pilot and symptom reference loaded")

    decisions = evaluate_pilot(
        pilot,
        symptom_names
    )

    require(
        len(decisions) == 600,
        "Unexpected number of symptom decisions"
    )

    require(
        not decisions.duplicated(
            ["annotation_id", "symptom_id"]
        ).any(),
        "Duplicate symptom decisions"
    )

    require(
        decisions["reference_positive"].sum()
        == freeze["affirmed_symptom_decisions"],
        "Positive support differs from freeze report"
    )

    print("[PASS] All 600 symptom decisions generated")

    overall = calculate_metrics(
        decisions["reference_positive"],
        decisions["predicted_positive"]
    )

    categories = category_metrics(
        decisions,
        symptom_names
    )

    contexts = context_metrics(decisions)

    supported = categories[
        categories["supported_category"]
    ]

    macro_supported = {
        metric: mean_defined(
            supported[metric].tolist()
        )
        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]
    }

    macro_all_defined = {
        metric: mean_defined(
            categories[metric].tolist()
        )
        for metric in [
            "precision",
            "recall",
            "f1_score",
        ]
    }

    candidate_metrics = calculate_metrics(
        decisions["reference_candidate"],
        decisions["predicted_candidate"]
    )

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

    binary_errors = decisions[
        decisions["binary_outcome"].isin(
            ["FP", "FN"]
        )
    ].copy()

    context_errors = decisions[
        decisions["exact_context_match"] == 0
    ].copy()

    context_relevant = decisions[
        (decisions["reference_candidate"] == 1)
        | (decisions["predicted_candidate"] == 1)
    ]

    relevant_context_accuracy = (
        float(
            context_relevant[
                "exact_context_match"
            ].mean()
        )
        if len(context_relevant)
        else None
    )

    require(
        sum(
            overall[key]
            for key in [
                "true_positive",
                "false_positive",
                "false_negative",
                "true_negative",
            ]
        ) == 600,
        "Confusion matrix totals do not reconcile"
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOCAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    categories.to_csv(
        REPORTS_DIR
        / "symptom_evaluation_metrics.csv",
        index=False,
        na_rep="NA"
    )

    contexts.to_csv(
        REPORTS_DIR
        / "symptom_context_metrics.csv",
        index=False,
        na_rep="NA"
    )

    decisions.to_csv(
        LOCAL_DIR
        / "pilot_symptom_predictions.csv",
        index=False
    )

    binary_errors.to_csv(
        LOCAL_DIR
        / "pilot_binary_errors.csv",
        index=False
    )

    context_errors.to_csv(
        LOCAL_DIR
        / "pilot_context_errors.csv",
        index=False
    )

    error_summary = (
        categories[
            [
                "symptom_id",
                "symptom_name",
                "positive_support",
                "false_positive",
                "false_negative",
            ]
        ]
        .copy()
    )

    error_summary["total_binary_errors"] = (
        error_summary["false_positive"]
        + error_summary["false_negative"]
    )

    error_summary.sort_values(
        "total_binary_errors",
        ascending=False
    ).to_csv(
        REPORTS_DIR
        / "symptom_error_summary.csv",
        index=False
    )

    report = {
        "evaluation_version": EVALUATION_VERSION,
        "evaluation_type": (
            "PRELIMINARY_DEVELOPMENT_PILOT"
        ),
        "independent_ground_truth": False,
        "frozen_inputs_verified": True,
        "freeze_report_sha256": sha256_file(
            FREEZE_REPORT
        ),
        "pilot_complaints": len(pilot),
        "symptom_categories": len(SYMPTOM_IDS),
        "supported_categories": len(supported),
        "unsupported_categories": (
            len(SYMPTOM_IDS) - len(supported)
        ),
        "primary_positive_definition": (
            "Any affirmed symptom context"
        ),
        "micro_metrics": overall,
        "macro_supported_categories": (
            macro_supported
        ),
        "macro_all_defined_categories": (
            macro_all_defined
        ),
        "candidate_detection_metrics": (
            candidate_metrics
        ),
        "complaint_exact_binary_match_rate": (
            float(complaint_matches.mean())
        ),
        "exact_context_match_rate_all_decisions": (
            float(
                decisions[
                    "exact_context_match"
                ].mean()
            )
        ),
        "exact_context_match_rate_relevant_decisions": (
            relevant_context_accuracy
        ),
        "context_relevant_decisions": (
            len(context_relevant)
        ),
        "binary_error_count": len(binary_errors),
        "context_error_count": len(context_errors),
        "all_nonpositive_baseline_accuracy": (
            freeze[
                "all_nonpositive_baseline_accuracy"
            ]
        ),
        "undefined_metric_policy": (
            "Undefined metrics are represented as "
            "null in JSON and NA in CSV. Macro "
            "averages exclude undefined values and "
            "report their contributing category counts."
        ),
        "limitations": [
            "Only 30 development complaints.",
            "AI-assisted reference annotations.",
            "No independent second annotator.",
            "No independent holdout evaluation.",
            "Only 20 affirmed symptom decisions.",
            "Eight categories have no positive support.",
            "No negated or uncertain reference examples.",
            "Decisions within complaints are dependent.",
            "Reported symptoms are not confirmed defects.",
        ],
    }

    with (
        REPORTS_DIR
        / "symptom_evaluation_report.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("[PASS] Evaluation metrics calculated")
    print("[PASS] Aggregate evaluation reports saved")
    print("[PASS] Local error analysis files saved")

    print("\n" + "=" * 65)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Complaints evaluated: {len(pilot)}")
    print(f"Symptom decisions: {len(decisions)}")

    print(
        "Reference positives:",
        overall["positive_support"]
    )

    print(
        "Predicted positives:",
        overall["predicted_positive"]
    )

    print(
        "\nTrue positives:",
        overall["true_positive"]
    )

    print(
        "False positives:",
        overall["false_positive"]
    )

    print(
        "False negatives:",
        overall["false_negative"]
    )

    print(
        "True negatives:",
        overall["true_negative"]
    )

    print("\nMicro-averaged metrics:")

    for metric in [
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "accuracy",
    ]:

        value = overall[metric]

        formatted = (
            f"{value:.4f}"
            if value is not None
            else "UNDEFINED"
        )

        print(f"  {metric}: {formatted}")

    print("\nMacro metrics — supported categories:")

    for metric, result in macro_supported.items():

        value = result["value"]

        formatted = (
            f"{value:.4f}"
            if value is not None
            else "UNDEFINED"
        )

        print(
            f"  {metric}: {formatted} "
            f"({result['defined_categories']} categories)"
        )

    print("\nPer-category results:")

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
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nContext evaluation:")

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
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        "\nAll-nonpositive baseline accuracy: "
        f"{freeze['all_nonpositive_baseline_accuracy']:.2%}"
    )

    print(
        f"Binary errors: {len(binary_errors)}"
    )

    print(
        f"Context errors: {len(context_errors)}"
    )

    print("\nEvaluation completed successfully.")

    print(
        "Results represent preliminary development "
        "performance, not independent test accuracy."
    )


if __name__ == "__main__":
    main()