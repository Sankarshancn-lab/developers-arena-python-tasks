"""
Automotive Quality Risk Intelligence

Symptom extraction root cause diagnostics.

Version: 1.0.0

Read-only diagnostic analysis of the frozen development pilot.
Does not modify annotations, dictionary or extraction rules.
"""

import sys
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.symptom_dictionary import (
    compile_dictionary,
    find_matching_symptoms,
)

from src.symptom_extraction import (
    extract_complaint_symptoms,
)


LOCAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "symptom_validation_local"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

FROZEN_FILE = LOCAL_DIR / "development_pilot_frozen.csv"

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


def main():

    print("=" * 65)
    print("SYMPTOM EXTRACTION ROOT CAUSE DIAGNOSTICS")
    print("=" * 65)

    if not FROZEN_FILE.is_file():
        raise FileNotFoundError(FROZEN_FILE)

    pilot = pd.read_csv(
        FROZEN_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    if len(pilot) != 30:
        raise ValueError("Unexpected pilot size")

    if not pilot["annotation_id"].is_unique:
        raise ValueError("Duplicate annotation IDs")

    if not pilot["annotation_status"].eq("COMPLETED").all():
        raise ValueError("Incomplete pilot annotations")

    compiled = compile_dictionary()

    print("[PASS] Frozen pilot loaded")
    print("[PASS] Dictionary compiled")

    diagnostic_rows = []

    for row in pilot.to_dict("records"):

        text = row["masked_text"]

        dictionary_matches = set(
            find_matching_symptoms(
                text,
                compiled,
            )
        )

        extraction = extract_complaint_symptoms(text)

        extracted_contexts = {
            symptom_id: set()
            for symptom_id in SYMPTOM_IDS
        }

        for mention in extraction["mentions"]:

            symptom_id = mention["symptom_id"]

            context_status = mention["context_status"]

            extracted_contexts[symptom_id].add(
                CONTEXT_MAP[context_status]
            )

        for symptom_id in SYMPTOM_IDS:

            reference_label = row[symptom_id]

            reference_codes = (
                set()
                if reference_label == "X"
                else set(reference_label.split(";"))
            )

            predicted_codes = extracted_contexts[symptom_id]

            dictionary_detected = (
                symptom_id in dictionary_matches
            )

            extraction_detected = bool(predicted_codes)

            if reference_codes:

                if not dictionary_detected:

                    if not extraction_detected:

                        cause = "NO_DICTIONARY_OR_EXTRACTION_MATCH"

                    elif reference_codes == predicted_codes:

                        cause = "SUPPLEMENTARY_EXTRACTION_MATCH"

                    else:

                        cause = "SUPPLEMENTARY_CONTEXT_MISMATCH"

                elif not extraction_detected:

                    cause = "DICTIONARY_MATCH_LOST_IN_EXTRACTION"

                elif reference_codes != predicted_codes:

                    cause = "CONTEXT_MISMATCH"

                else:

                    cause = "CORRECT_MATCH"

            elif extraction_detected:

                cause = "UNSUPPORTED_EXTRACTED_CANDIDATE"

            elif dictionary_detected:

                cause = "UNSUPPORTED_DICTIONARY_ONLY_MATCH"

            else:

                cause = "CORRECT_NONCANDIDATE"

            diagnostic_rows.append({
                "annotation_id": row["annotation_id"],
                "symptom_id": symptom_id,
                "reference_context": reference_label,
                "dictionary_detected": dictionary_detected,
                "extraction_detected": extraction_detected,
                "predicted_context": (
                    ";".join(
                        code
                        for code in ["A", "N", "U", "H", "M"]
                        if code in predicted_codes
                    )
                    if predicted_codes
                    else "X"
                ),
                "reference_candidate": bool(reference_codes),
                "reference_affirmed": "A" in reference_codes,
                "predicted_affirmed": "A" in predicted_codes,
                "diagnostic_category": cause,
            })

    diagnostics = pd.DataFrame(diagnostic_rows)

    if len(diagnostics) != 600:
        raise ValueError("Unexpected diagnostic decision count")

    if diagnostics.duplicated(
        ["annotation_id", "symptom_id"]
    ).any():
        raise ValueError("Duplicate diagnostic decisions")

    candidates = diagnostics[
        diagnostics["reference_candidate"]
    ].copy()

    if len(candidates) != 26:
        raise ValueError("Unexpected reference candidate count")

    print("[PASS] All 600 decisions inspected")

    print("\nREFERENCE CANDIDATE DIAGNOSTICS")

    print(
        candidates[
            [
                "annotation_id",
                "symptom_id",
                "reference_context",
                "dictionary_detected",
                "extraction_detected",
                "predicted_context",
                "diagnostic_category",
            ]
        ].to_string(index=False)
    )

    dictionary_hits = int(
        candidates["dictionary_detected"].sum()
    )

    extraction_hits = int(
        candidates["extraction_detected"].sum()
    )

    dictionary_unsupported = int(
        (
            ~diagnostics["reference_candidate"]
            & diagnostics["dictionary_detected"]
        ).sum()
    )

    extraction_unsupported = int(
        (
            ~diagnostics["reference_candidate"]
            & diagnostics["extraction_detected"]
        ).sum()
    )

    cause_counts = {
        str(key): int(value)
        for key, value in candidates[
            "diagnostic_category"
        ].value_counts().items()
    }

    print("\n" + "=" * 65)
    print("ROOT CAUSE SUMMARY")
    print("=" * 65)

    print("Reference candidates:", len(candidates))

    print("Direct dictionary hits:", dictionary_hits)

    print("Context extraction hits:", extraction_hits)

    print(
        "Dictionary candidate recall:",
        f"{dictionary_hits / len(candidates):.2%}"
    )

    print(
        "Extraction candidate recall:",
        f"{extraction_hits / len(candidates):.2%}"
    )

    print(
        "Unsupported dictionary candidates:",
        dictionary_unsupported
    )

    print(
        "Unsupported extracted candidates:",
        extraction_unsupported
    )

    print("\nDiagnostic categories:")

    for category, count in cause_counts.items():
        print(f"  {category}: {count}")

    print("\n" + "=" * 65)
    print("CONTROLLED LANGUAGE VARIATION TESTS")
    print("=" * 65)

    samples = [
        ("SYM001", "the engine stalled"),
        ("SYM001", "the vehicle stalled"),
        ("SYM001", "the car died"),
        ("SYM001", "the engine cuts out"),
        ("SYM002", "the engine lost power"),
        ("SYM002", "all propulsion power was lost"),
        ("SYM006", "the brakes failed"),
        ("SYM006", "the brake line failed"),
        ("SYM006", "the brake pedal went to the floor"),
        ("SYM008", "the steering wheel locked"),
        ("SYM008", "the steering wheel was locked"),
        ("SYM008", "the steering wheel was hard to turn"),
        ("SYM011", "the transmission would not shift"),
        ("SYM011", "the van won't shift into third gear"),
        ("SYM012", "the car would not start"),
        ("SYM013", "the battery died"),
        ("SYM013", "the battery was dead"),
        ("SYM018", "the vehicle accelerated unexpectedly"),
        ("SYM018", "the truck accelerated while braking"),
        ("SYM019", "the windshield cracked"),
        ("SYM019", "a crack appeared in the windshield"),
        ("SYM020", "the backup camera stopped working"),
        ("SYM020", "the backup camera blacked out"),
    ]

    probe_rows = []

    for expected, text in samples:

        dictionary_matches = set(
            find_matching_symptoms(text, compiled)
        )

        result = extract_complaint_symptoms(text)

        affirmed = set(
            result["affirmed_symptom_ids"]
        )

        probe_rows.append({
            "sentence": text,
            "expected_symptom": expected,
            "dictionary_matches": ";".join(
                sorted(dictionary_matches)
            ),
            "affirmed_predictions": ";".join(
                sorted(affirmed)
            ),
            "dictionary_hit": expected in dictionary_matches,
            "affirmed_hit": expected in affirmed,
        })

    probes = pd.DataFrame(probe_rows)

    print(
        probes[
            [
                "sentence",
                "expected_symptom",
                "dictionary_hit",
                "affirmed_hit",
            ]
        ].to_string(index=False)
    )

    report = {
        "diagnostic_version": "1.0.0",
        "evaluation_scope": "DEVELOPMENT_PILOT",
        "complaints": len(pilot),
        "total_decisions": len(diagnostics),
        "reference_candidates": len(candidates),
        "direct_dictionary_hits": dictionary_hits,
        "extraction_hits": extraction_hits,
        "dictionary_candidate_recall": (
            dictionary_hits / len(candidates)
        ),
        "extraction_candidate_recall": (
            extraction_hits / len(candidates)
        ),
        "unsupported_dictionary_candidates": (
            dictionary_unsupported
        ),
        "unsupported_extracted_candidates": (
            extraction_unsupported
        ),
        "reference_candidate_diagnostic_counts": cause_counts,
        "controlled_probes": {
            "total": len(probes),
            "dictionary_hits": int(
                probes["dictionary_hit"].sum()
            ),
            "affirmed_hits": int(
                probes["affirmed_hit"].sum()
            ),
            "independent_test": False,
        },
        "limitations": [
            "Development-only diagnostics.",
            "AI-assisted reference annotations.",
            "Missing matches may reflect annotation ambiguity.",
            "Controlled probes are not representative accuracy tests.",
            "No independent holdout evaluation.",
        ],
    }

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    diagnostics.to_csv(
        LOCAL_DIR / "pilot_root_cause_diagnostics.csv",
        index=False,
    )

    candidates.to_csv(
        LOCAL_DIR / "pilot_candidate_diagnostics.csv",
        index=False,
    )

    probes.to_csv(
        REPORTS_DIR / "symptom_language_variation_tests.csv",
        index=False,
    )

    with (
        REPORTS_DIR / "symptom_root_cause_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n[PASS] Diagnostic reports saved")

    print("No annotations or extraction rules modified.")

    print("\nRoot cause diagnostics completed.")


if __name__ == "__main__":
    main()