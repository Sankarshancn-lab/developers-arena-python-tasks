"""
Automotive Quality Risk Intelligence

Privacy-aware complaint narrative preprocessing.

Processed narratives are intended for local analysis only.
Pattern masking does not guarantee anonymization.
"""

import json
import re
import unicodedata

import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR


MIN_WORDS = 10
DEVELOPMENT_END = pd.Timestamp("2022-12-31")

PATTERNS = {
    "url": re.compile(
        r"https?://\S+|www\.\S+",
        re.IGNORECASE
    ),

    "email": re.compile(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        re.IGNORECASE
    ),

    "vin": re.compile(
        r"\b[A-HJ-NPR-Z0-9]{17}\b",
        re.IGNORECASE
    ),

    "phone": re.compile(
        r"(?<!\d)(?:\+?1[-.\s]?)?"
        r"(?:\(\d{3}\)|\d{3})[-.\s]?"
        r"\d{3}[-.\s]?\d{4}(?!\d)"
    ),
}

TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[-'][a-z0-9]+)*"
)

MASK_TOKENS = {
    "maskedurl",
    "maskedemail",
    "maskedvin",
    "maskedphone",
}


def preprocess_text(value):

    if pd.isna(value):
        return "", "", 0, 0

    text = unicodedata.normalize(
        "NFKC",
        str(value)
    ).lower()

    text = text.replace("’", "'")
    text = text.replace("‘", "'")

    mask_count = 0

    # Mask potentially identifying patterns.

    for name, pattern in PATTERNS.items():

        text, count = pattern.subn(
            f" masked{name} ",
            text
        )

        mask_count += count

    # Preserve important negation.

    text = re.sub(
        r"\bcan't\b",
        "can not",
        text
    )

    text = re.sub(
        r"\bwon't\b",
        "will not",
        text
    )

    text = re.sub(
        r"n't\b",
        " not",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    masked_text = text

    # Tokenization for NLP analysis.

    tokens = TOKEN_PATTERN.findall(text)

    # Remove privacy placeholders and purely
    # numeric tokens from lexical features.

    tokens = [
        token
        for token in tokens
        if token not in MASK_TOKENS
        and not token.isdigit()
    ]

    cleaned_text = " ".join(tokens)

    return (
        masked_text,
        cleaned_text,
        len(tokens),
        mask_count
    )


def assign_split(date):

    if pd.isna(date):
        return "UNKNOWN"

    if date <= DEVELOPMENT_END:
        return "DEVELOPMENT"

    if date.year == 2023:
        return "VALIDATION"

    if date.year == 2024:
        return "HOLDOUT"

    return "OUTSIDE_PERIOD"


def main():

    print("=" * 70)
    print("NLP PREPROCESSING PIPELINE")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    complaints = pd.read_parquet(
        PROCESSED_DIR / "complaints_cleaned.parquet",
        columns=[
            "complaint_id",
            "make",
            "model",
            "model_year",
            "complaint_received_date",
            "availability_date",
            "reported_severe_outcome",
            "complaint_description",
        ]
    )

    assert complaints["complaint_id"].is_unique

    print(f"\nLoaded complaints: {len(complaints):,}")

    raw_text = (
        complaints["complaint_description"]
        .astype("string")
        .str.strip()
    )

    normalized_raw = (
        raw_text.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Audit duplicates without removing complaints.

    complaints["duplicate_raw_narrative"] = (
        normalized_raw.notna()
        & normalized_raw.duplicated(keep=False)
    )

    complaints["source_character_count"] = (
        raw_text.str.len()
    )

    complaints["possible_source_length_limit"] = (
        complaints["source_character_count"].eq(2048)
    )

    print("\nProcessing complaint narratives...")

    results = []

    for i, value in enumerate(raw_text, start=1):

        results.append(
            preprocess_text(value)
        )

        if i % 50000 == 0:

            print(
                f"Processed {i:,} narratives"
            )

    processed = pd.DataFrame(
        results,
        columns=[
            "masked_text",
            "cleaned_text",
            "cleaned_word_count",
            "privacy_patterns_masked",
        ],
        index=complaints.index
    )

    complaints = pd.concat(
        [complaints, processed],
        axis=1
    )

    complaints["nlp_eligible"] = (
        complaints["cleaned_word_count"].ge(
            MIN_WORDS
        )
    )

    complaints["contains_masked_patterns"] = (
        complaints["privacy_patterns_masked"].gt(0)
    )

    complaints["duplicate_cleaned_narrative"] = (
        complaints["cleaned_text"].ne("")
        & complaints["cleaned_text"].duplicated(
            keep=False
        )
    )

    # Use availability date rather than incident date
    # for chronological development splits.

    complaints["temporal_split"] = (
        complaints["availability_date"]
        .map(assign_split)
    )

    complaints["availability_month"] = (
        complaints["availability_date"]
        .dt.to_period("M")
        .astype(str)
    )

    # Audit remaining detectable privacy patterns.

    residual_counts = {}

    print("\nPOST-MASKING PRIVACY AUDIT")

    for name, pattern in PATTERNS.items():

        remaining = int(
            complaints["masked_text"]
            .str.contains(pattern, na=False)
            .sum()
        )

        residual_counts[name] = remaining

        print(
            f"Remaining detectable {name} patterns: "
            f"{remaining:,}"
        )

    # Chronological split summary.

    split_summary = (
        complaints.groupby("temporal_split")
        .agg(
            total_complaints=(
                "complaint_id", "size"
            ),

            eligible_narratives=(
                "nlp_eligible", "sum"
            ),

            masked_narratives=(
                "contains_masked_patterns", "sum"
            ),

            median_cleaned_words=(
                "cleaned_word_count", "median"
            ),
        )
        .reset_index()
    )

    split_summary["nlp_eligibility_percent"] = (
        split_summary["eligible_narratives"]
        / split_summary["total_complaints"]
        * 100
    ).round(2)

    print("\nTEMPORAL DATA SPLITS")

    print(
        split_summary.to_string(index=False)
    )

    # Integrity checks.

    assert complaints["complaint_id"].is_unique

    assert len(complaints) == len(raw_text)

    assert complaints["cleaned_text"].notna().all()

    assert complaints["cleaned_word_count"].ge(0).all()

    assert (
        complaints["privacy_patterns_masked"]
        .ge(0)
        .all()
    )

    assert (
        split_summary["total_complaints"].sum()
        == len(complaints)
    )

    assert (
        complaints.loc[
            complaints["temporal_split"].eq(
                "DEVELOPMENT"
            ),
            "availability_date"
        ] <= DEVELOPMENT_END
    ).all()

    print("\nAll NLP integrity checks passed.")

    # Do not retain original narratives in
    # the new NLP output.

    complaints = complaints.drop(
        columns=[
            "complaint_description"
        ]
    )

    output_path = (
        PROCESSED_DIR /
        "complaint_nlp_local.parquet"
    )

    complaints.to_parquet(
        output_path,
        index=False
    )

    split_summary.to_csv(
        REPORTS_DIR /
        "nlp_temporal_split_summary.csv",
        index=False
    )

    total = len(complaints)

    eligible = int(
        complaints["nlp_eligible"].sum()
    )

    report = {
        "total_complaints": total,

        "eligible_narratives": eligible,

        "ineligible_narratives": total - eligible,

        "nlp_eligibility_percent": round(
            eligible / total * 100,
            2
        ),

        "minimum_cleaned_words": MIN_WORDS,

        "narratives_with_masked_patterns": int(
            complaints[
                "contains_masked_patterns"
            ].sum()
        ),

        "total_patterns_masked": int(
            complaints[
                "privacy_patterns_masked"
            ].sum()
        ),

        "duplicate_raw_narrative_members": int(
            complaints[
                "duplicate_raw_narrative"
            ].sum()
        ),

        "duplicate_cleaned_narrative_members": int(
            complaints[
                "duplicate_cleaned_narrative"
            ].sum()
        ),

        "possible_source_length_limit_records": int(
            complaints[
                "possible_source_length_limit"
            ].sum()
        ),

        "empty_cleaned_narratives": int(
            complaints["cleaned_text"].eq("").sum()
        ),

        "median_cleaned_word_count": float(
            complaints[
                "cleaned_word_count"
            ].median()
        ),

        "temporal_split_counts": {
            str(key): int(value)
            for key, value in complaints[
                "temporal_split"
            ].value_counts().items()
        },

        "residual_privacy_pattern_counts":
            residual_counts,

        "development_end": str(
            DEVELOPMENT_END.date()
        ),

        "privacy_warning": (
            "Pattern masking does not guarantee "
            "anonymization. Narrative-level data "
            "must remain local."
        ),
    }

    with (
        REPORTS_DIR /
        "nlp_preprocessing_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nNLP PREPROCESSING SUMMARY")

    for key, value in report.items():

        print(f"{key}: {value}")

    print("\nOUTPUT FILES")

    print(
        "data/processed/complaint_nlp_local.parquet"
    )

    print(
        "reports/nlp_temporal_split_summary.csv"
    )

    print(
        "reports/nlp_preprocessing_report.json"
    )

    print("\nNLP PREPROCESSING COMPLETED")


if __name__ == "__main__":
    main()