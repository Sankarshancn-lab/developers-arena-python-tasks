"""
Automotive Quality Risk Intelligence

Complaint narrative quality assessment.

Produces aggregate statistics without exporting
individual consumer complaint narratives.
"""

import json
import re

import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR


EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?"
    r"(?:\(\d{3}\)|\d{3})[-.\s]?"
    r"\d{3}[-.\s]?\d{4}(?!\d)"
)

VIN_PATTERN = re.compile(
    r"\b[A-HJ-NPR-Z0-9]{17}\b",
    re.IGNORECASE
)

URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE
)


def main():

    print("=" * 70)
    print("COMPLAINT NARRATIVE QUALITY PROFILING")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    complaints = pd.read_parquet(
        PROCESSED_DIR / "complaints_cleaned.parquet",
        columns=[
            "complaint_id",
            "complaint_description",
            "complaint_received_date",
            "reported_severe_outcome",
        ]
    )

    assert complaints["complaint_id"].is_unique

    text = (
        complaints["complaint_description"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    complaints["narrative_available"] = text.notna()

    complaints["character_count"] = text.str.len()

    complaints["word_count"] = (
        text.str.findall(r"\b\w+\b").str.len()
    )

    normalized = (
        text.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    valid = normalized.dropna()

    total = len(complaints)

    available = int(text.notna().sum())

    missing = total - available

    unique_narratives = int(valid.nunique())

    duplicate_excess = int(
        len(valid) - unique_narratives
    )

    duplicate_members = int(
        valid.duplicated(keep=False).sum()
    )

    short_narratives = int(
        complaints["word_count"].lt(10).sum()
    )

    very_long_narratives = int(
        complaints["word_count"].gt(1000).sum()
    )

    print("\nNARRATIVE COMPLETENESS")

    print(f"Unique complaints: {total:,}")
    print(f"Available narratives: {available:,}")
    print(f"Missing narratives: {missing:,}")
    print(
        f"Narrative coverage: "
        f"{available / total * 100:.2f}%"
    )

    print("\nNARRATIVE DUPLICATION")

    print(
        f"Distinct normalized narratives: "
        f"{unique_narratives:,}"
    )

    print(
        f"Duplicate narratives beyond first occurrence: "
        f"{duplicate_excess:,}"
    )

    print(
        f"Complaints belonging to duplicate text groups: "
        f"{duplicate_members:,}"
    )

    print("\nNARRATIVE LENGTH STATISTICS")

    length_summary = (
        complaints[
            ["character_count", "word_count"]
        ]
        .describe(
            percentiles=[
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
            ]
        )
    )

    print(length_summary.to_string())

    print(
        f"\nNarratives with fewer than 10 words: "
        f"{short_narratives:,}"
    )

    print(
        f"Narratives with more than 1,000 words: "
        f"{very_long_narratives:,}"
    )

    patterns = {
        "possible_email_addresses": EMAIL_PATTERN,
        "possible_phone_numbers": PHONE_PATTERN,
        "possible_vin_identifiers": VIN_PATTERN,
        "possible_urls": URL_PATTERN,
    }

    privacy_counts = {}

    print("\nPOTENTIAL PRIVACY-SENSITIVE PATTERNS")

    for name, pattern in patterns.items():

        count = int(
            text.str.contains(
                pattern,
                na=False
            ).sum()
        )

        privacy_counts[name] = count

        print(f"{name}: {count:,}")

    complaints["year"] = (
        complaints[
            "complaint_received_date"
        ].dt.year
    )

    annual_profile = (
        complaints.groupby("year")
        .agg(
            total_complaints=(
                "complaint_id", "size"
            ),
            available_narratives=(
                "narrative_available", "sum"
            ),
            median_word_count=(
                "word_count", "median"
            ),
            mean_word_count=(
                "word_count", "mean"
            ),
        )
        .reset_index()
    )

    annual_profile["coverage_percent"] = (
        annual_profile["available_narratives"]
        / annual_profile["total_complaints"]
        * 100
    ).round(2)

    print("\nANNUAL NARRATIVE PROFILE")

    print(
        annual_profile.to_string(index=False)
    )

    severity_profile = (
        complaints.groupby(
            "reported_severe_outcome",
            dropna=False
        )
        .agg(
            total_complaints=(
                "complaint_id", "size"
            ),
            available_narratives=(
                "narrative_available", "sum"
            ),
            median_word_count=(
                "word_count", "median"
            ),
            mean_word_count=(
                "word_count", "mean"
            ),
        )
        .reset_index()
    )

    print("\nNARRATIVE PROFILE BY SEVERITY")

    print(
        severity_profile.to_string(index=False)
    )

    annual_profile.to_csv(
        REPORTS_DIR / "annual_narrative_profile.csv",
        index=False
    )

    severity_profile.to_csv(
        REPORTS_DIR / "severity_narrative_profile.csv",
        index=False
    )

    length_summary.to_csv(
        REPORTS_DIR / "narrative_length_statistics.csv"
    )

    report = {
        "total_complaints": total,
        "available_narratives": available,
        "missing_narratives": missing,
        "narrative_coverage_percent": round(
            available / total * 100, 2
        ),
        "distinct_normalized_narratives":
            unique_narratives,
        "duplicate_narratives_beyond_first":
            duplicate_excess,
        "complaints_in_duplicate_text_groups":
            duplicate_members,
        "narratives_below_10_words":
            short_narratives,
        "narratives_above_1000_words":
            very_long_narratives,
        "median_word_count": float(
            complaints["word_count"].median()
        ),
        "mean_word_count": float(
            complaints["word_count"].mean()
        ),
        "privacy_pattern_counts": privacy_counts,
    }

    with (
        REPORTS_DIR / "narrative_quality_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nOUTPUT FILES")

    print("reports/annual_narrative_profile.csv")
    print("reports/severity_narrative_profile.csv")
    print("reports/narrative_length_statistics.csv")
    print("reports/narrative_quality_report.json")

    print("\nNARRATIVE QUALITY PROFILING COMPLETED")


if __name__ == "__main__":
    main()