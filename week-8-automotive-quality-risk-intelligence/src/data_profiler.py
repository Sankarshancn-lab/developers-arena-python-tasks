"""
Dataset quality profiling.

Measures:
- Record counts
- Missing values
- Unique identifiers
- Repeated identifiers
- Date coverage
- Invalid dates
- Category distributions
"""

import json
import pandas as pd

from collections import Counter

from config import REPORTS_DIR

from data_loader import (
    load_complaints,
    load_recalls,
    load_investigations,
    load_recall_documents,
)


def profile_dataset(
    name,
    loader,
    identifier,
    date_columns,
    category_columns
):

    print("\n" + "=" * 70)
    print(f"PROFILING: {name.upper()}")
    print("=" * 70)

    total_rows = 0
    missing = Counter()
    identifiers = set()
    missing_identifiers = 0

    date_ranges = {
        col: {
            "min": None,
            "max": None,
            "invalid": 0,
            "missing": 0,
        }
        for col in date_columns
    }

    categories = {
        col: Counter()
        for col in category_columns
    }

    for chunk in loader():

        total_rows += len(chunk)

        # Missing-value profiling
        for col in chunk.columns:

            values = chunk[col].str.strip()

            missing[col] += int(
                values.eq("").sum()
            )

        # Identifier profiling
        ids = chunk[identifier].str.strip()

        missing_identifiers += int(
            ids.eq("").sum()
        )

        identifiers.update(
            ids[ids.ne("")].tolist()
        )

        # Date profiling
        for col in date_columns:

            raw_dates = chunk[col].str.strip()

            valid_format = raw_dates.str.fullmatch(
                r"\d{8}"
            )

            parsed = pd.to_datetime(
                raw_dates.where(valid_format),
                format="%Y%m%d",
                errors="coerce"
            )

            stats = date_ranges[col]

            stats["missing"] += int(
                raw_dates.eq("").sum()
            )

            stats["invalid"] += int(
                (
                    raw_dates.ne("") &
                    parsed.isna()
                ).sum()
            )

            valid_dates = parsed.dropna()

            if not valid_dates.empty:

                current_min = valid_dates.min()
                current_max = valid_dates.max()

                if (
                    stats["min"] is None
                    or current_min < stats["min"]
                ):
                    stats["min"] = current_min

                if (
                    stats["max"] is None
                    or current_max > stats["max"]
                ):
                    stats["max"] = current_max

        # Category profiling
        for col in category_columns:

            values = chunk[col].str.strip()

            categories[col].update(
                values[values.ne("")].tolist()
            )

        print(
            f"\rProcessed {total_rows:,} records",
            end="",
            flush=True
        )

    print()

    missing_summary = {
        col: {
            "count": int(count),
            "percentage": round(
                count / total_rows * 100, 2
            ) if total_rows else 0,
        }
        for col, count in missing.items()
    }

    for stats in date_ranges.values():

        for key in ["min", "max"]:

            if stats[key] is not None:

                stats[key] = stats[key].strftime(
                    "%Y-%m-%d"
                )

    result = {
        "dataset": name,
        "total_records": total_rows,
        "identifier": identifier,
        "unique_identifiers": len(identifiers),
        "missing_identifiers": missing_identifiers,
        "repeated_identifier_rows": (
            total_rows
            - missing_identifiers
            - len(identifiers)
        ),
        "missing_values": missing_summary,
        "date_ranges": date_ranges,
        "category_distributions": {
            col: dict(counter.most_common(20))
            for col, counter in categories.items()
        },
    }

    print(f"\nTotal records: {total_rows:,}")
    print(
        f"Unique {identifier}: "
        f"{len(identifiers):,}"
    )

    print(
        "Missing identifiers:",
        missing_identifiers
    )

    print(
        "Repeated identifier rows:",
        result["repeated_identifier_rows"]
    )

    print("\nDATE COVERAGE")

    for col, stats in date_ranges.items():

        print(f"{col}: {stats}")

    print("\nTOP 10 COLUMNS BY MISSINGNESS")

    sorted_missing = sorted(
        missing_summary.items(),
        key=lambda item: item[1]["percentage"],
        reverse=True
    )

    for col, stats in sorted_missing[:10]:

        print(
            f"{col}: "
            f"{stats['count']:,} "
            f"({stats['percentage']}%)"
        )

    print("\nCATEGORY DISTRIBUTIONS")

    for col, counter in categories.items():

        print(f"\n{col}:")

        for value, count in counter.most_common(10):

            print(f"  {value}: {count:,}")

    return result


def main():

    results = []

    results.append(
        profile_dataset(
            name="complaints",
            loader=load_complaints,
            identifier="ODINO",
            date_columns=[
                "LDATE",
                "FAILDATE",
                "DATEA",
            ],
            category_columns=[
                "PROD_TYPE",
                "MAKETXT",
                "COMPDESC",
                "CRASH",
                "FIRE",
                "CMPL_TYPE",
            ],
        )
    )

    results.append(
        profile_dataset(
            name="recalls",
            loader=load_recalls,
            identifier="CAMPNO",
            date_columns=[
                "RCDATE",
                "ODATE",
                "DATEA",
            ],
            category_columns=[
                "RCLTYPECD",
                "MAKETXT",
                "COMPNAME",
                "INFLUENCED_BY",
            ],
        )
    )

    results.append(
        profile_dataset(
            name="investigations",
            loader=load_investigations,
            identifier="NHTSA_ACTION_NUMBER",
            date_columns=[
                "ODATE",
                "CDATE",
            ],
            category_columns=[
                "MAKE",
                "COMPNAME",
            ],
        )
    )

    results.append(
        profile_dataset(
            name="recall_documents",
            loader=load_recall_documents,
            identifier="NHTSA ID",
            date_columns=[],
            category_columns=[
                "MAKE",
            ],
        )
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        REPORTS_DIR /
        "data_quality_profile.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("DATA PROFILING COMPLETED")
    print(f"Report saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()