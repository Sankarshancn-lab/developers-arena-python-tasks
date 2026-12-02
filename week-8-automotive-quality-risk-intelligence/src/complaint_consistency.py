"""
Audit repeated complaint identifiers before deduplication.
"""

import json
import pandas as pd

from config import REPORTS_DIR
from data_loader import load_complaints


COLUMNS = [
    "CMPLID",
    "ODINO",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "PROD_TYPE",
    "CRASH",
    "FIRE",
    "INJURED",
    "DEATHS",
    "LDATE",
    "DATEA",
    "FAILDATE",
    "COMPDESC",
]


def main():

    print("=" * 70)
    print("COMPLAINT CONSISTENCY AUDIT")
    print("=" * 70)

    chunks = []

    for chunk in load_complaints(usecols=COLUMNS):

        chunks.append(chunk)

    df = pd.concat(
        chunks,
        ignore_index=True
    )

    del chunks

    for col in df.columns:

        df[col] = df[col].str.strip()

    print(f"Total records: {len(df):,}")

    print(
        "Unique CMPLID:",
        df["CMPLID"].nunique()
    )

    print(
        "Unique ODINO:",
        df["ODINO"].nunique()
    )

    print(
        "Repeated CMPLID rows:",
        df["CMPLID"].duplicated().sum()
    )

    vehicle = df.loc[
        df["PROD_TYPE"].eq("V")
    ].copy()

    print(
        f"\nVehicle records: {len(vehicle):,}"
    )

    print(
        "Unique vehicle complaints:",
        vehicle["ODINO"].nunique()
    )

    group_sizes = vehicle.groupby(
        "ODINO"
    ).size()

    print(
        "Complaints with multiple rows:",
        int(group_sizes.gt(1).sum())
    )

    print(
        "Maximum rows per complaint:",
        int(group_sizes.max())
    )

    fields_to_check = [
        "MAKETXT",
        "MODELTXT",
        "YEARTXT",
        "CRASH",
        "FIRE",
        "INJURED",
        "DEATHS",
        "LDATE",
        "DATEA",
        "FAILDATE",
    ]

    conflicts = {}

    print("\nFIELD CONSISTENCY")

    for field in fields_to_check:

        values = vehicle[
            ["ODINO", field]
        ].copy()

        values[field] = values[field].replace(
            "",
            pd.NA
        )

        distinct = values.groupby(
            "ODINO"
        )[field].nunique(dropna=True)

        conflict_count = int(
            distinct.gt(1).sum()
        )

        conflicts[field] = conflict_count

        print(
            f"{field}: "
            f"{conflict_count:,} conflicting IDs"
        )

    component_pairs = vehicle[
        ["ODINO", "COMPDESC"]
    ]

    repeated_pairs = int(
        component_pairs.duplicated().sum()
    )

    print(
        "\nRepeated complaint-component pairs:",
        repeated_pairs
    )

    print(
        "Unknown model-year records:",
        int(vehicle["YEARTXT"].eq("9999").sum())
    )

    print(
        "Blank component records:",
        int(vehicle["COMPDESC"].eq("").sum())
    )

    received = pd.to_datetime(
        vehicle["LDATE"],
        format="%Y%m%d",
        errors="coerce"
    )

    added = pd.to_datetime(
        vehicle["DATEA"],
        format="%Y%m%d",
        errors="coerce"
    )

    incident = pd.to_datetime(
        vehicle["FAILDATE"],
        format="%Y%m%d",
        errors="coerce"
    )

    incident_after_received = int(
        incident.gt(received).sum()
    )

    added_after_received = int(
        added.gt(received).sum()
    )

    added_before_received = int(
        added.lt(received).sum()
    )

    print("\nDATE CONSISTENCY")

    print(
        "Incident after received date:",
        incident_after_received
    )

    print(
        "Added after received date:",
        added_after_received
    )

    print(
        "Added before received date:",
        added_before_received
    )

    result = {
        "total_records": int(len(df)),
        "unique_cmplid": int(
            df["CMPLID"].nunique()
        ),
        "unique_odino": int(
            df["ODINO"].nunique()
        ),
        "vehicle_records": int(len(vehicle)),
        "unique_vehicle_complaints": int(
            vehicle["ODINO"].nunique()
        ),
        "complaints_with_multiple_rows": int(
            group_sizes.gt(1).sum()
        ),
        "maximum_rows_per_complaint": int(
            group_sizes.max()
        ),
        "field_conflicts": conflicts,
        "repeated_component_pairs": repeated_pairs,
        "incident_after_received": incident_after_received,
        "added_after_received": added_after_received,
        "added_before_received": added_before_received,
    }

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        REPORTS_DIR /
        "complaint_consistency_audit.json"
    )

    with output.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\nAudit saved to:", output)
    print("CONSISTENCY AUDIT COMPLETED")


if __name__ == "__main__":
    main()