"""
Automotive Quality Risk Intelligence

Deterministic component taxonomy harmonization.

Preserves original component terminology and
creates standardized automotive component families.
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    DOCS_DIR,
)

from cleaning_utils import normalize_category


ROOT_MAPPING = {

    # Engine and powertrain

    "ENGINE": "ENGINE",

    "ENGINE AND ENGINE COOLING": "ENGINE",

    "POWER TRAIN": "POWERTRAIN",

    # Electrical system

    "ELECTRICAL SYSTEM": "ELECTRICAL SYSTEM",

    # Braking systems

    "SERVICE BRAKES": "BRAKING SYSTEM",

    "SERVICE BRAKES, HYDRAULIC": "BRAKING SYSTEM",

    "SERVICE BRAKES, AIR": "BRAKING SYSTEM",

    "SERVICE BRAKES, ELECTRIC": "BRAKING SYSTEM",

    "PARKING BRAKE": "BRAKING SYSTEM",

    "SERVICE BRAKES, HYDRAULIC; AUTOHOLD BRAKE SYSTEM/BRAKE HOLD":
        "BRAKING SYSTEM",

    # Fuel and propulsion

    "FUEL/PROPULSION SYSTEM": "FUEL AND PROPULSION",

    "FUEL SYSTEM, GASOLINE": "FUEL AND PROPULSION",

    "FUEL SYSTEM, DIESEL": "FUEL AND PROPULSION",

    "FUEL SYSTEM, OTHER": "FUEL AND PROPULSION",

    "HYBRID PROPULSION SYSTEM": "FUEL AND PROPULSION",

    # Core automotive systems

    "STEERING": "STEERING",

    "AIR BAGS": "AIR BAGS",

    "SUSPENSION": "SUSPENSION",

    "STRUCTURE": "STRUCTURE",

    "WHEELS": "WHEELS",

    "TIRES": "TIRES",

    "SEAT BELTS": "SEAT BELTS",

    "SEATS": "SEATS",

    "LATCHES/LOCKS/LINKAGES": "LATCHES AND LOCKS",

    # Visibility and lighting

    "VISIBILITY": "VISIBILITY",

    "VISIBILITY/WIPER": "VISIBILITY",

    "EXTERIOR LIGHTING": "EXTERIOR LIGHTING",

    "INTERIOR LIGHTING": "INTERIOR LIGHTING",

    # Driver assistance and vehicle control

    "FORWARD COLLISION AVOIDANCE":
        "FORWARD COLLISION AVOIDANCE",

    "LANE DEPARTURE": "LANE DEPARTURE",

    "BACK OVER PREVENTION": "BACK OVER PREVENTION",

    "VEHICLE SPEED CONTROL": "VEHICLE SPEED CONTROL",

    "ELECTRONIC STABILITY CONTROL (ESC)":
        "STABILITY AND TRACTION CONTROL",

    "ELECTRONIC STABILITY CONTROL":
        "STABILITY AND TRACTION CONTROL",

    "TRACTION CONTROL SYSTEM":
        "STABILITY AND TRACTION CONTROL",

    # Equipment and communication

    "EQUIPMENT": "EQUIPMENT",

    "EQUIPMENT ADAPTIVE/MOBILITY":
        "ADAPTIVE EQUIPMENT",

    "COMMUNICATION": "COMMUNICATION",

    "COMMUNICATIONS": "COMMUNICATION",

    "TRAILER HITCHES": "TRAILER HITCHES",

    # Child restraints

    "CHILD SEAT": "CHILD RESTRAINT",

    "CHEST CLIP, BUCKLE, HARNESS":
        "CHILD RESTRAINT",

    "CARRY HANDLE, SHELL, BASE":
        "CHILD RESTRAINT",

    "TETHER, LOWER ANCHOR (ON CAR SEAT OR VEHICLE)":
        "CHILD RESTRAINT",

    "INSERT, PADDING": "CHILD RESTRAINT",

    "HARNESS/BUCKLE/ADJUSTER":
        "CHILD RESTRAINT",

    "I SUSPECT THE CAR SEAT IS COUNTERFEIT":
        "CHILD RESTRAINT",

    # Other reported categories

    "FIRERELATED": "FIRE RELATED",

    "ROLLOVER": "ROLLOVER",

    # Unknown categories

    "UNKNOWN OR OTHER": "UNKNOWN",

    "OTHER/I AM NOT SURE": "UNKNOWN",

    "OTHER": "UNKNOWN",

    "NONE": "UNKNOWN",

    "UNSPECIFIED": "UNKNOWN",
}


DATASETS = {
    "complaints": {
        "input": "complaint_components.parquet",
        "output": "complaint_components_harmonized.parquet",
        "id": "complaint_id",
    },

    "recalls": {
        "input": "recall_vehicles.parquet",
        "output": "recall_vehicles_harmonized.parquet",
        "id": "recall_campaign_id",
    },

    "investigations": {
        "input": "investigation_vehicles.parquet",
        "output": "investigation_vehicles_harmonized.parquet",
        "id": "investigation_id",
    },
}


NON_MATCHABLE_FAMILIES = {
    "UNKNOWN",
    "UNMAPPED",
    "FIRE RELATED",
    "ROLLOVER",
}


def harmonize(dataframe):

    df = dataframe.copy()

    df["component_original"] = (
        df["component"]
    )

    normalized = normalize_category(
        df["component"]
    )

    df["component_root"] = (
        normalized
        .str.split(":", n=1)
        .str[0]
        .str.strip()
    )

    df["component_family"] = (
        df["component_root"]
        .map(ROOT_MAPPING)
        .astype("string")
    )

    df["mapping_status"] = "MAPPED"

    missing = normalized.isna()

    unmapped = (
        df["component_family"].isna()
        & ~missing
    )

    df.loc[
        missing,
        "component_family"
    ] = "UNKNOWN"

    df.loc[
        missing,
        "mapping_status"
    ] = "MISSING_COMPONENT"

    df.loc[
        unmapped,
        "component_family"
    ] = "UNMAPPED"

    df.loc[
        unmapped,
        "mapping_status"
    ] = "UNMAPPED_ROOT"

    unknown = (
        df["component_family"].eq("UNKNOWN")
        & ~missing
    )

    df.loc[
        unknown,
        "mapping_status"
    ] = "UNKNOWN_COMPONENT"

    df["mapping_method"] = (
        "DETERMINISTIC_ROOT_MAPPING"
    )

    df["component_match_eligible"] = (
        ~df["component_family"]
        .isin(NON_MATCHABLE_FAMILIES)
    )

    return df


def process_dataset(source, settings):

    df = pd.read_parquet(
        PROCESSED_DIR /
        settings["input"]
    )

    original_count = len(df)

    harmonized = harmonize(df)

    assert len(harmonized) == original_count

    assert harmonized[
        "component_family"
    ].notna().all()

    assert harmonized[
        "component_original"
    ].equals(df["component"])

    print("\n" + "=" * 70)

    print(source.upper())

    print("=" * 70)

    print(
        f"Relationship records: "
        f"{len(harmonized):,}"
    )

    print("\nMAPPING STATUS")

    print(
        harmonized["mapping_status"]
        .value_counts()
        .to_string()
    )

    print("\nCOMPONENT FAMILY COUNTS")

    print(
        harmonized["component_family"]
        .value_counts()
        .to_string()
    )

    eligible = int(
        harmonized[
            "component_match_eligible"
        ].sum()
    )

    eligible_percent = (
        eligible / len(harmonized) * 100
        if len(harmonized) else 0
    )

    print(
        "\nEligible component relationships:",
        f"{eligible:,}"
    )

    print(
        "Component eligibility coverage:",
        f"{eligible_percent:.2f}%"
    )

    unmapped_roots = (
        harmonized.loc[
            harmonized["mapping_status"]
            .eq("UNMAPPED_ROOT"),
            "component_root"
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if unmapped_roots:

        print("\nUNMAPPED ROOTS")

        for root in unmapped_roots:

            print(root)

    harmonized.to_parquet(
        PROCESSED_DIR /
        settings["output"],
        index=False
    )

    report = {
        "relationship_records": int(
            len(harmonized)
        ),

        "component_families": int(
            harmonized[
                "component_family"
            ].nunique()
        ),

        "mapping_status_counts": {
            str(key): int(value)
            for key, value in
            harmonized["mapping_status"]
            .value_counts().items()
        },

        "eligible_relationships":
            eligible,

        "eligibility_coverage_percent":
            round(eligible_percent, 2),

        "unmapped_roots":
            sorted(unmapped_roots),
    }

    return harmonized, report


def main():

    print("=" * 70)

    print("COMPONENT TAXONOMY HARMONIZATION")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {}

    tables = {}

    for source, settings in DATASETS.items():

        table, report = process_dataset(
            source,
            settings
        )

        tables[source] = table

        reports[source] = report

    # Export the mapping dictionary.

    mapping = pd.DataFrame(
        [
            {
                "component_root": root,
                "component_family": family,
                "mapping_method":
                    "DETERMINISTIC_ROOT_MAPPING",
            }
            for root, family
            in ROOT_MAPPING.items()
        ]
    )

    mapping = mapping.sort_values(
        [
            "component_family",
            "component_root",
        ]
    )

    mapping.to_csv(
        DOCS_DIR /
        "component_family_mapping.csv",
        index=False
    )

    # Export mappings for actual observed labels.

    template = pd.read_csv(
        DOCS_DIR /
        "component_mapping_template.csv"
    )

    observed_mapping = harmonize(
        template
    )

    observed_mapping.to_csv(
        DOCS_DIR /
        "component_mapping_final.csv",
        index=False
    )

    # Evaluate cross-source family compatibility.

    complaint_families = set(
        tables["complaints"].loc[
            tables["complaints"][
                "component_match_eligible"
            ],
            "component_family"
        ]
    )

    recall_families = set(
        tables["recalls"].loc[
            tables["recalls"][
                "component_match_eligible"
            ],
            "component_family"
        ]
    )

    common_families = (
        complaint_families
        & recall_families
    )

    complaints = tables["complaints"]

    compatible = int(
        (
            complaints[
                "component_match_eligible"
            ]
            & complaints[
                "component_family"
            ].isin(common_families)
        ).sum()
    )

    compatibility_percent = (
        compatible / len(complaints) * 100
    )

    print("\n" + "=" * 70)

    print("CROSS-DATASET FAMILY COMPATIBILITY")

    print("=" * 70)

    print(
        "Eligible complaint families:",
        len(complaint_families)
    )

    print(
        "Eligible recall families:",
        len(recall_families)
    )

    print(
        "Common eligible families:",
        len(common_families)
    )

    print(
        "Complaint relationships with "
        "compatible recall families:",
        f"{compatible:,}"
    )

    print(
        "Eligible family compatibility:",
        f"{compatibility_percent:.2f}%"
    )

    reports["cross_dataset"] = {
        "eligible_complaint_families":
            len(complaint_families),

        "eligible_recall_families":
            len(recall_families),

        "common_eligible_families":
            len(common_families),

        "compatible_complaint_relationships":
            compatible,

        "family_compatibility_percent":
            round(compatibility_percent, 2),

        "common_families":
            sorted(common_families),

        "complaint_only_families":
            sorted(
                complaint_families
                - recall_families
            ),

        "recall_only_families":
            sorted(
                recall_families
                - complaint_families
            ),
    }

    report_path = (
        REPORTS_DIR /
        "component_harmonization_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4
        )

    print("\nOUTPUT FILES")

    for settings in DATASETS.values():

        print(
            PROCESSED_DIR /
            settings["output"]
        )

    print(
        DOCS_DIR /
        "component_family_mapping.csv"
    )

    print(
        DOCS_DIR /
        "component_mapping_final.csv"
    )

    print(report_path)

    print(
        "\nCOMPONENT HARMONIZATION COMPLETED"
    )


if __name__ == "__main__":
    main()