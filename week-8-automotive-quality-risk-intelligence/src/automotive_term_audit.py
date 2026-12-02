"""
Automotive Quality Risk Intelligence

Controlled automotive terminology audit.

Uses development-period terminology to support
symptom dictionary construction.

Only exact allowlisted tokens are displayed.
"""

import json
import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR


INPUT_FILE = (
    PROCESSED_DIR
    / "terminology_local"
    / "development_distinctive_terms.csv"
)

TOP_TERMS_PER_GROUP = 15


# Controlled automotive vocabulary.
# Candidate terms must contain only these tokens.

AUTOMOTIVE_WORDS = set("""
engine motor stall stalls stalled stalling
shutdown shut off stopped stops stopping
start starting started restart restarting
power loss lost lose losing reduced reduction
acceleration accelerate accelerating accelerated
unintended unexpected sudden suddenly
brake brakes braking pedal pressure
failure failed fails failing malfunction
malfunctions faulty fault issue issues
steering steer wheel wheels locked locking
assist assistance electric electrical
battery batteries charging charge voltage
alternator starter ignition
transmission gear gears shifting shift shifts
slip slips slipping slipped
clutch drivetrain powertrain
overheat overheating overheated temperature
coolant cooling radiator
oil consumption consuming leak leaks leaking
fuel gasoline gas diesel smell odor odour
smoke smoking smoked burning burned fire
knock knocking noise noises vibration
vibrating shaking shake jerking jerk
airbag airbags air bag bags deploy
deployment deployed deploying
seat seats belt belts restraint
crash collision impact accident
injury injuries injured
warning warnings light lights indicator
indicators dashboard check sensor sensors
camera cameras display screen
phantom automatic emergency
adaptive cruise control lane departure
collision avoidance detection
suspension spring springs shock shocks
strut struts axle axles
tire tires tyre tyres pressure
structure structural frame body
crack cracks cracked cracking
rust corrosion corroded
door doors latch latches lock locks
window windows windshield wiper wipers
visibility lighting headlight headlights
taillight taillights
pump pumps fluid fluids
pedals accelerator throttle
computer software system systems
module modules
vehicle vehicles car cars
drive driving driven driver
speed speeds highway road
low high excessive intermittent
complete completely partial
hard difficult difficulty
rough grinding rattling
no not never without
unable cannot can could would
did does do is was were
while when during after before
front rear left right
""".split())


def is_controlled_term(term):

    tokens = str(term).lower().split()

    if not tokens:
        return False

    return all(
        token in AUTOMOTIVE_WORDS
        for token in tokens
    )


def main():

    print("=" * 70)
    print("CONTROLLED AUTOMOTIVE TERMINOLOGY AUDIT")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    terms = pd.read_csv(
        INPUT_FILE,
        keep_default_na=False
    )

    required_columns = {
        "comparison_type",
        "group",
        "term",
        "rank",
        "group_term_documents",
        "group_prevalence_percent",
        "comparison_prevalence_percent",
        "prevalence_difference_pp",
        "smoothed_prevalence_ratio",
    }

    assert required_columns.issubset(
        terms.columns
    )

    assert not terms.duplicated(
        subset=[
            "comparison_type",
            "group",
            "term",
        ]
    ).any()

    print(
        f"\nInput terminology records: {len(terms):,}"
    )

    print(
        f"Distinct input terms: "
        f"{terms['term'].nunique():,}"
    )

    terms["controlled_term"] = (
        terms["term"]
        .map(is_controlled_term)
    )

    controlled = terms.loc[
        terms["controlled_term"]
    ].copy()

    controlled = controlled.sort_values(
        [
            "comparison_type",
            "group",
            "rank",
        ]
    )

    selected = (
        controlled.groupby(
            [
                "comparison_type",
                "group",
            ],
            group_keys=False
        )
        .head(TOP_TERMS_PER_GROUP)
        .copy()
    )

    print("\nCONTROLLED TERMINOLOGY SUMMARY")

    print(
        f"Allowlisted terminology records: "
        f"{len(controlled):,}"
    )

    print(
        f"Excluded unrestricted records: "
        f"{len(terms) - len(controlled):,}"
    )

    print(
        f"Selected terminology records: "
        f"{len(selected):,}"
    )

    print(
        f"Distinct selected terms: "
        f"{selected['term'].nunique():,}"
    )

    print("\nCOMPONENT-SPECIFIC AUTOMOTIVE TERMS")

    summary_rows = []

    for (comparison_type, group), group_data in (
        selected.groupby(
            [
                "comparison_type",
                "group",
            ]
        )
    ):

        print("\n" + "-" * 70)
        print(f"{comparison_type}: {group}")
        print("-" * 70)

        display_columns = [
            "term",
            "group_term_documents",
            "group_prevalence_percent",
            "prevalence_difference_pp",
            "smoothed_prevalence_ratio",
        ]

        display = group_data[
            display_columns
        ].copy()

        numeric_columns = [
            "group_prevalence_percent",
            "prevalence_difference_pp",
            "smoothed_prevalence_ratio",
        ]

        display[numeric_columns] = (
            display[numeric_columns].round(2)
        )

        print(
            display.to_string(index=False)
        )

        summary_rows.append({
            "comparison_type": comparison_type,
            "group": group,
            "selected_terms": len(group_data),
        })

    summary = pd.DataFrame(
        summary_rows,
        columns=[
            "comparison_type",
            "group",
            "selected_terms",
        ]
    )

    # Confirm all exported terms are controlled.

    assert selected["term"].map(
        is_controlled_term
    ).all()

    selected.drop(
        columns=["controlled_term"]
    ).to_csv(
        REPORTS_DIR /
        "controlled_automotive_terms.csv",
        index=False
    )

    summary.to_csv(
        REPORTS_DIR /
        "automotive_term_audit_summary.csv",
        index=False
    )

    report = {
        "input_term_records": int(len(terms)),

        "distinct_input_terms": int(
            terms["term"].nunique()
        ),

        "controlled_term_records": int(
            len(controlled)
        ),

        "excluded_unrestricted_records": int(
            len(terms) - len(controlled)
        ),

        "selected_term_records": int(
            len(selected)
        ),

        "distinct_selected_terms": int(
            selected["term"].nunique()
        ),

        "groups_represented": int(
            len(summary)
        ),

        "allowlist_size": int(
            len(AUTOMOTIVE_WORDS)
        ),

        "maximum_terms_per_group":
            TOP_TERMS_PER_GROUP,

        "analysis_period": "DEVELOPMENT",

        "privacy_method":
            "EXACT_TOKEN_ALLOWLIST",

        "interpretation_warning": (
            "Controlled terms are candidate "
            "automotive terminology, not "
            "validated symptom labels."
        ),
    }

    with (
        REPORTS_DIR /
        "automotive_term_audit_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nFINAL AUDIT SUMMARY")

    for key, value in report.items():

        print(f"{key}: {value}")

    print("\nAll implemented integrity checks passed.")

    print("\nOUTPUT FILES")

    print("reports/controlled_automotive_terms.csv")
    print("reports/automotive_term_audit_summary.csv")
    print("reports/automotive_term_audit_report.json")

    print("\nAUTOMOTIVE TERMINOLOGY AUDIT COMPLETED")


if __name__ == "__main__":
    main()