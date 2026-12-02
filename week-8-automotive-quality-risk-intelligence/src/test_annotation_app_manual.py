"""
Isolated synthetic functional testing for the
automotive symptom annotation application.

No real complaint narratives are used.
The actual development annotation file is not modified.
"""

import hashlib
import tkinter as tk
from pathlib import Path

import pandas as pd
import symptom_annotation_app as app


ROOT = Path(__file__).resolve().parents[1]

REAL_DIR = (
    ROOT / "data" / "processed"
    / "symptom_validation_local"
)

TEST_DIR = REAL_DIR / "synthetic_app_test"

REAL_FILE = REAL_DIR / "development_annotation.csv"

TEST_FILE = TEST_DIR / "development_annotation.csv"


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def create_test_dataset():

    TEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if TEST_FILE.exists():

        print("Existing synthetic test file retained.")
        return

    narratives = [
        "The engine stalled while driving.",
        "The engine did not stall.",
        "The driver suspects a fuel leak.",
        "The driver fears the brakes may fail.",
        "The vehicle lost power, but the type of power is unclear.",
        "The engine stalled previously but did not stall today.",
        "The rear camera stopped working.",
        "The vehicle has a damaged door handle.",
        "The brakes failed and smoke came from the engine.",
        "The driver reports an unclear mechanical problem.",
    ]

    rows = []

    for index, narrative in enumerate(
        narratives,
        start=1,
    ):

        row = {
            column: ""
            for column in app.REQUIRED_COLUMNS
        }

        row["annotation_id"] = f"TEST-{index:04d}"
        row["masked_text"] = narrative
        row["annotation_status"] = "PENDING"

        rows.append(row)

    data = pd.DataFrame(
        rows,
        columns=app.REQUIRED_COLUMNS,
    )

    data.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Synthetic dataset created.")
    print(f"Synthetic complaints: {len(data)}")


def main():

    original_hash = file_hash(REAL_FILE)

    create_test_dataset()

    # Redirect application to isolated synthetic data.
    app.LOCAL_DIR = TEST_DIR
    app.SAMPLE_SIZES["DEVELOPMENT"] = 10

    print("=" * 60)
    print("SYNTHETIC ANNOTATION APPLICATION TEST")
    print("=" * 60)
    print("Real complaint data: Protected")
    print("Extraction predictions: Not loaded")
    print(f"Test directory: {TEST_DIR}")

    window = tk.Tk()

    application = app.AnnotationApp(
        window,
        "DEVELOPMENT",
    )

    window.title(
        "SYNTHETIC TEST MODE - Annotation Application"
    )

    window.state("zoomed")

    print(f"Loaded synthetic records: {len(application.data)}")

    window.mainloop()

    final_hash = file_hash(REAL_FILE)

    assert original_hash == final_hash, (
        "Original annotation file unexpectedly changed."
    )

    print("=" * 60)
    print("Original development dataset unchanged: True")
    print("Synthetic testing session closed safely.")
    print("=" * 60)


if __name__ == "__main__":
    main()