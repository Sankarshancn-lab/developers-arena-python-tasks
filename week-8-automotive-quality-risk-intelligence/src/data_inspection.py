from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = {
    "Consumer Complaints": (
        RAW_DIR / "complaints" /
        "COMPLAINTS_RECEIVED_2020-2024.txt"
    ),
    "Vehicle Recalls": (
        RAW_DIR / "recalls" /
        "RCL_FROM_2020_2024.csv"
    ),
    "Defect Investigations": (
        RAW_DIR / "investigations" /
        "FLAT_INV.txt"
    ),
}


def inspect_dataset(name, path):
    print("\n" + "=" * 80)
    print(name.upper())
    print("=" * 80)

    if not path.exists():
        print("ERROR: Dataset not found.")
        return

    print(f"Filename: {path.name}")
    print(f"File size: {path.stat().st_size / 1_000_000:.2f} MB")

    with open(path, "rb") as file:
        sample = file.read(65536)

    try:
        sample_text = sample.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        sample_text = sample.decode("cp1252", errors="replace")
        encoding = "cp1252 (candidate)"

    print(f"Candidate encoding: {encoding}")

    try:
        dialect = csv.Sniffer().sniff(
            sample_text,
            delimiters="\t,|;"
        )
        delimiter = dialect.delimiter
        print(f"Candidate delimiter: {repr(delimiter)}")
    except csv.Error:
        delimiter = None
        print("Delimiter could not be determined reliably.")

    print("\nFirst three physical lines:")

    for index, line in enumerate(
        sample_text.splitlines()[:3], start=1
    ):
        print(f"\nLine {index}:")
        print(repr(line[:500]))

    print("\nCounting physical lines...")

    with open(path, "rb") as file:
        line_count = sum(1 for _ in file)

    print(f"Physical lines: {line_count:,}")
    print("Inspection completed.")


def main():
    print("=" * 80)
    print("AUTOMOTIVE QUALITY RISK INTELLIGENCE")
    print("INITIAL DATASET FEASIBILITY AUDIT")
    print("=" * 80)

    for name, path in DATASETS.items():
        inspect_dataset(name, path)

    print("\n" + "=" * 80)
    print("DATASET INSPECTION FINISHED")
    print("=" * 80)


if __name__ == "__main__":
    main()