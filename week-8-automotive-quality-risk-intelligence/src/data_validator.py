import csv
import json
from collections import Counter

from config import (
    COMPLAINTS_FILE,
    RECALLS_FILE,
    INVESTIGATIONS_FILE,
    RECALL_DOCUMENTS_FILE,
    EXPECTED_COLUMNS,
    REPORTS_DIR,
)


DATASETS = {
    "complaints": (COMPLAINTS_FILE, "\t", False),
    "recalls": (RECALLS_FILE, "\t", False),
    "investigations": (INVESTIGATIONS_FILE, "\t", False),
    "recall_documents": (RECALL_DOCUMENTS_FILE, ",", True),
}


def validate_dataset(name, path, delimiter, has_header):

    print("\n" + "=" * 70)
    print(f"VALIDATING: {name.upper()}")
    print("=" * 70)

    expected = EXPECTED_COLUMNS[name]

    result = {
        "dataset": name,
        "filename": path.name,
        "expected_columns": expected,
        "parsed_records": 0,
        "matching_width_records": 0,
        "unexpected_width_records": 0,
        "column_distribution": {},
        "problem_record_locations": [],
        "scan_completed": False,
    }

    if not path.exists():
        result["error"] = "File not found"
        print(result["error"])
        return result

    distribution = Counter()

    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            errors="strict",
            newline=""
        ) as file:

            options = {
                "delimiter": delimiter,
                "strict": True,
            }

            if delimiter == "\t":
                options["quoting"] = csv.QUOTE_NONE

            reader = csv.reader(file, **options)

            if has_header:
                header = next(reader, [])
                result["header"] = header
                print("Header:", header)

            for row in reader:

                result["parsed_records"] += 1

                field_count = len(row)
                distribution[field_count] += 1

                if field_count == expected:
                    result["matching_width_records"] += 1
                else:
                    result["unexpected_width_records"] += 1

                    if len(result["problem_record_locations"]) < 10:
                        result["problem_record_locations"].append({
                            "record": result["parsed_records"],
                            "physical_line": reader.line_num,
                            "field_count": field_count,
                        })

            result["scan_completed"] = True

    except (UnicodeError, csv.Error, OSError) as error:
        result["error"] = str(error)
        print(f"ERROR: {error}")

    result["column_distribution"] = dict(distribution)

    print(f"Expected columns: {expected}")
    print(f"Parsed records: {result['parsed_records']:,}")
    print(
        "Matching-width records:",
        f"{result['matching_width_records']:,}"
    )
    print(
        "Unexpected-width records:",
        f"{result['unexpected_width_records']:,}"
    )
    print(f"Column distribution: {dict(distribution)}")
    print(f"Scan completed: {result['scan_completed']}")

    return result


def main():

    print("=" * 70)
    print("AUTOMOTIVE QUALITY RISK INTELLIGENCE")
    print("FULL DATASET STRUCTURAL VALIDATION")
    print("=" * 70)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for name, (path, delimiter, has_header) in DATASETS.items():

        result = validate_dataset(
            name,
            path,
            delimiter,
            has_header
        )

        results.append(result)

    output_file = REPORTS_DIR / "dataset_validation.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 70)
    print("VALIDATION FINISHED")
    print(f"Report saved to: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()