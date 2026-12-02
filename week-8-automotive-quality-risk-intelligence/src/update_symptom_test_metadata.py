"""
Update regression test metadata for symptom dictionary v1.1.0.

Preserves existing behavioural assertions.
Only updates explicitly identified version and pattern-count checks.
"""

from pathlib import Path
import ast
import re
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TESTS_DIR = PROJECT_ROOT / "tests"


UPDATES = {
    "test_symptom_dictionary.py": [
        (
            'assert DICTIONARY_VERSION == "1.0.2"',
            'assert DICTIONARY_VERSION == "1.1.0"',
        ),
        (
            "assert pattern_count == 85",
            "assert pattern_count == 175",
        ),
    ],
    "test_symptom_extraction.py": [
        (
            'assert DICTIONARY_VERSION == "1.0.2"',
            'assert DICTIONARY_VERSION == "1.1.0"',
        ),
        (
            'assert mention["dictionary_version"] == "1.0.2"',
            'assert mention["dictionary_version"] == "1.1.0"',
        ),
    ],
}


def main():

    print("=" * 65)
    print("SYMPTOM TEST METADATA UPDATE")
    print("=" * 65)

    prepared = {}
    total_changes = 0

    for filename, replacements in UPDATES.items():

        path = TESTS_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        original = path.read_text(encoding="utf-8")
        updated = original

        for old, new in replacements:

            count = updated.count(old)

            if count != 1:
                raise ValueError(
                    f"{filename}: expected exactly one "
                    f"occurrence of {old!r}, found {count}"
                )

            updated = updated.replace(old, new, 1)

            total_changes += 1

        if filename == "test_symptom_extraction.py":

            pattern = (
                r"(assert\s+sum\(\s*"
                r'len\(item\["patterns"\]\)\s*'
                r"for item in "
                r"COMPILED_DICTIONARY\.values\(\)\s*"
                r"\)\s*==\s*)85\b"
            )

            updated, count = re.subn(
                pattern,
                r"\g<1>175",
                updated,
            )

            if count != 1:
                raise ValueError(
                    "Expected exactly one extraction "
                    "pattern-count assertion"
                )

            total_changes += count

        ast.parse(updated)

        prepared[path] = updated

        print(f"[PASS] Prepared {filename}")

    if total_changes != 5:
        raise ValueError(
            f"Expected 5 changes, found {total_changes}"
        )

    for path in prepared:

        backup = path.with_name(
            path.name + ".pre_v110_metadata.bak"
        )

        if backup.exists():
            raise FileExistsError(backup)

    for path, updated in prepared.items():

        backup = path.with_name(
            path.name + ".pre_v110_metadata.bak"
        )

        shutil.copy2(path, backup)

        path.write_text(
            updated,
            encoding="utf-8",
        )

        print(f"[PASS] Updated {path.name}")
        print(f"[PASS] Backup: {backup.name}")

    print("\nTotal metadata assertions updated:", total_changes)

    print("Existing behavioural tests preserved.")
    print("Metadata update completed successfully.")


if __name__ == "__main__":
    main()