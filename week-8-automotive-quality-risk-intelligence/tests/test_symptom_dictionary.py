"""
Automotive Quality Risk Intelligence.

Automated unit and regression tests for
the automotive symptom dictionary.

Dictionary version: 1.0.2
"""

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from symptom_dictionary import (
    DICTIONARY_VERSION,
    SYMPTOM_DICTIONARY,
    compile_dictionary,
    find_matching_symptoms,
)


COMPILED = compile_dictionary()


# ==========================================================
# HELPER FUNCTION
# ==========================================================

def contains_symptom(symptom_id, text):

    return any(
        pattern.search(text)
        for pattern in COMPILED[symptom_id]["patterns"]
    )


# ==========================================================
# DICTIONARY INTEGRITY TESTS
# ==========================================================

def test_dictionary_version():

    assert DICTIONARY_VERSION == "1.1.0"


def test_dictionary_size():

    assert len(SYMPTOM_DICTIONARY) == 20


def test_unique_symptom_names():

    names = [
        definition["name"]
        for definition in SYMPTOM_DICTIONARY.values()
    ]

    assert len(names) == len(set(names))


def test_all_categories_have_patterns():

    assert all(
        definition["patterns"]
        for definition in COMPILED.values()
    )


def test_total_pattern_count():

    pattern_count = sum(
        len(definition["patterns"])
        for definition in COMPILED.values()
    )

    assert pattern_count == 175


# ==========================================================
# POSITIVE SYMPTOM MATCHING TESTS
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        ("SYM001", "The engine stalled while driving."),
        ("SYM002", "The vehicle experienced a loss of power."),
        ("SYM003", "The engine overheated."),
        ("SYM004", "Excessive oil consumption was observed."),
        ("SYM005", "The engine was making a knocking sound."),
        ("SYM006", "The brake pedal went to the floor."),
        ("SYM007", "The vehicle experienced phantom braking."),
        ("SYM008", "The steering wheel locked."),
        ("SYM009", "I lost power steering."),
        ("SYM010", "The transmission was slipping."),
        ("SYM011", "The transmission would not shift."),
        ("SYM012", "The vehicle would not start."),
        ("SYM013", "The battery was dead."),
        ("SYM014", "I noticed smoke."),
        ("SYM015", "There was a burning smell."),
        ("SYM016", "Fuel was leaking."),
        ("SYM017", "The air bags did not deploy."),
        ("SYM018", "The car accelerated on its own."),
        ("SYM019", "The windshield cracked."),
        ("SYM020", "The backup camera stopped working."),
    ],
)
def test_positive_symptom_mentions(symptom_id, text):

    assert contains_symptom(symptom_id, text)


# ==========================================================
# UNRELATED TEXT REJECTION TESTS
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        ("SYM001", "The engine runs normally."),
        ("SYM006", "The brakes work correctly."),
        ("SYM007", "The vehicle stopped normally."),
        ("SYM012", "The engine started successfully."),
        ("SYM017", "The airbags deployed correctly."),
        ("SYM019", "The windshield was cleaned."),
        ("SYM020", "The backup camera works correctly."),
    ],
)
def test_unrelated_text(symptom_id, text):

    assert not contains_symptom(symptom_id, text)


# ==========================================================
# CASE-INSENSITIVE MATCHING
# ==========================================================

def test_case_insensitive_matching():

    assert contains_symptom(
        "SYM001",
        "THE ENGINE STALLED."
    )


# ==========================================================
# EMPTY INPUT HANDLING
# ==========================================================

def test_empty_text():

    assert not any(
        contains_symptom(symptom_id, "")
        for symptom_id in COMPILED
    )


# ==========================================================
# ENGINE KNOCKING REGRESSION TESTS
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The engine was making a knocking sound.",
        "The engine is making a knocking noise.",
        "The engine has been making a knocking sound.",
        "The engine had been making a knocking noise.",
        "The engine was knocking.",
        "The engine is knocking.",
        "The engine made a knocking sound.",
        "The engine makes a knocking noise.",
        "There was a knocking noise from the engine.",
    ],
)
def test_engine_knocking_variations(text):

    assert contains_symptom("SYM005", text)


# ==========================================================
# ENGINE KNOCKING FALSE-POSITIVE TESTS
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The engine is running smoothly.",
        "The engine was making normal sounds.",
        "Someone was knocking on the door.",
        "The transmission was making a grinding sound.",
    ],
)
def test_engine_knocking_unrelated_mentions(text):

    assert not contains_symptom("SYM005", text)


# ==========================================================
# STEERING AND PROPULSION DISAMBIGUATION
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "I lost power steering.",
        "The vehicle experienced a loss of power steering.",
        "There was a sudden loss of power steering.",
        "I lost power steering while driving.",
        "The vehicle lost power steering assistance.",
    ],
)
def test_steering_not_classified_as_propulsion_loss(text):

    assert contains_symptom("SYM009", text)

    assert not contains_symptom("SYM002", text)

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == {"SYM009"}


# ==========================================================
# PROPULSION POWER LOSS TESTS
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The vehicle experienced a loss of power.",
        "The vehicle lost power while driving.",
        "The engine lost power.",
        "There was a loss of engine power.",
        "The engine power was reduced.",
        "The vehicle experienced a loss of propulsion.",
        "I was unable to accelerate.",
    ],
)
def test_propulsion_power_loss_candidates(text):

    assert contains_symptom("SYM002", text)

    assert not contains_symptom("SYM009", text)

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == {"SYM002"}


# ==========================================================
# MULTIPLE DISTINCT SYMPTOMS
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The engine lost power and I lost power steering.",
        "There was a loss of engine power and a loss of power steering.",
        "I lost power steering and was unable to accelerate.",
    ],
)
def test_multiple_distinct_symptoms(text):

    assert contains_symptom("SYM002", text)

    assert contains_symptom("SYM009", text)

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == {"SYM002", "SYM009"}


# ==========================================================
# INVALID INPUT HANDLING
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        123,
        12.5,
        [],
        {},
    ],
)
def test_invalid_input_handling(text):

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == set()


# ==========================================================
# DUPLICATE SYMPTOM HANDLING
# ==========================================================

def test_duplicate_symptom_mentions():

    text = (
        "The engine stalled. "
        "The engine stalled again. "
        "The engine died."
    )

    matches = find_matching_symptoms(
        text,
        COMPILED
    )

    assert matches == {"SYM001"}


# ==========================================================
# MULTI-CATEGORY SYMPTOM EXTRACTION
# ==========================================================

def test_multiple_symptom_categories():

    text = (
        "The engine stalled. "
        "I lost power steering. "
        "I noticed smoke. "
        "There was a burning smell."
    )

    expected = {
        "SYM001",
        "SYM009",
        "SYM014",
        "SYM015",
    }

    actual = find_matching_symptoms(
        text,
        COMPILED
    )

    assert actual == expected


# ==========================================================
# NO SYMPTOM DETECTION
# ==========================================================

def test_no_symptoms_detected():

    text = (
        "The vehicle was serviced. "
        "The engine runs normally. "
        "The brakes work correctly."
    )

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == set()


# ==========================================================
# CASE-INSENSITIVE MULTI-SYMPTOM DETECTION
# ==========================================================

def test_case_insensitive_multiple_symptoms():

    text = (
        "THE ENGINE STALLED. "
        "I LOST POWER STEERING."
    )

    assert find_matching_symptoms(
        text,
        COMPILED
    ) == {"SYM001", "SYM009"}