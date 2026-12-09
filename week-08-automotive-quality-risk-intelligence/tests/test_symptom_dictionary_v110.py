"""
Regression tests for expanded linguistic coverage.

Dictionary version: 1.1.0

Tests candidate detection and selected end-to-end
context-aware extraction behaviours.
"""

import pytest

from src.symptom_dictionary import (
    DICTIONARY_VERSION,
    compile_dictionary,
    find_matching_symptoms,
)

from src.symptom_extraction import (
    extract_complaint_symptoms,
)


COMPILED = compile_dictionary()


POSITIVE_EXAMPLES = [
    ("SYM001", "The engine stalled."),
    ("SYM001", "The vehicle stalled."),
    ("SYM001", "The car died."),
    ("SYM001", "The engine cuts out."),
    ("SYM002", "The engine lost power."),
    ("SYM002", "All propulsion power was lost."),
    ("SYM006", "The brakes failed."),
    ("SYM006", "The brake line failed."),
    ("SYM006", "The brake pedal went to the floor."),
    ("SYM008", "The steering wheel locked."),
    ("SYM008", "The steering wheel was locked."),
    ("SYM008", "The steering wheel was hard to turn."),
    ("SYM011", "The transmission would not shift."),
    ("SYM011", "The van won't shift into third gear."),
    ("SYM012", "The car would not start."),
    ("SYM013", "The battery died."),
    ("SYM013", "The battery was dead."),
    ("SYM018", "The vehicle accelerated unexpectedly."),
    ("SYM018", "The truck accelerated while braking."),
    ("SYM019", "The windshield cracked."),
    ("SYM019", "A crack appeared in the windshield."),
    ("SYM020", "The backup camera stopped working."),
    ("SYM020", "The backup camera blacked out."),
]


NEGATIVE_EXAMPLES = [
    ("SYM001", "The engine runs normally."),
    ("SYM002", "I lost power steering."),
    ("SYM006", "The brakes work correctly."),
    ("SYM008", "The steering wheel turns freely."),
    ("SYM012", "The engine started successfully."),
    ("SYM013", "The battery is fully charged."),
    ("SYM016", "There was a smell of gasoline."),
    ("SYM017", "The airbags deployed correctly."),
    ("SYM018", "The driver accelerated normally."),
    ("SYM019", "The side window cracked."),
    ("SYM020", "The front camera stopped working."),
]


CONTEXT_EXAMPLES = [
    ("SYM001", "The engine stalled.", "AFFIRMED"),
    ("SYM001", "The vehicle stalled.", "AFFIRMED"),
    ("SYM001", "The engine never stalled.", "NEGATED"),
    ("SYM001", "The engine might stall.", "UNCERTAIN"),
    ("SYM001", "If the engine stalls.", "HYPOTHETICAL"),
    ("SYM006", "The brake line failed.", "AFFIRMED"),
    ("SYM008", "The steering wheel was locked.", "AFFIRMED"),
    ("SYM009", "I lost power steering.", "AFFIRMED"),
    ("SYM011", "The van won't shift into third gear.", "AFFIRMED"),
    ("SYM013", "The battery died.", "AFFIRMED"),
    ("SYM018", "The vehicle accelerated unexpectedly.", "AFFIRMED"),
    ("SYM019", "A crack appeared in the windshield.", "AFFIRMED"),
    ("SYM020", "The backup camera blacked out.", "AFFIRMED"),
]


def test_upgraded_dictionary_version():

    assert DICTIONARY_VERSION == "1.1.0"


def test_upgraded_pattern_count():

    assert sum(
        len(item["patterns"])
        for item in COMPILED.values()
    ) == 175


def test_symptom_category_count():

    assert len(COMPILED) == 20


@pytest.mark.parametrize(
    "expected,text",
    POSITIVE_EXAMPLES,
)
def test_expanded_positive_language(expected, text):

    matches = find_matching_symptoms(
        text,
        COMPILED,
    )

    assert expected in matches


@pytest.mark.parametrize(
    "excluded,text",
    NEGATIVE_EXAMPLES,
)
def test_expanded_negative_language(excluded, text):

    matches = find_matching_symptoms(
        text,
        COMPILED,
    )

    assert excluded not in matches


@pytest.mark.parametrize(
    "symptom_id,text,expected_context",
    CONTEXT_EXAMPLES,
)
def test_expanded_context_extraction(
    symptom_id,
    text,
    expected_context,
):

    result = extract_complaint_symptoms(text)

    contexts = {
        mention["context_status"]
        for mention in result["mentions"]
        if mention["symptom_id"] == symptom_id
    }

    assert expected_context in contexts


def test_steering_propulsion_separation():

    matches = find_matching_symptoms(
        "I lost power steering.",
        COMPILED,
    )

    assert "SYM009" in matches
    assert "SYM002" not in matches


def test_multiple_expanded_symptoms():

    text = (
        "The battery died. "
        "The backup camera blacked out."
    )

    result = extract_complaint_symptoms(text)

    affirmed = set(
        result["affirmed_symptom_ids"]
    )

    assert {"SYM013", "SYM020"}.issubset(affirmed)


def test_upgraded_mention_traceability():

    result = extract_complaint_symptoms(
        "The vehicle stalled."
    )

    mentions = [
        mention
        for mention in result["mentions"]
        if mention["symptom_id"] == "SYM001"
    ]

    assert mentions

    for mention in mentions:

        assert mention["dictionary_version"] == "1.1.0"
        assert mention["rule_id"]
        assert mention["symptom_name"]