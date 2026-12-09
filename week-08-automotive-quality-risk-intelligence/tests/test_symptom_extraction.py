"""
Automotive Quality Risk Intelligence.

Automated unit and regression tests for the
context-aware automotive symptom extraction engine.

Extraction version: 1.0.0
Dictionary version: 1.0.2
"""

import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))


from symptom_extraction import (
    EXTRACTION_VERSION,
    DICTIONARY_VERSION,
    COMPILED_DICTIONARY,
    COMPILED_SUPPLEMENTARY,
    AFFIRMED,
    NEGATED,
    UNCERTAIN,
    HYPOTHETICAL,
    AMBIGUOUS,
    valid_text,
    extract_symptom_mentions,
    summarize_symptoms,
    extract_complaint_symptoms,
)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_symptom_statuses(text, symptom_id):

    result = extract_complaint_symptoms(text)

    return {
        mention["context_status"]
        for mention in result["mentions"]
        if mention["symptom_id"] == symptom_id
    }


def get_symptom_summary(text, symptom_id):

    result = extract_complaint_symptoms(text)

    return next(
        (
            item
            for item in result["symptom_summary"]
            if item["symptom_id"] == symptom_id
        ),
        None,
    )


# ==========================================================
# ENGINE INTEGRITY TESTS
# ==========================================================

def test_extraction_version():

    assert EXTRACTION_VERSION == "1.0.0"


def test_dictionary_version():

    assert DICTIONARY_VERSION == "1.1.0"


def test_symptom_category_count():

    assert len(COMPILED_DICTIONARY) == 20


def test_dictionary_pattern_count():

    assert sum(
        len(item["patterns"])
        for item in COMPILED_DICTIONARY.values()
    ) == 175


def test_supplementary_pattern_count():

    assert sum(
        len(patterns)
        for patterns in COMPILED_SUPPLEMENTARY.values()
    ) == 8


def test_supplementary_categories_are_valid():

    assert set(
        COMPILED_SUPPLEMENTARY
    ).issubset(COMPILED_DICTIONARY)


# ==========================================================
# AFFIRMED SYMPTOM TESTS
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        (
            "SYM001",
            "The engine stalled while driving.",
        ),
        (
            "SYM002",
            "The engine lost power.",
        ),
        (
            "SYM003",
            "The engine overheated.",
        ),
        (
            "SYM004",
            "Excessive oil consumption was observed.",
        ),
        (
            "SYM005",
            "The engine was making a knocking sound.",
        ),
        (
            "SYM006",
            "The brake pedal went to the floor.",
        ),
        (
            "SYM007",
            "The vehicle experienced phantom braking.",
        ),
        (
            "SYM008",
            "The steering wheel locked.",
        ),
        (
            "SYM009",
            "I lost power steering.",
        ),
        (
            "SYM010",
            "The transmission was slipping.",
        ),
        (
            "SYM011",
            "The transmission would not shift.",
        ),
        (
            "SYM012",
            "The vehicle would not start.",
        ),
        (
            "SYM013",
            "The battery was dead.",
        ),
        (
            "SYM014",
            "I noticed smoke.",
        ),
        (
            "SYM015",
            "There was a burning smell.",
        ),
        (
            "SYM016",
            "Fuel was leaking.",
        ),
        (
            "SYM017",
            "The air bags did not deploy.",
        ),
        (
            "SYM018",
            "The car accelerated on its own.",
        ),
        (
            "SYM019",
            "The windshield cracked.",
        ),
        (
            "SYM020",
            "The backup camera stopped working.",
        ),
    ],
)
def test_affirmed_symptom_categories(
    symptom_id,
    text,
):

    assert get_symptom_statuses(
        text,
        symptom_id,
    ) == {AFFIRMED}


# ==========================================================
# NEGATION DETECTION
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        (
            "SYM001",
            "The engine never stalled.",
        ),
        (
            "SYM001",
            "The engine did not stall.",
        ),
        (
            "SYM005",
            "There was no engine knocking.",
        ),
        (
            "SYM005",
            "The engine never knocked.",
        ),
        (
            "SYM005",
            "No evidence of engine knocking.",
        ),
        (
            "SYM014",
            "There was no smoke from the engine.",
        ),
        (
            "SYM016",
            "There was no fuel leakage.",
        ),
        (
            "SYM006",
            "There was no brake failure.",
        ),
        (
            "SYM005",
            "Engine knocking was not observed.",
        ),
        (
            "SYM005",
            "Engine knocking was ruled out.",
        ),
    ],
)
def test_negated_symptoms(
    symptom_id,
    text,
):

    assert get_symptom_statuses(
        text,
        symptom_id,
    ) == {NEGATED}


# ==========================================================
# UNCERTAINTY DETECTION
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        (
            "SYM001",
            "The engine might stall.",
        ),
        (
            "SYM001",
            "The engine may stall.",
        ),
        (
            "SYM005",
            "The mechanic suspects engine knocking.",
        ),
        (
            "SYM005",
            "There is possible engine knocking.",
        ),
        (
            "SYM005",
            "I am not sure about engine knocking.",
        ),
        (
            "SYM016",
            "The mechanic suspects fuel leakage.",
        ),
        (
            "SYM006",
            "There is possibly brake failure.",
        ),
    ],
)
def test_uncertain_symptoms(
    symptom_id,
    text,
):

    assert get_symptom_statuses(
        text,
        symptom_id,
    ) == {UNCERTAIN}


# ==========================================================
# HYPOTHETICAL DETECTION
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        (
            "SYM001",
            "I am worried that the engine might stall.",
        ),
        (
            "SYM001",
            "If the engine stalls, I will stop.",
        ),
        (
            "SYM001",
            "I am concerned that the engine may stall.",
        ),
        (
            "SYM005",
            "There is a risk of engine knocking.",
        ),
        (
            "SYM006",
            "There is potential for brake failure.",
        ),
        (
            "SYM016",
            "I am afraid that fuel leakage may occur.",
        ),
    ],
)
def test_hypothetical_symptoms(
    symptom_id,
    text,
):

    assert get_symptom_statuses(
        text,
        symptom_id,
    ) == {HYPOTHETICAL}


# ==========================================================
# INTRINSIC NEGATIVE SYMPTOM EXPRESSIONS
# ==========================================================

@pytest.mark.parametrize(
    "symptom_id,text",
    [
        (
            "SYM017",
            "The air bags did not deploy.",
        ),
        (
            "SYM017",
            "The airbags never deployed.",
        ),
        (
            "SYM017",
            "The air bags failed to deploy.",
        ),
        (
            "SYM012",
            "The vehicle would not start.",
        ),
        (
            "SYM012",
            "The engine failed to start.",
        ),
        (
            "SYM006",
            "The brakes did not work.",
        ),
        (
            "SYM011",
            "The transmission would not shift.",
        ),
        (
            "SYM013",
            "The battery would not hold a charge.",
        ),
        (
            "SYM020",
            "The backup camera did not work.",
        ),
        (
            "SYM007",
            "The vehicle braked for no reason.",
        ),
    ],
)
def test_intrinsic_negative_expressions(
    symptom_id,
    text,
):

    assert get_symptom_statuses(
        text,
        symptom_id,
    ) == {AFFIRMED}


# ==========================================================
# POWER-LOSS DISAMBIGUATION
# ==========================================================

@pytest.mark.parametrize(
    "text,expected_status",
    [
        (
            "The vehicle lost power.",
            AMBIGUOUS,
        ),
        (
            "There was a loss of power.",
            AMBIGUOUS,
        ),
        (
            "The engine lost power.",
            AFFIRMED,
        ),
        (
            "There was a loss of engine power.",
            AFFIRMED,
        ),
        (
            "The engine power was reduced.",
            AFFIRMED,
        ),
        (
            "The vehicle experienced a loss of propulsion.",
            AFFIRMED,
        ),
        (
            "I was unable to accelerate.",
            AFFIRMED,
        ),
        (
            "The vehicle lost power to the dashboard.",
            AMBIGUOUS,
        ),
        (
            "The vehicle lost power to the radio.",
            AMBIGUOUS,
        ),
        (
            "The vehicle lost power while accelerating.",
            AFFIRMED,
        ),
    ],
)
def test_power_loss_context(
    text,
    expected_status,
):

    assert get_symptom_statuses(
        text,
        "SYM002",
    ) == {expected_status}


# ==========================================================
# STEERING AND PROPULSION SEPARATION
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "I lost power steering.",
        "There was a loss of power steering.",
        "The vehicle lost power steering assistance.",
    ],
)
def test_steering_power_separation(text):

    result = extract_complaint_symptoms(text)

    assert result["affirmed_symptom_ids"] == [
        "SYM009"
    ]

    assert not get_symptom_statuses(
        text,
        "SYM002",
    )


# ==========================================================
# CLAUSE AND SENTENCE BOUNDARIES
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        (
            "There was no engine knocking. "
            "The engine stalled."
        ),
        (
            "There was no engine knocking; "
            "the engine stalled."
        ),
        (
            "There was no engine knocking "
            "but the engine stalled."
        ),
        (
            "There was no engine knocking "
            "however the engine stalled."
        ),
        (
            "There was no engine knocking "
            "and the engine stalled."
        ),
    ],
)
def test_context_boundary_separation(text):

    assert get_symptom_statuses(
        text,
        "SYM005",
    ) == {NEGATED}

    assert get_symptom_statuses(
        text,
        "SYM001",
    ) == {AFFIRMED}


# ==========================================================
# NEGATION EXCEPTIONS
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "Without warning the engine stalled.",
        "Without notice the engine stalled.",
        "Without any warning the engine stalled.",
        "There is no doubt the engine stalled.",
        "Not only the engine stalled.",
        "The engine stalled without warning.",
    ],
)
def test_negation_exceptions(text):

    assert get_symptom_statuses(
        text,
        "SYM001",
    ) == {AFFIRMED}


# ==========================================================
# MULTIPLE SYMPTOM EXTRACTION
# ==========================================================

def test_multiple_affirmed_symptoms():

    text = (
        "The engine stalled and I noticed smoke. "
        "There was a burning smell."
    )

    result = extract_complaint_symptoms(text)

    assert set(
        result["affirmed_symptom_ids"]
    ) == {
        "SYM001",
        "SYM014",
        "SYM015",
    }

    assert result["affirmed_symptom_count"] == 3


def test_affirmed_and_negated_symptoms():

    text = (
        "The engine stalled but there was "
        "no smoke from the engine."
    )

    result = extract_complaint_symptoms(text)

    assert result["affirmed_symptom_ids"] == [
        "SYM001"
    ]

    assert get_symptom_statuses(
        text,
        "SYM014",
    ) == {NEGATED}


def test_affirmed_and_uncertain_symptoms():

    text = (
        "The engine stalled. "
        "The mechanic suspects fuel leakage."
    )

    result = extract_complaint_symptoms(text)

    assert result["affirmed_symptom_ids"] == [
        "SYM001"
    ]

    assert get_symptom_statuses(
        text,
        "SYM016",
    ) == {UNCERTAIN}


def test_affirmed_and_ambiguous_symptoms():

    text = (
        "The vehicle lost power. "
        "I noticed smoke."
    )

    result = extract_complaint_symptoms(text)

    assert result["affirmed_symptom_ids"] == [
        "SYM014"
    ]

    assert get_symptom_statuses(
        text,
        "SYM002",
    ) == {AMBIGUOUS}


# ==========================================================
# COMPLAINT-LEVEL DEDUPLICATION
# ==========================================================

def test_repeated_symptom_mentions():

    text = (
        "The engine stalled. "
        "The engine stalled again. "
        "The engine died."
    )

    result = extract_complaint_symptoms(text)

    assert result["candidate_symptom_count"] == 1

    assert result["affirmed_symptom_count"] == 1

    assert result["affirmed_symptom_ids"] == [
        "SYM001"
    ]


def test_duplicate_exact_candidate_spans():

    mentions = extract_symptom_mentions(
        "The engine was making a knocking sound."
    )

    keys = [
        (
            mention.symptom_id,
            mention.start_position,
            mention.end_position,
        )
        for mention in mentions
    ]

    assert len(keys) == len(set(keys))


# ==========================================================
# MIXED CONTEXT PRESERVATION
# ==========================================================

def test_mixed_affirmed_negated_context():

    text = (
        "The engine never stalled before. "
        "Today the engine stalled."
    )

    summary = get_symptom_summary(
        text,
        "SYM001",
    )

    assert summary["has_affirmed_mention"]

    assert summary["has_negated_mention"]

    assert summary["has_mixed_context"]

    assert set(
        summary["context_statuses"]
    ) == {
        AFFIRMED,
        NEGATED,
    }


def test_mixed_affirmed_uncertain_context():

    text = (
        "The mechanic suspects engine knocking. "
        "The engine was knocking."
    )

    summary = get_symptom_summary(
        text,
        "SYM005",
    )

    assert summary["has_affirmed_mention"]

    assert summary["has_uncertain_mention"]

    assert summary["has_mixed_context"]


# ==========================================================
# INVALID INPUT HANDLING
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        " ",
        "\n\t",
        123,
        12.5,
        [],
        {},
        True,
    ],
)
def test_invalid_input(text):

    result = extract_complaint_symptoms(text)

    assert not valid_text(text)

    assert not result["text_available"]

    assert result["candidate_symptom_count"] == 0

    assert result["affirmed_symptom_count"] == 0

    assert result["mentions"] == []

    assert result["symptom_summary"] == []


# ==========================================================
# NO SYMPTOM DETECTION
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The vehicle was serviced normally.",
        "The engine runs smoothly.",
        "The brakes work correctly.",
        "The airbags deployed correctly.",
        "The windshield was cleaned.",
        "The battery is fully charged.",
    ],
)
def test_no_symptoms_detected(text):

    result = extract_complaint_symptoms(text)

    assert result["text_available"]

    assert result["candidate_symptom_count"] == 0

    assert result["affirmed_symptom_count"] == 0


# ==========================================================
# CASE-INSENSITIVE EXTRACTION
# ==========================================================

def test_case_insensitive_context():

    text = "THERE WAS NO ENGINE KNOCKING."

    assert get_symptom_statuses(
        text,
        "SYM005",
    ) == {NEGATED}


def test_case_insensitive_affirmed_symptom():

    text = "THE ENGINE STALLED."

    assert get_symptom_statuses(
        text,
        "SYM001",
    ) == {AFFIRMED}


# ==========================================================
# OUTPUT STRUCTURE AND TRACEABILITY
# ==========================================================

def test_output_schema():

    result = extract_complaint_symptoms(
        "The engine stalled."
    )

    expected_keys = {
        "text_available",
        "candidate_symptom_count",
        "affirmed_symptom_count",
        "affirmed_symptom_ids",
        "mentions",
        "symptom_summary",
        "dictionary_version",
        "extraction_version",
    }

    assert set(result) == expected_keys


def test_mention_traceability():

    text = "The engine stalled."

    result = extract_complaint_symptoms(text)

    mention = result["mentions"][0]

    assert mention["symptom_id"] == "SYM001"

    assert mention["symptom_name"]

    assert mention["rule_id"]

    assert mention["dictionary_version"] == "1.1.0"

    assert mention["extraction_version"] == "1.0.0"

    assert mention["pattern_source"] in {
        "DICTIONARY",
        "SUPPLEMENTARY",
    }


def test_mention_character_positions():

    text = "The engine stalled while driving."

    mentions = extract_symptom_mentions(text)

    assert mentions

    for mention in mentions:

        assert 0 <= mention.start_position

        assert (
            mention.start_position
            < mention.end_position
        )

        assert mention.end_position <= len(text)

        matched_text = text[
            mention.start_position:
            mention.end_position
        ]

        assert matched_text.strip()


def test_mention_ordering():

    text = (
        "I noticed smoke. "
        "The engine stalled. "
        "There was a burning smell."
    )

    mentions = extract_symptom_mentions(text)

    positions = [
        (
            item.start_position,
            item.end_position,
            item.symptom_id,
        )
        for item in mentions
    ]

    assert positions == sorted(positions)


def test_no_raw_narrative_in_output():

    text = (
        "The engine stalled. "
        "Additional private narrative."
    )

    result = extract_complaint_symptoms(text)

    assert "text" not in result

    assert "masked_text" not in result

    assert "cleaned_text" not in result

    assert text not in str(result)


def test_empty_summary():

    assert summarize_symptoms([]) == []


def test_deterministic_output():

    text = (
        "The engine stalled. "
        "There was no smoke from the engine."
    )

    first = extract_complaint_symptoms(text)

    second = extract_complaint_symptoms(text)

    assert first == second


# ==========================================================
# COUNT CONSISTENCY
# ==========================================================

@pytest.mark.parametrize(
    "text",
    [
        "The engine stalled.",
        "The vehicle lost power.",
        "There was no engine knocking.",
        "The engine might stall.",
        "The engine stalled and I noticed smoke.",
        "The vehicle was serviced normally.",
    ],
)
def test_extraction_count_consistency(text):

    result = extract_complaint_symptoms(text)

    assert (
        result["candidate_symptom_count"]
        == len(result["symptom_summary"])
    )

    assert (
        result["affirmed_symptom_count"]
        == len(result["affirmed_symptom_ids"])
    )

    assert (
        result["affirmed_symptom_count"]
        <= result["candidate_symptom_count"]
    )

    assert len(
        result["affirmed_symptom_ids"]
    ) == len(
        set(result["affirmed_symptom_ids"])
    )