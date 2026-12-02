"""
Automotive Quality Risk Intelligence.

Context-aware automotive symptom extraction engine.

Version: 1.0.0

Identifies candidate symptom mentions and assigns
rule-based contextual classifications.

Extracted symptoms are consumer-reported mentions,
not confirmed mechanical defects.
"""

import re

from dataclasses import dataclass, asdict

from symptom_dictionary import (
    DICTIONARY_VERSION,
    compile_dictionary,
)


EXTRACTION_VERSION = "1.0.0"

COMPILED_DICTIONARY = compile_dictionary()

CONTEXT_WINDOW = 12


# ==========================================================
# CONTEXT CLASSIFICATIONS
# ==========================================================

AFFIRMED = "AFFIRMED"
NEGATED = "NEGATED"
UNCERTAIN = "UNCERTAIN"
HYPOTHETICAL = "HYPOTHETICAL"
AMBIGUOUS = "AMBIGUOUS"


# ==========================================================
# CONTEXT PATTERNS
# ==========================================================

NEGATION_PATTERN = re.compile(
    r"\b(?:"
    r"no|"
    r"never|"
    r"not|"
    r"without|"
    r"denies|"
    r"denied|"
    r"absence of|"
    r"no evidence of|"
    r"no signs of"
    r")\b",
    re.IGNORECASE,
)


UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:"
    r"suspect(?:s|ed|ing)?|"
    r"possibly|"
    r"possible|"
    r"perhaps|"
    r"apparently|"
    r"may|"
    r"might|"
    r"could be|"
    r"seems?|"
    r"believe(?:s|d)?|"
    r"not sure|"
    r"uncertain"
    r")\b",
    re.IGNORECASE,
)


HYPOTHETICAL_PATTERN = re.compile(
    r"\b(?:"
    r"if|"
    r"in case|"
    r"worried that|"
    r"concerned that|"
    r"afraid that|"
    r"fear that|"
    r"risk of|"
    r"potential for|"
    r"could potentially"
    r")\b",
    re.IGNORECASE,
)


CLAUSE_BOUNDARY_PATTERN = re.compile(
    r"[.!?;:\n]+"
    r"|\b(?:but|however|although|whereas|yet)\b"
    r"|\band\s+(?:i|we|the|my|it)\b",
    re.IGNORECASE,
)


NEGATION_EXCEPTION_PATTERN = re.compile(
    r"\b(?:"
    r"not only|"
    r"not sure|"
    r"no doubt|"
    r"without warning|"
    r"without notice|"
    r"without any warning"
    r")\b",
    re.IGNORECASE,
)


POST_NEGATION_PATTERN = re.compile(
    r"^\s*(?:(?:was|were|is|are|has been|have been)\s+)?"
    r"(?:not observed|not detected|not present|"
    r"ruled out|not confirmed)\b",
    re.IGNORECASE,
)


# ==========================================================
# POWER-LOSS DISAMBIGUATION
# ==========================================================

EXPLICIT_PROPULSION_PATTERN = re.compile(
    r"\b(?:"
    r"engine|"
    r"propulsion|"
    r"accelerat\w*|"
    r"horsepower|"
    r"torque|"
    r"powertrain|"
    r"throttle"
    r")\b",
    re.IGNORECASE,
)


ELECTRICAL_CONTEXT_PATTERN = re.compile(
    r"\b(?:"
    r"electrical|"
    r"electricity|"
    r"dashboard|"
    r"radio|"
    r"headlights|"
    r"interior lights|"
    r"battery|"
    r"infotainment"
    r")\b",
    re.IGNORECASE,
)


# ==========================================================
# SUPPLEMENTARY CANDIDATE PATTERNS
# ==========================================================

# These patterns improve coverage of grammatical forms
# that may appear in negated or hypothetical statements.
#
# The verified dictionary itself remains unchanged.

SUPPLEMENTARY_PATTERNS = {

    "SYM001": [
        r"\bengine\s+(?:never|not)\s+stall(?:ed|s|ing)?\b",

        r"\bengine\s+(?:may|might|could|would)\s+stall\b",

        r"\bengine\s+(?:did|does|do)\s+not\s+stall\b",

        r"\bengine\s+stalling\b",
    ],

    "SYM005": [
        r"\bengine\s+knocking\b",

        r"\bengine\s+knock\b",

        r"\bengine\s+(?:never|not)\s+knock(?:ed|s|ing)?\b",

        r"\bengine\s+(?:may|might|could)\s+knock\b",
    ],

}


COMPILED_SUPPLEMENTARY = {
    symptom_id: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]
    for symptom_id, patterns
    in SUPPLEMENTARY_PATTERNS.items()
}


# ==========================================================
# STRUCTURED EXTRACTION RESULT
# ==========================================================

@dataclass(frozen=True)
class SymptomMention:

    symptom_id: str

    symptom_name: str

    context_status: str

    rule_id: str

    start_position: int

    end_position: int

    pattern_source: str

    dictionary_version: str

    extraction_version: str


# ==========================================================
# TEXT VALIDATION
# ==========================================================

def valid_text(text):

    return (
        isinstance(text, str)
        and bool(text.strip())
    )


# ==========================================================
# CONTEXT WINDOW EXTRACTION
# ==========================================================

def get_context(text, start, end):

    left_boundary = 0

    right_boundary = len(text)

    for boundary in CLAUSE_BOUNDARY_PATTERN.finditer(text):

        if boundary.end() <= start:

            left_boundary = boundary.end()

        elif boundary.start() >= end:

            right_boundary = boundary.start()

            break

    prefix = text[left_boundary:start]

    suffix = text[end:right_boundary]

    prefix_words = prefix.split()

    suffix_words = suffix.split()

    prefix = " ".join(
        prefix_words[-CONTEXT_WINDOW:]
    )

    suffix = " ".join(
        suffix_words[:CONTEXT_WINDOW]
    )

    matched_text = text[start:end]

    return prefix, matched_text, suffix


# ==========================================================
# NEGATION EXCEPTION REMOVAL
# ==========================================================

def remove_negation_exceptions(text):

    return NEGATION_EXCEPTION_PATTERN.sub(
        " ",
        text
    )


# ==========================================================
# POWER-LOSS CLASSIFICATION
# ==========================================================

def classify_power_loss(prefix, matched_text, suffix):

    context = (
        f"{prefix} "
        f"{matched_text} "
        f"{suffix}"
    )

    if EXPLICIT_PROPULSION_PATTERN.search(matched_text):

        return AFFIRMED, "POWER_EXPLICIT_PROPULSION"

    propulsion_context = bool(
        EXPLICIT_PROPULSION_PATTERN.search(context)
    )

    electrical_context = bool(
        ELECTRICAL_CONTEXT_PATTERN.search(context)
    )

    if propulsion_context and not electrical_context:

        return AFFIRMED, "POWER_PROPULSION_CONTEXT"

    if electrical_context:

        return AMBIGUOUS, "POWER_ELECTRICAL_CONTEXT"

    return AMBIGUOUS, "POWER_UNSPECIFIED_CONTEXT"


# ==========================================================
# CONTEXT CLASSIFICATION
# ==========================================================

def classify_context(
    symptom_id,
    prefix,
    matched_text,
    suffix,
    pattern_source,
):

    cleaned_prefix = remove_negation_exceptions(
        prefix
    )

    internal_context = ""

    # Supplementary patterns may intentionally include
    # negation or modal words inside the candidate span.

    if pattern_source == "SUPPLEMENTARY":

        internal_context = matched_text

    cue_context = (
        f"{cleaned_prefix} "
        f"{internal_context}"
    )

    uncertainty_context = (
        f"{prefix} "
        f"{internal_context}"
    )

    # Hypothetical statements take priority over
    # ordinary uncertainty cues.

    if HYPOTHETICAL_PATTERN.search(
        uncertainty_context
    ):

        return HYPOTHETICAL, "HYPOTHETICAL_CUE"

    # Avoid treating uncertainty such as "not sure"
    # as direct symptom negation.

    if UNCERTAINTY_PATTERN.search(
        uncertainty_context
    ):

        return UNCERTAIN, "UNCERTAINTY_CUE"

    # Negation inside ordinary dictionary patterns
    # is not automatically interpreted as absence.
    #
    # Example:
    # "Air bags did not deploy" is an affirmed
    # air bag non-deployment symptom.

    if NEGATION_PATTERN.search(cue_context):

        return NEGATED, "PRECEDING_NEGATION"

    if POST_NEGATION_PATTERN.search(suffix):

        return NEGATED, "FOLLOWING_NEGATION"

    if symptom_id == "SYM002":

        return classify_power_loss(
            prefix,
            matched_text,
            suffix
        )

    return AFFIRMED, "DEFAULT_AFFIRMED"


# ==========================================================
# CANDIDATE SYMPTOM EXTRACTION
# ==========================================================

def extract_symptom_mentions(text):

    if not valid_text(text):

        return []

    mentions = []

    seen = set()

    for symptom_id, definition in (
        COMPILED_DICTIONARY.items()
    ):

        pattern_groups = [
            (
                "DICTIONARY",
                definition["patterns"]
            ),
            (
                "SUPPLEMENTARY",
                COMPILED_SUPPLEMENTARY.get(
                    symptom_id,
                    []
                )
            ),
        ]

        for pattern_source, patterns in pattern_groups:

            for pattern in patterns:

                for match in pattern.finditer(text):

                    start = match.start()

                    end = match.end()

                    key = (
                        symptom_id,
                        start,
                        end
                    )

                    if key in seen:

                        continue

                    seen.add(key)

                    prefix, matched_text, suffix = (
                        get_context(
                            text,
                            start,
                            end
                        )
                    )

                    status, rule_id = classify_context(
                        symptom_id,
                        prefix,
                        matched_text,
                        suffix,
                        pattern_source,
                    )

                    mentions.append(
                        SymptomMention(
                            symptom_id=symptom_id,

                            symptom_name=definition["name"],

                            context_status=status,

                            rule_id=rule_id,

                            start_position=start,

                            end_position=end,

                            pattern_source=pattern_source,

                            dictionary_version=DICTIONARY_VERSION,

                            extraction_version=EXTRACTION_VERSION,
                        )
                    )

    return sorted(
        mentions,
        key=lambda item: (
            item.start_position,
            item.end_position,
            item.symptom_id,
        )
    )


# ==========================================================
# COMPLAINT-LEVEL SYMPTOM SUMMARY
# ==========================================================

def summarize_symptoms(mentions):

    grouped = {}

    for mention in mentions:

        symptom_id = mention.symptom_id

        if symptom_id not in grouped:

            grouped[symptom_id] = {
                "symptom_id": symptom_id,

                "symptom_name": mention.symptom_name,

                "context_statuses": set(),

                "rule_ids": set(),
            }

        grouped[symptom_id]["context_statuses"].add(
            mention.context_status
        )

        grouped[symptom_id]["rule_ids"].add(
            mention.rule_id
        )

    results = []

    for symptom_id in sorted(grouped):

        item = grouped[symptom_id]

        statuses = item["context_statuses"]

        results.append({

            "symptom_id": symptom_id,

            "symptom_name": item["symptom_name"],

            "context_statuses": sorted(statuses),

            "has_affirmed_mention": (
                AFFIRMED in statuses
            ),

            "has_negated_mention": (
                NEGATED in statuses
            ),

            "has_uncertain_mention": (
                UNCERTAIN in statuses
            ),

            "has_hypothetical_mention": (
                HYPOTHETICAL in statuses
            ),

            "has_ambiguous_mention": (
                AMBIGUOUS in statuses
            ),

            "has_mixed_context": (
                len(statuses) > 1
            ),

            "rule_ids": sorted(
                item["rule_ids"]
            ),

        })

    return results


# ==========================================================
# PUBLIC EXTRACTION INTERFACE
# ==========================================================

def extract_complaint_symptoms(text):

    mentions = extract_symptom_mentions(text)

    summary = summarize_symptoms(mentions)

    affirmed_symptoms = [

        item["symptom_id"]

        for item in summary

        if item["has_affirmed_mention"]
    ]

    return {

        "text_available": valid_text(text),

        "candidate_symptom_count": len(summary),

        "affirmed_symptom_count": len(
            affirmed_symptoms
        ),

        "affirmed_symptom_ids": affirmed_symptoms,

        "mentions": [
            asdict(mention)
            for mention in mentions
        ],

        "symptom_summary": summary,

        "dictionary_version": DICTIONARY_VERSION,

        "extraction_version": EXTRACTION_VERSION,
    }


# ==========================================================
# INTERNAL VERIFICATION
# ==========================================================

def main():

    print("=" * 75)

    print("CONTEXT-AWARE AUTOMOTIVE SYMPTOM EXTRACTION")

    print("=" * 75)

    print(
        f"Extraction version: {EXTRACTION_VERSION}"
    )

    print(
        f"Dictionary version: {DICTIONARY_VERSION}"
    )

    print(
        f"Symptom categories: "
        f"{len(COMPILED_DICTIONARY)}"
    )

    dictionary_pattern_count = sum(
        len(item["patterns"])
        for item in COMPILED_DICTIONARY.values()
    )

    supplementary_pattern_count = sum(
        len(patterns)
        for patterns
        in COMPILED_SUPPLEMENTARY.values()
    )

    print(
        f"Dictionary patterns: "
        f"{dictionary_pattern_count}"
    )

    print(
        f"Supplementary patterns: "
        f"{supplementary_pattern_count}"
    )

    verification_examples = [

        (
            "The engine stalled while driving.",
            "SYM001",
            AFFIRMED,
        ),

        (
            "The engine never stalled.",
            "SYM001",
            NEGATED,
        ),

        (
            "The engine did not stall.",
            "SYM001",
            NEGATED,
        ),

        (
            "There was no engine knocking.",
            "SYM005",
            NEGATED,
        ),

        (
            "The mechanic suspects engine knocking.",
            "SYM005",
            UNCERTAIN,
        ),

        (
            "The engine might stall.",
            "SYM001",
            UNCERTAIN,
        ),

        (
            "I am worried that the engine might stall.",
            "SYM001",
            HYPOTHETICAL,
        ),

        (
            "The air bags did not deploy.",
            "SYM017",
            AFFIRMED,
        ),

        (
            "The vehicle would not start.",
            "SYM012",
            AFFIRMED,
        ),

        (
            "The brakes did not work.",
            "SYM006",
            AFFIRMED,
        ),

        (
            "I lost power steering.",
            "SYM009",
            AFFIRMED,
        ),

        (
            "The vehicle lost power.",
            "SYM002",
            AMBIGUOUS,
        ),

        (
            "The engine lost power.",
            "SYM002",
            AFFIRMED,
        ),

        (
            "There was a loss of engine power.",
            "SYM002",
            AFFIRMED,
        ),

        (
            "The vehicle lost power and the radio stopped.",
            "SYM002",
            AMBIGUOUS,
        ),

        (
            "The engine stalled without warning.",
            "SYM001",
            AFFIRMED,
        ),

        (
            "The engine was making a knocking sound.",
            "SYM005",
            AFFIRMED,
        ),

        (
            "The engine stalled but there was no smoke from the engine.",
            "SYM014",
            NEGATED,
        ),

    ]

    print("\nCONTEXT VERIFICATION")

    print("-" * 75)

    passed_count = 0

    for text, symptom_id, expected_status in (
        verification_examples
    ):

        result = extract_complaint_symptoms(text)

        detected_statuses = {

            item["context_status"]

            for item in result["mentions"]

            if item["symptom_id"] == symptom_id
        }

        passed = (
            detected_statuses == {expected_status}
        )

        print(
            f"\n{'PASS' if passed else 'FAIL'} | "
            f"{text}"
        )

        print(
            f"Expected: {symptom_id} "
            f"{expected_status}"
        )

        print(
            f"Detected: "
            f"{sorted(detected_statuses)}"
        )

        if passed:

            passed_count += 1

    print("\n" + "=" * 75)

    print("VERIFICATION SUMMARY")

    print("=" * 75)

    print(
        f"Total verification cases: "
        f"{len(verification_examples)}"
    )

    print(
        f"Passed: {passed_count}"
    )

    print(
        f"Failed: "
        f"{len(verification_examples) - passed_count}"
    )

    assert passed_count == len(
        verification_examples
    ), (
        "One or more context verification cases failed."
    )

    # Multiple symptom verification.

    result = extract_complaint_symptoms(
        "The engine stalled and I noticed smoke."
    )

    assert set(
        result["affirmed_symptom_ids"]
    ) == {
        "SYM001",
        "SYM014",
    }

    print("\nMultiple symptom extraction: PASSED")

    # Duplicate symptom verification.

    result = extract_complaint_symptoms(
        "The engine stalled. The engine stalled again."
    )

    assert result["affirmed_symptom_count"] == 1

    print("Complaint-level deduplication: PASSED")

    # Invalid input verification.

    for value in [None, "", "   ", 123]:

        result = extract_complaint_symptoms(value)

        assert result["candidate_symptom_count"] == 0

        assert not result["text_available"]

    print("Invalid input handling: PASSED")

    print("\nCONTEXT EXTRACTION ENGINE READY")


if __name__ == "__main__":

    main()