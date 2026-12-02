"""
Automotive Quality Risk Intelligence.

Versioned automotive symptom dictionary.

Version: 1.1.0

Expanded linguistic coverage for consumer-reported
automotive symptoms.

Patterns identify candidate symptom mentions,
not confirmed mechanical defects.
"""

import re


DICTIONARY_VERSION = "1.1.0"


SYMPTOM_DICTIONARY = {

    # ======================================================
    # ENGINE AND PROPULSION
    # ======================================================

    "SYM001": {
        "name": "Engine stalling",
        "patterns": [

            r"\bengine\s+(?:suddenly\s+)?stall(?:ed|s|ing)?\b",

            r"\bengine\s+(?:suddenly\s+)?shut(?:s)?\s+off\b",

            r"\bengine\s+(?:suddenly\s+)?died\b",

            r"\bengine\s+cut\s+out\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:(?:suddenly|unexpectedly|completely)\s+)?"
            r"stall(?:ed|s|ing)?\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:(?:suddenly|unexpectedly)\s+)?died\b",

            r"\bengine\s+(?:suddenly\s+)?"
            r"cut(?:s|ting)?\s+out\b",

            r"\bengine\s+(?:suddenly\s+)?"
            r"shut(?:s|ting)?\s+down\b",

            r"\bengine\s+stopped\s+running\b",

            r"\bengine\s+"
            r"(?:keeps?|kept|started)\s+stalling\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:shut\s+off|shut\s+down|died)\s+"
            r"(?:while|during)\s+"
            r"(?:driving|moving|accelerating)\b",
        ],
    },

    "SYM002": {
        "name": "Loss of propulsion power",
        "patterns": [

            r"\bloss\s+of\s+(?:engine\s+)?power\b"
            r"(?!\s+steering\b)",

            r"\blost\s+(?:engine\s+)?power\b"
            r"(?!\s+steering\b)",

            r"\bengine\s+power\s+(?:was\s+)?reduced\b",

            r"\bloss\s+of\s+propulsion\b",

            r"\bunable\s+to\s+accelerate\b",

            r"\b(?:engine|propulsion)\s+power\s+"
            r"(?:(?:was|is|has been|had been)\s+)?lost\b",

            r"\b(?:complete|total|sudden)\s+"
            r"loss\s+of\s+(?:engine|propulsion)\s+power\b",

            r"\b(?:lost|losing)\s+(?:all\s+)?propulsion\b",

            r"\b(?:engine|propulsion)\s+"
            r"(?:lost|loses|losing)\s+(?:all\s+)?power\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:would|could|did|does|will|can)\s+"
            r"not\s+accelerate\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:won['’]t|wouldn['’]t|couldn['’]t|"
            r"can['’]t|didn['’]t)\s+accelerate\b",

            r"\b(?:no|little)\s+response\s+"
            r"(?:from|to)\s+(?:the\s+)?"
            r"(?:accelerator|gas pedal|throttle)\b",
        ],
    },

    "SYM003": {
        "name": "Engine overheating",
        "patterns": [

            r"\bengine\s+(?:was\s+)?"
            r"overheat(?:ed|s|ing)?\b",

            r"\bengine\s+temperature\s+"
            r"(?:was\s+)?too\s+high\b",

            r"\bengine\s+overheating\b",

            r"\bengine\s+(?:keeps?|kept|started)\s+"
            r"overheating\b",

            r"\bengine\s+(?:became|got)\s+"
            r"(?:extremely|excessively|too)\s+hot\b",

            r"\boverheating\s+(?:of\s+)?"
            r"(?:the\s+)?engine\b",
        ],
    },

    "SYM004": {
        "name": "Excessive oil consumption",
        "patterns": [

            r"\bexcessive\s+oil\s+consumption\b",

            r"\bhigh\s+oil\s+consumption\b",

            r"\bburning\s+(?:excessive|too\s+much)\s+oil\b",

            r"\bconsum(?:es|ed|ing)\s+too\s+much\s+oil\b",

            r"\bengine\s+(?:uses|used|using)\s+"
            r"too\s+much\s+oil\b",

            r"\b(?:abnormal|unusually high)\s+"
            r"oil\s+consumption\b",

            r"\bengine\s+(?:burns|burned|burning)\s+"
            r"(?:an\s+)?excessive\s+amount\s+of\s+oil\b",
        ],
    },

    "SYM005": {
        "name": "Engine knocking",
        "patterns": [

            r"\bengine\s+"
            r"(?:(?:was|is|has been|had been)\s+)?"
            r"knock(?:ed|s|ing)?\b",

            r"\bknocking\s+(?:noise|sound)\s+"
            r"from\s+(?:the\s+)?engine\b",

            r"\bengine\s+"
            r"(?:(?:was|is|has been|had been)\s+)?"
            r"(?:made|makes|making)\s+(?:a\s+)?knocking\b",

            r"\bengine\s+(?:developed|started making)\s+"
            r"(?:a\s+)?knocking\s+(?:noise|sound)\b",

            r"\bknocking\s+(?:noise|sound)\s+"
            r"(?:in|inside)\s+(?:the\s+)?engine\b",
        ],
    },

    # ======================================================
    # BRAKING SYSTEM
    # ======================================================

    "SYM006": {
        "name": "Braking malfunction",
        "patterns": [

            r"\bbrake\s+failure\b",

            r"\bbrakes?\s+failed\b",

            r"\bloss\s+of\s+braking\b",

            r"\bbrakes?\s+(?:did|do|would)\s+not\s+work\b",

            r"\bbrake\s+pedal\s+(?:went|goes|going)\s+"
            r"to\s+(?:the\s+)?floor\b",

            r"\bbrake\s+pedal\s+(?:was|is|became)\s+hard\b",

            r"\bbrake\s+(?:lines?|hoses?)\s+"
            r"(?:(?:had|has|have)\s+)?"
            r"(?:failed|ruptured|burst|broke)\b",

            r"\bbrake\s+(?:line|hose)\s+"
            r"(?:failure|rupture)\b",

            r"\bbrake\s+pedal\s+"
            r"(?:sank|sinks|sinking|dropped|drops)\s+"
            r"to\s+(?:the\s+)?floor\b",

            r"\bbrake\s+pedal\s+"
            r"(?:went|goes|going)\s+"
            r"(?:almost|nearly)\s+to\s+(?:the\s+)?floor\b",

            r"\b(?:lost|losing)\s+"
            r"(?:all\s+)?braking\s+(?:power|ability)\b",

            r"\b(?:reduced|insufficient|inadequate)\s+"
            r"braking\s+(?:power|performance|effectiveness)\b",

            r"\bbrakes?\s+"
            r"(?:stopped working|became unresponsive)\b",

            r"\bbrakes?\s+"
            r"(?:wouldn['’]t|didn['’]t|don['’]t)\s+work\b",

            r"\bbrake\s+pedal\s+"
            r"(?:was|became|felt)\s+"
            r"(?:extremely\s+|very\s+)?"
            r"hard\s+to\s+press\b",
        ],
    },

    "SYM007": {
        "name": "Unexpected braking",
        "patterns": [

            r"\bphantom\s+braking\b",

            r"\bunintended\s+braking\b",

            r"\bunexpected\s+braking\b",

            r"\bbraked\s+(?:for\s+)?no\s+reason\b",

            r"\bbrakes?\s+(?:were\s+)?applied\s+unexpectedly\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"braked\s+(?:unexpectedly|unnecessarily)\b",

            r"\bbrakes?\s+"
            r"(?:activated|engaged)\s+"
            r"(?:unexpectedly|on their own)\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"applied\s+(?:the\s+)?brakes\s+"
            r"(?:on its own|without warning)\b",
        ],
    },

    # ======================================================
    # STEERING SYSTEM
    # ======================================================

    "SYM008": {
        "name": "Steering difficulty",
        "patterns": [

            r"\bsteering\s+wheel\s+locked\b",

            r"\bsteering\s+(?:was|is|became)\s+difficult\b",

            r"\bdifficult\s+to\s+steer\b",

            r"\bunable\s+to\s+steer\b",

            r"\bsteering\s+wheel\s+"
            r"(?:was|is)\s+hard\s+to\s+turn\b",

            r"\bsteering\s+wheel\s+"
            r"(?:was|is|became|got)\s+locked\b",

            r"\bsteering\s+wheel\s+locked\s+up\b",

            r"\bsteering\s+wheel\s+"
            r"(?:became|got|felt)\s+"
            r"(?:very\s+|extremely\s+)?"
            r"(?:stiff|hard\s+to\s+turn)\b",

            r"\b(?:difficulty|trouble)\s+"
            r"(?:steering|turning\s+(?:the\s+)?steering wheel)\b",

            r"\b(?:could|can|would)\s+not\s+"
            r"(?:steer|turn\s+(?:the\s+)?steering wheel)\b",

            r"\b(?:couldn['’]t|can['’]t|wouldn['’]t)\s+"
            r"(?:steer|turn\s+(?:the\s+)?steering wheel)\b",

            r"\b(?:lost|losing)\s+"
            r"(?:all\s+)?steering\s+control\b",

            r"\bsteering\s+became\s+unresponsive\b",
        ],
    },

    "SYM009": {
        "name": "Steering assist loss",
        "patterns": [

            r"\bloss\s+of\s+power\s+steering\b",

            r"\blost\s+power\s+steering\b",

            r"\bpower\s+steering\s+fail(?:ed|ure)\b",

            r"\bloss\s+of\s+steering\s+assist\b",

            r"\bsteering\s+assist\s+fail(?:ed|ure)\b",

            r"\bpower\s+steering\s+"
            r"(?:stopped working|cut out)\b",

            r"\bsteering\s+assist\s+"
            r"(?:was|is|became)\s+"
            r"(?:unavailable|disabled|reduced)\b",

            r"\b(?:lost|losing)\s+"
            r"(?:electric\s+|electronic\s+)?"
            r"steering\s+assist(?:ance)?\b",

            r"\bpower\s+steering\s+"
            r"(?:was|is|has been)\s+lost\b",
        ],
    },

    # ======================================================
    # TRANSMISSION
    # ======================================================

    "SYM010": {
        "name": "Transmission slipping",
        "patterns": [

            r"\btransmission\s+slip(?:s|ped|ping)?\b",

            r"\bslipping\s+transmission\b",

            r"\btransmission\s+(?:was|is)\s+slipping\b",

            r"\btransmission\s+(?:keeps?|kept)\s+slipping\b",

            r"\btransmission\s+"
            r"(?:began|started)\s+to\s+slip\b",

            r"\btransmission\s+"
            r"(?:began|started)\s+slipping\b",
        ],
    },

    "SYM011": {
        "name": "Gear shifting malfunction",
        "patterns": [

            r"\bunable\s+to\s+shift\b",

            r"\bdifficulty\s+shifting\b",

            r"\btransmission\s+"
            r"(?:would|does|did)\s+not\s+shift\b",

            r"\bgear\s+shift(?:ing)?\s+"
            r"(?:failure|malfunction)\b",

            r"\bstuck\s+in\s+gear\b",

            r"\b(?:vehicle|car|truck|van|suv|transmission)\s+"
            r"(?:won['’]t|wouldn['’]t|couldn['’]t|"
            r"doesn['’]t|didn['’]t)\s+shift\b",

            r"\b(?:vehicle|car|truck|van|suv|transmission)\s+"
            r"(?:would|could|will|can|did|does)\s+"
            r"not\s+shift\b",

            r"\b(?:unable|failed)\s+to\s+"
            r"engage\s+(?:a\s+|the\s+)?gear\b",

            r"\bstuck\s+in\s+"
            r"(?:first|second|third|fourth|fifth|sixth|"
            r"1st|2nd|3rd|4th|5th|6th)\s+gear\b",

            r"\btransmission\s+"
            r"(?:refused|fails|failed)\s+to\s+shift\b",
        ],
    },

    # ======================================================
    # STARTING AND BATTERY
    # ======================================================

    "SYM012": {
        "name": "Starting failure",
        "patterns": [

            r"\b(?:vehicle|car|engine)\s+"
            r"(?:would|could|did|does|will|can)\s+"
            r"not\s+start\b",

            r"\bengine\s+failed\s+to\s+start\b",

            r"\bunable\s+to\s+start\s+(?:the\s+)?"
            r"(?:vehicle|car|engine)\b",

            r"\bno[-\s]+start\s+condition\b",

            r"\b(?:vehicle|car|truck|van|suv|engine)\s+"
            r"(?:won['’]t|wouldn['’]t|couldn['’]t|"
            r"doesn['’]t|didn['’]t)\s+start\b",

            r"\b(?:truck|van|suv)\s+"
            r"(?:would|could|did|does|will|can)\s+"
            r"not\s+start\b",

            r"\bengine\s+"
            r"(?:would|could|did)\s+not\s+crank\b",

            r"\bengine\s+"
            r"(?:cranks|cranked|turned over)\s+"
            r"but\s+(?:would|did|does)\s+not\s+start\b",

            r"\b(?:vehicle|car|truck|van|suv|engine)\s+"
            r"(?:failed|refused)\s+to\s+start\b",
        ],
    },

    "SYM013": {
        "name": "Battery malfunction",
        "patterns": [

            r"\bbattery\s+fail(?:ed|ure)\b",

            r"\bdead\s+battery\b",

            r"\bbattery\s+(?:was|is|went)\s+dead\b",

            r"\bbattery\s+(?:would|does|did|will)\s+"
            r"not\s+(?:hold\s+a\s+charge|charge)\b",

            r"\bbattery\s+"
            r"(?:(?:suddenly|completely)\s+)?died\b",

            r"\bbattery\s+(?:had|has)\s+died\b",

            r"\bbattery\s+"
            r"(?:keeps?|kept)\s+dying\b",

            r"\bbattery\s+"
            r"(?:was|became|got)\s+"
            r"(?:completely\s+)?discharged\b",

            r"\bbattery\s+"
            r"(?:won['’]t|wouldn['’]t|doesn['’]t)\s+"
            r"(?:charge|hold\s+a\s+charge)\b",
        ],
    },

    # ======================================================
    # SMOKE, BURNING ODOUR AND FUEL
    # ======================================================

    "SYM014": {
        "name": "Smoke",
        "patterns": [

            r"\bsmoke\s+(?:was\s+)?coming\s+from\b",

            r"\bsmoke\s+(?:came|coming)\s+out\b",

            r"\b(?:saw|noticed|observed)\s+smoke\b",

            r"\b(?:engine|vehicle|car)\s+"
            r"(?:was\s+)?smoking\b",

            r"\bsmoke\s+from\s+(?:the\s+)?"
            r"(?:engine|dashboard|hood|vehicle)\b",

            r"\bsmoke\s+(?:began|started)\s+"
            r"coming\s+from\b",

            r"\bsmoke\s+(?:was\s+)?"
            r"(?:pouring|billowing)\s+"
            r"(?:from|out of)\s+(?:the\s+)?"
            r"(?:engine|hood|dashboard|vents?)\b",

            r"\b(?:engine|vehicle|car|truck|van)\s+"
            r"(?:started|began)\s+smoking\b",
        ],
    },

    "SYM015": {
        "name": "Burning odour",
        "patterns": [

            r"\bburning\s+(?:smell|odor|odour)\b",

            r"\bsmell\s+of\s+burning\b",

            r"\bsmelled\s+(?:something\s+)?burning\b",

            r"\bsmells?\s+like\s+(?:something\s+)?burning\b",

            r"\b(?:smell|odor|odour)\s+of\s+"
            r"(?:burnt|burning)\s+"
            r"(?:plastic|rubber|wiring|oil)\b",

            r"\b(?:burnt|burned)\s+"
            r"(?:plastic|rubber|electrical)\s+"
            r"(?:smell|odor|odour)\b",
        ],
    },

    "SYM016": {
        "name": "Fuel leakage",
        "patterns": [

            r"\b(?:fuel|gasoline)\s+leak(?:s|ed|ing|age)?\b",

            r"\bleak(?:s|ed|ing|age)?\s+"
            r"(?:of\s+)?(?:fuel|gasoline)\b",

            r"\b(?:fuel|gasoline)\s+"
            r"(?:was|is)\s+leaking\b",

            r"\b(?:fuel|gasoline)\s+"
            r"(?:was\s+)?dripping\s+from\b",

            r"\b(?:fuel|gasoline)\s+"
            r"(?:was\s+)?pouring\s+out\b",

            r"\b(?:fuel|gasoline)\s+"
            r"(?:was|is)\s+"
            r"leaking\s+(?:from|underneath)\b",
        ],
    },

    # ======================================================
    # OCCUPANT SAFETY AND VEHICLE CONTROL
    # ======================================================

    "SYM017": {
        "name": "Air bag non-deployment",
        "patterns": [

            r"\bair\s*bags?\s+"
            r"(?:did|do|would|does)\s+not\s+deploy\b",

            r"\bair\s*bags?\s+failed\s+to\s+deploy\b",

            r"\bair\s*bag\s+non[-\s]?deployment\b",

            r"\bair\s*bags?\s+never\s+deployed\b",

            r"\bair\s*bags?\s+were\s+not\s+deployed\b",

            r"\bair\s*bags?\s+"
            r"(?:won['’]t|wouldn['’]t|didn['’]t|"
            r"doesn['’]t)\s+deploy\b",

            r"\bair\s*bags?\s+"
            r"(?:will|could|can)\s+not\s+deploy\b",

            r"\bair\s*bags?\s+"
            r"(?:failed|failure)\s+to\s+deploy\b",

            r"\b(?:no|lack of)\s+deployment\s+"
            r"of\s+(?:the\s+)?air\s*bags?\b",
        ],
    },

    "SYM018": {
        "name": "Unintended acceleration",
        "patterns": [

            r"\bunintended\s+acceleration\b",

            r"\buncommanded\s+acceleration\b",

            r"\baccelerated\s+(?:on\s+)?its\s+own\b",

            r"\baccelerated\s+without\s+"
            r"(?:pressing|touching)\s+(?:the\s+)?"
            r"(?:gas|accelerator)\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"accelerat(?:ed|es|ing)\s+"
            r"(?:unexpectedly|unintentionally)\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:unexpectedly|unintentionally)\s+"
            r"accelerat(?:ed|es|ing)\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"accelerat(?:ed|es|ing)\s+"
            r"while\s+(?:i\s+was\s+)?braking\b",

            r"\b(?:vehicle|car|truck|van|suv)\s+"
            r"(?:sped up|accelerated)\s+"
            r"without\s+(?:driver|pedal)\s+input\b",

            r"\b(?:unexpected|involuntary)\s+"
            r"acceleration\b",
        ],
    },

    # ======================================================
    # WINDSHIELD AND CAMERA
    # ======================================================

    "SYM019": {
        "name": "Windshield cracking",
        "patterns": [

            r"\bwindshield\s+(?:was\s+)?"
            r"crack(?:ed|s|ing)?\b",

            r"\bcrack(?:s)?\s+in\s+(?:the\s+)?windshield\b",

            r"\bcracked\s+windshield\b",

            r"\bwindshield\s+developed\s+(?:a\s+)?crack\b",

            r"\bcracks?\s+"
            r"(?:appeared|formed|developed)\s+"
            r"(?:in|on)\s+(?:the\s+|my\s+)?windshield\b",

            r"\bwindshield\s+"
            r"(?:began|started)\s+cracking\b",

            r"\bwindshield\s+"
            r"(?:has|had|developed)\s+"
            r"(?:multiple|several|numerous)\s+cracks\b",

            r"\bwindshield\s+"
            r"(?:has|had)\s+"
            r"(?:a\s+)?(?:large\s+|long\s+)?crack\b",
        ],
    },

    "SYM020": {
        "name": "Camera malfunction",
        "patterns": [

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+fail(?:ed|ure)\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+(?:does|did|would)\s+not\s+work\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+malfunction\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+stopped\s+working\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+blacked\s+out\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+(?:went|goes|turned)\s+"
            r"(?:black|blank)\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+(?:image|display|screen)\s+"
            r"(?:went|goes|turned)\s+(?:black|blank)\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+(?:won['’]t|wouldn['’]t|"
            r"doesn['’]t|didn['’]t)\s+work\b",

            r"\b(?:rear|backup|back[-\s]up|rearview)\s+"
            r"camera\s+(?:image|display)\s+"
            r"(?:froze|freezes|disappeared)\b",
        ],
    },
}


# ==========================================================
# COMPILE DICTIONARY
# ==========================================================

def compile_dictionary():

    return {
        symptom_id: {
            "name": definition["name"],
            "patterns": [
                re.compile(pattern, re.IGNORECASE)
                for pattern in definition["patterns"]
            ],
        }
        for symptom_id, definition
        in SYMPTOM_DICTIONARY.items()
    }


# ==========================================================
# CANDIDATE MATCHING
# ==========================================================

def find_matching_symptoms(text, compiled):

    if not isinstance(text, str) or not text.strip():

        return set()

    return {
        symptom_id
        for symptom_id, definition in compiled.items()
        if any(
            pattern.search(text)
            for pattern in definition["patterns"]
        )
    }


# ==========================================================
# DICTIONARY VERIFICATION
# ==========================================================

def main():

    compiled = compile_dictionary()

    pattern_count = sum(
        len(item["patterns"])
        for item in compiled.values()
    )

    print("=" * 70)
    print("AUTOMOTIVE SYMPTOM DICTIONARY")
    print("=" * 70)

    print(f"Version: {DICTIONARY_VERSION}")

    print(f"Symptom categories: {len(compiled)}")

    print(f"Compiled patterns: {pattern_count}")

    print(
        f"Additional patterns over baseline: "
        f"{pattern_count - 85}"
    )

    print("\nSYMPTOM CATEGORIES")

    for symptom_id, item in compiled.items():

        print(
            f"{symptom_id} | "
            f"{item['name']:30} | "
            f"Patterns: {len(item['patterns'])}"
        )

    expected_ids = {
        f"SYM{i:03d}"
        for i in range(1, 21)
    }

    assert set(compiled) == expected_ids

    assert all(
        item["patterns"]
        for item in compiled.values()
    )

    assert pattern_count > 85

    print("\n[PASS] Dictionary structure verified")

    print("[PASS] All regex patterns compiled")

    verification_examples = [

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

    print("\nLANGUAGE VARIATION VERIFICATION")

    passed = 0

    for expected, text in verification_examples:

        matches = find_matching_symptoms(
            text,
            compiled
        )

        success = expected in matches

        passed += int(success)

        print(
            f"{'PASS' if success else 'FAIL'} | "
            f"{expected} | {text}"
        )

    print("\n" + "=" * 70)

    print("NEGATIVE VERIFICATION")

    negative_examples = [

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

    negative_passed = 0

    for excluded, text in negative_examples:

        matches = find_matching_symptoms(
            text,
            compiled
        )

        success = excluded not in matches

        negative_passed += int(success)

        print(
            f"{'PASS' if success else 'FAIL'} | "
            f"{excluded} | {text}"
        )

    print("\n" + "=" * 70)
    print("DICTIONARY VERIFICATION SUMMARY")
    print("=" * 70)

    print(
        f"Positive language tests: "
        f"{passed}/{len(verification_examples)}"
    )

    print(
        f"Negative language tests: "
        f"{negative_passed}/{len(negative_examples)}"
    )

    assert passed == len(verification_examples)

    assert negative_passed == len(negative_examples)

    assert find_matching_symptoms(
        "I lost power steering.",
        compiled
    ) == {"SYM009"}

    print("[PASS] Steering and propulsion separation")

    print("\nAll dictionary verification checks passed.")

    print("SYMPTOM DICTIONARY V1.1.0 READY")


if __name__ == "__main__":

    main()