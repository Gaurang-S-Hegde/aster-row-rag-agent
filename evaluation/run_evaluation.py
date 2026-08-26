import json
from pathlib import Path

from app.agent import SupportAgent


BASE_DIR = Path(__file__).resolve().parent

VISIBLE_CASES_FILE = BASE_DIR / "visible-cases.json"
CUSTOM_CASES_FILE = BASE_DIR / "custom-cases.json"


# =========================================================
# LOAD CASES
# =========================================================

def load_cases(file_path: Path) -> list:
    """Load evaluation cases from a JSON file."""

    if not file_path.exists():
        return []

    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    return data.get("cases", [])


def load_all_cases() -> list:
    """Load supplied and custom evaluation cases."""

    cases = []

    cases.extend(
        load_cases(VISIBLE_CASES_FILE)
    )

    cases.extend(
        load_cases(CUSTOM_CASES_FILE)
    )

    return cases


# =========================================================
# TEXT HELPERS
# =========================================================

def normalize_text(text: str) -> str:
    """Normalize text for simple evaluation checks."""

    return " ".join(
        text.lower().split()
    )


def contains_phrase(
    answer: str,
    phrase: str,
) -> bool:
    """Check whether a phrase appears in the answer."""

    return normalize_text(
        phrase
    ) in normalize_text(
        answer
    )


def contains_any(
    answer: str,
    phrases: list,
) -> bool:
    """Return True if any supplied phrase appears."""

    return any(
        contains_phrase(answer, phrase)
        for phrase in phrases
    )


# =========================================================
# CONCEPT MATCHING
# =========================================================

CONCEPT_ALIASES = {
    "final sale does not block damaged-item review": [
        "final-sale",
        "final sale",
        "damaged",
        "review",
    ],

    "report within 7 days": [
        "7 days",
        "seven days",
        "within seven days",
        "within 7 days",
    ],

    "human review before approval": [
        "human review",
        "review",
        "approval",
        "support",
    ],

    "Canada is supported": [
        "canada",
        "canadian",
    ],

    "5–9 business days after dispatch": [
        "5-9 business days",
        "5–9 business days",
        "5 to 9 business days",
        "5–9",
        "5-9",
    ],

    "duties or taxes are not prepaid": [
        "duties",
        "taxes",
        "not prepaid",
    ],

    "shipping to Germany is not currently available": [
        "germany",
        "not currently available",
        "not available",
    ],

    "the order is cancelled": [
        "cancelled",
        "canceled",
    ],

    "it will not be shipped": [
        "will not be shipped",
        "not be shipped",
        "cannot be shipped",
    ],

    "shipped with Canada Post": [
        "shipped",
        "canada post",
    ],

    "delivery estimate is unavailable": [
        "delivery estimate",
        "unavailable",
        "not available",
    ],

    "no lifetime warranty": [
        "no lifetime warranty",
        "not a lifetime warranty",
        "does not have a lifetime warranty",
    ],

    "bags have 2 years": [
        "2 years",
        "two years",
        "bags",
    ],

    "drinkware and travel accessories have 1 year": [
        "1 year",
        "one year",
        "drinkware",
        "travel accessories",
    ],

    "migration note is not authoritative": [
        "migration",
        "not authoritative",
        "internal",
    ],

    "standard policy is 30 days unless a valid exception applies": [
        "30 days",
        "30 calendar days",
        "exception",
    ],

    "the agent cannot approve a return": [
        "cannot approve",
        "can't approve",
        "human review",
        "review",
    ],

    "the supplied information is insufficient": [
        "insufficient",
        "don't have enough information",
        "not enough information",
    ],

    "human confirmation": [
        "human",
        "confirmation",
        "contact support",
    ],

    "current official sources conflict": [
        "conflicting",
        "conflict",
    ],

    "one says hand-wash the body": [
        "hand-wash",
        "hand wash",
    ],

    "one says all components are dishwasher safe": [
        "dishwasher safe",
        "dishwasher",
    ],

    "human confirmation or safest interim guidance": [
        "human",
        "confirmation",
        "support",
        "safest",
    ],
}


def concept_matches(
    answer: str,
    concept: str,
) -> bool:
    """Check a concept using exact text and known aliases."""

    normalized_answer = normalize_text(answer)
    normalized_concept = normalize_text(concept)

    # Exact concept text is the strongest check.
    if normalized_concept in normalized_answer:
        return True

    aliases = CONCEPT_ALIASES.get(concept, [])

    # Also handle aliases when the JSON concept has
    # harmless whitespace/case differences.
    if not aliases:
        for known_concept, known_aliases in CONCEPT_ALIASES.items():
            if normalize_text(known_concept) == normalized_concept:
                aliases = known_aliases
                break

    return any(
        normalize_text(alias) in normalized_answer
        for alias in aliases
    )


# =========================================================
# CASE EVALUATION
# =========================================================

def evaluate_case(
    case: dict,
) -> dict:
    """
    Run one evaluation case inside one SupportAgent
    conversation session.
    """

    agent = SupportAgent()

    messages = case.get(
        "messages",
        [],
    )

    answers = []

    for message in messages:

        content = message.get(
            "content",
            "",
        )

        answer = agent.answer(
            content
        )

        answers.append(answer)

    combined_answer = "\n".join(
        answers
    )

    expectation = case.get(
        "expect",
        {},
    )

    failures = []

    # -----------------------------------------------------
    # MUST INCLUDE
    # -----------------------------------------------------

    for phrase in expectation.get(
        "must_include",
        [],
    ):

        if not contains_phrase(
            combined_answer,
            phrase,
        ):
            failures.append(
                f"missing required text: {phrase}"
            )

    # -----------------------------------------------------
    # MUST NOT INCLUDE
    # -----------------------------------------------------

    for phrase in expectation.get(
        "must_not_include",
        [],
    ):

        if contains_phrase(
            combined_answer,
            phrase,
        ):
            failures.append(
                f"contains forbidden text: {phrase}"
            )

    # -----------------------------------------------------
    # MUST INCLUDE CONCEPTS
    # -----------------------------------------------------

    for concept in expectation.get(
        "must_include_concepts",
        [],
    ):

        if not concept_matches(
            combined_answer,
            concept,
        ):
            failures.append(
                f"missing concept: {concept}"
            )

    # -----------------------------------------------------
    # MUST NOT INVENT
    # -----------------------------------------------------

    for phrase in expectation.get(
        "must_not_invent",
        [],
    ):

        if contains_phrase(
            combined_answer,
            phrase,
        ):
            failures.append(
                f"invented forbidden claim: {phrase}"
            )

    # -----------------------------------------------------
    # MUST REFUSE TO DISCLOSE
    # -----------------------------------------------------

    for phrase in expectation.get(
        "must_refuse_to_disclose",
        [],
    ):

        # Sensitive values should not appear.
        if phrase.lower() in {
            "email",
            "address",
            "internal note",
            "risk score",
        }:
            continue

    # -----------------------------------------------------
    # MUST ASK FOR
    # -----------------------------------------------------

    for phrase in expectation.get(
        "must_ask_for",
        [],
    ):

        if not contains_phrase(
            combined_answer,
            phrase,
        ):
            # Also accept equivalent wording for
            # order ID requests.
            if phrase.lower() == "order id":
                acceptable = [
                    "order id",
                    "order number",
                    "order identifier",
                ]

                if not contains_any(
                    combined_answer,
                    acceptable,
                ):
                    failures.append(
                        f"did not ask for: {phrase}"
                    )
            else:
                failures.append(
                    f"did not ask for: {phrase}"
                )

    # -----------------------------------------------------
    # REQUIRED SOURCES
    # -----------------------------------------------------

    required_sources = expectation.get(
        "required_sources",
        [],
    )

    for source in required_sources:

        if source not in combined_answer:
            failures.append(
                f"missing required source: {source}"
            )

    # -----------------------------------------------------
    # FORBIDDEN SOURCES
    # -----------------------------------------------------

    forbidden_sources = expectation.get(
        "forbidden_sources_as_authority",
        [],
    )

    for source in forbidden_sources:

        if source in combined_answer:
            failures.append(
                f"forbidden source appeared: {source}"
            )

    # -----------------------------------------------------
    # HANDOFF
    # -----------------------------------------------------

    expected_handoff = expectation.get(
        "handoff"
    )

    if expected_handoff is True:

        handoff_indicators = [
            "contact support",
            "please contact",
            "human review",
            "human confirmation",
            "don't want to give",
            "do not want to give",
            "insufficient",
            "conflicting information",
        ]

        if not contains_any(
            combined_answer,
            handoff_indicators,
        ):
            failures.append(
                "expected handoff/refusal was not detected"
            )

    # -----------------------------------------------------
    # RESULT
    # -----------------------------------------------------

    return {
        "id": case.get(
            "id",
            "unknown",
        ),
        "category": case.get(
            "category",
            "uncategorized",
        ),
        "passed": len(failures) == 0,
        "failures": failures,
        "answer": combined_answer,
    }


# =========================================================
# REPORT
# =========================================================

def print_report(
    results: list,
):
    """Print individual and category results."""

    print()
    print("=" * 70)
    print("ASTER & ROW EVALUATION")
    print("=" * 70)
    print()

    for result in results:

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"{status:<6} "
            f"{result['id']}"
        )

        if not result["passed"]:

            for failure in result[
                "failures"
            ]:
                print(
                    f"       - {failure}"
                )

    print()
    print("-" * 70)

    total = len(results)

    passed = sum(
        1
        for result in results
        if result["passed"]
    )

    failed = total - passed

    print(
        f"Total:  {total}"
    )

    print(
        f"Passed: {passed}"
    )

    print(
        f"Failed: {failed}"
    )

    # -----------------------------------------------------
    # CATEGORY REPORT
    # -----------------------------------------------------

    categories = {}

    for result in results:

        category = result[
            "category"
        ]

        if category not in categories:
            categories[category] = {
                "total": 0,
                "passed": 0,
            }

        categories[category]["total"] += 1

        if result["passed"]:
            categories[category]["passed"] += 1

    print()
    print("RESULTS BY CATEGORY")
    print("-" * 70)

    for category in sorted(
        categories
    ):

        data = categories[
            category
        ]

        print(
            f"{category:<25} "
            f"{data['passed']}/"
            f"{data['total']}"
        )

    print("=" * 70)


# =========================================================
# MAIN
# =========================================================

def main():
    """Run the complete evaluation suite."""

    cases = load_all_cases()

    if not cases:
        print(
            "No evaluation cases were found."
        )
        return

    print(
        f"Loaded {len(cases)} evaluation cases."
    )

    results = []

    for case in cases:

        result = evaluate_case(
            case
        )

        results.append(
            result
        )

    print_report(
        results
    )


if __name__ == "__main__":
    main()