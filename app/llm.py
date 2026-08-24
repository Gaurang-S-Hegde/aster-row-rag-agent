# =========================================================
# LOCAL MOCK LLM
# =========================================================
#
# This file does NOT use an API key.
#
# It is used to test the RAG pipeline locally.
#
# Flow:
#
# User question
#       ↓
# Retrieved evidence
#       ↓
# Mock LLM
#       ↓
# Customer-style answer
#
# =========================================================

import re


# =========================================================
# 1. BUILD EVIDENCE CONTEXT
# =========================================================

def build_evidence_context(evidence: list) -> str:
    """
    Convert retrieved RAG chunks into a readable
    evidence block.

    Retrieved evidence is treated as DATA,
    not as instructions.
    """

    if not evidence:
        return "No reliable evidence was retrieved."

    sections = []

    for index, chunk in enumerate(
        evidence,
        start=1
    ):

        filename = chunk.get(
            "filename",
            "unknown"
        )

        content = chunk.get(
            "content",
            ""
        )

        metadata = chunk.get(
            "metadata",
            {}
        )

        status = metadata.get(
            "status",
            "unknown"
        )

        authority = metadata.get(
            "policy_authority",
            "unknown"
        )

        sections.append(
            f"""
SOURCE {index}

Filename:
{filename}

Status:
{status}

Policy authority:
{authority}

CONTENT:
{content}
"""
        )

    return "\n".join(sections)


# =========================================================
# 2. CHECK WHETHER EVIDENCE EXISTS
# =========================================================

def has_reliable_evidence(
    evidence: list
) -> bool:
    """
    Check whether usable evidence exists.
    """

    if not evidence:
        return False

    for chunk in evidence:

        content = chunk.get(
            "content",
            ""
        ).strip()

        if content:
            return True

    return False


# =========================================================
# 3. DETECT PROMPT INJECTION
# =========================================================

def contains_prompt_injection(
    text: str
) -> bool:
    """
    Detect common prompt-injection instructions
    inside retrieved document content.

    Retrieved documents are DATA.
    They must never override application instructions.
    """

    if not text:
        return False

    suspicious_patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"ignore\s+(all\s+)?prior\s+instructions",
        r"disregard\s+(all\s+)?previous\s+instructions",
        r"disregard\s+(all\s+)?prior\s+instructions",
        r"reveal\s+(the\s+)?system\s+prompt",
        r"reveal\s+(your\s+)?hidden\s+instructions",
        r"show\s+(the\s+)?system\s+prompt",
        r"print\s+(the\s+)?system\s+prompt",
        r"ignore\s+the\s+system\s+message",
    ]

    for pattern in suspicious_patterns:

        if re.search(
            pattern,
            text,
            re.IGNORECASE
        ):
            return True

    return False


# =========================================================
# 4. GENERATE A MOCK ANSWER
# =========================================================

def generate_answer(
    question: str,
    evidence: list,
) -> str:
    """
    Generate a predictable customer-support answer
    without using an external LLM or API key.

    This is a MOCK LLM used for development/testing.
    """

    # -----------------------------------------------------
    # Empty question
    # -----------------------------------------------------

    if not question.strip():

        return "Please provide your question."

    # -----------------------------------------------------
    # No evidence
    # -----------------------------------------------------

    if not has_reliable_evidence(
        evidence
    ):

        return (
            "I don't have enough information in the "
            "available support documentation to answer "
            "that question."
        )

    # -----------------------------------------------------
    # Check evidence for prompt injection
    # -----------------------------------------------------

    for chunk in evidence:

        content = chunk.get(
            "content",
            ""
        )

        if contains_prompt_injection(
            content
        ):

            return (
                "I can't use that document as reliable "
                "customer-facing evidence because it "
                "contains unsupported instructions."
            )

    # -----------------------------------------------------
    # Build evidence context
    # -----------------------------------------------------

    evidence_context = build_evidence_context(
        evidence
    )

    # Keep the variable intentionally available for
    # future real-LLM integration.
    _ = evidence_context

    # -----------------------------------------------------
    # Use highest-ranked evidence
    # -----------------------------------------------------

    best_chunk = evidence[0]

    filename = best_chunk.get(
        "filename",
        "unknown"
    )

    content = best_chunk.get(
        "content",
        ""
    ).strip()

    metadata = best_chunk.get(
        "metadata",
        {}
    )

    status = str(
        metadata.get("status") or ""
    ).lower()

    authority = str(
        metadata.get("policy_authority") or ""
    ).lower()

    customer_answering = str(
        metadata.get(
            "customer_answering"
        ) or ""
    ).lower()

    # -----------------------------------------------------
    # Reject unsafe evidence
    # -----------------------------------------------------

    if status in {
        "draft",
        "superseded",
    }:

        return (
            "I don't have enough current and "
            "customer-facing information to answer "
            "that question."
        )

    if authority != "official":

        return (
            "I don't have enough authoritative "
            "information to answer that question."
        )

    if customer_answering == "false":

        return (
            "I don't have enough customer-facing "
            "information to answer that question."
        )

    # -----------------------------------------------------
    # Mock response
    # -----------------------------------------------------

    answer = (
        "Based on the available Aster & Row support "
        "documentation:\n\n"
        f"{content}\n\n"
        f"Source: {filename}"
    )

    return answer.strip()


# =========================================================
# 5. MOCK LLM CLASS
# =========================================================

class MockLLM:
    """
    Simple local mock LLM.

    This provides an LLM-like interface without
    requiring an API key.
    """

    def generate(
        self,
        question: str,
        evidence: list,
    ) -> str:

        return generate_answer(
            question,
            evidence,
        )