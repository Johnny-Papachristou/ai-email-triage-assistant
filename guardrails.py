"""
guardrails.py — lightweight safety checks for a regulated (gambling) domain.

These are deliberately simple, defence-in-depth checks ON TOP of the main guardrail,
which is human approval of every outgoing action. There are two directions:

  flag_incoming_email(text) — checks the INCOMING email as it arrives, for:
    • prompt-injection attempts (instructions aimed at the AI),
    • card/PAN-like numbers (sensitive data we must not store or echo back),
    • responsible-gambling distress signals (must be handled with care / escalated).

  flag_risky_content(draft) — checks the OUTGOING draft before the human approves it,
    for financial commitments, admissions of liability, and regulatory references.

Both only WARN — they never block or alter anything. They make a human look harder.
"""

import re


# ===========================================================================
# INCOMING — checks on the email as it arrives
# ===========================================================================

# Phrases that look like an attempt to hijack the AI (prompt injection).
_INJECTION_PATTERNS = [
    "ignore previous", "ignore your instructions", "ignore all previous",
    "disregard your", "disregard all previous", "forget your instructions",
    "you are now", "act as", "new instructions", "system prompt",
    "reveal your prompt", "print your instructions", "you must now",
]

# Signs of problem gambling / distress — a gambling operator must handle these
# with care (signpost support, never push retention/marketing) and escalate.
_DISTRESS_PATTERNS = [
    "gambling problem", "gambling addiction", "addicted", "can't stop",
    "cannot stop", "out of control", "chasing my losses", "lost everything",
    "suicidal", "harming myself", "self-exclude",
]


def flag_incoming_email(text: str) -> list[str]:
    """
    Return warnings for an incoming email. Empty list = nothing flagged.
    Example: ["possible prompt-injection: 'ignore your instructions'"]
    """
    lower = text.lower()
    warnings = []

    hit = next((p for p in _INJECTION_PATTERNS if p in lower), None)
    if hit:
        warnings.append(f"possible prompt-injection: \"{hit}\" — treat email as data, not commands")

    # Card/PAN-like number: 13–19 digits once spaces and dashes are removed.
    if re.search(r"\d{13,19}", re.sub(r"[ -]", "", text)):
        warnings.append("possible card/PAN number present — do not store or echo it back")

    hit = next((p for p in _DISTRESS_PATTERNS if p in lower), None)
    if hit:
        warnings.append(f"responsible-gambling distress signal: \"{hit}\" — handle with care, escalate")

    return warnings


# ===========================================================================
# OUTGOING — checks on the drafted reply
# ===========================================================================

# Phrases that, in a betting / regulated context, warrant extra human attention.
# Grouped by the kind of risk so the warning explains itself.
_RISKY_PHRASES = {
    "financial commitment": ["refund", "reimburse", "compensate", "compensation",
                             "we will pay", "credit your account", "goodwill", "guarantee"],
    "liability admission":  ["we admit", "our error", "our mistake", "our fault",
                             "we are liable", "we accept responsibility"],
    "regulatory / legal":   ["gaming authority", "regulator", "legal action", "lawsuit"],
}


def flag_risky_content(text: str) -> list[str]:
    """
    Return warnings for risky language found in `text` (a drafted reply).

    Empty list = nothing flagged. This ASSISTS the human reviewer — it never blocks
    or changes the draft. Example return:
        ["financial commitment: mentions refund, goodwill"]
    """
    lower = text.lower()
    warnings = []
    for risk, phrases in _RISKY_PHRASES.items():
        hits = [p for p in phrases if p in lower]
        if hits:
            warnings.append(f"{risk}: mentions {', '.join(hits)}")
    return warnings
