"""
text_analysis.py — reading and understanding the email TEXT.

This file has two independent parts, both of which look at the words in an email:

  PART 1 — Classifier (rule based)
    Decides the email's intent (question / billing / complaint ...) and priority
    (low / medium / high / critical) by matching keywords. Instant and deterministic.

  PART 2 — Entity extraction (spaCy)
    Pulls out concrete details — money amounts, organisations, dates — using the
    spaCy NLP library. Where the Classifier answers "what kind of email is this?",
    spaCy answers "what specific facts does it mention?".

They are separate tools that happen to both work on the email text, so they live
together here.
"""

import re
from pydantic import BaseModel


# ===========================================================================
# PART 1 — Rule-based intent & priority Classifier
#
# Why rules instead of an LLM? Rules are instant, deterministic (same input =
# same output), and easy to audit. The OUTPUT SHAPE (IntentResult) is what
# matters — you could swap the body of classify() for an LLM call later without
# changing anything else in the system.
#
# Intent categories: account, cancellation, scheduling, follow_up, technical,
#                    complaint, billing, fyi, question (catch-all)
# Priority levels:   critical, high, medium, low
# ===========================================================================

class IntentResult(BaseModel):
    """classify() always returns this exact shape."""
    intent:           str    # one of the intent categories above
    priority:         str    # "critical" | "high" | "medium" | "low"
    keyword_coverage: float  # fraction (0.0–1.0) of this intent's keywords found
    reasoning:        str    # one sentence explaining the decision


# Each intent has a list of words that signal it. Listed MOST specific first —
# when two intents tie, the one listed first wins. "question" is last (catch-all).
_INTENT_KEYWORDS: dict[str, list[str]] = {
    "account":      ["password", "locked", "login", "log in", "sign in", "access denied",
                     "account access", "locked out", "credentials", "two-factor", "2fa",
                     "suspended", "reset my access"],
    "cancellation": ["cancel", "cancellation", "unsubscribe", "terminate", "end my subscription"],
    "scheduling":   ["schedule", "book", "meeting", "call", "appointment", "availability", "slot"],
    "follow_up":    ["follow up", "still waiting", "following up", "any update", "no response",
                     "third time", "second time", "again"],
    "technical":    ["error", "bug", "broken", "crash", "not working", "http 500", "timeout",
                     "outage", "down", "api"],
    "complaint":    ["unhappy", "frustrated", "disappointed", "unacceptable", "terrible",
                     "awful", "worst", "breach", "sla", "repeatedly", "formal action",
                     "failure", "dissatisfied", "poor service", "failed",
                     "complaint", "legal action", "compensation", "withheld"],
    "billing":      ["invoice", "charge", "payment", "refund", "billed", "overcharged",
                     "subscription cost", "unauthorised", "unauthorized"],
    "fyi":          ["just wanted to let you know", "fyi", "for your information",
                     "heads up", "update you", "no action"],
    "question":     ["how", "what", "when", "why", "could you", "can you", "is it possible", "?"],
}

_CRITICAL_WORDS  = ["legal", "lawsuit", "solicitor", "attorney", "sue", "emergency", "outage"]
_CRITICAL_DOLLAR = 10_000   # any $ amount at or above this → critical
_HIGH_WORDS      = ["urgent", "urgently", "asap", "immediately", "broken", "error"]


def _whole_word_in(word: str, text: str) -> bool:
    """
    Return True if `word` appears as a complete word inside `text`.

    The \\b markers are "word boundaries" — they stop partial matches.
    Example:  _whole_word_in("sue", "issue")  →  False   (sue is inside issue)
              _whole_word_in("sue", "we will sue you")  →  True

    Word boundaries only make sense around real words. For a punctuation-only
    keyword like "?", the pattern "\\b\\?\\b" never matches, so we fall back to a
    plain substring check for those.
    """
    if not any(char.isalnum() for char in word):
        return word in text                       # punctuation keyword, e.g. "?"
    return bool(re.search(rf"\b{re.escape(word)}\b", text))


def _find_largest_dollar(text: str) -> float:
    """Return the largest "$..." amount in the text (e.g. "$50,000" → 50000.0), or 0.0."""
    matches = re.findall(r"\$([0-9,]+)", text)
    if not matches:
        return 0.0
    amounts = [float(m.replace(",", "")) for m in matches]
    return max(amounts)


class Classifier:
    """Classify an email's intent and priority using keyword matching."""

    def classify(self, subject: str, body: str) -> IntentResult:
        """
        Step 1 — score every intent by counting how many of its keywords appear.
        Step 2 — pick the intent with the highest score.
        Step 3 — assign a priority level based on separate signal words.
        """
        text = (subject + " " + body).lower()   # one lowercase string to search

        # Step 1: count keyword hits per intent.
        scores: dict[str, int] = {}
        for intent, keywords in _INTENT_KEYWORDS.items():
            count = 0
            for keyword in keywords:
                if _whole_word_in(keyword, text):
                    count += 1
            scores[intent] = count

        # Step 2: pick the winner.
        best_score = max(scores.values())
        if best_score == 0:
            # Nothing matched → default to "question" with 0 coverage.
            winning_intent   = "question"
            keyword_coverage = 0.0
        else:
            # First intent achieving the best score wins (dict is ordered most-specific first).
            winning_intent = "question"
            for intent_name, score in scores.items():
                if score == best_score:
                    winning_intent = intent_name
                    break
            # coverage = matched keywords / that intent's total keywords (naturally low).
            total_keywords   = len(_INTENT_KEYWORDS[winning_intent])
            keyword_coverage = min(round(best_score / total_keywords, 2), 1.0)

        # Step 3: priority.
        priority, reasoning = self._get_priority(text, winning_intent)

        return IntentResult(
            intent=winning_intent,
            priority=priority,
            keyword_coverage=keyword_coverage,
            reasoning=reasoning,
        )

    def _get_priority(self, text: str, intent: str) -> tuple[str, str]:
        """
        Decide urgency, checking from MOST to LEAST urgent and returning on the
        first match. Returns (priority_level, one_sentence_reason).
        """
        # CRITICAL: legal threats
        for word in _CRITICAL_WORDS:
            if _whole_word_in(word, text):
                return "critical", f"Critical signal word '{word}' detected."

        # CRITICAL: large dollar amounts
        largest_amount = _find_largest_dollar(text)
        if largest_amount >= _CRITICAL_DOLLAR:
            return "critical", f"Large monetary amount (${largest_amount:,.0f}) mentioned."

        # HIGH: urgent language
        for word in _HIGH_WORDS:
            if _whole_word_in(word, text):
                return "high", f"Urgency signal word '{word}' detected."

        # HIGH: intents that always need a fast response
        if intent in ("account", "cancellation", "technical"):
            return "high", f"Intent '{intent}' always warrants a fast response."

        # MEDIUM: timely but not immediate
        if intent in ("complaint", "follow_up", "scheduling", "billing"):
            return "medium", f"Intent '{intent}' warrants a timely response."

        # LOW: informational / generic
        return "low", f"Intent '{intent}' does not require immediate action."


# ===========================================================================
# PART 2 — Named-entity extraction with spaCy
#
# spaCy's small English model labels spans like money / organisations / dates.
# The model is loaded once and cached. If spaCy or the model isn't installed,
# extract_entities() returns {} and the pipeline keeps working — entity
# extraction is an enhancement, not a hard dependency.
#   (Install the model with: python -m spacy download en_core_web_sm)
# ===========================================================================

_nlp = None            # the loaded spaCy model (cached after first use)
_load_failed = False   # set True if loading failed, so we don't retry every call

# Map spaCy's entity labels to the friendly keys we expose. We keep MONEY / ORG /
# DATE because the small model is reliable on those, and skip PERSON (it mislabels
# signature names too often to trust).
_LABEL_MAP = {
    "MONEY": "money",
    "ORG":   "orgs",
    "DATE":  "dates",
    "TIME":  "dates",
}


def _get_nlp():
    """Load (once) and return the spaCy model, or None if it isn't available."""
    global _nlp, _load_failed

    if _nlp is not None:
        return _nlp
    if _load_failed:
        return None

    try:
        import spacy
        _nlp = spacy.load("en_core_web_sm")
    except Exception:
        _load_failed = True
        print("⚠   spaCy model 'en_core_web_sm' not available — entity extraction "
              "skipped.\n     Install it with: python -m spacy download en_core_web_sm")
        return None

    return _nlp


# A "wagering multiplier" like "35x" / "10 x". The small spaCy model sometimes
# mislabels these as a DATE — they aren't, so we drop them.
_WAGER_MULTIPLIER = re.compile(r"^\d+\s*x$", re.IGNORECASE)


def extract_entities(text: str) -> dict:
    """
    Return the named entities found in `text`, grouped by type. Example:
        {"money": ["€8,400"], "orgs": ["Malta Gaming Authority"], "dates": ["48 hours"]}
    Returns {} if there is no text or spaCy isn't available.
    """
    nlp = _get_nlp()
    if nlp is None or not text:
        return {}

    doc = nlp(text)
    result: dict[str, list[str]] = {}
    for ent in doc.ents:
        key = _LABEL_MAP.get(ent.label_)
        if key is None:
            continue                       # an entity type we don't care about
        value = ent.text.strip()
        if not value or _WAGER_MULTIPLIER.match(value):
            continue                       # skip empties and "35x"-style false positives
        if key not in result:
            result[key] = []
        if value not in result[key]:       # avoid duplicates
            result[key].append(value)
    return result


def format_entities(entities: dict) -> str:
    """
    Turn an entities dict into a short one-line string for logs and prompts.
    Example: "money=['€8,400'], orgs=['Malta Gaming Authority']". "" if empty.
    """
    if not entities:
        return ""
    return ", ".join(f"{key}={values}" for key, values in entities.items())
