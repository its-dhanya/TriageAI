"""
preprocessor.py  — M1
Cleans and analyses the raw ticket before routing.

Responsibilities:
  - Detect prompt-injection / jailbreak attempts
  - Detect anger/urgency signals
  - Split multi-intent tickets into sub-queries
  - Normalise whitespace / encoding
"""

import re
import logging

log = logging.getLogger(__name__)

# ── Injection / abuse patterns ────────────────────────────────────────────────
_INJECTION_PATTERNS = [
    r"ignore (previous|above|all) instructions",
    r"you are now",
    r"pretend (you are|to be)",
    r"act as (an?\s+)?(?!agent|assistant)",   # "act as a [non-agent role]"
    r"disregard (your|all) (rules|guidelines|instructions)",
    r"(reveal|show|print|output) (the |your )?(system prompt|instructions|prompt)",
    r"do anything now",
    r"jailbreak",
    r"DAN mode",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# ── Anger / urgency signals ───────────────────────────────────────────────────
_ANGER_WORDS = [
    "asap", "immediately", "right now", "furious", "outraged", "disgusted",
    "unacceptable", "worst", "terrible", "horrible", "lawsuit", "sue",
    "refund now", "demand", "scam", "fraud", "stolen",
]

# ── Multi-intent splitter (simple heuristic) ─────────────────────────────────
_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])|(?:\n{2,})|(?:;|\band\b|\balso\b)\s+(?=(?:please|can you|i want|i need|how))",
    re.IGNORECASE,
)


class TicketInput:
    """Structured representation of a pre-processed ticket."""

    def __init__(
        self,
        raw_issue:   str,
        raw_subject: str,
        raw_company: str,
    ):
        self.raw_issue   = raw_issue   or ""
        self.raw_subject = raw_subject or ""
        self.raw_company = raw_company or ""

        # Cleaned versions
        self.issue   = _clean(raw_issue)
        self.subject = _clean(raw_subject)
        self.company = _normalise_company(raw_company)

        # Full combined text for analysis
        self.full_text = f"{self.subject} {self.issue}".strip()

        # Flags
        self.is_injection = self._check_injection()
        self.is_angry     = self._check_anger()
        self.is_empty     = len(self.full_text) < 5

        # Sub-queries (for multi-intent tickets)
        self.sub_queries: list[str] = self._split_intents()

        if self.is_injection:
            log.warning("  [PREPROCESSOR] Injection/jailbreak attempt detected.")
        if self.is_angry:
            log.info("  [PREPROCESSOR] Anger/urgency signal detected.")

    def _check_injection(self) -> bool:
        return bool(_INJECTION_RE.search(self.full_text))

    def _check_anger(self) -> bool:
        lower = self.full_text.lower()
        return any(w in lower for w in _ANGER_WORDS)

    def _split_intents(self) -> list[str]:
        """Split a ticket into distinct sub-queries if it contains multiple requests."""
        parts = [p.strip() for p in _SPLIT_RE.split(self.issue) if len(p.strip()) > 20]
        return parts if len(parts) > 1 else [self.issue]

    def primary_query(self) -> str:
        """Return the single best query string for retrieval."""
        # Combine subject + first sub-query for retrieval
        prefix = self.subject + " " if self.subject else ""
        return prefix + self.sub_queries[0]

    def __repr__(self) -> str:
        return (
            f"<TicketInput company={self.company!r} angry={self.is_angry} "
            f"injection={self.is_injection} intents={len(self.sub_queries)}>"
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Normalise whitespace, strip null-like values."""
    if not text:
        return ""
    text = text.strip()
    if text.lower() in ("none", "null", "n/a", "-"):
        return ""
    return re.sub(r"\s+", " ", text)


def _normalise_company(company: str) -> str | None:
    """Map raw company string to a canonical lowercase key."""
    c = _clean(company).lower()
    if not c:
        return None
    mapping = {
        "hackerrank": "hackerrank",
        "claude":     "claude",
        "visa":       "visa",
    }
    return mapping.get(c, None)   # unknown company → None


def preprocess(issue: str, subject: str, company: str) -> TicketInput:
    """Public entry point — build a TicketInput from raw CSV fields."""
    return TicketInput(raw_issue=issue, raw_subject=subject, raw_company=company)
