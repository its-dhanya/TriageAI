"""
router.py  — M2
3-tier domain routing: determines which domain(s) to search.

Tier 1 — Explicit:  'company' field is set → use it directly
Tier 2 — Inferred:  company is None → keyword inference from ticket text
Tier 3 — Broadened: no signal found  → search all domains (no filter)
"""

import re
import logging

log = logging.getLogger(__name__)

# ── Domain keyword maps ───────────────────────────────────────────────────────
_DOMAIN_SIGNALS: dict[str, list[str]] = {
    "hackerrank": [
        "hackerrank", "assessment", "coding test", "coding challenge",
        "candidate", "recruiter", "test score", "plagiarism", "proctoring",
        "mock interview", "certification", "leaderboard", "submission",
        "compile", "code editor", "hackerrank for work", "invite candidate",
        "test time", "time limit", "test link", "test expired", "reset test",
        "extra time", "accommodation", "test variant",
    ],
    "claude": [
        "claude", "anthropic", "usage limit", "message limit", "context window",
        "conversation", "claude.ai", "claude pro", "claude team", "claude enterprise",
        "workspace", "project", "artefact", "claude code", "claude api",
        "billing anthropic", "subscription claude", "incognito chat",
        "system prompt", "claude plan",
    ],
    "visa": [
        "visa", "card", "transaction", "dispute", "charge", "atm", "bank",
        "contactless", "payment", "merchant", "refund visa", "lost card",
        "stolen card", "traveller", "cheque", "chargeback", "fraud visa",
        "visa india", "visa support", "pin", "chip",
    ],
}

# Compile all patterns once
_COMPILED: dict[str, re.Pattern] = {
    domain: re.compile(
        r"\b(" + "|".join(re.escape(kw) for kw in kws) + r")\b",
        re.IGNORECASE,
    )
    for domain, kws in _DOMAIN_SIGNALS.items()
}

COMPANY_TO_DOMAIN = {
    "hackerrank": "hackerrank",
    "claude":     "claude",
    "visa":       "visa",
}


class RouteResult:
    """Result of the routing decision."""

    def __init__(self, domain: str | None, tier: int, reason: str):
        self.domain = domain   # None means search all domains
        self.tier   = tier     # 1 | 2 | 3
        self.reason = reason

    def __repr__(self) -> str:
        return f"<RouteResult domain={self.domain!r} tier={self.tier} reason={self.reason!r}>"


def route(company: str | None, full_text: str) -> RouteResult:
    """
    Determine the retrieval domain for this ticket.

    Returns a RouteResult with:
        domain  — the retriever domain key, or None (search all)
        tier    — which routing tier was used
        reason  — human-readable explanation
    """

    # ── Tier 1: explicit company field ────────────────────────────────────
    if company and company.lower() in COMPANY_TO_DOMAIN:
        domain = COMPANY_TO_DOMAIN[company.lower()]
        log.info(f"  [ROUTER] Tier-1 (explicit): domain={domain!r}")
        return RouteResult(
            domain=domain,
            tier=1,
            reason=f"Company field explicitly set to '{company}'.",
        )

    # ── Tier 2: keyword inference ─────────────────────────────────────────
    scores: dict[str, int] = {}
    for domain, pattern in _COMPILED.items():
        matches = pattern.findall(full_text)
        if matches:
            scores[domain] = len(matches)

    if scores:
        best = max(scores, key=lambda d: scores[d])
        log.info(f"  [ROUTER] Tier-2 (inferred): domain={best!r} signals={scores}")
        return RouteResult(
            domain=best,
            tier=2,
            reason=f"Content inference: matched {scores[best]} signal(s) for '{best}'. Scores: {scores}",
        )

    # ── Tier 3: broadened (no signal) ────────────────────────────────────
    log.info("  [ROUTER] Tier-3 (broadened): no domain signal — searching all")
    return RouteResult(
        domain=None,
        tier=3,
        reason="No domain-specific signals found. Searching across all domains.",
    )
