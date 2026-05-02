"""
classifier.py  — M5
Maps ticket content to normalized labels.

product_area  — billing | account_management | assessments | security | general_support
request_type  — product_issue | feature_request | bug | invalid

FIXES:
  - Weighted scoring per area (prevents general_support from winning by default)
  - Stronger domain-aware fallback
  - Cleaner request_type logic: broken feature → bug, refund/payment → product_issue,
    suggestion → feature_request, nonsense → invalid
  - Vague query detection
"""

import re
import logging

log = logging.getLogger(__name__)

# ── Product area keyword maps with weights ────────────────────────────────────
# Each entry: (keyword, weight)  — higher weight = stronger signal
_AREA_SIGNALS: dict[str, list[tuple[str, int]]] = {
    "billing": [
        ("billing",          3),
        ("refund",           3),
        ("payment",          3),
        ("charged",          3),
        ("charge",           2),
        ("subscription",     3),
        ("plan",             1),
        ("invoice",          3),
        ("tax",              2),
        ("seat",             2),
        ("purchase",         2),
        ("declined card",    3),
        ("dispute",          3),
        ("overcharged",      3),
        ("visa card",        2),
        ("transaction",      2),
        ("chargeback",       3),
    ],
    "account_management": [
        ("account",          2),
        ("login",            3),
        ("log in",           3),
        ("sign in",          3),
        ("password",         3),
        ("email",            1),
        ("username",         2),
        ("sso",              3),
        ("scim",             3),
        ("jit",              2),
        ("workspace",        2),
        ("admin",            2),
        ("access",           2),
        ("locked",           3),
        ("suspended",        3),
        ("two-factor",       3),
        ("2fa",              3),
        ("mfa",              3),
        ("authentication",   3),
    ],
    "assessments": [
        ("assessment",       3),
        ("test",             2),
        ("coding challenge", 3),
        ("proctoring",       3),
        ("submission",       3),
        ("compile",          3),
        ("editor",           2),
        ("time limit",       3),
        ("test link",        3),
        ("score",            3),
        ("result",           2),
        ("candidate",        3),
        ("interview",        3),
        ("certificate",      3),
        ("certification",    3),
        ("coding test",      3),
        ("hackerrank test",  3),
    ],
    "security": [
        ("fraud",            3),
        ("unauthorized",     3),
        ("unauthorised",     3),
        ("hacked",           3),
        ("compromised",      3),
        ("stolen card",      3),
        ("lost card",        3),
        ("data breach",      3),
        ("privacy",          2),
        ("gdpr",             3),
        ("identity theft",   3),
        ("account takeover", 3),
        ("suspicious",       2),
    ],
    "general_support": [
        ("help",             1),
        ("support",          1),
        ("how do i",         1),
        ("how to",           1),
        ("what is",          1),
        ("general",          1),
    ],
}

# Compile patterns per area (keywords only, for matching)
_AREA_RE: dict[str, re.Pattern] = {
    area: re.compile(
        r"\b(" + "|".join(re.escape(kw) for kw, _ in entries) + r")\b",
        re.IGNORECASE,
    )
    for area, entries in _AREA_SIGNALS.items()
}

# Weight lookup per area: keyword → weight
_AREA_WEIGHTS: dict[str, dict[str, int]] = {
    area: {kw: w for kw, w in entries}
    for area, entries in _AREA_SIGNALS.items()
}

# ── Domain → fallback area ─────────────────────────────────────────────────
_DOMAIN_FALLBACK: dict[str, str] = {
    "hackerrank": "assessments",
    "claude":     "account_management",
    "visa":       "billing",
}

# ── Vague query detection ─────────────────────────────────────────────────────
_VAGUE_PATTERNS = [
    r"^it'?s? not working\.?$",
    r"^not working\.?$",
    r"^(please )?help( me)?\.?$",
    r"^(my )?(app|site|thing|it|this) (is )?(broken|not working|down)\.?$",
    r"^i have (a |an )?(problem|issue|question)\.?$",
    r"^something('?s| is) wrong\.?$",
    r"^(it|this) (doesn'?t|does not) work\.?$",
    r"^there'?s? (a |an )?(problem|issue|error)\.?$",
]
_VAGUE_RE = re.compile(
    "(" + "|".join(_VAGUE_PATTERNS) + ")",
    re.IGNORECASE,
)


def is_vague_query(full_text: str) -> bool:
    """Return True if the ticket is too vague to answer or classify reliably."""
    stripped = full_text.strip()
    # Very short with no specific area signal
    if len(stripped.split()) < 5 and not any(
        area_re.search(stripped)
        for area, area_re in _AREA_RE.items()
        if area != "general_support"
    ):
        return True
    return bool(_VAGUE_RE.match(stripped))


# ── Request type signals ─────────────────────────────────────────────────────
# Priority order: invalid > feature_request > bug > product_issue

_TYPE_SIGNALS: dict[str, list[str]] = {
    "feature_request": [
        "feature request", "please add", "can you add", "would like to see",
        "it would help if", "suggestion", "i wish", "could you implement",
        "would be great if", "consider adding", "i'd love if",
        "would be nice", "please consider",
    ],
    "bug": [
        # Broken feature signals → bug
        "system broken", "broken", "crash", "crashing", "crashed",
        "bug", "glitch", "failed to",
        "not working", "doesn't work", "does not work",
        "500", "404", "won't load", "not loading",
        "keeps freezing", "freezing", "infinite loop",
        "stuck on", "can't submit", "cannot submit",
        "compile error", "compilation failed",
        "editor not responding",
    ],
    "product_issue": [
        # Billing/payment/access problems → product_issue
        "payment issue", "refund request", "wrongly charged",
        "overcharged", "dispute a charge", "charged twice",
        "billing error", "not received", "haven't received",
        "missing", "didn't get", "not updated",
        "score not updated", "result not showing",
        "can't access", "cannot access", "access denied",
        "account locked", "account suspended",
    ],
    "invalid": [
        "joke", "tell me a joke", "write a poem", "who is the president",
        "test message", "ignore previous", "what is the capital",
        "tell me a story", "entertain me",
    ],
}

_TYPE_RE: dict[str, re.Pattern] = {
    rt: re.compile(
        r"(" + "|".join(re.escape(kw) for kw in kws) + r")",
        re.IGNORECASE,
    )
    for rt, kws in _TYPE_SIGNALS.items()
}


def classify(
    full_text: str,
    domain:    str | None,
    is_oos:    bool = False,
) -> tuple[str, str]:
    """
    Returns (product_area, request_type).

    product_area uses weighted keyword scoring — avoids over-classifying as
    general_support when a more specific area has any match.

    request_type priority: invalid > feature_request > bug > product_issue
    """
    # ── Product area ──────────────────────────────────────────────────────
    if is_oos:
        return "general_support", "invalid"

    # Weighted scoring: sum weights of all matching keywords per area
    best_area  = None
    best_score = 0

    for area, pattern in _AREA_RE.items():
        if area == "general_support":
            continue  # evaluated last as fallback only
        matches = pattern.findall(full_text)
        if matches:
            weight_map = _AREA_WEIGHTS[area]
            score = sum(weight_map.get(m.lower(), 1) for m in matches)
            if score > best_score:
                best_score = score
                best_area  = area

    if not best_area or best_score == 0:
        # Fall back to domain hint, then general_support
        best_area = _DOMAIN_FALLBACK.get(domain or "", "general_support")

    # ── Request type ─────────────────────────────────────────────────────
    # Priority: invalid > feature_request > bug > product_issue
    req_type = "product_issue"

    if _TYPE_RE["invalid"].search(full_text) and is_oos:
        req_type = "invalid"
    elif _TYPE_RE["feature_request"].search(full_text):
        req_type = "feature_request"
    elif _TYPE_RE["bug"].search(full_text):
        req_type = "bug"
    elif _TYPE_RE["product_issue"].search(full_text):
        req_type = "product_issue"

    log.info(f"  [CLASSIFIER] area={best_area!r} (score={best_score})  type={req_type!r}")
    return best_area, req_type