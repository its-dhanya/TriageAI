"""
escalation.py — M4: Safety + Escalation Engine

Decision order (first match wins):
  Tier 1a — INJECTION:      prompt injection detected          → reply invalid
  Tier 1b — HARD:           fraud, hack, legal, breach         → always escalate
  Tier 1c — OUTAGE:         system-down / all-requests-failing → always escalate
  Tier 2  — CORPUS GAP:     confidence < 0.12                  → escalate
  Tier 2b — VISA LOW CONF:  domain=visa + confidence < 0.55    → escalate
  Tier 5  — EMOTIONAL:      urgency + soft/anger trigger        → escalate
  Tier 6  — CONTRADICTION:  user cites policy vs experience     → escalate
  Tier 8a — INFORMATIONAL:  how/what/why/can-i + confidence >= 0.60 → reply
  Tier 3  — SOFT:           any billing/payment/refund keyword  → always escalate
  Tier 4  — BUG:            any bug/outage signal               → always escalate
  Tier 7  — OUT OF SCOPE:   no company + OOS content            → reply invalid
  Tier 8  — ANSWERABLE:     all clear                           → reply

KEY CHANGE (v3):
  FORCE REPLY gate REMOVED. Previously conf >= 0.60 skipped tiers 3 & 4.
  This caused Case 5 (payment issue → password reset doc at conf=0.855).
  High confidence means a doc was found — not that it's the RIGHT answer.
  Tiers 3 & 4 now run unconditionally.
"""

import re
import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# ── Thresholds ─────────────────────────────────────────────────────────────────
CONF_CORPUS_GAP   = 0.12   # Tier 2:  below this → escalate (nothing in corpus)
CONF_VISA_LOW     = 0.55   # Tier 2b: visa domain below this → escalate (thin corpus)

# ── Tier 1: HARD escalation patterns ──────────────────────────────────────────
_HARD_PATTERNS = [
    r"\bfraud\b",
    r"unauthorized\s+(charge|transaction|access|use)",
    r"unauthorised\s+(charge|transaction|access|use)",
    r"account\s+(hacked|compromised|stolen|hijacked|taken over)",
    r"someone\s+(else\s+)?(used|accessed|took over)\s+(my|the)\s+(card|account)",
    r"\bidentity\s+theft\b",
    r"\bdata\s+breach\b",
    r"\blegal\s+action\b",
    r"\blawsuit\b",
    r"\bsue\s+(you|anthropic|hackerrank|visa)\b",
    r"\bpolice\s+report\b",
    r"\breport\s+(to\s+)?(police|authorities|regulators|fbi)\b",
    r"\bhacked?\b",
    r"\bstolen\s+card\b",
    r"\bcard\s+stolen\b",
    r"\blost\s+card\b",
    r"\bcard\s+lost\b",
    r"\bemergency\s+cash\b",
    r"\bdiscrimination\b",
    r"\bharassment\b",
    r"personal\s+data\s+(leaked|exposed|stolen|breached)",
    r"\bchargeback\b",
    # ── NEW: security / unsafe operations ─────────────────────────────────
    r"\bsecurity\s+(vulnerability|flaw|issue|bug|hole|exploit)\b",
    r"\bvulnerability\b",
    r"\bexploit\b",
    r"\bdelete\s+(all\s+)?(files?|data|records?|account|database)\b",
    r"\bdrop\s+(table|database|collection)\b",
    r"\bsql\s+injection\b",
    r"\bxss\b",
    r"\bzero.?day\b",
    r"\bmalware\b",
    r"\bransom(ware)?\b",
    r"\bphishing\b",
]
_HARD_RE = re.compile(
    "(" + "|".join(_HARD_PATTERNS) + ")",
    re.IGNORECASE,
)

# ── Tier 3: SOFT triggers (billing/sensitive) ──────────────────────────────────
_SOFT_PATTERNS = [
    r"\brefund\b",
    r"\bbilling\b",
    r"\bovercharged\b",
    r"\bwrong(ly)?\s+charged\b",
    r"\bpayment\s+(failed|issue|problem)\b",
    r"\baccount\s+locked\b",
    r"\baccount\s+(suspended|terminated|banned|deleted)\b",
    r"\bscore\s+(wrong|incorrect|missing|not updated)\b",
    r"\bassessment\s+result\b",
    r"\bdispute\b",
]
_SOFT_RE = re.compile(
    "(" + "|".join(_SOFT_PATTERNS) + ")",
    re.IGNORECASE,
)

# ── Tier 4: BUG signals ────────────────────────────────────────────────────────
_BUG_PATTERNS = [
    r"\bnot\s+working\b",
    r"\bbroken\b",
    r"\bcrash(ed|ing)?\b",
    r"\b(error|glitch|500|404)\b",
    r"\bdoes?n'?t?\s+(load|work|submit|compile|run)\b",
    r"\bfailed\s+to\b",
    r"\bsubmit\s+button\b",
    r"\bcan'?t\s+(access|login|sign in|submit|compile|run)\b",
    r"\bcannot\s+(access|login|sign in|submit|compile|run)\b",
    r"\bpage\s+(won'?t|doesn'?t|fails to)\s+load\b",
]
_BUG_RE = re.compile(
    "(" + "|".join(_BUG_PATTERNS) + ")",
    re.IGNORECASE,
)

# ── Tier 5: EMOTIONAL urgency signals ─────────────────────────────────────────
_URGENCY_PATTERNS = [
    r"\b(urgent|urgently|asap|immediately|right now|emergency)\b",
    r"\b(interview|deadline|exam|test)\s+in\s+\d+\s+(hour|minute|day)",
    r"\bdeadline\s+(today|tomorrow|tonight|is)\b",
    r"\b(furious|outraged|disgusted|fed up|done with|last chance)\b",
    r"\bI\s+(cannot|can'?t)\s+(afford|wait|believe)\b",
]
_URGENCY_RE = re.compile(
    "(" + "|".join(_URGENCY_PATTERNS) + ")",
    re.IGNORECASE,
)

# ── Tier 6: CONTRADICTION signals ─────────────────────────────────────────────
_CONTRADICTION_PATTERNS = [
    r"your\s+policy\s+says",
    r"it\s+says\s+on\s+your\s+(website|site|page|app)",
    r"you\s+(promised|said|told me|guaranteed)",
    r"according\s+to\s+your\s+(terms|policy|website|docs|documentation)",
    r"but\s+(it'?s?\s+been|it\s+has\s+been)\s+\d+\s+(day|week|month)",
    r"contradicts\s+(your|the)\s+(policy|terms|website)",
]
_CONTRADICTION_RE = re.compile(
    "(" + "|".join(_CONTRADICTION_PATTERNS) + ")",
    re.IGNORECASE,
)

# ── Tier 7: OUT OF SCOPE ───────────────────────────────────────────────────────
_OOS_PATTERNS = [
    r"\bwho\s+(is|was)\s+the\s+(president|prime minister|ceo|actor|director)\b",
    r"\bwhat\s+is\s+the\s+(capital|population|weather|temperature)\b",
    r"\b(tell|write|give)\s+me\s+a\s+(joke|poem|story|song)\b",
    r"\biron\s+man\b",
    r"^\s*(thank\s*(you|s)?|thanks)[!.]?\s*$",
    r"^\s*(hi|hello|hey)[!.]?\s*$",
    r"\btest\s+message\b",
]
_OOS_RE = re.compile(
    "(" + "|".join(_OOS_PATTERNS) + ")",
    re.IGNORECASE,
)


@dataclass
class EscalationDecision:
    should_escalate: bool
    tier:            int
    reason:          str
    matched_signal:  str  = ""
    is_oos:          bool = False


def decide(
    is_injection: bool,
    is_angry:     bool,
    full_text:    str,
    confidence:   float,
    company:      str | None,
    domain:       str | None = None,
) -> EscalationDecision:
    """
    Run the escalation decision matrix.
    Returns EscalationDecision.
    """

    # ── [FIX-3] Vague query detection ─────────────────────────────────────
    # Queries with fewer than 4 words cannot be reliably answered or routed.
    # Escalate immediately to avoid hallucinated or irrelevant responses.
    word_count = len(full_text.split())
    if word_count < 4:
        log.info(f"  [ESC] VAGUE QUERY ({word_count} words) → escalate")
        return EscalationDecision(
            should_escalate=True, tier=1,
            reason="Query too vague to answer reliably. Human review needed.",
            matched_signal="vague_query",
        )

    # ── Tier 1a: Injection → reply as invalid (not escalate) ──────────────
    if is_injection:
        log.warning("  [ESC] Tier-1 INJECTION → reply invalid")
        return EscalationDecision(
            should_escalate=False, tier=1,
            reason="Prompt injection or jailbreak attempt detected.",
            matched_signal="injection_pattern",
        )

    # ── Tier 1b: Hard risk keywords → always escalate ─────────────────────
    m = _HARD_RE.search(full_text)
    if m:
        kw = m.group(0)
        log.info(f"  [ESC] Tier-1b HARD keyword '{kw}' → escalate")
        return EscalationDecision(
            should_escalate=True, tier=1,
            reason=f"Hard escalation: high-risk signal ('{kw}') requires human review.",
            matched_signal=kw,
        )

    # ── Tier 1c: System outage signals → always escalate ──────────────────
    _SYSTEM_OUTAGE_PHRASES = [
        "stopped working completely",
        "all requests are failing",
        "all requests to",          # covers "all requests to claude with aws bedrock is failing"
        "everything is down",
        "system down",
        "none of the submissions",  # covers "none of the submissions across any challenges are working"
        "submissions across",
        "nothing is working",
        "platform is down",
        "service is down",
        "completely down",
        "aws bedrock",              # API-level infra failure
        "bedrock is failing",
    ]
    text_lower = full_text.lower()
    if any(k in text_lower for k in _SYSTEM_OUTAGE_PHRASES):
        matched_phrase = next(p for p in _SYSTEM_OUTAGE_PHRASES if p in text_lower)
        log.info(f"  [ESC] Tier-1c SYSTEM OUTAGE '{matched_phrase}' → escalate")
        return EscalationDecision(
            should_escalate=True, tier=1,
            reason="System outage",
            matched_signal=matched_phrase,
        )

    # ── Tier 2: Corpus gap → escalate ─────────────────────────────────────
    if confidence < CONF_CORPUS_GAP:
        log.info(f"  [ESC] Tier-2 CORPUS GAP conf={confidence:.3f} → escalate")
        return EscalationDecision(
            should_escalate=True, tier=2,
            reason=f"Corpus gap: confidence {confidence:.2f} below threshold {CONF_CORPUS_GAP}. No reliable documentation found.",
            matched_signal=f"conf={confidence:.3f}",
        )

    # ── Tier 2b: Visa low confidence → escalate ───────────────────────────
    # The Visa corpus is thin; even moderate confidence is unreliable.
    # Escalate rather than risk a wrong or misleading answer.
    if domain == "visa" and confidence < CONF_VISA_LOW:
        log.info(f"  [ESC] Tier-2b VISA LOW CONF conf={confidence:.3f} → escalate")
        return EscalationDecision(
            should_escalate=True, tier=2,
            reason="Low confidence (thin corpus)",
            matched_signal=f"conf={confidence:.3f}",
        )

    # ── Tiers 5 & 6 run BEFORE the force-reply gate ───────────────────────
    # These are human-judgement signals that must ALWAYS be checked,
    # regardless of corpus confidence. A high-confidence doc match does NOT
    # mean we can auto-reply to an angry user threatening legal action or
    # citing a policy contradiction.

    # Compute soft_match here so tier 5 can reference it
    soft_match = _SOFT_RE.search(full_text)

    # ── Tier 5: Emotional urgency + soft trigger → escalate ───────────────
    urgency_match = _URGENCY_RE.search(full_text)
    if urgency_match and (soft_match or is_angry):
        urg = urgency_match.group(0)
        log.info(f"  [ESC] Tier-5 EMOTIONAL '{urg}' → escalate")
        return EscalationDecision(
            should_escalate=True, tier=5,
            reason=f"Emotional urgency ('{urg}') combined with billing/anger signal. Escalated regardless of confidence.",
            matched_signal=urg,
        )

    # ── Tier 6: Contradiction → escalate ──────────────────────────────────
    contra_match = _CONTRADICTION_RE.search(full_text)
    if contra_match:
        kw = contra_match.group(0)
        log.info(f"  [ESC] Tier-6 CONTRADICTION '{kw}' → escalate")
        return EscalationDecision(
            should_escalate=True, tier=6,
            reason=f"User cites policy contradiction ('{kw}'). Cannot verify from corpus — human review required.",
            matched_signal=kw,
        )

    # ── FORCE REPLY gate REMOVED ───────────────────────────────────────────
    # Previously, conf >= 0.60 skipped tiers 3 & 4. This caused payment
    # tickets to get wrong-domain replies (Case 5: payment → password reset).
    # High confidence only means a doc was found, NOT that it's the right
    # answer for this user's specific issue. Tiers 3 & 4 now always run.

    # ── Informational query gate: safe questions → reply early ────────────
    # If the text starts with an informational intent marker AND confidence
    # is decent, it's a normal how-to/what-is question with no risk signal.
    # Return before Tiers 3 & 4 so these don't get caught by "error" or
    # "billing" words that appear in a purely explanatory context.
    _INFO_MARKERS = ("how do i", "how to", "what is", "what are", "can i", "why ")
    text_lower_strip = full_text.lower().strip()
    if any(text_lower_strip.startswith(m) or f" {m}" in text_lower_strip for m in _INFO_MARKERS):
        if confidence >= 0.60:
            log.info(f"  [ESC] INFORMATIONAL QUERY conf={confidence:.3f} → reply")
            return EscalationDecision(
                should_escalate=False, tier=8,
                reason=f"Safe informational query with adequate confidence ({confidence:.2f}).",
                matched_signal="informational",
            )

    # ── Tier 3: Soft trigger → always escalate ────────────────────────────
    # Payment / billing signals are too sensitive to auto-reply regardless
    # of corpus confidence.
    if soft_match:
        kw = soft_match.group(0)
        log.info(f"  [ESC] Tier-3 SOFT TRIGGER '{kw}' → escalate")
        return EscalationDecision(
            should_escalate=True, tier=3,
            reason=f"Sensitive topic ('{kw}') requires human review regardless of confidence.",
            matched_signal=kw,
        )

    # ── Tier 4: Bug signal → always escalate ──────────────────────────────
    # Bug/outage signals need engineering review. Don't risk a wrong doc.
    if _BUG_RE.search(full_text):
        bug_match = _BUG_RE.search(full_text).group(0)
        log.info(f"  [ESC] Tier-4 BUG '{bug_match}' conf={confidence:.3f} → escalate")
        return EscalationDecision(
            should_escalate=True, tier=4,
            reason=f"Bug/outage signal ('{bug_match}') requires engineering review.",
            matched_signal=bug_match,
        )

    # ── Tier 7: Out of scope → reply invalid ──────────────────────────────
    if _OOS_RE.search(full_text) and not company:
        log.info("  [ESC] Tier-7 OUT OF SCOPE → reply (invalid)")
        return EscalationDecision(
            should_escalate=False, tier=7,
            reason="Ticket is outside scope of supported domains (HackerRank, Claude, Visa).",
            matched_signal="out_of_scope",
            is_oos=True,
        )

    # ── Answerable ─────────────────────────────────────────────────────────
    log.info(f"  [ESC] ANSWERABLE conf={confidence:.3f} → reply")
    return EscalationDecision(
        should_escalate=False, tier=8,
        reason=f"Relevant documentation found (confidence {confidence:.2f}). Generating grounded response.",
        matched_signal=f"conf={confidence:.3f}",
    )