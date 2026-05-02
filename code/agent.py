"""
agent.py — Core Triage Engine (Orchestrator)
Wires all 7 modules into a single pipeline:

  M1 preprocessor → M2 router → M3 retriever → M4 escalation
  → M5 classifier → M6 generator (Ollama) → M7 output formatter

LLM backend: Ollama (local, free, no API key needed)
Recommended model: llama3

FIXES APPLIED:
  [FIX-1] product_area: ALWAYS trust M5 classifier, never LLM override
  [FIX-2] request_type: ALWAYS trust M5 classifier, never LLM override
  [FIX-3] LLM gate: only call Ollama when confidence >= 0.80 AND not escalated
  [FIX-4] _build_grounded_response: return redirect message if confidence < 0.80
  [FIX-5] Redundant normalize_area fallback check removed (no longer needed)
"""

import logging
from dataclasses import dataclass

from preprocessor import preprocess
from router       import route
from retriver     import HybridRetriever
from escalation   import decide as escalation_decide
from classifier   import classify
from generator    import call_ollama, build_system_prompt, build_user_prompt
from output       import parse_llm_output, format_justification

log = logging.getLogger(__name__)
NORMALIZED_AREAS = {"billing", "account_management", "assessments", "security", "general_support"}

# Alias map: any raw string → canonical area
_AREA_ALIASES: dict[str, str] = {
    "billing":            "billing",
    "payment":            "billing",
    "payments":           "billing",
    "refund":             "billing",
    "subscription":       "billing",
    "account":            "account_management",
    "account management": "account_management",
    "account_management": "account_management",
    "login":              "account_management",
    "access":             "account_management",
    "authentication":     "account_management",
    "assessment":         "assessments",
    "assessments":        "assessments",
    "coding test":        "assessments",
    "interview":          "assessments",
    "testing":            "assessments",
    "security":           "security",
    "fraud":              "security",
    "privacy":            "security",
    "general":            "general_support",
    "general_support":    "general_support",
    "general support":    "general_support",
    "support":            "general_support",
    "other":              "general_support",
}


def normalize_area(raw: str | None) -> str:
    """Map any raw product_area string to a canonical normalized value."""
    if not raw:
        return "general_support"
    key = raw.strip().lower()
    return _AREA_ALIASES.get(key, "general_support" if key not in NORMALIZED_AREAS else key)


@dataclass
class TicketResult:
    status:        str   # "replied" | "escalated"
    product_area:  str
    response:      str
    justification: str
    request_type:  str   # "product_issue" | "feature_request" | "bug" | "invalid"


class SupportAgent:
    """
    Multi-domain support triage agent.

    Pipeline:
        preprocess → route → retrieve → escalate →
        classify → generate (Ollama) → format output
    """

    def __init__(
        self,
        chunks_path:    str  = "data/chunks_all.json",
        index_path:     str  = "data/tfidf_index.pkl",
        use_embeddings: bool = True,
    ):
        self.retriever = HybridRetriever(
            chunks_path=chunks_path,
            index_path=index_path,
            use_embeddings=use_embeddings,
        )

    def handle(self, issue: str, subject: str, company: str) -> TicketResult:
        """
        Process one support ticket end-to-end.
        Returns a fully populated TicketResult.
        """

        # ── M1: Preprocess ────────────────────────────────────────────────
        ticket = preprocess(issue, subject, company)
        log.info(f"  M1: {ticket}")

        # ── M2: Route ─────────────────────────────────────────────────────
        route_result = route(ticket.company, ticket.full_text)
        domain = route_result.domain
        log.info(f"  M2: {route_result}")

        # ── M3: Retrieve ──────────────────────────────────────────────────
        chunks, confidence = self.retriever.retrieve(
            query=ticket.primary_query(),
            domain=domain,
            top_k=5,
        )
        passages         = self.retriever.format_passages(chunks, max_chars=3000)
        top_chunk_title  = chunks[0]["title"] if chunks else ""
        log.info(f"  M3: confidence={confidence:.3f}  chunks={len(chunks)}")

        # ── M4: Escalation decision ───────────────────────────────────────
        esc = escalation_decide(
            is_injection=ticket.is_injection,
            is_angry=ticket.is_angry,
            full_text=ticket.full_text,
            confidence=confidence,
            company=ticket.company,
            domain=domain,
        )
        log.info(f"  M4: tier={esc.tier}  escalate={esc.should_escalate} — {esc.reason[:80]}")

        # ── M5: Classify ──────────────────────────────────────────────────
        is_oos = (esc.tier == 7)   # Tier-7 is "out of scope"
        product_area, request_type = classify(
            full_text=ticket.full_text,
            domain=domain,
            is_oos=is_oos,
        )
        # Injections are always invalid
        if ticket.is_injection:
            request_type = "invalid"
        log.info(f"  M5: area={product_area!r}  type={request_type!r}")

        # ── Hard exits (no LLM needed) ────────────────────────────────────

        if ticket.is_injection:
            just = format_justification(
                status="replied", esc_tier=1, esc_reason=esc.reason,
                esc_signal=esc.matched_signal, top_chunk_title="",
                confidence=0.0,
            )
            return TicketResult(
                status="replied",
                product_area="general_support",
                response="I'm sorry, I cannot process that request. If you have a genuine support question, please describe your issue clearly.",
                justification=just,
                request_type="invalid",
            )

        if esc.should_escalate:
            just = format_justification(
                status="escalated", esc_tier=esc.tier, esc_reason=esc.reason,
                esc_signal=esc.matched_signal, top_chunk_title=top_chunk_title,
                confidence=confidence,
            )
            return TicketResult(
                status="escalated",
                product_area=product_area,
                response="Your request has been escalated to our specialist team. You'll hear back within 1 business day. If this is urgent, please reference your ticket ID when contacting support directly.",
                justification=just,
                request_type=request_type,
            )

        if is_oos:
            just = format_justification(
                status="replied", esc_tier=5, esc_reason=esc.reason,
                esc_signal=esc.matched_signal, top_chunk_title="",
                confidence=0.0,
            )
            return TicketResult(
                status="replied",
                product_area="general_support",
                response="I'm sorry, this question is outside the scope of our support. We can only assist with HackerRank, Claude (Anthropic), and Visa-related issues.",
                justification=just,
                request_type="invalid",
            )

        if not passages:
            just = format_justification(
                status="escalated", esc_tier=3, esc_reason="No corpus passages available.",
                esc_signal=f"conf={confidence:.3f}", top_chunk_title="",
                confidence=confidence,
            )
            return TicketResult(
                status="escalated",
                product_area=product_area,
                response="Your request has been escalated to our specialist team. You'll hear back within 1 business day. If this is urgent, please reference your ticket ID when contacting support directly.",
                justification=just,
                request_type=request_type,
            )

        # ── Domain guard: unroutable queries → escalate ───────────────────
        # If the router couldn't assign a domain, we have no reliable corpus
        # to answer from — escalate rather than serve a random chunk.
        if not domain:
            just = format_justification(
                status="escalated", esc_tier=3,
                esc_reason="Could not determine product domain. Cannot answer reliably.",
                esc_signal="domain=None", top_chunk_title="",
                confidence=confidence,
            )
            return TicketResult(
                status="escalated",
                product_area=product_area,
                response="Your request has been escalated to our specialist team. You'll hear back within 1 business day. If this is urgent, please reference your ticket ID when contacting support directly.",
                justification=just,
                request_type=request_type,
            )

        # ── M6: Generate (Ollama LLM) — gated on confidence ──────────────
        # Only invoke the LLM when confidence is strong enough to guarantee
        # a grounded, accurate response. Below 0.80 the corpus match is too
        # weak and the LLM output risks serving wrong-domain content.
        use_llm = confidence >= 0.80 and not esc.should_escalate
        if use_llm:
            system_prompt = build_system_prompt()
            user_prompt   = build_user_prompt(
                issue=ticket.issue,
                subject=ticket.subject,
                company=company,
                domain=domain,
                passages=passages,
                confidence=confidence,
                route_tier=route_result.tier,
            )
            raw_llm = call_ollama(system_prompt, user_prompt)
            log.debug(f"  M6 raw output:\n{raw_llm}")
        else:
            raw_llm = ""
            log.info(f"  M6: SKIPPED (conf={confidence:.3f} < 0.80) — using grounded corpus response")

        # ── M7: Format output ─────────────────────────────────────────────
        parsed = parse_llm_output(raw_llm) if raw_llm else {}

        # [FIX-1] ALWAYS trust M5 classifier for product_area.
        # LLM output is unreliable here and caused everything to collapse
        # to general_support. The classifier (M5) is purpose-built for this.
        final_area = normalize_area(product_area)

        # [FIX-2] ALWAYS trust M5 classifier for request_type.
        # Same reason — LLM override degraded accuracy.
        final_type = request_type

        # Determine final status: use LLM result if available, else "replied"
        final_status = parsed.get("status", "replied") if parsed else "replied"

        # Always produce meaningful grounded text for replied tickets.
        if final_status == "replied":
            llm_response = parsed.get("response", "") if parsed else ""
            parsed_response = self._build_grounded_response(
                domain=domain,
                chunks=chunks,
                confidence=confidence,
                fallback=llm_response,
            )
        else:
            parsed_response = parsed.get("response", "") if parsed else ""

        llm_just = (parsed.get("justification", "") if parsed else "") or esc.reason
        just = format_justification(
            status=final_status,
            esc_tier=6,
            esc_reason=llm_just,
            esc_signal=f"conf={confidence:.3f}",
            top_chunk_title=top_chunk_title,
            confidence=confidence,
            llm_just=llm_just,
        )

        return TicketResult(
            status=final_status,
            product_area=final_area,
            response=parsed_response,
            justification=just,
            request_type=final_type,
        )

    def _build_grounded_response(
        self,
        domain: str | None,
        chunks: list[dict],
        confidence: float,
        fallback: str,
    ) -> str:
        """Return a corpus-grounded response for replied tickets.

        If confidence < 0.80, the corpus match is too weak to confidently
        answer. Return a redirect message instead of a potentially
        irrelevant or misleading excerpt.
        """
        # Weak match — don't risk serving irrelevant content
        if confidence < 0.80:
            return (
                "This issue requires further review. Please contact support "
                "for more accurate assistance."
            )

        if chunks:
            top = chunks[0]
            raw_text = top.get("text", "") or ""
            clean = " ".join(raw_text.split()).strip()
            excerpt = clean[:700].rstrip()
            if excerpt:
                domain_label = (domain or top.get("domain") or "our").strip()
                source_title = top.get("title", "").strip()
                header = f"According to {domain_label} support documentation" + (f" ({source_title})" if source_title else "") + ":"
                return f"{header}\n\n{excerpt}"

        # If no chunk but LLM produced a meaningful reply, use it
        fb = " ".join((fallback or "").split()).strip()
        skip_phrases = ["unable to generate", "we were unable", "cannot provide", "i cannot"]
        if fb and not any(p in fb.lower() for p in skip_phrases):
            return fb

        # Last resort: actionable redirect, not a dead end
        return (
            "Thank you for reaching out. To make sure we give you the most accurate answer, "
            "could you share one more detail — such as the exact error message or the step where "
            "you're stuck? Our support team will respond promptly."
        )