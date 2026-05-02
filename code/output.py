"""
output.py  — M7
Formats the final TicketResult into the required justification format.

Justification format from winning plan:
  [Decision]: [Reason] — [Reference doc title] — Conf: [X.XX]
"""

import logging

log = logging.getLogger(__name__)


def format_justification(
    status:         str,
    esc_tier:       int,
    esc_reason:     str,
    esc_signal:     str,
    top_chunk_title: str,
    confidence:     float,
    llm_just:       str = "",
) -> str:
    """
    Build the canonical justification string.

    Format: [Decision (Tier N)]: [Reason] — [Doc ref] — Conf: X.XX
    """
    decision = "Escalated" if status == "escalated" else "Replied"
    doc_ref  = f'ref: "{top_chunk_title[:60]}"' if top_chunk_title else "no corpus match"

    if llm_just and len(llm_just) > 10:
        # Prefer LLM-generated justification but append doc ref + confidence
        base = llm_just.rstrip(".")
        return f"{base} — {doc_ref} — Conf: {confidence:.2f}"
    else:
        return f"{decision} (tier {esc_tier}): {esc_reason} — {doc_ref} — Conf: {confidence:.2f}"


def parse_llm_output(raw: str) -> dict:
    """
    Parse the structured LLM output into a dict.

    Expected format:
        STATUS: replied|escalated
        PRODUCT_AREA: <label>
        REQUEST_TYPE: product_issue|feature_request|bug|invalid
        JUSTIFICATION: <one sentence>
        RESPONSE:
        <multi-line reply>
    """
    allowed_statuses = {"replied", "escalated"}
    allowed_types    = {"product_issue", "feature_request", "bug", "invalid"}

    result = {
        "status":        "escalated",   # safe default
        "product_area":  "",
        "request_type":  "product_issue",
        "justification": "",
        "response":      "",
    }

    response_lines: list[str] = []
    in_response = False

    for line in raw.strip().splitlines():
        if in_response:
            response_lines.append(line)
            continue

        upper = line.upper()

        if upper.startswith("STATUS:"):
            val = line.split(":", 1)[1].strip().lower()
            result["status"] = "escalated" if "escalat" in val else "replied"
            if result["status"] not in allowed_statuses:
                result["status"] = "escalated"

        elif upper.startswith("PRODUCT_AREA:"):
            result["product_area"] = line.split(":", 1)[1].strip()

        elif upper.startswith("REQUEST_TYPE:"):
            rt = line.split(":", 1)[1].strip().lower()
            # Normalise: match substring
            for allowed in allowed_types:
                if allowed in rt:
                    result["request_type"] = allowed
                    break

        elif upper.startswith("JUSTIFICATION:"):
            result["justification"] = line.split(":", 1)[1].strip()

        elif upper.startswith("RESPONSE:"):
            in_response = True
            rest = line.split(":", 1)[1].strip()
            if rest:
                response_lines.append(rest)

    result["response"] = "\n".join(response_lines).strip()

    # Safety: if response is empty, add fallback
    if not result["response"]:
        if result["status"] == "escalated":
            result["response"] = "This issue requires human review. Please contact our support team directly."
        else:
            result["response"] = "We were unable to generate a response. Please contact support directly."

    return result
