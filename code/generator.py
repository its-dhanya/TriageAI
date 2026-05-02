"""
generator.py  — M6
Calls the local Ollama LLM to generate grounded support responses.

Uses the Ollama REST API (http://localhost:11434).
No API key required — completely free, runs locally.

Model preference: llama3 > phi3:mini > tinyllama (in order of capability)
"""

import json
import logging
import time
import urllib.request
import urllib.error

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL   = "phi3:mini"   # lightweight, fast, great instruction-following
MAX_TOKENS      = 1024
TEMPERATURE     = 0          # deterministic output
TIMEOUT_SEC     = 120        # seconds to wait for Ollama response


def _available_models() -> list[str]:
    """Ask Ollama which models are locally available."""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def _pick_model() -> str:
    """Pick the best available model in priority order."""
    # phi3:mini first — best quality/speed tradeoff; llama3 is too heavy for most laptops
    preference = ["phi3:mini", "phi3:latest", "phi3", "tinyllama:latest", "tinyllama", "qwen:0.5b", "llama3:latest", "llama3"]
    available  = _available_models()
    for model in preference:
        if model in available:
            log.info(f"  [GENERATOR] Using Ollama model: {model}")
            return model
    # Fall back to whatever is first available
    if available:
        log.warning(f"  [GENERATOR] None of the preferred models found. Using: {available[0]}")
        return available[0]
    raise RuntimeError(
        "No Ollama models found. Run: ollama pull llama3\n"
        "Then make sure Ollama is running: ollama serve"
    )


# Pick model once at import time (avoids re-checking every call)
try:
    _MODEL = _pick_model()
except RuntimeError as _e:
    _MODEL = DEFAULT_MODEL
    log.warning(f"  [GENERATOR] Ollama model selection failed: {_e}. Will retry at first call.")


def call_ollama(system_prompt: str, user_prompt: str, model: str | None = None) -> str:
    """
    Call the local Ollama API with a system + user prompt.
    Returns the model's response text.

    Raises:
        RuntimeError  if Ollama is not reachable or returns an error.
    """
    chosen_model = model or _MODEL

    payload = json.dumps({
        "model":  chosen_model,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": MAX_TOKENS,
        },
        "messages": [
            {"role": "system",  "content": system_prompt},
            {"role": "user",    "content": user_prompt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        url=f"{OLLAMA_BASE_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
            data = json.loads(resp.read())
            return data["message"]["content"].strip()

    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running: run 'ollama serve' in a terminal.\n"
            f"Original error: {e}"
        )
    except KeyError:
        raise RuntimeError(f"Unexpected Ollama response format: {data}")


def build_system_prompt() -> str:
    return """\
You are a support triage agent for HackerRank, Claude (Anthropic), and Visa. Answer ONLY from the provided documentation.

RULES:
- Use ONLY the documentation given. Never invent steps, phone numbers, or policies.
- If docs clearly cover the issue → reply with a helpful, specific answer.
- If docs don't support the answer AND confidence is low → escalate.
- Escalate for: fraud, hacking, legal threats, account takeover, unresolvable billing disputes.
- Out-of-scope tickets (jokes, unrelated topics) → STATUS: replied, REQUEST_TYPE: invalid.
- NEVER write "We were unable to..." or "I cannot provide..." — always give the most helpful answer the docs support.
- Responses must be specific and actionable, not vague redirects.

PRODUCT AREAS (use exactly one):
  billing | account_management | assessments | security | general_support

REQUEST TYPES (use exactly one):
  product_issue | feature_request | bug | invalid

OUTPUT FORMAT (copy exactly, no extra text):
STATUS: replied|escalated
PRODUCT_AREA: <one of the five above>
REQUEST_TYPE: product_issue|feature_request|bug|invalid
JUSTIFICATION: <one sentence: decision + which doc section was used>
RESPONSE:
<user-facing reply from docs only. If escalated: "Your request has been escalated to our specialist team. You'll hear back within 1 business day.">
"""


def build_user_prompt(
    issue:      str,
    subject:    str,
    company:    str | None,
    domain:     str | None,
    passages:   str,
    confidence: float,
    route_tier: int,
) -> str:
    if confidence < 0.55:
        conf_note = "⚠ Low corpus coverage — be conservative. If unsure, escalate."
    elif confidence < 0.70:
        conf_note = "Moderate coverage — answer only what docs clearly state."
    else:
        conf_note = "Good coverage — proceed with grounded answer."

    return f"""\
=== SUPPORT TICKET ===
Company : {company or 'Unknown'}
Domain  : {domain or 'unknown (searched all)'} (routing tier {route_tier})
Subject : {subject or '(none)'}
Issue   :
{issue}

=== RETRIEVAL CONFIDENCE ===
{confidence:.2f} / 1.00  — {conf_note}

=== RELEVANT SUPPORT DOCUMENTATION ===
{passages if passages else 'No relevant documentation found.'}

=== TASK ===
Using ONLY the documentation above, triage this ticket.
Respond in the exact structured format. Do not guess. Do not hallucinate.
"""
