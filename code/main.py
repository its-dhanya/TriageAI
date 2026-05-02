"""
main.py — CLI Entry Point
Reads support_tickets/support_tickets.csv, runs each row through the
7-module Ollama-powered pipeline, writes results to support_tickets/output.csv.

Usage (run from project root):
    python code/main.py
    python code/main.py --max-rows 5
    python code/main.py --dry-run        # skips LLM, just tests pipeline
    python code/main.py --no-embeddings  # TF-IDF only, faster
    python code/main.py --debug          # verbose DEBUG logs
"""

import os
import sys
import csv
import time
import logging
import argparse
import textwrap
from datetime import datetime
from pathlib import Path

# ── ANSI color formatter for terminal debugging ───────────────────────────────

class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG:    "\033[36m",   # Cyan
        logging.INFO:     "\033[32m",   # Green
        logging.WARNING:  "\033[33m",   # Yellow
        logging.ERROR:    "\033[31m",   # Red
        logging.CRITICAL: "\033[35m",   # Magenta
    }
    RESET = "\033[0m"
    BOLD  = "\033[1m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, "")
        ts    = datetime.now().strftime("%H:%M:%S")
        level = f"{color}{record.levelname:<8}{self.RESET}"
        msg   = record.getMessage()
        return f"  {self.BOLD}{ts}{self.RESET}  {level}  {msg}"


def setup_logging(debug: bool = False) -> None:
    level = logging.DEBUG if debug else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(ColorFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)

    os.makedirs("logs", exist_ok=True)
    fh = logging.FileHandler("logs/agent_run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s"))
    logging.getLogger().addHandler(fh)


log = logging.getLogger("main")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _from_repo_root(path_str: str) -> str:
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    return str((REPO_ROOT / p).resolve())

# ── Terminal display helpers ───────────────────────────────────────────────────

BANNER = """\033[1;36m
╔══════════════════════════════════════════════════════════════╗
║        MULTI-DOMAIN SUPPORT TRIAGE AGENT  (Ollama)          ║
║        HackerRank · Claude · Visa                            ║
╚══════════════════════════════════════════════════════════════╝
\033[0m"""

DIVIDER = "\033[90m" + "─" * 66 + "\033[0m"
RESET = "\033[0m"
BOLD  = "\033[1m"

STATUS_COLORS  = {"replied": "\033[32m", "escalated": "\033[33m"}
TYPE_COLORS    = {
    "product_issue":   "\033[34m",
    "feature_request": "\033[35m",
    "bug":             "\033[31m",
    "invalid":         "\033[90m",
}


def _wrap(text: str, width: int = 62, indent: str = "    ") -> str:
    return textwrap.fill(text, width=width, subsequent_indent=indent)


def _print_ticket_header(idx: int, total: int, subject: str, company: str) -> None:
    print(f"\n{DIVIDER}")
    pct = int((idx / total) * 30)
    bar = "\033[32m" + "█" * pct + "\033[90m" + "░" * (30 - pct) + RESET
    print(f"  {BOLD}[{idx}/{total}]{RESET}  {bar}  {BOLD}\033[34m{company or 'Unknown'}\033[0m{RESET}")
    print(f"  Subject: {subject or '(no subject)'}")
    print(DIVIDER)


def _print_result(result) -> None:
    sc = STATUS_COLORS.get(result.status, "")
    tc = TYPE_COLORS.get(result.request_type, "")
    print(f"  {BOLD}Status      :{RESET} {sc}{BOLD}{result.status.upper()}{RESET}")
    print(f"  {BOLD}Product Area:{RESET} {result.product_area}")
    print(f"  {BOLD}Req. Type   :{RESET} {tc}{result.request_type}{RESET}")
    print(f"  {BOLD}Justification:{RESET}")
    print(f"    \033[3m{_wrap(result.justification)}\033[0m")
    print(f"  {BOLD}Response preview:{RESET}")
    preview = result.response[:220].replace("\n", " ")
    if len(result.response) > 220:
        preview += "…"
    print(f"    {preview}")


# ── Pre-flight helpers ─────────────────────────────────────────────────────────

def _check_ollama() -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def _check_data_files(chunks_path: str, index_path: str) -> bool:
    missing = [p for p in (chunks_path, index_path) if not os.path.exists(p)]
    if missing:
        for p in missing:
            log.error(f"Missing: {p}")
        log.error("Run corpus builder first:  python code/corpusbuilder.py")
        return False
    return True


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-domain support triage agent — Ollama backend"
    )
    parser.add_argument("--input",   default="support_tickets/support_tickets.csv")
    parser.add_argument("--output",  default="support_tickets/output.csv")
    parser.add_argument("--chunks",  default="data/chunks_all.json")
    parser.add_argument("--index",   default="data/tfidf_index.pkl")
    parser.add_argument("--max-rows", type=int, default=None, dest="max_rows",
                        help="Process only first N rows (for testing)")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="TF-IDF only (faster, no sentence-transformers)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip LLM calls — tests routing + retrieval only")
    parser.add_argument("--debug",   action="store_true",
                        help="Enable DEBUG-level logging")
    args = parser.parse_args()
    args.input = _from_repo_root(args.input)
    args.output = _from_repo_root(args.output)
    args.chunks = _from_repo_root(args.chunks)
    args.index = _from_repo_root(args.index)

    setup_logging(debug=args.debug)
    print(BANNER)

    # ── Pre-flight checks ──────────────────────────────────────────────────
    log.info("Pre-flight checks…")

    if not args.dry_run:
        if not _check_ollama():
            log.error(
                "Ollama not reachable at http://localhost:11434\n"
                "        ► In a new terminal run:  ollama serve\n"
                "        ► Then pull a model:       ollama pull phi3:mini"
            )
            sys.exit(1)
        log.info("  ✓ Ollama is running")

    if not _check_data_files(args.chunks, args.index):
        sys.exit(1)
    log.info(f"  ✓ Corpus index found")

    if not os.path.exists(args.input):
        log.error(f"Input CSV not found: {args.input}")
        sys.exit(1)
    log.info(f"  ✓ Input CSV: {args.input}")

    # ── Load agent ─────────────────────────────────────────────────────────
    log.info("Loading retriever index (may take ~30s first run for embeddings)…")
    t0 = time.time()
    from agent import SupportAgent
    agent = SupportAgent(
        chunks_path=args.chunks,
        index_path=args.index,
        use_embeddings=not args.no_embeddings,
    )
    log.info(f"  ✓ Agent ready in {time.time()-t0:.1f}s")

    # ── Read CSV ───────────────────────────────────────────────────────────
    with open(args.input, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if args.max_rows:
        rows = rows[: args.max_rows]
        log.info(f"  → Processing first {args.max_rows} rows (--max-rows)")

    total = len(rows)
    log.info(f"Starting — {total} ticket(s) to process\n")

    OUTPUT_FIELDS = [
        "issue", "subject", "company",
        "status", "product_area", "response", "justification", "request_type",
    ]
    os.makedirs(
        os.path.dirname(args.output) if os.path.dirname(args.output) else ".",
        exist_ok=True,
    )

    out_rows    = []
    n_replied   = 0
    n_escalated = 0
    n_errors    = 0
    times: list[float] = []

    # ── Process tickets ────────────────────────────────────────────────────
    for idx, row in enumerate(rows, start=1):
        issue   = row.get("issue",   row.get("Issue",   ""))
        subject = row.get("subject", row.get("Subject", ""))
        company = row.get("company", row.get("Company", ""))

        _print_ticket_header(idx, total, subject, company)
        log.info(f"Issue: {issue[:130]}{'…' if len(issue) > 130 else ''}")

        # ── Dry-run mode ───────────────────────────────────────────────
        if args.dry_run:
            from preprocessor import preprocess
            from router import route as do_route
            ticket = preprocess(issue, subject, company)
            rt     = do_route(ticket.company, ticket.full_text)
            chunks, conf = agent.retriever.retrieve(
                query=ticket.primary_query(), domain=rt.domain, top_k=3
            )
            log.info(
                f"  DRY-RUN  domain={rt.domain!r}  conf={conf:.3f}  "
                f"chunks={len(chunks)}  top='{chunks[0]['title'][:50] if chunks else 'N/A'}'"
            )
            out_rows.append({
                "issue": issue, "subject": subject, "company": company,
                "status": "escalated", "product_area": "dry_run",
                "response": "DRY RUN — no LLM call.",
                "justification": f"dry-run: domain={rt.domain}, conf={conf:.3f}",
                "request_type": "product_issue",
            })
            continue

        # ── Live run ───────────────────────────────────────────────────
        t_tick = time.time()
        try:
            result  = agent.handle(issue=issue, subject=subject, company=company)
            elapsed = time.time() - t_tick
            times.append(elapsed)

            _print_result(result)
            log.info(f"  ⏱  {elapsed:.1f}s")

            n_replied   += result.status == "replied"
            n_escalated += result.status == "escalated"

            out_rows.append({
                "issue":         issue,
                "subject":       subject,
                "company":       company,
                "status":        result.status,
                "product_area":  result.product_area,
                "response":      result.response,
                "justification": result.justification,
                "request_type":  result.request_type,
            })

        except KeyboardInterrupt:
            log.warning("Interrupted — saving partial results…")
            break

        except Exception as exc:
            elapsed = time.time() - t_tick
            log.error(f"  ✗ Ticket {idx} error: {exc}", exc_info=args.debug)
            n_errors += 1
            out_rows.append({
                "issue":         issue,
                "subject":       subject,
                "company":       company,
                "status":        "escalated",
                "product_area":  "error",
                "response":      "Processing error — requires human review.",
                "justification": f"Processing error: {str(exc)[:200]}",
                "request_type":  "product_issue",
            })

    # ── Write output ───────────────────────────────────────────────────────
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)

    # ── Summary ────────────────────────────────────────────────────────────
    avg = sum(times) / len(times) if times else 0.0
    print(f"\n{DIVIDER}")
    print(f"\n  {BOLD}✓ COMPLETE{RESET}  —  {len(out_rows)} tickets processed\n")
    print(f"  {'Replied':18s}: {BOLD}\033[32m{n_replied}\033[0m{RESET}")
    print(f"  {'Escalated':18s}: {BOLD}\033[33m{n_escalated}\033[0m{RESET}")
    if n_errors:
        print(f"  {'Errors':18s}: {BOLD}\033[31m{n_errors}\033[0m{RESET}")
    print(f"  {'Avg time/ticket':18s}: {avg:.1f}s")
    print(f"  {'Output':18s}: {args.output}")
    print(f"  {'Log':18s}: logs/agent_run.log")
    print(f"\n{DIVIDER}\n")


if __name__ == "__main__":
    main()
