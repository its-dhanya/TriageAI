# Support Triage Agent — Code

This directory contains the complete implementation of the multi-domain support triage agent.

---

## Architecture

```
support ticket (CSV row)
        │
        ▼
  ┌──────────────┐
  │   main.py    │  ← CLI entry point; reads CSV, writes output.csv
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │   agent.py   │  ← Core triage engine
  │              │     1. Detect domain (hackerrank / claude / visa)
  │              │     2. Pre-check: out-of-scope? high-risk keyword?
  │              │     3. Retrieve passages (retriver.py)
  │              │     4. Assess confidence → escalate or answer
  │              │     5. Call Claude API with grounded RAG prompt
  │              │     6. Parse structured output
  └──────┬───────┘
         │
         ▼
  ┌──────────────┐
  │  retriver.py │  ← Hybrid TF-IDF + embedding retriever
  │              │     Loads: data/chunks_all.json
  │              │            data/tfidf_index.pkl
  │              │            data/chunk_embeddings.npy
  └──────────────┘
```

**Corpus is built separately:**

```
corpusbuilder.py  →  scrapes 3 domains  →  data/
```

---

## Files

| File               | Purpose                                              |
|--------------------|------------------------------------------------------|
| `main.py`          | CLI entry point, batch-processes the ticket CSV      |
| `agent.py`         | Triage logic: domain detection, escalation, LLM call |
| `retriver.py`      | Hybrid TF-IDF + embedding retriever with confidence  |
| `corpusbuilder.py` | Scrapes HackerRank / Claude / Visa support sites     |
| `requirements.txt` | Python dependencies                                  |

---

## Setup

### 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r code/requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env           # if .env.example exists, else create .env
# Add your key:
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
```

### 3. Build the corpus (first time only)

```bash
python code/corpusbuilder.py
```

This scrapes ~300 HackerRank articles, ~200 Claude articles, and the Visa support page. Takes ~10–15 minutes. Outputs to `data/`.

---

## Running the agent

### Full run (all 57 tickets → output.csv)

```bash
source venv/bin/activate
python code/main.py
```

### Dry run (no API key, tests pipeline end-to-end)

```bash
python code/main.py --dry-run
```

### First N tickets only

```bash
python code/main.py --max-rows 5
```

### Custom input/output paths

```bash
python code/main.py \
  --input support_tickets/support_tickets.csv \
  --output support_tickets/output.csv
```

---

## Output format

`support_tickets/output.csv` has these columns:

| Column          | Values                                             |
|-----------------|----------------------------------------------------|
| `issue`         | Original ticket text (pass-through)                |
| `subject`       | Original subject (pass-through)                    |
| `company`       | Original company (pass-through)                    |
| `status`        | `replied` or `escalated`                           |
| `product_area`  | E.g. `account_management`, `billing`, `card_support` |
| `response`      | User-facing answer grounded in the corpus          |
| `justification` | One-sentence explanation of the decision           |
| `request_type`  | `product_issue`, `feature_request`, `bug`, `invalid` |

---

## Escalation logic

The agent escalates when **any** of the following are true:

1. **High-risk keyword** — fraud, stolen, hack, legal, emergency, unauthorized charge, etc.
2. **Low confidence** — retriever confidence < 0.35 (no relevant documentation found)
3. **LLM decision** — Claude judges the docs insufficient to answer safely
4. **Thin corpus warning** — domain has < 30 chunks (confidence is penalised by 30%)

---

## Environment variables

| Variable            | Required | Description             |
|---------------------|----------|-------------------------|
| `ANTHROPIC_API_KEY` | ✅ Yes   | Claude API key          |

---

## Dependencies

- `anthropic` — Claude API client
- `sentence-transformers` — semantic embeddings (all-MiniLM-L6-v2)
- `scikit-learn` — TF-IDF vectoriser
- `beautifulsoup4`, `requests` — corpus scraping
- `python-dotenv` — env var loading
- `numpy`, `tqdm`
