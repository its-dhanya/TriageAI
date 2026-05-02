# HackerRank Orchestrate - Multi-Domain Support Triage Agent

This repository contains a production-style submission for the **HackerRank Orchestrate (May 2026)** challenge.

The project implements a terminal-first, retrieval-grounded support agent that triages tickets across:
- **HackerRank**
- **Claude (Anthropic)**
- **Visa**

The agent reads support tickets from CSV, routes each request to the right domain, retrieves grounded documentation chunks, decides whether to escalate, and writes structured predictions to `support_tickets/output.csv`.

## What This Project Does

For each ticket in `support_tickets/support_tickets.csv`, the pipeline predicts:
- `status` (`replied` or `escalated`)
- `product_area`
- `response` (grounded, user-facing answer)
- `justification` (why this decision was made)
- `request_type` (`product_issue`, `feature_request`, `bug`, `invalid`)

The implementation prioritizes **safe escalation over confident hallucination** when confidence is low or the ticket is high-risk.

## Pipeline Architecture

The core orchestrator is `code/agent.py`, which wires a 7-stage flow:

1. `preprocessor.py` - normalizes issue text and extracts ticket signals
2. `router.py` - maps ticket to domain (`hackerrank`, `claude`, `visa`)
3. `retriver.py` - hybrid retrieval (TF-IDF + optional embeddings)
4. `escalation.py` - risk and confidence-based escalation policy
5. `classifier.py` - predicts `product_area` and `request_type`
6. `generator.py` - invokes Ollama for grounded response generation (gated)
7. `output.py` - parses/formats final structured output

Entry-point CLI: `code/main.py`

## Repository Layout

```text
.
├── README.md
├── AGENTS.md
├── problem_statement.md
├── evalutation_criteria.md
├── code/
│   ├── main.py
│   ├── agent.py
│   ├── retriver.py
│   ├── classifier.py
│   ├── escalation.py
│   ├── generator.py
│   ├── preprocessor.py
│   ├── output.py
│   ├── corpusbuilder.py
│   └── requirements.txt
├── data/
│   ├── hackerrank/
│   ├── claude/
│   └── visa/
└── support_tickets/
    ├── sample_support_tickets.csv
    ├── support_tickets.csv
    └── output.csv
```

## Tech Stack

- Python 3
- Ollama (local LLM runtime)
- `scikit-learn` TF-IDF retrieval
- `sentence-transformers` dense retrieval (optional, enabled by default)
- Local corpus files under `data/` (no live web retrieval in inference path)

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r code/requirements.txt
```

3. Install and start Ollama:

```bash
ollama serve
ollama pull llama3
```

## Run The Agent

Run from repository root:

```bash
python code/main.py
```

Useful CLI flags:

```bash
python code/main.py --max-rows 5
python code/main.py --dry-run
python code/main.py --no-embeddings
python code/main.py --debug
```

Input defaults:
- `--input support_tickets/support_tickets.csv`
- `--chunks data/chunks_all.json`
- `--index data/tfidf_index.pkl`

Output default:
- `--output support_tickets/output.csv`

## Key Safety and Quality Controls

- **Confidence gating**: LLM generation is skipped when retrieval confidence is below threshold.
- **Escalation-first policy**: risky, unsupported, or weakly grounded tickets are escalated.
- **Classifier priority**: final `product_area` and `request_type` come from classifier outputs, not LLM overrides.
- **Grounded fallback responses**: low-confidence replies avoid fabricated details.
- **Deterministic file I/O pipeline**: CSV in, CSV out, explicit defaults and logging.

## Logs and Debugging

- Runtime logs: `logs/agent_run.log`
- Corpus builder logs: `logs/corpus_builder.log`
- Debug mode: `python code/main.py --debug`

If you hit startup failures, check:
- Ollama server is reachable at `http://localhost:11434`
- `data/chunks_all.json` and `data/tfidf_index.pkl` exist
- Python dependencies installed in the active environment

## Challenge References

- Problem statement: `problem_statement.md`
- Scoring rubric: `evalutation_criteria.md`
- Main challenge flow and requirements: `AGENTS.md`

## Submission Checklist

Submit the following to the HackerRank platform:
1. Zipped `code/` directory
2. Generated `support_tickets/output.csv`
3. Conversation transcript log at:
   - macOS/Linux: `$HOME/hackerrank_orchestrate/log.txt`
   - Windows: `%USERPROFILE%\hackerrank_orchestrate\log.txt`