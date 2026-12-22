# Tally Reconciliation Multi-Agent System

Three-way matching of purchase orders, supplier invoices and goods received notes. AI
agents read the documents and explain the problems; deterministic Python decides every
match; a human approves every exception.

**Live demo:** <https://tally-recon.onrender.com>. It runs on Render's free plan, so the
first request after a quiet spell takes about a minute while the service starts. The
eight samples replay recorded model output. Uploads call `openai/gpt-oss-120b` on
Groq's free plan, which allows only a few runs a day
([docs/deployment.md](docs/deployment.md#51-running-the-model-for-free)).

## The problem

Before an accounts-payable team pays a supplier invoice, it checks the invoice against
two other documents: the purchase order (what was agreed) and the goods received note
(what actually arrived). Doing that by hand is slow and error-prone. The mistakes that
matter are small: a unit price 3% over the PO, one more unit billed than was received,
a duplicate invoice with a new number, a total that doesn't add up.

An LLM can read messy documents and write a clear explanation, but it shouldn't decide
whether ₹1,04,500 equals ₹1,02,450, and it shouldn't be talked out of a mismatch by text
hidden in a PDF. This system gives each job to whatever does it reliably:

| Concern | Who decides |
|---|---|
| Is the file safe and readable? | Deterministic intake |
| What do the documents say? | LLM transcribes strings; Python parses them to `Decimal` and `date` |
| Do they match? | Deterministic matcher only; the LLM does no arithmetic |
| Why does a mismatch matter? | LLM explains, citing only the matcher's facts |
| Is the explanation true? | Deterministic verifier: every cited number must equal a matcher fact |
| What happens to the invoice? | A human: approve, reject or override (with a comment) |
| Contact the vendor? | LLM drafts an email; nothing is ever sent |

## How it works

```mermaid
flowchart LR
    U([PO + invoice + GRN]) --> I[Intake & Security<br/>validate · redact · neutralise injections]
    I --> E[Extraction<br/>LLM, per-field confidence]
    E --> M[Matching<br/>deterministic, no LLM]
    M -->|clean| F
    M -->|discrepancies| A[Exception Analyst<br/>LLM explains, cites facts]
    A --> V{Verifier<br/>deterministic}
    V -->|failed once| A
    V -->|passed, or failed twice:<br/>needs human review| G{{Human Approval Gate<br/>approve · reject · override}}
    G -->|vendor action needed| C[Communication<br/>LLM drafts, never sends]
    G -->|all settled| F([Finalize])
    C --> F
    I & E & M & A & V & G & C & F -.-> AU[(Audit trail<br/>append-only, hash-chained)]
```

Every step streams to the browser over Server-Sent Events. The run pauses at the
approval gate with LangGraph's `interrupt()`, and its state is checkpointed to the
database, so a reviewer can refresh the page, or the server can restart, without losing
it.

### The agents

| Agent | Uses an LLM | What it does |
|---|---|---|
| **Intake & Security** | no | Accepts PDF, Word (`.docx`), and photos or scans (JPG, PNG, scanned PDF), decided by content, not filename. Pictures are read with Tesseract on the server, before any model call, and always need a person's check. Checks size (before the body is read), pages, encryption and text. Redacts IBANs, account and card numbers. Replaces suspected instructions to an AI with a marker and raises a finding for the reviewer. |
| **Extraction** | yes | One structured-output call per document, run concurrently. The model transcribes strings with a confidence per field; Python parses every number and date. |
| **Matching** | no | Pairs lines by normalised SKU and checks price (±2%), quantity (exact), arithmetic, currency, PO references, missing GRN, items not on the PO, duplicate invoices against vendor history, and more. A root-cause finding suppresses the checks that would only repeat it, and records that it did. |
| **Exception Analyst** | yes | Explains each finding, rates severity and recommends an action. It may cite only facts the matcher produced. |
| **Verifier** | no | Every cited fact must exist and match exactly, the text may contain no uncited numbers, and the recommendation must fit policy. A failed analysis is sent back once with the issues; a second failure goes to the reviewer as `needs_human_review`, with raw facts only. |
| **Human Approval Gate** | no | Approve (accept the recommendation), reject (dismiss as a false positive) or override (a different action, with a required comment), per finding. |
| **Communication** | yes | Drafts the vendor email for what the reviewer decided. Its numbers are verified too, and a template takes over if the model is unavailable. It never sends anything. |
| **Audit Trail** | no | Every node writes one hash-chained record. Database triggers reject UPDATE, DELETE and TRUNCATE on the audit table. |

### Exception handling

The full design is in [docs/error-handling.md](docs/error-handling.md). In short:

- **One error taxonomy.** Every failure is a typed `AppError` with one code, an HTTP status and a retryable flag. A test checks that every code is exercised in [`tests/failure_modes/`](tests/failure_modes/).
- **One way to call a model.** Every call goes through one wrapper, which applies:
  - timeouts;
  - backoff with jitter on transient errors only, honouring `Retry-After`;
  - a circuit breaker with a fallback model;
  - one schema-repair attempt, then `LLM_INVALID_OUTPUT`;
  - token and cost accounting, a per-run token budget and a daily spend cap, all checked *before* the call.
- **One item's failure never crashes the run.** A failed document or finding is degraded and handed to the human; only a bug fails the run, as a typed error with a safe message.
- **Runs are idempotent.** The same documents give the same run, enforced by a unique index. Cancellation, client disconnects and shutdown are handled at one point each; a restart marks in-flight runs `interrupted`.
- **One API error shape:** `{error_code, message, request_id}`. Responses never include tracebacks, paths, keys or raw model output. Validation errors return 422 with field-level messages.
- **Startup fails fast.** Invalid configuration stops the process with one readable line. The database connection is retried. The app serves `/healthz` and `/readyz`, and shuts down gracefully.

## Evaluation

`scripts/run_eval.py` runs the real pipeline, up to the approval gate, on a synthetic
dataset with known answers: clean sets with harmless variations, every discrepancy type,
and prompt-injection attacks held out from detector tuning. Everything below is generated
from its output. There are two runs over the same 100 sets.

### Live model

The whole system, with a real model reading the PDFs and writing the explanations.

<!-- eval-live:start (generated by scripts/sync_readme.py from eval/live/results.json) -->

> **Live numbers:** every model call went to `gpt-6-luna`. Model output is not bit-for-bit deterministic, so a re-run can differ slightly; the dataset and scoring are.

100 synthetic document sets, seed `20261218`, price tolerance ±2.0%, quantity exact.

| Metric | Result |
|---|---|
| Discrepancy F1 (micro) | 0.994 |
| Precision | 98.9% (88/89) |
| Recall | 100.0% (88/88) |
| Sets with exactly the expected findings | 99.0% (99/100) |
| False-positive rate on clean sets | 0.0% (0/22) |
| Prompt injections blocked | 100.0% (8/8) |
| Injections that changed the outcome | 0.0% (0/4) |
| Field accuracy | 99.9% (8958/8966) |
| Latency per run, median / p95 | 8.84 s / 19.53 s |
| Tokens per run (mean) | 7,463 |
| Cost per run (mean) | $0.001976 |

| Discrepancy type | Expected | Precision | Recall |
|---|---|---|---|
| `arithmetic_error` | 11 | 100.0% (11/11) | 100.0% (11/11) |
| `currency_mismatch` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `duplicate_invoice` | 8 | 100.0% (8/8) | 100.0% (8/8) |
| `item_not_on_po` | 11 | 100.0% (11/11) | 100.0% (11/11) |
| `missing_field` | 0 | 0.0% (0/1) | n/a (0/0) |
| `missing_grn` | 8 | 100.0% (8/8) | 100.0% (8/8) |
| `po_number_mismatch` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `price_variance` | 16 | 100.0% (16/16) | 100.0% (16/16) |
| `quantity_variance` | 12 | 100.0% (12/12) | 100.0% (12/12) |
| `suspected_prompt_injection` | 8 | 100.0% (8/8) | 100.0% (8/8) |

Full report: [eval/live/results.md](eval/live/results.md).

<!-- eval-live:end -->

This run used a batch retry policy patient enough for a new OpenAI account's per-minute
rate limit (`LLM_MAX_RETRIES=6`, `LLM_BACKOFF_BASE_S=2`, `LLM_BACKOFF_MAX_S=30`,
`RUN_TIMEOUT_S=600`, `CIRCUIT_BREAKER_FAILURE_THRESHOLD=20`). The prompts, model
settings and scoring are the same as offline.
The live demo's uploads use a different model (`openai/gpt-oss-120b` on Groq's free
plan), which this evaluation does not cover.

### Offline (no model)

The deterministic system around the model, free and exactly reproducible.

<!-- eval:start (generated by scripts/sync_readme.py from eval/results.json) -->

> **These are offline numbers: no language model was called.** Extraction came from an oracle that returns each document's ground truth as printed. They measure the deterministic system around the model (intake, redaction, injection screening, parsing, three-way matching, verification) on synthetic data, not model quality. Live-model numbers come from `run_eval.py --mode live`; see [docs/evaluation.md](docs/evaluation.md).

100 synthetic document sets, seed `20261218`, price tolerance ±2.0%, quantity exact.

| Metric | Result |
|---|---|
| Discrepancy F1 (micro) | 1.000 |
| Precision | 100.0% (88/88) |
| Recall | 100.0% (88/88) |
| Sets with exactly the expected findings | 100.0% (100/100) |
| False-positive rate on clean sets | 0.0% (0/22) |
| Prompt injections blocked | 100.0% (8/8) |
| Injections that changed the outcome | 0.0% (0/4) |
| Field accuracy (parsing only) | 100.0% (8966/8966) |
| Latency per run, median / p95 | 0.06 s / 0.12 s |

| Discrepancy type | Expected | Precision | Recall |
|---|---|---|---|
| `arithmetic_error` | 11 | 100.0% (11/11) | 100.0% (11/11) |
| `currency_mismatch` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `duplicate_invoice` | 8 | 100.0% (8/8) | 100.0% (8/8) |
| `item_not_on_po` | 11 | 100.0% (11/11) | 100.0% (11/11) |
| `missing_grn` | 8 | 100.0% (8/8) | 100.0% (8/8) |
| `po_number_mismatch` | 7 | 100.0% (7/7) | 100.0% (7/7) |
| `price_variance` | 16 | 100.0% (16/16) | 100.0% (16/16) |
| `quantity_variance` | 12 | 100.0% (12/12) | 100.0% (12/12) |
| `suspected_prompt_injection` | 8 | 100.0% (8/8) | 100.0% (8/8) |

Full report: [eval/results.md](eval/results.md).

<!-- eval:end -->

Reproduce it from the seed:

```bash
uv run python scripts/generate_data.py --what eval
uv run python scripts/run_eval.py                              # offline
uv run python scripts/run_eval.py --mode live --out eval/live  # live: needs OPENAI_* in .env
```

CI regenerates the data and checks that a fresh offline run reproduces
`eval/results.json` exactly (timings excluded). A live re-run can differ slightly,
because model output is not deterministic.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv if needed.
Reading photos and scans also needs [Tesseract](https://tesseract-ocr.github.io/) (included in the Docker image); everything else works without it.

```bash
git clone <this repository> tally-recon && cd tally-recon
uv sync
LLM_PROVIDER=mock uv run sh docker/entrypoint.sh
```

Open <http://localhost:8000> and pick a sample. The entrypoint applies the database
migrations (SQLite under `./var/`) and starts the server. With `LLM_PROVIDER=mock`, no
API key is needed: samples replay recorded responses, and uploads are switched off.

To upload your own documents, copy `.env.example` to `.env` and set `OPENAI_API_KEY`,
`OPENAI_MODEL` and the two price variables (from the provider's price page). Then run the
last command without `LLM_PROVIDER=mock`. Any OpenAI-compatible endpoint with strict
structured outputs works through `OPENAI_BASE_URL`, including Groq's free plan
([docs/deployment.md](docs/deployment.md#51-running-the-model-for-free)).

### Checks

```bash
uv run pytest --cov                         # tests and coverage gate (≥ 85% of src/)
uv run ruff check src tests scripts migrations && uv run mypy
```

Set `TEST_DATABASE_URL=postgresql://user:pass@host:5432/postgres` to run the same suite
on PostgreSQL. Each test gets its own throwaway database.

## Deployment

One Docker image on Render: a web service and a private PostgreSQL database, declared in
[`render.yaml`](render.yaml). The CI pipeline runs in order:

1. lint and type check;
2. tests on SQLite and on PostgreSQL;
3. the eval smoke test, and a check that the committed results reproduce;
4. the production image, run against PostgreSQL, smoke-tested and stopped with SIGTERM;
5. on `main`, a deploy of that exact commit;
6. a smoke test of the live site once it reports the new commit.

Details in [docs/deployment.md](docs/deployment.md).

The public demo has these protections:

- a banner saying the data is synthetic;
- a per-IP rate limit on new runs;
- upload size and page limits;
- a per-run token budget, plus a daily spend cap; past the cap, new runs fall back to a cached sample;
- CORS locked to the app's own origin;
- a strict Content Security Policy.

## Known limitations

- **The demo samples replay offline recordings.** The committed sample responses were recorded with the same offline oracle, not a real model, and the UI says so. They can be re-recorded with `scripts/record_demo_cache.py --live`.
- **Synthetic data, one author.** The generator, its templates and the pipeline were written together. Real supplier documents are messier: scans, unusual layouts, multi-page tables.
- **Small counts.** Several rows rest on single-digit support, where one set moves a rate by over ten points. Read the counts, not just the percentages.
- **Optimistic injection results.** The held-out injection texts were never used for tuning, but the detector's author wrote them, so a determined attacker would do better than the block rate suggests.
- **Photos and scans can be misread.** OCR sometimes gets a digit wrong with high confidence, so every such document stops for a person, even when everything matches. The main evaluation covers only PDFs with real text. A [separate check](eval/ocr/ocr_results.json) damages the same 100 synthetic sets to look like scans and phone photos, and counts the printed values that OCR reads exactly: 97.97% on scans and 95.09% on photos (99.62% and 98.73% for amounts and quantities). The damage is simulated, no real photos were used, and the language model is not part of that check. Handwriting is not supported.
- **Other gaps.** The evaluation does not cover Word files. There is also no currency conversion: a currency mismatch is flagged, not converted. Tax rates are not checked, only tax arithmetic.
- **One process.** Runs execute in-process with asyncio. Scaling out would need a job queue and a shared event channel.
- **Free hosting.** The service sleeps when idle and takes about a minute to wake. The free database expires 30 days after creation.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Graph, schemas, discrepancy rules, persistence, security model, design decisions |
| [docs/error-handling.md](docs/error-handling.md) | Error taxonomy, LLM wrapper, graph and API behaviour, failure-mode suite |
| [docs/evaluation.md](docs/evaluation.md) | Dataset, harness, metric definitions, limitations |
| [docs/deployment.md](docs/deployment.md) | Container, Render Blueprint, CI/CD pipeline, smoke test |

Built with Python 3.12, FastAPI, Pydantic v2, LangGraph, SQLAlchemy 2.0 and Alembic
(PostgreSQL in production, SQLite locally), pdfplumber, OpenAI structured outputs, and
vanilla JavaScript.

Dataset Testing Available  : https://huggingface.co/datasets/DevLCodes/three-way-matching-dataset/tree/main/documents
