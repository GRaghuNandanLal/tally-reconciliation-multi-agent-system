# Architecture

Status: **complete.** Every module listed in §8 exists and is tested.

## 1. What the system does

A user uploads (or picks a sample of) a **Purchase Order**, a **Supplier Invoice** and a
**Goods Received Note**. The system extracts typed data from each, runs a deterministic
3-way match, explains each discrepancy in plain English, has every explanation
fact-checked, and stops for a human to approve, reject or override each flagged
exception. It then drafts (never sends) a vendor follow-up email. Every step streams to
the browser and is written to an append-only audit trail.

### Division of authority

| Concern | Who decides | Why |
|---|---|---|
| Is the file safe and readable? | Deterministic code (intake) | Security must not depend on a model |
| What do the documents say? | LLM transcribes strings → Python parses to `Decimal`/`date` | Model reads; code converts. No LLM arithmetic |
| Do they match? | Deterministic matcher only | Rule 3: the LLM never decides a match |
| Why does a mismatch matter? | LLM explains, cites facts | Language is where the LLM adds value |
| Is the explanation true? | Deterministic verifier | Every cited number must equal a matcher fact |
| What happens to the invoice? | Human | The approval gate is mandatory |
| Contact the vendor? | LLM drafts; human sends outside the app | Rule 2: no external actions |

## 2. Agent graph (LangGraph)

```mermaid
flowchart TD
    S([Upload or sample set]) --> I

    I["<b>1 Intake & Security</b><br/>type · size · pages · text<br/>redact bank/card numbers<br/>neutralise injected instructions"]
    I --> E

    E["<b>2 Extraction</b> (LLM)<br/>one call per document, run concurrently<br/>wire schema → deterministic normalisation"]
    E --> M

    M["<b>3 Matching</b> (no LLM)<br/>pair lines · apply tolerances<br/>emit Discrepancy + Facts<br/>(a failed document becomes processing_failed)"]
    M -->|clean| F
    M -->|discrepancies| A

    A["<b>4 Exception Analyst</b> (LLM)<br/>explain · severity · recommended action<br/>may cite only matcher facts"]
    A --> V

    V["<b>5 Verifier</b> (no LLM)<br/>cited keys exist · values equal<br/>no uncited numbers · policy respected"]
    V -->|some failed, attempt 1| A
    V -->|all passed, or attempt 2 done| P

    P["<b>Prepare review</b><br/>verified analysis, or facts only<br/>status: awaiting_approval"]
    P --> G

    G{{"<b>6 Human Approval Gate</b><br/>LangGraph interrupt()<br/>approve · reject · override+comment"}}
    G -->|vendor-actionable item held / rejected / credit note| C
    G -->|all approved or dismissed| F

    C["<b>7 Communication</b> (LLM)<br/>draft vendor email · numbers verified<br/>template fallback if LLM unavailable"]
    C --> F

    F["<b>Finalize</b><br/>status · summary"] --> Z([Done])

    AU[("<b>8 Audit trail</b><br/>append-only · hash-chained<br/>written by every node wrapper")]
    I -.-> AU
    E -.-> AU
    M -.-> AU
    A -.-> AU
    V -.-> AU
    G -.-> AU
    C -.-> AU
    F -.-> AU
```

Notes on the graph:

* **Audit is cross-cutting, not a node.** Every node body is wrapped by one function
  (`graph/build.py::_wrap`) that (a) emits `node_started`/`node_completed`/`node_degraded`
  events, (b) appends one `AuditRecord`, (c) appends the node's non-fatal `NodeError`s to
  state. No node can forget to audit. Node bodies (`graph/nodes.py`) contain no LangGraph
  code except the gate's `interrupt()`.
* **Two failure levels.** A failure scoped to one document or one discrepancy is returned
  by the agent as a typed value and recorded as a `NodeError`; the run continues and the
  item is degraded (e.g. `needs_human_review`). An exception that escapes a node body is a
  run-level failure: the wrapper turns it into a typed error (`INTERNAL_ERROR` for anything
  that is not an `AppError`, with no exception text in the message), marks the run
  `failed`, emits `run_failed`, audits it, and every edge routes a failed run to the end.
  LangGraph's own control flow (`GraphBubbleUp`, i.e. `interrupt`) and `CancelledError`
  are never caught.
* **Fan-out is inside nodes, not graph branches.** Extraction runs the 3 documents with
  `asyncio.gather(return_exceptions=False)` around per-document `try/except AppError`
  wrappers; the Analyst runs discrepancies with a bounded semaphore. This keeps the graph
  readable and makes per-item failure isolation one code path.
* **The revision loop runs at most once.** Only discrepancies that failed verification on
  attempt 1 are re-analysed, with the verifier's issues fed back. Failing attempt 2 makes
  the item `needs_human_review` (raw facts + the matcher's deterministic summary only).
* **The gate is always reached when there are discrepancies**, even if every LLM call
  failed: the reviewer then sees raw facts for every item. An LLM outage is not retried by
  the revision loop (the LLM wrapper already retried it); only failed *verifications* are.
* **The gate node re-runs from the top on resume** (LangGraph semantics). So the gate does
  nothing before `interrupt()`; the review items are built in the separate
  `prepare_review` node, which runs once.
* **Raw upload bytes are never checkpointed.** They reach the intake node through
  LangGraph's runtime *context* (`RunContext`), which is not persisted; state holds only
  the redacted, neutralised text. A test scans the database files for PDF bytes.
* **Checkpoints deserialize against an allowlist** of this project's schema types
  (`graph/checkpoint.py`), so a tampered checkpoint cannot instantiate arbitrary classes.
* **A status is published only after the state it describes is checkpointed.** Nodes
  put `awaiting_approval` / `completed` into graph state only; `RunService` writes the
  stored status and the `awaiting_approval` / `run_completed` event once `ainvoke` has
  returned. Clients act on these at once (the UI re-reads the run, a reviewer may send a
  decision), and they read the checkpoint, so it must already hold the review items or
  the summary. `tests/graph/test_publication_order.py` reads the state at the instant
  each is written. These events are also the last of their phase, so a client that stops
  reading at one misses nothing.

## 3. Data flow and schemas

```mermaid
flowchart LR
    PDF[PDF, .docx or image bytes] -->|pdfplumber / docx reader / Tesseract OCR| T[raw text]
    T -->|redact + neutralise| ID[IntakeDocument<br/>sanitized_text]
    ID -->|LLM structured output| W[LLMInvoice / LLMPurchaseOrder / LLMGoodsReceipt<br/>strings + confidence]
    W -->|normalize: Decimal, date, ISO currency| N[Invoice / PurchaseOrder / GoodsReceipt]
    N --> MR[MatchResult<br/>LineMatch + Discrepancy + Fact]
    MR -->|LLM| EA[ExceptionAnalysis]
    EA -->|verify vs Facts| RI[ReviewItem]
    RI -->|human| AD[ApprovalDecision]
    AD -->|LLM| ED[EmailDraft]
```

| Module | Purpose | Key models |
|---|---|---|
| `schemas/common.py` | Shared types | `Money`, `Quantity` (Decimal), `CurrencyCode`, `DocumentType`, `Confidence`, `Severity`, `RecommendedAction` |
| `schemas/llm.py` | What the LLM must return | `LLMField{value: str\|None, confidence}`, `LLMInvoice`, `LLMPurchaseOrder`, `LLMGoodsReceipt`, `LLMExceptionAnalysis`, `LLMEmailDraft` |
| `schemas/documents.py` | Intake + normalized docs | `IntakeDocument`, `Redaction`, `InjectionFinding`, `LineItem`, `PurchaseOrder`, `Invoice`, `GoodsReceipt`, `ExtractionOutcome` (document **xor** error) |
| `schemas/matching.py` | Deterministic match | `MatchTolerances`, `DiscrepancyType`, `DISCREPANCY_POLICY`, `InvoiceFingerprint`, `Fact`, `Discrepancy`, `LineMatch`, `MatchResult` |
| `schemas/review.py` | Analysis → human | `ExceptionAnalysis`, `VerificationResult`, `ReviewItem`, `DecisionInput`, `ApprovalDecision`, `FinalOutcome` |
| `schemas/run.py` | Run-level | `RunState` (graph state), `NodeError`, `LLMUsage`, `EmailDraft`, `AuditRecord`, `RunEvent` |
| `schemas/api.py` | HTTP | `ErrorResponse`, `RunCreated`, `SampleSet` |

Key schema decisions:

1. **The LLM transcribes numbers as strings.** `"1,25,000.00"` (Indian grouping),
   `"1.250,00"` and `"₹ 1,250"` are parsed by one tested Python function. A bad parse becomes
   `None` + `NormalizationIssue(reason="unparseable_number")`, which the matcher surfaces as
   `MISSING_FIELD`, instead of a confidently wrong number.
2. **Wire schemas are strict-mode compatible.** Every field required, nullable via
   `X | None`, `additionalProperties: false`. Length caps are `AfterValidator`s so they're
   enforced on the response without constraining the schema sent to the provider.
3. **Discrepancy IDs are deterministic** (`d_` + 16 hex of a hash of type + line ref) and are
   never produced by the LLM. The analyst's output is bound to an ID by code.
4. **Facts are the citation contract.** Each discrepancy carries `Fact(key, value, kind)`
   values rendered canonically. The analyst must cite `(key, value)` pairs, and every number
   in its prose must equal some fact numerically. See `docs/error-handling.md` §6.
5. **Policy guard-rails are data** (`DISCREPANCY_POLICY`): a severity floor and allowed
   actions per discrepancy type, e.g. a duplicate invoice is at least `high` and can't be
   recommended for `approve`.
6. **No "sent" state exists.** `EmailDraft.status` is `Literal["draft"]`.

### Discrepancy types

| Type | Rule (deterministic) | Default tolerance |
|---|---|---|
| `price_variance` | `abs(inv_price − po_price) / po_price × 100 > price_pct` | 2.00 % (inclusive boundary passes) |
| `quantity_variance` | billed qty − received qty > `quantity_abs` (also billed > ordered) | 0 (exact) |
| `missing_grn` | invoice present, GRN missing or no GRN line for an invoiced SKU | – |
| `item_not_on_po` | invoice line SKU not on the PO | – |
| `duplicate_invoice` | same vendor + invoice no. in history, **or** same vendor + total + date within window | 30 days |
| `currency_mismatch` | currencies differ across documents (no FX conversion, by design) | – |
| `arithmetic_error` | q2(qty × price) ≠ printed line total; Σ q2(qty × price) ≠ subtotal; subtotal + tax ≠ total (tax *rate* is not checked) | ±0.01 |
| `po_number_mismatch` | invoice/GRN PO reference ≠ PO number (line checks still run) | exact after normalisation |
| `missing_field` | a field required for a check is missing/unparseable | – |
| `invalid_quantity` | quantity ≤ 0 | – |
| `duplicate_line_item` | same SKU appears twice on one document | – |
| `suspected_prompt_injection` | intake detector fired, or the extraction model set `contains_instructions_to_ai` | – |
| `read_from_image` | the document was a photo or scan; a person must confirm its values, and it cannot be dismissed | – |
| `processing_failed` | a document or line could not be processed | – |

**Cascade suppression:** a root-cause finding suppresses checks whose result would only be its
consequence. Each skipped check is recorded in `MatchResult.suppressions` so it is visible,
not silent:

* `currency_mismatch` → no `price_variance` (no FX conversion).
* missing / invalid quantity or price on an invoice line → no price, quantity or line
  arithmetic checks for that item.
* no GRN provided → one header `missing_grn`, no received-quantity checks.
* a document that failed intake/extraction → `processing_failed`, status `incomplete`, and
  no findings that need it (a failed GRN is *not* reported as `missing_grn`).

A `po_number_mismatch` deliberately does **not** suppress line checks: it is usually a typo,
and suppressing would let it hide a real overcharge.

Lines are paired by normalized SKU (`sku_key`), falling back to a normalized description
when a line has no SKU; the PO's spelling is the canonical label. Every finding's id is
`d_` + 16 hex of sha256(type | scope), so reruns on the same input produce the same ids.
Implementation: `src/tally_recon/agents/matching.py` (pure function `match_documents`).

## 4. Persistence

One database (SQLite locally, PostgreSQL in production) holds the application tables
(Alembic, `migrations/versions/0001_initial.py`) and the LangGraph checkpoint tables
(created by the checkpointer's own `setup()`). All access goes through one class,
`persistence/store.py::Store`, which returns domain objects and translates driver errors
into `DB_UNAVAILABLE` / `PERSISTENCE_FAILED` (no SQL or DSN reaches a caller).

| Table | Purpose | Notes |
|---|---|---|
| `runs` | Run header, status, idempotency key, summary | Partial unique index on `idempotency_key` where status not in (failed, cancelled, interrupted) |
| `documents` | Per-document metadata (hash, size, pages, status, error code, counts) | **Raw PDFs and document text are not stored here** |
| `run_events` | Timeline events, `(run_id, seq)` PK | Lets a refreshed page replay from `Last-Event-ID` |
| `audit_records` | Append-only, hash-chained audit | Triggers reject `UPDATE` and `DELETE` (SQLite and PostgreSQL) and `TRUNCATE` (PostgreSQL); `Store` has no update/delete method |
| `approval_decisions` | One row per (run, discrepancy); editable until the run is finalized | Every save is also audited |
| `invoice_fingerprints` | Invoices seen by completed runs | The history the matcher uses for duplicate detection |
| `llm_calls` | Model, tokens, cost, latency, outcome code | Source of truth for the daily spend cap |

Amounts are stored as exact decimal strings and timestamps as timezone-aware UTC on both
backends (`DecimalString`, `UtcDateTime` column types). Alembic owns the schema; a test
checks the models and the migration agree (`alembic check`) and that the triggers fire.

### 4.1 Audit trail

Every node completion or failure, every reviewer decision and run creation appends one
`AuditRecord`: actor (`agent:<node>`, `user:<reviewer>`, `system:<component>`), action,
`input_hash` (sha256 of the canonical JSON of the node's input state, never the input
itself), a short output summary, decision, error code, model and token usage.

`record_hash` = sha256 of the record's canonical JSON (every field except itself), and
that JSON includes `prev_hash`, the previous record's hash. `audit.verify_chain()` returns
the first broken `seq`; editing, deleting or reordering any record is detected even if the
attacker recomputes that record's hash. Sequence numbers are allocated under a per-run
lock and guarded by a `(run_id, seq)` unique constraint.

**Idempotency:** `idempotency_key = sha256(PIPELINE_VERSION | sorted("<doc_type>:<sha256>"))`.
Re-submitting identical documents returns the existing active run (`reused = true`); a
concurrent identical submit that loses the unique-index race returns the winner. A run
that failed, was cancelled or was interrupted frees its key. Bumping `PIPELINE_VERSION`
(prompt/rule changes) produces new runs.

## 5. Runtime model

* **One assembly for every entry point.** `runtime.open_runtime(settings)` connects to the
  database (with retries), refuses to start unless the schema is at the Alembic head,
  then builds the store, sample library, model stack, checkpointer, graph and
  `RunService`. The web app's lifespan and `scripts/record_demo_cache.py` both use it, so
  the recorder runs exactly the pipeline the app serves.
* **Runs execute in background asyncio tasks**, held in a registry keyed by `run_id`. The
  HTTP request that starts a run returns `202` immediately.
* **SSE streams only read** persisted events, after `Last-Event-ID` (or `?after=`). An
  in-process notifier (`notify.py`) wakes streams when an event commits; they re-read the
  database at least every 5 s anyway, so a missed wake-up only delays an event. A stream
  ends after a final event (`run_completed`, `run_failed`, `run_cancelled`), when the run
  is finished and quiet, or after `SSE_MAX_DURATION_S` (the browser reconnects and
  resumes). A client disconnecting closes its generator and nothing else: the run
  continues. Keep-alive comments every 15 s.
* **Approval** is a LangGraph `interrupt()` in the gate node. Decisions are saved one at a
  time (`PUT /api/runs/{id}/decisions/{discrepancy_id}`) so a refresh loses nothing; `POST
  /api/runs/{id}/finalize` resumes the graph with `Command(resume=decisions)` once every item
  has a decision.
* **Restart semantics:** a run *awaiting approval* is fully checkpointed and survives a
  page refresh or a server restart (tested by reopening the database with a new engine and
  checkpointer). A run that was mid-processing cannot be resumed, because its raw uploads
  lived only in memory: on startup `RunService.recover_after_restart()` marks it
  `interrupted` with a clear message, and resubmitting the same documents starts a new run.
* **Graceful shutdown:** on SIGTERM the lifespan calls `RunService.shutdown()`, which
  cancels in-flight run tasks and gives them `SHUTDOWN_GRACE_S` to record `interrupted`
  (audit record, status, event). Runs awaiting approval have no task and are untouched.
  Then the tracer is flushed and the engine disposed.
* **Refresh-safe UI:** the page keeps the run id in the URL (`/?run=<id>`); on load it
  re-reads `GET /api/runs/{id}`, then replays the timeline from the start over SSE.

### HTTP surface

| Method & path | Purpose |
|---|---|
| `GET /` | Single-page UI (also sets the anonymous reviewer cookie) |
| `GET /healthz` | Liveness: process is up (no dependencies checked); `HEAD` allowed |
| `GET /readyz` | Readiness: `SELECT 1` within 2 s and schema at head, else `503` with check names |
| `GET /api/config` | Demo mode, whether a live model is configured, upload limits |
| `GET /api/samples` | Curated demo sets, with the model their cached responses came from |
| `POST /api/runs` | Multipart `invoice` (required), `purchase_order`, `goods_receipt` → `202 RunCreated` |
| `POST /api/runs/samples/{sample_id}` | Start a sample run (model responses replayed) → `202` |
| `GET /api/runs/{id}` | The run's view (documents, extractions, match, review, email, usage) |
| `GET /api/runs/{id}/events` | SSE timeline: `id` = event seq, `event` = type; resumable |
| `PUT /api/runs/{id}/decisions/{discrepancy_id}` | Save or replace one decision (body: `choice`, `override_action`, `comment`) |
| `POST /api/runs/{id}/finalize` | Validate that every item is decided, then resume the graph → `202` |
| `POST /api/runs/{id}/cancel` | Cancel a processing run or abandon one awaiting approval |
| `GET /api/runs/{id}/audit` | Audit records and whether the hash chain verifies |
| `GET /api/openapi.json` | OpenAPI schema (the CDN-hosted docs UI is off: the CSP blocks it) |

Views leave out sanitized document text and internal ids. Uploads are deduplicated by
content hash (`reused: true` returns the existing run); sample runs never are.

**Reviewer identity.** There are no accounts in the demo. Each browser gets an anonymous
id (`tr_reviewer=anon-<10 hex>`, `HttpOnly`, `SameSite=Strict`, `Secure` over https);
decisions and cancellations are audited as `user:anon-…`. Anyone holding a run link (an
unguessable UUID) can act on that run: acceptable for a synthetic-data demo, not for real
use (see Known limitations in the README).

**The UI** (`web/`) is plain HTML, CSS and one ES module, no build step. The CSP allows
scripts and styles from the app's own origin only (no inline code; a test checks the
page), and every server value is inserted with `textContent`, never parsed as markup (a
test bans the HTML-parsing sinks), because document text and model output are
untrusted.

*Recent runs* are kept in the browser's `localStorage` (the last 15 run ids, with title,
status and summary), not on the server. Run ids are the only thing standing between one
visitor and another's run, so a server-side list would hand everyone everyone's links.
On page load each entry is refreshed from `GET /api/runs/{id}`, and runs the server no
longer has (404) are dropped. The cost: history does not follow a person across
browsers.

Fonts are named, not shipped: `font-src 'self'` allows no font CDN, so the page asks for
JetBrains Mono / IBM Plex Mono and Inter Tight when the visitor has them installed and
otherwise falls back to the system's own grotesk and monospace faces.

## 6. Security model

Uploaded documents are untrusted input (rule 6). Defence in depth:

1. **Intake validation**: type decided by content (PDF, JPEG or PNG header, or a zip whose
   main part is a Word document), size checked from `Content-Length` *and* while
   streaming, page count, encrypted files, text presence, text length. Word files are
   unpacked in memory under a hard cap; macros, DTDs and external links are never used.
   Hidden Word text is screened and reported but never sent to the model. Pictures have
   their pixel count checked before unpacking and are read by Tesseract on our own server,
   so redaction and injection screening still happen before any LLM call
   ([error-handling.md §5.3](error-handling.md)).
2. **Redaction before any LLM call** (`security/redaction.py`): checksum-valid IBANs,
   labelled bank account numbers (`A/c No`, `Account Number`, `Konto` …; the label is kept),
   and 13–19 digit card numbers (network prefix 2–6 and Luhn-valid, found even inside longer
   digit runs) → `[REDACTED:<kind>]`. Counts are recorded, values never are.
3. **Injection detector** (`security/injection.py`): 15 regex rules in technique families
   (instruction override, addressing the AI, role/delimiter spoofing, persona switching,
   outcome manipulation, output steering, data override), each with an id. A matching line
   *and the rest of its wrapped sentence* become `[REMOVED: suspected instruction to AI]`;
   the rule ids become a `suspected_prompt_injection` finding for the reviewer. Tuned only
   on the dev pool, hand-written variants and clean documents (zero hits on all 6,944 lines
   of the generated clean documents). Caveat: the same author wrote the held-out eval pool,
   so its block rate is optimistic.
4. **Prompt hygiene** (`llm/prompts.py`): document text is fenced as
   `<document-NONCE> … </document-NONCE>`, where NONCE is derived from the document's own
   hash (a document cannot contain its own hash, and identical inputs give identical
   prompts). Fence-like text inside the document is neutralised; the system prompt says the
   block is untrusted data and that numbers must be transcribed verbatim.
5. **Structured outputs**: the model can only return the wire schema.
6. **No authority to abuse**: even a successful injection can only change *transcribed
   strings*; it cannot mark anything matched (deterministic), cannot pass verification with
   numbers that aren't matcher facts, and cannot approve anything (human only).
7. **Secondary signal**: the extraction schema asks the model whether the document
   contains instructions to an AI (`contains_instructions_to_ai`).

Plus: CORS locked to `PUBLIC_BASE_URL`, per-IP rate limit on run creation (the client IP
comes from `X-Forwarded-For` only when the peer is in `TRUSTED_PROXY_IPS`), request bodies
limited before they are read, security headers on every response (strict CSP with no
inline code, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer`, COOP,
HSTS over https, `Cache-Control: no-store` on the API), and no secrets in logs (structlog
processor redacts by key name and by the same bank/card patterns).

## 7. Demo protections

* Banner: synthetic data only, and vendor emails are drafts that are never sent.
* **Samples replay recorded model responses ("cassettes", `llm/replay.py`).** Only the
  model calls are replayed: intake, redaction, matching, verification, the approval gate
  and the audit trail run for real on every click, so the timeline is genuine. A response
  is keyed by a hash of exactly what would be sent (schema, system prompt, user prompt) and
  is validated against the schema before use. The cache is consulted only inside a sample
  run, and only that sample's own cassette: an upload never replays, even if it is
  byte-for-byte a sample's files. Replies are paced (`REPLAY_PACING_S`) so the live
  timeline is watchable. Cassettes live in `data/demo_cache/`, are written by
  `scripts/record_demo_cache.py` (byte-for-byte reproducible) and a test replays every
  one end to end, failing on any miss, so a prompt change cannot silently break the demo.
* **Disclosure:** the committed cassettes were recorded with the offline oracle
  (`scripts/datagen/offline.py`: it echoes the ground truth and writes explanations from
  the matcher's facts, recommending *hold* when holding is allowed), not a real model. The
  samples endpoint reports `responses_recorded_with`, and the UI says so on the sample
  cards. Re-record with `--live` once an API key is available.
* The recorder approves every item, so the email for "approve all" is recorded. Other
  choices produce a request the cassette does not have: it goes to the live model, or,
  without one, the communication agent's template draft.
* `LLM_PROVIDER=mock` runs with no model at all: samples still work from the cache, and
  uploads degrade cleanly (every extraction `LLM_UNAVAILABLE`, every item to the human).
* When today's spend has reached `DAILY_SPEND_CAP_USD`, `POST /api/runs` returns `202`
  with the cached `08_multiple_issues` sample run and a notice, instead of an error.
* Per-IP rate limit on run creation; upload size and page limits; CORS locked to the
  app's own origin.

## 8. Repository layout

```
.
├── src/tally_recon/
│   ├── config.py            ✅ env settings, validated at startup
│   ├── errors.py            ✅ error taxonomy (one class per ErrorCode)
│   ├── schemas/             ✅ all Pydantic models (see §3)
│   ├── normalization.py     ✅ identity keys + amount/date/currency parsers
│   ├── pipeline.py          ✅ intake → extraction → matching (graph-free core)
│   ├── logging.py           ✅ structlog JSON + secret scrubbing processor
│   ├── documents/           ✅ reader.py picks pdf.py (pdfplumber), docx.py (stdlib) or images.py + ocr.py (Pillow, Tesseract)
│   ├── security/            ✅ redaction.py, injection.py
│   ├── llm/                 ✅ base.py (StructuredLLM protocol), prompts.py, scripted.py,
│   │                           provider.py (OpenAI adapter), client.py (ResilientLLM),
│   │                           breaker.py, budget.py (run budget, spend ledger, prices)
│   ├── agents/              ✅ intake, extraction, normalize, matching, analyst,
│   │                           verifier, approval, communication
│   ├── audit.py             ✅ canonical JSON, record hashing, chain verification
│   ├── graph/               ✅ nodes.py (bodies), build.py (wrapper + edges), checkpoint.py
│   ├── persistence/         ✅ db.py (engine, retries, error mapping), models.py, store.py
│   ├── service.py           ✅ RunService: submit, execute, decisions, finalize, recovery,
│   │                           shutdown
│   ├── runtime.py           ✅ open_runtime(): the one assembly of the running system
│   ├── samples.py           ✅ curated sample library (files + invoice history)
│   ├── notify.py            ✅ wakes event streams when an event commits
│   ├── llm/replay.py        ✅ cassette replay for sample runs, and the recorder
│   ├── api/                 ✅ app.py (factory, lifespan), routes.py, views.py, sse.py,
│   │                           errors.py (one error shape), middleware.py (request id,
│   │                           security headers, error boundary), limits.py (body
│   │                           limits), ratelimit.py
│   ├── __main__.py          ✅ `python -m tally_recon`: validate config, then serve
│   ├── observability.py     ✅ node spans + LLM generations: Langfuse or JSON logs
│   └── web/                 ✅ index.html, app.js, styles.css (no build step)
├── scripts/                 ✅ generate_data.py, datagen/ (incl. echo.py and offline.py
│                               oracles), record_demo_cache.py, run_eval.py and
│                               evaluation/ (dataset, runner, scoring, report, readme),
│                               sync_readme.py (README results from results.json),
│                               smoke_test.py (post-deploy checks against a live URL)
├── data/demo/               ✅ 8 curated sets
├── data/demo_cache/         ✅ one cassette per sample (offline-oracle recordings)
├── data/eval/               ✅ 100 generated sets (git-ignored, reproducible from seed)
├── eval/                    ✅ results.md, results.json (written by run_eval.py only)
├── migrations/              ✅ Alembic (async env, URL from validated settings)
├── tests/
│   ├── unit/                ✅ errors, config, schemas, pdf, redaction, injection, parsers,
│   │                           extraction, matching, pipeline, verifier, analyst,
│   │                           approval, communication, audit, provider, llm client,
│   │                           breaker, logging, observability, replay, samples,
│   │                           notifier, runtime and entry point
│   ├── persistence/         ✅ store on the real migrated database (triggers, idempotency)
│   ├── graph/               ✅ full graph on demo sets: interrupt, restart, failures,
│   │                           publication order
│   ├── api/                 ✅ the real ASGI app in-process: surface, runs, SSE, limits,
│   │                           the smoke test script
│   ├── datagen/             ✅ generator + independent ground-truth oracle
│   ├── integration/         ✅ core pipeline on all 108 sets (echo extractor); every
│   │                           cassette replays without a miss
│   ├── eval_harness/        ✅ dataset verification, scorer sensitivity, CLI, live mode
│   │                           over a faked network
│   ├── failure_modes/       ✅ at least one test per ErrorCode (checked statically)
│   └── pg_support.py        ✅ the same suite on PostgreSQL when TEST_DATABASE_URL is set
├── docs/                    ✅ architecture.md, error-handling.md, evaluation.md,
│                               deployment.md
├── Dockerfile, docker/      ✅ multi-stage image, non-root; entrypoint migrates then serves
├── render.yaml              ✅ Render Blueprint: Docker web service + private PostgreSQL
├── .github/workflows/ci.yml ✅ lint → types → tests (SQLite, PostgreSQL) → eval smoke and
│                               reproducibility → container test → deploy → smoke test
└── pyproject.toml, uv.lock, .env.example        ✅
```

## 9. Design decisions (approved in review)

| # | Decision | Alternative |
|---|---|---|
| D1 | Package is `src/tally_recon/` (src layout); the spec's `src/errors.py` lives at `src/tally_recon/errors.py` | A top-level package literally named `src` (imports like `from src.errors import …`) |
| D2 | Verifier is deterministic (no LLM) | An LLM judge; rejected because a judge can hallucinate too |
| D3 | Reviewer buttons: **Approve** = accept the recommended action; **Reject** = dismiss the exception as a false positive; **Override** = choose a different action + comment | Approve/Reject = pay/don't-pay the item regardless of recommendation |
| D4 | Prompt injection is neutralised and flagged, not a hard block of the whole document | Reject the document outright |
| D5 | LLM prices come from env vars (`LLM_*_PRICE_PER_MTOK_USD`), not a hard-coded table | Hard-coded per-model prices (go stale) |
| D6 | Sample sets replay cached results by default; uploads run live | Samples also run live while budget allows |
| D7 | No FX conversion; differing currencies are always a `currency_mismatch` | Convert using a rate table |
| D8 | Runs execute in-process (asyncio tasks) on a single Render instance | A separate worker + queue (more infra for a demo) |
