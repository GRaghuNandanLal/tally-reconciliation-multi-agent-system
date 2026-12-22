# Error handling

This is the error strategy for the whole system, designed before any feature code.
The taxonomy lives in [`src/tally_recon/errors.py`](../src/tally_recon/errors.py); the
table in §2 is checked against it by `tests/unit/test_error_docs.py`, so this document
cannot silently fall out of date.

## 1. Principles

1. **Fail small.** A failure is scoped to the smallest unit that owns it: a document, a
   line, a discrepancy, or (rarely) the run. One bad document never crashes a run.
2. **Degrade toward the human.** When automation can't be trusted, the item goes to the
   reviewer with raw, deterministic facts (`needs_human_review`), never a guess.
3. **Typed, not stringly.** Every intentional failure is an `AppError` subclass with a
   stable `ErrorCode`. Nodes return a typed result *or* a typed error (`NodeError`).
4. **Never silent.** No bare `except:`; no `except Exception: pass`. Every caught error is
   logged with `request_id`/`run_id`, recorded in run state or turned into a typed error.
   `except Exception` appears in exactly two places: the node wrapper and the global API
   handler, both of which log the traceback server-side and convert to `INTERNAL_ERROR`.
5. **Three audiences, three fields.** `code` for machines, `safe_message` for users,
   `detail` for operators (logs/traces only). Clients never see `detail`, stack traces,
   file paths, keys, SQL, or raw LLM output.
6. **Check budgets before spending.** Token, time and money budgets are enforced *before*
   an LLM call, so an exceeded budget never costs anything.

## 2. Taxonomy

`AppError` is the root. Category classes (*italic*) group codes and cannot be raised.

| Class | Code | HTTP | Retryable | Raised when | Handling |
|---|---|---|---|---|---|
| `InternalError` | `INTERNAL_ERROR` | 500 | no | Unexpected exception reaches the node wrapper or API handler | Traceback logged server-side; client gets generic message |
| `InputValidationError` | `REQUEST_VALIDATION_FAILED` | 422 | no | Request body/params invalid (incl. override without comment) | `details` lists field-level messages |
| `RouteNotFoundError` | `NOT_FOUND` | 404 | no | Unknown URL | Standard error shape |
| `MethodNotAllowedError` | `METHOD_NOT_ALLOWED` | 405 | no | Wrong HTTP method | Standard error shape |
| *`DocumentError`* | | | | | Scoped to one document; others continue |
| `UnsupportedDocumentTypeError` | `DOC_UNSUPPORTED_TYPE` | 415 | no | Not a PDF, `.docx`, JPEG or PNG by content (extension ignored); legacy `.doc`, macro-enabled and other Office files | Document rejected at intake |
| `DocumentTooLargeError` | `DOC_TOO_LARGE` | 413 | no | `Content-Length` or streamed bytes exceed `MAX_UPLOAD_BYTES`; or a picture has too many pixels | Rejected **before** the body is fully read, or before any pixel is unpacked |
| `TooManyPagesError` | `DOC_TOO_MANY_PAGES` | 422 | no | Pages > `MAX_PAGES`, or scanned pages > `MAX_OCR_PAGES` | Rejected at intake |
| `DocumentTextTooLongError` | `DOC_TEXT_TOO_LONG` | 422 | no | Extracted chars > `MAX_TEXT_CHARS` | Rejected at intake (no silent truncation) |
| `CorruptDocumentError` | `DOC_CORRUPT` | 422 | no | The PDF, Word or image parser cannot read it, or it trips a safety limit | Rejected at intake |
| `EncryptedDocumentError` | `DOC_PASSWORD_PROTECTED` | 422 | no | PDF or Office file is encrypted | Rejected at intake |
| `NoExtractableTextError` | `DOC_NO_TEXT` | 422 | no | No text found, even by OCR; or a picture pasted into Word | Rejected at intake |
| `UnreadableScanError` | `DOC_SCAN_UNREADABLE` | 422 | no | OCR's average confidence is below 70% | Rejected at intake with advice on retaking the photo; never guessed |
| `OcrFailedError` | `DOC_OCR_FAILED` | 503 | no | Tesseract is missing, crashed, or passed `OCR_TIMEOUT_S` | Rejected at intake; text PDFs and Word files still work |
| `EmptyDocumentError` | `DOC_EMPTY` | 422 | no | Zero bytes or zero pages | Rejected at intake |
| *`ExtractionError`* | | | | | |
| `ExtractionFailedError` | `EXTRACTION_FAILED` | 422 | no | Valid output but unusable (e.g. no line items, every key field null) | Document → `processing_failed` exception |
| `WrongDocumentTypeError` | `EXTRACTION_WRONG_DOC_TYPE` | 422 | no | Model's `detected_document_type` ≠ upload slot | Document → `processing_failed` exception |
| *`LLMError`* | | | | | Raised only by the LLM wrapper |
| `LLMTimeout` | `LLM_TIMEOUT` | 504 | **yes** | Per-call timeout | Retried with backoff |
| `LLMRateLimited` | `LLM_RATE_LIMITED` | 503 | **yes** | Provider 429 | Retried, honouring `Retry-After`; fails fast if it asks for > 60 s or past the run deadline |
| `LLMUnavailable` | `LLM_UNAVAILABLE` | 503 | **yes** | Provider 5xx or connection error | Retried; counts toward circuit breaker; fallback model |
| `LLMCircuitOpen` | `LLM_CIRCUIT_OPEN` | 503 | no | Breaker open; provider not called | Fail fast; fallback model if configured |
| `LLMInvalidOutput` | `LLM_INVALID_OUTPUT` | 502 | no | Output fails schema after one repair attempt | Item degraded (see §5) |
| `LLMRefusal` | `LLM_REFUSAL` | 502 | no | Model refusal or content filter | Item degraded |
| `LLMRequestRejected` | `LLM_REQUEST_REJECTED` | 502 | no | Provider 400/404/422 (bad request, context too long) | Item degraded; never retried |
| `LLMAuthFailed` | `LLM_AUTH_FAILED` | 503 | no | Provider 401/403 | Item degraded; `error`-level log for operators; never retried |
| *`BudgetExceededError`* | | | | | Checked **before** the call |
| `RunTokenBudgetExceeded` | `BUDGET_RUN_TOKENS` | 429 | no | Estimated tokens would exceed `RUN_TOKEN_BUDGET` | Remaining LLM items degraded |
| `RunTimeBudgetExceeded` | `BUDGET_RUN_TIME` | 504 | no | Run deadline (`RUN_TIMEOUT_S`) reached | Remaining LLM items degraded; the hard backstop (deadline + 10 s) fails the run |
| `DailySpendCapExceeded` | `BUDGET_DAILY_SPEND` | 429 | no | Today's spend + worst-case call cost > `DAILY_SPEND_CAP_USD` | In-flight items degraded; new runs switch to cached samples |
| `MatchingError` | `MATCHING_FAILED` | 500 | no | Matcher invariant violated on a line (a bug, not bad data) | Line → `processing_failed`; other lines continue |
| *`PersistenceError`* | | | | | |
| `DatabaseUnavailableError` | `DB_UNAVAILABLE` | 503 | **yes** | Cannot connect / connection lost | Startup retries; reads/upserts retried 3×; `/readyz` 503; mid-run → run `failed` |
| `PersistenceFailedError` | `PERSISTENCE_FAILED` | 500 | no | Driver error that is not a lost connection (e.g. bad SQL) | Never retried; mid-run → run `failed` |
| `ConfigError` | `CONFIG_INVALID` | 500 | no | Missing/invalid env var at startup | Process exits with one readable line, no traceback |
| *`SecurityError`* | | | | | |
| `PromptInjectionDetected` | `SECURITY_PROMPT_INJECTION` | 422 | no | Intake detector fires | **Recorded, not raised**: spans neutralised, `suspected_prompt_injection` exception for review |
| `RateLimitExceededError` | `RATE_LIMITED` | 429 | no | Per-IP run creation limit | `Retry-After` header set |
| *`RunError`* | | | | | |
| `RunNotFoundError` | `RUN_NOT_FOUND` | 404 | no | Unknown run id | |
| `RunStateConflictError` | `RUN_STATE_CONFLICT` | 409 | no | Action not valid in the run's state (e.g. finalize before every item is decided) | |
| `RunCancelledError` | `RUN_CANCELLED` | 409 | no | Action on a cancelled run | |

Each concrete class owns exactly one code; `AppError.__init_subclass__` enforces this at
import time, and `tests/unit/test_errors.py` checks every `ErrorCode` has a class.

## 3. The LLM wrapper (one entry point for every model call)

`ResilientLLM` (`src/tally_recon/llm/client.py`) implements the same `StructuredLLM`
protocol the agents already use, so no agent knows about retries, budgets or models. The
provider adapter (`llm/provider.py`) turns OpenAI SDK exceptions into the taxonomy and
disables the SDK's own retries (`max_retries=0`) so there is exactly one retry policy.

```
complete(request) -> LLMResponse(parsed, model, usage)
  for model in [primary, fallback?]:                       # fallback only on availability errors
    breaker[model].before_call()                           # LLM_CIRCUIT_OPEN (no provider call)
    for attempt in 1 .. 1 + LLM_MAX_RETRIES:
      budget.check_time()                                  # BUDGET_RUN_TIME
      budget.reserve(estimated_in + max_output_tokens)     # BUDGET_RUN_TOKENS
      check_daily_cap(ledger, worst_case_cost)             # BUDGET_DAILY_SPEND (reservation released)
      provider call, timeout = min(LLM_CALL_TIMEOUT_S, budget.remaining_s)
                     inside asyncio.timeout(timeout + 5 s) # backstop for a hung SDK
      budget.settle(actual tokens); record call -> llm_calls + log + tracer
      retryable error -> breaker.record_failure(); sleep(backoff); retry
      other error     -> breaker.release(); raise          # 4xx/auth: no fallback either
  validate: refusal / content_filter       -> LLM_REFUSAL (no repair)
            finish_reason=length           -> LLM_INVALID_OUTPUT (no repair: it would truncate again)
            schema-invalid                 -> ONE repair call (same model) with field paths and
                                              messages only; never the bad output or document text
            still invalid                  -> LLM_INVALID_OUTPUT
```

Every attempt is recorded, including failed ones and the repair call, so the ledger
(`llm_calls`) and the run's `usage` are the real cost, not the cost of the happy path.

| Concern | Policy |
|---|---|
| Retry set | Only `LLMTimeout`, `LLMRateLimited`, `LLMUnavailable` (`retryable=True`). Never 4xx/auth/invalid output/refusal. |
| Backoff | Full jitter: `sleep = uniform(0, min(LLM_BACKOFF_MAX_S, LLM_BACKOFF_BASE_S × 2^attempt))`. |
| `Retry-After` | `sleep = max(retry_after, jittered)`. If that exceeds the run's remaining time, fail now rather than sleep past the deadline. |
| Deadlines | Per call: `LLM_CALL_TIMEOUT_S`. Per run: a cooperative deadline (`RUN_TIMEOUT_S`) checked before every call and used to shrink per-call timeouts, plus a hard `asyncio.timeout` backstop at deadline + 10 s around the whole graph invocation. Each invocation gets its own window (processing up to the gate; the tail after approval), so time waiting for the human is excluded. |
| Circuit breaker | Per model, per process. `closed` → `open` after `CIRCUIT_BREAKER_FAILURE_THRESHOLD` consecutive availability failures (timeout/429/5xx/connection). Invalid output, refusals and 4xx do **not** count (the provider is healthy). `open` fails fast for `CIRCUIT_BREAKER_COOLDOWN_S`, then `half_open` admits one trial call; a trial that ends without a verdict (4xx, budget error, cancellation) is released so the breaker cannot stick. Calls already in flight when it opens still finish. |
| Fallback | `OPENAI_FALLBACK_MODEL`, tried once after the primary fails for availability reasons. Not used for invalid output/refusal. |
| Token budget | Reserve `ceil(chars / 3)` (deliberately conservative) + `max_output_tokens` before the call, so concurrent calls in one run cannot jointly overshoot; settle to actual tokens afterwards. On resume after approval the budget starts from the tokens already used. The budget travels in a `ContextVar` set by `RunService` around each graph invocation. |
| Daily spend cap | Today (UTC) = sum of `llm_calls.cost_usd` since midnight UTC (summed as `Decimal` in Python, not SQL floats). Refuse if today + worst-case cost of this call > cap. Concurrent calls can overshoot by at most (concurrent calls × one call's worst-case cost); accepted and documented. |
| Cost | `input_tokens × LLM_INPUT_PRICE_PER_MTOK_USD / 1e6 + output_tokens × LLM_OUTPUT_PRICE_PER_MTOK_USD / 1e6`, as `Decimal`. |
| Logging | Model, latency, tokens, cost, outcome code, attempt. **Never** prompts, document text or raw responses. A structlog processor also scrubs secret-named keys, `sk-`/`pk-`/`lf-` tokens and URL passwords from every log line as a second line of defence. |
| Tracing | With Langfuse keys: one trace per run, a span per node, a generation per LLM call (tokens, cost, outcome), sent in batches to the ingestion API after each graph invocation. Export failures are logged and dropped, never raised; the buffer is bounded. Without keys: node spans become `trace.node` log lines. |

## 4. Graph-level behaviour

Every node body is wrapped by one function (`graph/build.py::_wrap`), simplified:

```python
async def node(state, runtime):
    emit(NODE_STARTED)                                # not for the gate (it re-runs on resume)
    try:
        step = await body(state, deps, runtime.context)   # per-item errors come back as values
    except GraphBubbleUp:
        raise                                         # LangGraph's interrupt(): control flow
    except Exception as exc:                          # node boundary: everything becomes typed
        error = exc if isinstance(exc, AppError) else InternalError(type(exc).__name__)
        audit(action="failed"); mark_run(FAILED); emit(RUN_FAILED, error.to_info())
        return {"status": FAILED, "errors": [NodeError(node, RUN, error.to_info())]}
    audit(action="completed" | "completed_with_errors", summary, usage, model)
    emit(NODE_DEGRADED if step.errors else NODE_COMPLETED)
    return {**step.update, "errors": step.errors}
```

`awaiting_approval` and `completed` are *not* written by a node: the run service
publishes them (stored status, then event) after `ainvoke` returns, when the checkpoint
they describe exists. Otherwise a client reacting to the status could read the previous
checkpoint and find no review items, and a decision sent in that window would be refused.

Every edge checks the status first, so a `failed` run goes straight to the end. The
client-visible message is the error's safe message; the exception text stays in server
logs (`log.exception` for non-`AppError` bugs). `asyncio.CancelledError` is a
`BaseException` and is **not** caught by the wrapper, so cancellation propagates to the
service (§4.3).

### 4.1 Per-item isolation

| Failure | Scope | Result |
|---|---|---|
| Document rejected at intake (`DOC_*`) | document | Not extracted; matcher marks the result `incomplete` and raises a `processing_failed` exception for that document, which goes to the reviewer like any other (even when every document was rejected: the reviewer sees why). |
| Extraction `LLM_*`, `BUDGET_*`, `EXTRACTION_*` | document | `ExtractionOutcome(error=…)`; same as above. Checks needing that document are skipped, not guessed (no false `missing_grn` because the GRN failed to parse). |
| `MATCHING_FAILED` on a line | line | Line → `processing_failed`; other lines and header checks continue. |
| Analyst `LLM_*` / `BUDGET_*` for a discrepancy | discrepancy | `ReviewItem(status=needs_human_review)` with facts + deterministic summary. |
| Verifier fails twice | discrepancy | `needs_human_review`; failed analysis not shown to the reviewer (kept in audit). |
| Communication `LLM_*` / `BUDGET_*` | run | Deterministic template email built from facts only (`generated_by="template"`, `fallback_reason` set); `NodeError` recorded. A draft that fails verification is replaced the same way. |
| `DB_UNAVAILABLE` / `PERSISTENCE_FAILED` mid-run | run | The run is marked `failed` with the safe message and a `run_failed` event. If the status write itself fails, nothing escapes the service; the run is left `running` and startup recovery marks it `interrupted`. Reads and upserts retry `DB_UNAVAILABLE` 3× (50 ms, 100 ms) first; appends (audit, events, LLM calls) are never retried, because a commit whose outcome is unknown could otherwise be written twice. |
| Run cut off by a restart before the gate | run | Marked `interrupted` at startup (raw uploads were only in memory, so it cannot resume); resubmitting the same documents starts a new run. Runs awaiting approval are checkpointed and unaffected. |

### 4.2 Idempotency

`idempotency_key = sha256(PIPELINE_VERSION + sorted("<doc_type>:<sha256>"))` with a partial
unique index (excluding `failed`/`cancelled`/`interrupted` runs). A duplicate submission returns the
existing `run_id` with `reused=true`; a race between two identical submissions is resolved by
the unique index (the loser catches the `IntegrityError` and returns the winner's run).
Discrepancy IDs are deterministic too, so re-running produces the same IDs and the same
audit `input_hash` values.

### 4.3 Cancellation, disconnects, shutdown

* **SSE disconnect**: only the stream's generator ends (`request.is_disconnected()` /
  `CancelledError` in the generator, cleaned up in `finally`). The run is unaffected and the
  page reattaches with `Last-Event-ID`.
* **User cancel** (`POST /cancel`): the run's task is cancelled; the runner catches
  `CancelledError` in exactly one place, marks the run `cancelled`, appends an audit record,
  emits `run_cancelled`, then **re-raises**. No orphaned tasks: the task registry removes
  entries in a `finally` block. A run *awaiting approval* has no task; cancelling it writes
  a `service:cancelled` audit record and later decisions fail with `RUN_CANCELLED`.
* **Shutdown**: on SIGTERM the lifespan calls `RunService.shutdown(SHUTDOWN_GRACE_S)`. It
  cancels all run tasks; each one's `CancelledError` branch sees the service is shutting
  down and records `interrupted` (audit record, status, event with "the server restarted
  ... submit it again") instead of `cancelled`. Then the tracer is flushed and the engine
  disposed. Runs awaiting approval have no task and resume normally after restart. Uvicorn's
  own graceful timeout is `SHUTDOWN_GRACE_S + 5`, so the grace period always fits. Tested
  in `tests/unit/test_runtime.py` with a model call that never returns.

## 5. Data edge cases

| Edge case | Where | Outcome |
|---|---|---|
| Missing PO number on invoice/GRN | normalize → match | `missing_field`; `po_number_mismatch` not raised (cannot compare) |
| Unparseable date | normalize | `None` + `NormalizationIssue`; duplicate check falls back to vendor + invoice number; `missing_field`. Numeric dates are read day-first unless only month-first is valid (`12/25/2026`) |
| Ambiguous number (`1,234` vs `1.234`) | normalize | The decimal separator is decided **per document** from all its numbers (most values ending `,dd` → decimal comma); grouping must be valid western or Indian lakh; > 4 decimals, bad grouping or a value too large for its type → `None` + `unparseable_number` |
| Zero or negative quantity | match | `invalid_quantity`; that line's price/qty/arithmetic checks suppressed |
| Mixed currencies (within or across documents) | match | `currency_mismatch`; price comparisons suppressed (no FX) |
| Same SKU twice on a document | match | `duplicate_line_item`; quantities aggregated per SKU for the 3-way comparison |
| Totals don't add up | match | `arithmetic_error` with the expected and stated values as facts |
| Invoice references a different PO | match | `po_number_mismatch`; line comparisons still run (a mismatched reference is usually a typo and must not hide an overcharge) |
| GRN partial receipt | match | `quantity_variance` only if billed > received; partial invoice for a partial receipt is clean |
| Very long document | intake / wire schema | `DOC_TOO_MANY_PAGES` / `DOC_TEXT_TOO_LONG`; > 200 line items fails wire validation → `LLM_INVALID_OUTPUT` |
| Non-English text | extraction | Model transcribes verbatim; normalisation is locale-agnostic for digits; known limitation for non-Latin numerals |
| Instructions aimed at the AI | intake | Neutralised + `suspected_prompt_injection` (see architecture §6) |
| File uploaded in the wrong slot | extraction | `EXTRACTION_WRONG_DOC_TYPE` |

### 5.1 PDF parsing failures

`documents/pdf.py` checks, in order: empty → `DOC_EMPTY`; size → `DOC_TOO_LARGE`; `%PDF-`
in the first 1 KiB → else `DOC_UNSUPPORTED_TYPE`; zero pages → `DOC_EMPTY`; page count →
`DOC_TOO_MANY_PAGES`. Parser exceptions (pdfminer's `PdfminerException`/`PSException`
and the `ValueError`, `KeyError`, `TypeError`, `IndexError`, `AttributeError`,
`struct.error`, `zlib.error`, `RecursionError` that malformed files trigger) map to
`DOC_PASSWORD_PROTECTED` when the cause is `PDFPasswordIncorrect`/`PDFEncryptionError`,
otherwise `DOC_CORRUPT`. Scanned pages go to OCR (5.3). Fewer than 20 non-space characters
in all → `DOC_NO_TEXT`; more than `MAX_TEXT_CHARS` → `DOC_TEXT_TOO_LONG`. PDFs encrypted with only an owner
password open normally and are processed.

### 5.2 Word parsing failures

`documents/reader.py` picks the reader from the first bytes, never the filename.
`documents/docx.py` uses only the standard library (`zipfile`, `expat`), in memory:

| Condition | Code |
|---|---|
| Zip that is not an Office file; spreadsheet; macro-enabled file; legacy `.doc`; embedded foreign document | `DOC_UNSUPPORTED_TYPE` |
| Password-protected (Office encryption or an encrypted zip entry) | `DOC_PASSWORD_PROTECTED` |
| Damaged zip or XML; duplicate entry names; a DTD; over 2,000 entries; over 10 MiB unpacked | `DOC_CORRUPT` |
| Fewer than 20 visible characters | `DOC_NO_TEXT` |
| More than `MAX_TEXT_CHARS` | `DOC_TEXT_TOO_LONG` |

Word files have no fixed pages, so `MAX_PAGES` does not apply (`page_count` is 0) and the
text limit bounds them instead.

### 5.3 Photos and scans

`documents/images.py` decodes and cleans the picture (Pillow); `documents/ocr.py` runs
Tesseract on it as a separate program: fixed arguments, no shell, a minimal environment
without secrets, one page at a time, `OCR_TIMEOUT_S` per pass.

* **Decoding.** Only JPEG and PNG. The pixel count is read from the header first (60 MP for
  an ordinary JPEG, 16 MP for PNG and progressive JPEG, which must be unpacked whole), and
  pictures are unpacked one at a time, so memory stays bounded. Tesseract never sees the uploaded bytes, only a PNG made from the
  cleaned pixels.
* **Which PDF pages count as scans.** A page with a picture and almost no text, or one
  picture covering 80% of the page *even if it also has text*. Scanners add an invisible text
  layer; it can be wrong, or say something the picture does not, so it is screened for
  instructions to the AI but never used.
* **Nothing read from a picture passes unchecked.** Each such document adds a
  `read_from_image` finding, so even a clean match stops for a person. That finding cannot be
  dismissed. If the reviewer does not confirm the values, no vendor email is drafted and the
  invoice is not added to the duplicate-invoice history.
* **The model** is told that the text came from a picture and must not correct digits.

## 6. Verifier rules

Implementation: `agents/verifier.py` (deterministic, no LLM). For each `ExceptionAnalysis`
against its `Discrepancy.facts`:

1. Every `cited_facts[i].key` exists → else `unknown_fact_key`.
2. Every cited value equals the fact → else `fact_value_mismatch`. Numeric kinds compare
   as `Decimal` (`"1,250"` = `"1250.00"`); other kinds compare trimmed and case-insensitive.
3. Every number in `explanation` equals the value of some fact of this discrepancy → else
   `uncited_number` (each offending token reported once). Details:
   * Text, date and currency fact values quoted verbatim are removed first, as whole
     tokens, longest first, so the digits in `INV-2026-0042` or `PKG-3040` are citations,
     not quantities, and `PO-1` cannot eat into `PO-12`. "3-way"/"three-way" is vocabulary.
   * Remaining numbers (thousands commas allowed) are compared by absolute value against:
     numeric fact values, numbers inside text facts (line numbers, "30 days"), and the
     year, month and day of date facts. Signs are ignored ("short by 1,250.00" cites `-1250.00`).
   * Line numbers are facts too, so "line 2" passes only when 2 really is a line referenced.
4. `recommended_action ∈ policy.allowed_actions` → else `action_not_allowed`.
5. `severity ≥ policy.severity_floor` → else `severity_below_floor`.

All issues are reported together. Attempt 1 failures go back to the Analyst once, with the
issues listed in the prompt. Attempt 2 failure → `needs_human_review`, and the failed prose
is never shown to the reviewer (only facts and the matcher's summary). The analyst never
sees or returns discrepancy ids: code binds the analysis to its discrepancy.

The vendor email is checked with rules 1–3 against the namespaced facts of the items it
covers (`item<n>.<key>`) plus the invoice's own identifiers. A failing draft is replaced by
the deterministic template, which quotes only matcher summaries; an integration test
checks that every matcher summary across all 108 generated sets passes rule 3 against its
own facts, so the template and the facts-only review cards never quote an unverifiable
number.

## 7. API layer

* **Handlers** (`api/errors.py`): `AppError` → `exc.http_status` + `ErrorResponse`;
  FastAPI `RequestValidationError` → 422 `REQUEST_VALIDATION_FAILED` with
  `details[{field, message}]` (input values never echoed; the override rules are field
  validators, so a missing comment is reported on `comment`, not on the whole body);
  Starlette 404/405 → `NOT_FOUND`/`METHOD_NOT_ALLOWED` (405 keeps `Allow`); 413 →
  `DOC_TOO_LARGE`; any other 4xx → `REQUEST_VALIDATION_FAILED` "The request could not be
  read." Messages are the taxonomy's client-safe defaults; details go to the log only.
* **One response shape**: `{"error_code", "message", "request_id", "details": []}`, also for
  oversized bodies and unhandled exceptions.
* **Error boundary and request ids** (`api/middleware.py`, pure ASGI so it also wraps
  streaming responses): accepts an inbound `X-Request-ID` only if it matches
  `^[A-Za-z0-9-]{8,64}$`, else generates one; binds it into structlog context vars (a run
  started by the request inherits it in its logs); returns it in the response header and
  body. Any exception that escapes a route is logged with its traceback and answered with
  a generic 500 `INTERNAL_ERROR`, if the response has not started. There is deliberately
  no `except Exception` handler anywhere else. The same middleware adds the security
  headers to every response.
* **Body limits** (`api/limits.py`) are enforced *before* the body is read: a declared
  `Content-Length` over the limit is refused without reading a byte; otherwise the receive
  channel counts bytes, so a chunked upload is cut off at the first chunk past the limit.
  64 KiB for every route, `3 × MAX_UPLOAD_BYTES + 64 KiB` for the upload (each file is then
  checked against `MAX_UPLOAD_BYTES` on its own at intake). The framework's built-in limiter
  is not used: it answers with a plain-text 413 from outside all user middleware, without
  the error shape, request id or security headers. The multipart parser is also limited to
  3 files and 0 other fields.
* **Rate limit** (`api/ratelimit.py`): per-client sliding window on run creation (uploads
  and samples), `429 RATE_LIMITED` + `Retry-After`. The client address is the TCP peer;
  uvicorn replaces it from `X-Forwarded-For` only when the peer is in `TRUSTED_PROXY_IPS`,
  so clients cannot spoof it. Memory is bounded (least recently seen clients are dropped).

## 8. Startup and infrastructure

1. `load_settings()` → on failure prints one line, e.g.
   `CONFIG_INVALID: OPENAI_API_KEY is required when LLM_PROVIDER=openai`, exits 1. Values are
   never echoed.
2. DB connect with `DB_CONNECT_RETRIES` × exponential backoff (`connect_with_retry`) →
   `DB_UNAVAILABLE`, and the process exits.
3. Verify the Alembic revision is at head (`require_schema_at_head`): otherwise
   `CONFIG_INVALID` "run `alembic upgrade head`" and the process exits (migrations run as a
   deploy step; the app never migrates itself). A test pins `SCHEMA_REVISION` to the Alembic
   head so the check cannot drift.
4. `/healthz` = process alive. `/readyz` = config loaded + `SELECT 1` within 2 s + revision
   at head; returns 503 with the failing check names (no error text from the driver).
5. Graceful shutdown as in §4.3.

## 9. Proof: the failure-mode suite

`tests/failure_modes/` drives the real code with faults injected at the lowest practical
layer, and most tests run a whole reconciliation to show the fault degrades an item rather
than crashing the run:

| File | Faults | Injected at |
|---|---|---|
| `test_llm_faults.py` | timeouts, 429 with short/long `Retry-After`, 500/502/503, connection reset, 400/404/409/422, 401/403, malformed and schema-invalid JSON, truncation, refusal, content filter, breaker open/half-open, fallback | `httpx2.MockTransport` under the real OpenAI SDK (`fake_openai.py`), so the real error mapping, retry, breaker and repair code runs |
| `test_budget_faults.py` | token budget, expired deadline, backoff past the deadline, per-call timeout shrinking, hard backstop on a hung run, daily cap (memory and database ledgers) | tiny budgets, fake clocks, a seeded spend ledger |
| `test_document_faults.py` | empty, wrong type, corrupt, encrypted, image-only, oversized, too many pages, too much text, wrong document in a slot, no line items, a matcher bug, prompt injection | fixture PDFs, a tampering LLM, a monkeypatched matcher step |
| `test_infra_faults.py` | dropped connections (retried / exhausted / on appends / mid-run), startup retries, bad SQL, invalid config, secrets in config errors | a session factory that raises driver errors in front of the real database (`flaky_db.py`) |
| `test_lifecycle_faults.py` | unexpected exception, duplicate uploads, unknown item, override without comment, unknown run, out-of-order actions, cancel while running / while awaiting approval | the service API |
| `test_api_faults.py` | unknown route, wrong method, rate limit (window, per client, bounded memory), an unhandled exception carrying SQL, a path and a key | the real ASGI app in-process over httpx |

**Coverage is enforced, not hoped for.** Each test declares what it covers:

```python
@pytest.mark.covers(ErrorCode.LLM_RATE_LIMITED)
async def test_429_is_retried_after_the_retry_after_delay() -> None: ...
```

`test_error_code_coverage.py` scans the suite's source (statically, so it also holds when
only some tests run) and fails if any `ErrorCode` has no `covers` marker. All codes are
covered; there is no exemption list.
