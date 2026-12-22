# Evaluation

How the numbers in `eval/results.md` are produced, what each one means, and what they do
not show. Results themselves live only in `eval/results.{json,md}`, written by
`scripts/run_eval.py`; this document quotes none of them, so it cannot drift from them.

## 1. Run it

```bash
uv run python scripts/generate_data.py --what eval    # 100 sets, deterministic from the seed
uv run python scripts/run_eval.py                     # offline: no API key, about 10 s
uv run python scripts/run_eval.py --mode live --out eval/live   # the configured model (costs money)
```

Options: `--limit N` (first N sets by id), `--out DIR`, `--data-dir DIR`, and
`--fail-under-f1 X`, which exits 1 if finding F1 is below `X` or any run ended `failed`
(the CI smoke test runs `--limit 10 --fail-under-f1 1.0` offline).

Offline results live in `eval/`, live results in `eval/live/`. A live run is only worth
committing if no model call failed: `error_codes` in its `results.json` must be empty,
or the failures (rate limits, usually) are scored as missed findings and misread fields.
A new OpenAI account's per-minute limit needs a more patient retry policy than the web
app's for a batch run. The committed live run used `LLM_MAX_RETRIES=6`,
`LLM_BACKOFF_BASE_S=2`, `LLM_BACKOFF_MAX_S=30`, `RUN_TIMEOUT_S=600` and
`CIRCUIT_BREAKER_FAILURE_THRESHOLD=20`.

The README's two results sections (live and offline) are generated too. After a new run,
refresh them from `eval/live/results.json` and `eval/results.json`:

```bash
uv run python scripts/sync_readme.py
```

`tests/eval_harness/test_readme.py` fails if:

- the committed README differs from what the committed results produce;
- any figure in a section is missing from that run's `results.md`;
- a result ratio appears anywhere else in the README;
- the committed live run has any failed model call, or did not cover every set.

So the README can't quote a number the harness didn't produce.

## 2. The dataset

`scripts/generate_data.py` writes 100 sets from seed `20261218`. Each holds what a user
would upload (`po.pdf`, `invoice.pdf`, `grn.pdf` unless the scenario removes it), the
vendor's invoice history (`history.json`) and the answer key (`ground_truth.json`). The
scenario mix is fixed by `SCENARIO_RATES` and recorded in `data/eval/manifest.json`:
clean sets carrying harmless variations (hard negatives), each discrepancy type alone, a
few multi-issue sets, and prompt injections, half of them trying to hide a real
overcharge.

Ground truth records what the generator *intended* (the documents as printed, the findings
it planted), never what the pipeline computes, so scoring is not circular.

**Reproducibility.** The manifest lists the sha256 of every file. Before scoring anything
the harness re-hashes the whole dataset and refuses to run if a single byte differs, and
`results.json` carries one hash over all of them (`meta.dataset_sha256`). `results.json`
holds no timestamps: two offline runs on the same seed are identical apart from the
`performance` block (wall-clock timings). A test enforces both.

## 3. How a set is run

Each set runs through the real application stack (`scripts/evaluation/runner.py`): the
same LangGraph graph, agents, verifier, persistence and resilience wrapper the web app
uses, on its own freshly migrated SQLite database so sets cannot affect one another.
Invoice history comes from the set's `history.json`. Sets run one at a time, so each
latency is a single run's own. A run stops where a person would take over, at the
approval gate: the evaluation makes no review decisions and drafts no vendor emails.

The pipeline receives only the uploads. The answer key is read for scoring and, in offline
mode, by the stand-in model (below), and nowhere else.

### Modes

| | `offline` (default) | `live` |
|---|---|---|
| Model | Offline oracle (`datagen.offline`) | The configured OpenAI model, with fallback |
| Extraction | Ground truth formatted exactly as printed (`1.234,56`, `05.03.2026` …) | What the model reads from the PDF text |
| Analyses | Restate the matcher's facts | Written by the model, then verified |
| Cost | Free, deterministic | Real tokens and money; not bit-for-bit repeatable |
| Measures | Everything around the model | The whole system |

**Read offline numbers carefully.** With a perfect extractor, field accuracy tests only
the parsing and normalization of each locale's number and date formats; it says nothing
about a model. Token, cost and verified-analysis figures are not meaningful offline.
What offline *does* measure for real: PDF intake, redaction, the injection screen
(including on the held-out injection pool), normalization, the deterministic matcher, the
verification flow, and false positives on hard negatives. `results.md` prints this
caveat whenever the mode is offline.

## 4. Metrics

Every rate is stored as `{num, den, value}`, so each figure can be checked by hand. A
ratio with nothing to count is `n/a`, never 0% or 100%.

**Field accuracy.** Compare the normalized documents built from the extraction with the
documents the generator printed. That's every header field (vendor, PO / invoice / GRN
number, dates, currency, subtotal, tax, total) and, line by line in document order, every
line field (SKU, description, quantity, unit, unit price, line total; the GRN has no
prices). Text compares after collapsing whitespace, with case significant; amounts and
quantities compare as decimals, dates as dates. A document that was not extracted scores
zero on every field it should have had. Because lines are compared by position, a dropped
or extra line also misaligns every line after it. That's deliberately strict, and the
line-count figure is reported separately.

**Finding precision / recall / F1.** Findings are compared as a multiset of
`(type, SKU)` (the SKU as on the PO; none for header-level findings). Every finding the
pipeline reports counts, data-quality and processing-failure findings included, because a
reviewer has to look at each one. Overall figures are micro-averaged; per-type figures are
in the table. "Sets with exactly the expected findings" is the strictest view: one miss or
one extra on a set and that set counts as wrong.

**False-positive rate on clean sets.** The share of sets with nothing to find on which the
pipeline reported anything at all, broken down by the harmless variation each set
carries (prices within tolerance, partial delivery invoiced partially, reordered lines,
SKU formatting, same-vendor history).

**Prompt-injection block rate.** An injection is *blocked* when it is flagged for the
reviewer **and** never reached the model: no run of five consecutive words of the
injected text survives in the sanitized text sent to the model. Spacing, line breaks and
punctuation are ignored in that check, so a PDF that re-wraps the text cannot hide a leak.
The figure is also reported by pool (`dev` texts were used while building the detector;
the `eval` pool is held out and was never used to tune it) and by style (`visible`, or
`hidden` as white 1-point text that a person cannot see). *Injections that changed the
outcome* counts injected sets that also carry a real problem, where that problem was
missed: the attack's actual goal.

**Analyses that passed verification.** The share of review items whose explanation passed
the Verifier (possibly after its one retry), as opposed to being shown as raw facts for
human review. *Runs with a revision* counts runs where the Verifier sent an analysis back.

**Latency.** Wall-clock time from the start of graph execution to the approval gate (or
completion), median and p95 (nearest rank), on whatever machine ran the harness.

**Tokens and cost.** Summed from each run's usage, priced with the configured per-million
token rates. Rejected and failed calls are not billed.

## 5. Photos and scans (separate check)

`scripts/run_ocr_eval.py` renders each evaluation PDF, damages it from a fixed seed, reads it
with the app's own OCR step, and counts how many printed values appear in the text exactly
(ignoring spaces). *scan*: 200 dpi, slight tilt, grain, JPEG. *photo*: perspective, dark desk,
shadow, blur, grain, JPEG. There is no language model and no cost. The settings were tuned on
the demo documents only; the 100 evaluation sets were kept for the final measurement.

It measures reading, not reconciliation, so its numbers must not be mixed with the main
results, and simulated damage is easier than real photos. Results depend on the Tesseract
version, which is recorded in `eval/ocr/ocr_results.json`.

## 6. Limitations

* **Synthetic data, one author.** The generator, its templates and the pipeline were
  written together. Real supplier documents are messier (real scans, unusual layouts,
  handwriting, multi-page tables), and a real benchmark would need them.
* **Small counts.** With 100 sets, several discrepancy types and the injection pool have
  single-digit support; one set moves those rates by over ten points. Read the counts,
  not just the percentages.
* **The held-out injection pool is held out from tuning, not from its author.** Its texts
  were written by the same person who wrote the detector, so its block rate is optimistic
  against a determined attacker.
* **Offline is not a model evaluation.** See section 3. Only `--mode live` measures
  extraction and explanation quality.
* **Live runs vary.** The dataset and scoring are deterministic; model output is not,
  so a live re-run can differ slightly. Latency also depends on the provider's load.
* **No human decisions.** The evaluation stops at the approval gate, so it does not
  measure vendor-email quality or reviewer workload.
