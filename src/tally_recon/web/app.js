// Tally Reconciliation UI. Plain ES module, no build step.
// Every value from the server is inserted as text (textContent), never parsed as markup:
// document text and model output are untrusted, and the CSP forbids inline script anyway.

const $ = (id) => document.getElementById(id);

const LABELS = {
  types: {
    price_variance: "Price variance",
    quantity_variance: "Quantity variance",
    missing_grn: "Missing goods receipt",
    item_not_on_po: "Item not on PO",
    duplicate_invoice: "Possible duplicate invoice",
    currency_mismatch: "Currency mismatch",
    arithmetic_error: "Arithmetic error",
    po_number_mismatch: "PO number mismatch",
    missing_field: "Missing field",
    invalid_quantity: "Invalid quantity",
    duplicate_line_item: "Duplicate line item",
    suspected_prompt_injection: "Suspected prompt injection",
    processing_failed: "Could not be processed",
    read_from_image: "Read from an image",
  },
  actions: {
    approve: "Approve payment",
    hold: "Hold payment",
    reject: "Reject invoice",
    request_credit_note: "Request credit note",
  },
  outcomes: {
    approved: "approved",
    held: "held",
    rejected: "rejected",
    credit_note_requested: "credit note requested",
    dismissed: "dismissed as false positive",
  },
  docs: { purchase_order: "Purchase order", invoice: "Invoice", goods_receipt: "Goods receipt" },
  status: {
    pending: "Pending",
    running: "Processing",
    awaiting_approval: "Awaiting your review",
    completed: "Completed",
    failed: "Failed",
    cancelled: "Cancelled",
    interrupted: "Interrupted",
  },
  nodes: {
    intake: "Intake & security",
    extraction: "Extraction",
    matching: "Three-way match",
    analyze: "Exception analyst",
    verify: "Verifier",
    prepare_review: "Review",
    approval_gate: "Approval",
    communicate: "Communication",
    finalize: "Finalize",
    service: "Run",
  },
};

const FINAL_EVENTS = new Set(["run_completed", "run_failed", "run_cancelled"]);
const REFRESH_EVENTS = new Set([
  "node_completed", "node_degraded", "awaiting_approval", "decision_recorded",
  "run_completed", "run_failed", "run_cancelled",
]);

const state = { config: null, samples: [], run: null, runId: null, source: null, seen: new Set() };

// -- tiny DOM helper ----------------------------------------------------------------------
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "text") el.textContent = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

function show(id, visible = true) { $(id).classList.toggle("hidden", !visible); }
const label = (group, key) => LABELS[group][key] ?? String(key).replaceAll("_", " ");
const fmt = (v) => (v === null || v === undefined || v === "" ? "—" : String(v));
const time = (iso) => new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

// -- API ------------------------------------------------------------------------------------
class ApiError extends Error {
  constructor(body, status) {
    super(body?.message ?? `Request failed (${status})`);
    this.body = body;
    this.status = status;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", ...options });
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(body, response.status);
  return body;
}

function describeError(err) {
  if (!(err instanceof ApiError) || !err.body) return "Could not reach the server. Please try again.";
  const details = (err.body.details ?? []).map((d) => `${d.field}: ${d.message}`).join("; ");
  const ref = err.body.request_id ? ` (ref ${err.body.request_id.slice(0, 8)})` : "";
  return `${err.body.message}${details ? ` ${details}` : ""}${ref}`;
}

function fatal(message) {
  show("start", false);
  show("run", false);
  $("fatal-message").textContent = message;
  show("fatal");
}

// -- start page -----------------------------------------------------------------------------
function renderBanner() {
  const parts = [];
  if (state.config.demo_mode) {
    parts.push("Demo · every document here is synthetic · vendor emails are drafted, never sent");
  }
  if (!state.config.live_llm) {
    parts.push("No model is configured on this server · samples replay recorded responses · uploads reach review without extracted fields");
  }
  $("banner").replaceChildren(...parts.map((p) => h("p", { text: p })));
  show("banner", parts.length > 0);
}

const pad = (n) => String(n).padStart(2, "0");

function renderStart() {
  show("start");
  show("new-run", false);
  $("sample-list").replaceChildren(
    ...state.samples.map((s, i) =>
      h("li", {},
        h("span", { class: "index", text: pad(i + 1) }),
        h("div", {},
          h("h3", { text: s.title }),
          h("p", { text: s.description }),
          h("p", {
            class: "findings",
            text: s.expected_findings.length
              ? `expects: ${s.expected_findings.join(", ")}`
              : "expects: clean match, nothing to review",
          })),
        h("div", { class: "actions" },
          h("button", { class: "button small", type: "button", onclick: (e) => startSample(s.id, e.currentTarget) }, "Run")),
      )),
  );
  const offline = state.samples.some((s) => s.responses_recorded_with === "offline-oracle");
  $("samples-note").textContent = offline
    ? "Model responses are replayed from a recording, so a sample costs nothing to run; everything else runs for real. These recordings come from an offline stand-in, not a real model, so they show how the pipeline behaves, not how good a model is."
    : "Model responses are replayed from a recording, so a sample costs nothing to run. Intake, matching, verification, approval and the audit trail run for real every time.";
  renderHistory();
  const mb = (state.config.max_upload_bytes / (1024 * 1024)).toFixed(0);
  $("upload-limits").textContent = `PDF, Word (.docx), JPG or PNG, up to ${mb} MB per file; PDFs up to ${state.config.max_pages} pages, or ${state.config.max_ocr_pages} if scanned. ${state.config.rate_limit_runs_per_minute} runs per minute per visitor.`;
}

async function startSample(sampleId, button) {
  button.disabled = true;
  try {
    const created = await api(`/api/runs/samples/${encodeURIComponent(sampleId)}`, { method: "POST" });
    openRun(created.run_id, created.notice);
  } catch (err) {
    button.disabled = false;
    $("sample-error").textContent = describeError(err);
  }
}

async function submitUpload(event) {
  event.preventDefault();
  const form = event.currentTarget;
  $("upload-error").textContent = "";
  const data = new FormData();
  for (const input of form.querySelectorAll("input[type=file]")) {
    if (input.files.length) data.append(input.name, input.files[0]);
  }
  if (!data.has("invoice")) {
    $("upload-error").textContent = "Choose at least the invoice.";
    return;
  }
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    const created = await api("/api/runs", { method: "POST", body: data });
    openRun(created.run_id, created.reused ? "These exact documents were already submitted: showing that run." : created.notice);
  } catch (err) {
    $("upload-error").textContent = describeError(err);
  } finally {
    button.disabled = false;
  }
}

// -- recent runs (this browser only) ---------------------------------------------------------
// Kept in localStorage on purpose: run ids are unguessable links, and a server-side list
// would show every visitor everybody's runs.
const HISTORY_KEY = "tally-recon:recent-runs";
const HISTORY_MAX = 15;
const RUN_ID = /^[0-9a-f-]{36}$/i;

function readHistory() {
  try {
    const list = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
    return Array.isArray(list) ? list.filter((e) => e && RUN_ID.test(String(e.id))) : [];
  } catch {
    return [];
  }
}

function writeHistory(list) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, HISTORY_MAX)));
  } catch {
    // storage full or disabled: history is a convenience, never a requirement
  }
}

function remember(run) {
  const list = readHistory();
  const entry = { id: run.run_id, title: runTitle(run), status: run.status, summary: run.summary ?? null };
  const at = list.findIndex((e) => e.id === run.run_id);
  if (at === -1) list.unshift({ ...entry, opened: new Date().toISOString() });
  else list[at] = { ...list[at], ...entry };
  writeHistory(list);
}

const when = (iso) => new Date(iso).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

function renderHistory() {
  const list = readHistory();
  $("history-list").replaceChildren(
    ...list.map((e, i) =>
      h("li", {},
        h("span", { class: "index", text: pad(i + 1) }),
        h("div", {},
          h("a", { href: `/?run=${e.id}`, onclick: (ev) => { ev.preventDefault(); openRun(e.id); } },
            h("h3", { text: e.title || "Run" })),
          h("p", { text: e.summary || label("status", e.status) }),
          h("p", { class: "when", text: `${e.opened ? when(e.opened) : ""} · ${e.id.slice(0, 8)}` })),
        h("div", { class: "actions" }, h("span", { class: `status ${e.status}`, text: label("status", e.status) })),
      )),
  );
  show("history-empty", list.length === 0);
  show("history-clear", list.length > 0);
  refreshHistory(list);
}

let historyRefreshed = false;
async function refreshHistory(list) {
  if (historyRefreshed || !list.length) return; // once per page load is enough
  historyRefreshed = true;
  const kept = [];
  for (const entry of list) {
    try {
      const run = await api(`/api/runs/${entry.id}`);
      kept.push({ ...entry, status: run.status, summary: run.summary ?? null });
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 404)) kept.push(entry); // keep on network errors
    }
  }
  writeHistory(kept);
  if (!state.runId) renderHistory();
}

function clearHistory() {
  writeHistory([]);
  renderHistory();
}

// -- run page -------------------------------------------------------------------------------
function openRun(runId, notice) {
  const url = new URL(window.location.href);
  url.searchParams.set("run", runId);
  if (notice) sessionStorage.setItem(`notice:${runId}`, notice);
  window.history.pushState({}, "", url);
  loadRun(runId);
}

async function loadRun(runId) {
  closeStream();
  window.scrollTo(0, 0);
  state.runId = runId;
  state.seen = new Set();
  $("timeline").replaceChildren();
  show("start", false);
  show("fatal", false);
  show("run");
  show("new-run");
  const notice = sessionStorage.getItem(`notice:${runId}`);
  $("run-notice").textContent = notice ?? "";
  show("run-notice", Boolean(notice));
  try {
    await refresh();
  } catch (err) {
    fatal(err instanceof ApiError && err.status === 404 ? "That run does not exist." : describeError(err));
    return;
  }
  openStream(runId);
}

function openStream(runId) {
  const source = new EventSource(`/api/runs/${runId}/events`);
  state.source = source;
  const onEvent = (msg) => {
    const event = JSON.parse(msg.data);
    if (state.seen.has(event.seq)) return;
    state.seen.add(event.seq);
    addTimeline(event);
    if (REFRESH_EVENTS.has(event.type)) scheduleRefresh();
    if (FINAL_EVENTS.has(event.type)) closeStream(); // otherwise EventSource reconnects forever
  };
  for (const type of ["run_started", "node_started", "node_completed", "node_degraded", "awaiting_approval",
    "decision_recorded", "run_completed", "run_failed", "run_cancelled"]) {
    source.addEventListener(type, onEvent);
  }
}

function closeStream() {
  if (state.source) state.source.close();
  state.source = null;
}

let refreshTimer = null;
function scheduleRefresh() {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(() => refresh().catch(() => {}), 150);
}

async function refresh() {
  const run = await api(`/api/runs/${state.runId}`);
  state.run = run;
  remember(run);
  renderRun(run);
  if (!["running", "pending"].includes(run.status)) loadAudit().catch(() => {});
}

function runTitle(run) {
  const sample = state.samples.find((s) => s.id === run.sample_id);
  return sample ? sample.title : "Uploaded documents";
}

function renderRun(run) {
  $("run-title").textContent = runTitle(run);
  $("run-meta").textContent = `run ${run.run_id}${run.sample_id ? ` · sample ${run.sample_id}` : ""}`;
  const status = $("run-status");
  status.className = `status ${run.status}`;
  status.textContent = label("status", run.status);
  show("cancel-run", ["running", "awaiting_approval"].includes(run.status));
  renderSummary(run);
  renderDocuments(run);
  renderMatch(run);
  renderReview(run);
  renderEmail(run);
  renderErrors(run);
}

function addTimeline(event) {
  const tone = {
    node_completed: "ok", run_completed: "ok", decision_recorded: "human",
    node_degraded: "warn", awaiting_approval: "warn",
    run_failed: "bad", run_cancelled: "bad",
    node_started: "active",
  }[event.type] ?? "";
  // A started node is replaced by its completion so the list reads as progress.
  if (event.type !== "node_started" && event.node) {
    const pending = $("timeline").querySelector(`li[data-running="${CSS.escape(event.node)}"]`);
    if (pending) pending.remove();
  }
  const item = h("li", { class: tone, "data-running": event.type === "node_started" ? event.node : null },
    h("span", { class: "seq", text: pad(event.seq) }),
    h("span", { class: "node", text: timelineActor(event) }),
    h("span", { class: "msg", text: event.message }),
    event.error ? h("span", { class: "code", text: event.error.code }) : null,
    h("time", { datetime: event.at, text: time(event.at) }),
  );
  $("timeline").append(item);
  const card = $("timeline").parentElement; // scroll the timeline itself, never the page
  card.scrollTop = card.scrollHeight;
}

function timelineActor(event) {
  if (event.type === "decision_recorded") return "reviewer";
  if (event.type.startsWith("run_") || !event.node) return "run";
  return event.node; // the agent's real name, as in the logs and the audit trail
}

function renderSummary(run) {
  $("summary-card").hidden = !run.summary;
  $("summary").textContent = run.summary ?? "";
  const u = run.usage;
  const cost = Number(u.cost_usd);
  $("usage").replaceChildren(
    ...[
      ["Model calls", u.calls],
      ["Input tokens", u.input_tokens.toLocaleString()],
      ["Output tokens", u.output_tokens.toLocaleString()],
      ["Model cost", cost === 0 && run.sample_id ? "$0 (replayed)" : `$${cost.toFixed(4)}`],
    ].map(([k, v]) => h("div", {}, h("dt", { text: k }), h("dd", { text: String(v) }))),
  );
}

const HEADER_FIELDS = {
  purchase_order: [["po_number", "PO number"], ["po_date", "Date"], ["vendor_name", "Vendor"], ["total", "Total"]],
  invoice: [["invoice_number", "Invoice no."], ["invoice_date", "Date"], ["vendor_name", "Vendor"], ["po_number", "PO ref."], ["total", "Total"]],
  goods_receipt: [["grn_number", "GRN no."], ["received_date", "Received"], ["vendor_name", "Vendor"], ["po_number", "PO ref."]],
};

function renderDocuments(run) {
  if (!run.documents.length) return;
  const extractions = Object.fromEntries(run.extractions.map((e) => [e.doc_type, e]));
  $("documents").replaceChildren(
    ...run.documents.map((doc) => {
      const outcome = extractions[doc.doc_type];
      const parsed = outcome?.document;
      let badge;
      if (doc.error) badge = h("span", { class: "tag bad", text: "rejected" });
      else if (outcome?.error) badge = h("span", { class: "tag bad", text: "not extracted" });
      else if (parsed) badge = h("span", { class: "tag ok", text: "extracted" });
      else badge = h("span", { class: "tag", text: "accepted" });
      const fields = parsed
        ? h("dl", { class: "kv" },
          (HEADER_FIELDS[doc.doc_type] ?? []).flatMap(([key, name]) => {
            let value = parsed[key];
            if (key === "total" && value) value = `${value} ${parsed.currency ?? ""}`.trim();
            const low = ["low", "medium"].includes(parsed.field_confidence?.[key]);
            return [h("dt", { text: name }),
              h("dd", {}, h("span", { class: low ? "low-confidence" : null, title: low ? `Model confidence: ${parsed.field_confidence[key]}` : null, text: fmt(value) }))];
          }),
          h("dt", { text: "Lines" }), h("dd", { text: String(parsed.line_items.length) }))
        : null;
      const redacted = Object.entries(doc.redacted ?? {});
      return h("article", { class: "doc" },
        h("header", {}, h("h3", { text: label("docs", doc.doc_type) }), badge),
        h("div", { class: "filename", text: doc.page_count ? `${doc.filename} · ${doc.page_count} page(s)` : doc.filename }),
        fields,
        doc.error ? h("p", { class: "alert bad", text: doc.error.message }) : null,
        outcome?.error ? h("p", { class: "alert bad", text: outcome.error.message }) : null,
        redacted.length ? h("p", { class: "alert", text: `Redacted before the model saw it: ${redacted.map(([k, n]) => `${n} ${k.replaceAll("_", " ")}`).join(", ")}` }) : null,
        doc.ocr ? h("p", { class: "alert", text: `Read from an image (${doc.ocr.confidence}% average reading confidence). Check the values against the original.` }) : null,
        doc.injection_rules.length ? h("p", { class: "alert bad", text: "Contains text addressed to an AI. It was removed before extraction and flagged for review." }) : null,
      );
    }),
  );
}

function renderMatch(run) {
  const m = run.match;
  if (!m) return;
  const statusText = { clean: "Clean match", exceptions: "Exceptions found", incomplete: "Incomplete: some documents could not be used" }[m.status] ?? m.status;
  const rows = m.line_matches.map((lm) =>
    h("tr", { class: lm.status },
      h("td", { class: "mono", text: fmt(lm.line.sku) }),
      h("td", { class: "num", text: fmt(lm.ordered_qty) }),
      h("td", { class: "num", text: fmt(lm.received_qty) }),
      h("td", { class: "num", text: fmt(lm.billed_qty) }),
      h("td", { class: "num", text: fmt(lm.po_unit_price) }),
      h("td", { class: "num", text: fmt(lm.invoice_unit_price) }),
      h("td", {}, h("span", { class: `tag ${lm.status === "matched" ? "ok" : lm.status === "discrepancy" ? "warn" : "bad"}`, text: lm.status })),
    ));
  const tol = m.tolerances;
  $("match").replaceChildren(
    h("p", { class: "match-line" }, h("strong", { text: statusText }), " · ",
      h("span", { class: "muted", text: `${m.discrepancies.length} finding(s). Price tolerance ±${tol.price_pct}%; ${Number(tol.quantity_abs) === 0 ? "quantities must match exactly" : `quantity tolerance ${tol.quantity_abs}`}.` })),
    rows.length
      ? h("div", { class: "table-wrap" }, h("table", { class: "table" },
        h("thead", {}, h("tr", {},
          h("th", { text: "SKU" }),
          ["Ordered", "Received", "Billed", "PO price", "Invoice price"].map((t) => h("th", { class: "num", text: t })),
          h("th", { text: "" }))),
        h("tbody", {}, rows)))
      : h("p", { class: "muted", text: "No line items could be compared." }),
  );
}

function renderReview(run) {
  const items = run.review_items;
  const decisions = Object.fromEntries(run.decisions.map((d) => [d.discrepancy_id, d]));
  const awaiting = run.status === "awaiting_approval";
  if (!items.length) {
    if (run.match) $("review").replaceChildren(h("p", { class: "muted", text: run.match.status === "clean" ? "Nothing to review: every line matched." : "No review items." }));
    show("finalize-row", false);
    $("review-progress").textContent = "";
    return;
  }
  $("review").replaceChildren(...items.map((item) => reviewCard(item, decisions[item.discrepancy.id], awaiting, run)));
  const decided = items.filter((i) => decisions[i.discrepancy.id]).length;
  $("review-progress").textContent = `${decided} of ${items.length} decided`;
  show("finalize-row", awaiting);
  $("finalize").disabled = decided < items.length;
}

const LINE_FIELDS = [["sku", "SKU"], ["description", "Description"], ["quantity", "Qty"], ["unit_price", "Unit price"], ["line_total", "Line total"]];
const EXTRA_FIELDS = [["currency", "Currency"], ["subtotal", "Subtotal"], ["tax_amount", "Tax"]];

// Everything read from a photo or scan, so the reviewer can compare it with the original.
function scannedValues(item, run) {
  const name = item.discrepancy.facts.find((f) => f.key === "document")?.value ?? "";
  const docType = name.replaceAll(" ", "_");
  const doc = run.extractions.find((e) => e.doc_type === docType)?.document;
  if (!doc) return null;
  const header = [...HEADER_FIELDS[docType], ...EXTRA_FIELDS.filter(([key]) => key in doc)];
  const columns = LINE_FIELDS.filter(([key]) => doc.line_items.some((line) => line[key] !== null));
  const numeric = (key) => (["sku", "description"].includes(key) ? null : "num");
  return h("div", { class: "scan-values" },
    h("dl", { class: "kv" }, header.flatMap(([key, text]) => [h("dt", { text }), h("dd", { text: fmt(doc[key]) })])),
    h("div", { class: "table-wrap" }, h("table", { class: "table" },
      h("thead", {}, h("tr", {}, columns.map(([key, text]) => h("th", { class: numeric(key), text })))),
      h("tbody", {}, doc.line_items.map((line) =>
        h("tr", {}, columns.map(([key]) => h("td", { class: key === "sku" ? "mono" : numeric(key), text: fmt(line[key]) }))))))));
}

function reviewCard(item, decision, editable, run) {
  const scan = item.discrepancy.type === "read_from_image";
  const d = item.discrepancy;
  const a = item.analysis;
  const facts = h("details", { class: "facts" },
    h("summary", { text: `Matcher facts (${d.facts.length})` }),
    h("table", { class: "table" }, h("tbody", {},
      d.facts.map((f) => h("tr", {}, h("td", { class: "mono", text: f.key }), h("td", { text: f.value }))))));
  const analysis = a
    ? h("div", { class: "analysis" },
      h("span", { class: "label", text: scan ? "Your check" : "Model's explanation · checked against the matcher's numbers" }),
      h("p", { text: a.explanation }),
      scan ? null : h("p", {}, h("strong", { text: "Recommends: " }), label("actions", a.recommended_action)))
    : h("div", { class: "analysis missing" },
      h("span", { class: "label", text: "No checked explanation" }),
      h("p", { text: item.failure_reason ?? "The explanation could not be verified, so only the matcher's facts are shown." }));
  const card = h("article", { class: `review-item${decision ? " decided" : ""}` },
    h("header", {},
      h("h3", { text: label("types", d.type) }),
      a ? h("span", { class: `tag ${{ high: "bad", medium: "warn", low: "" }[a.severity] ?? ""}`, text: `${a.severity} severity` }) : null,
      d.line?.sku ? h("span", { class: "chip mono", text: d.line.sku }) : null),
    h("p", { class: "matcher", text: d.summary }),
    scan ? scannedValues(item, run) : null,
    analysis,
    facts,
  );
  if (decision) {
    card.append(h("p", { class: "saved", text: `Decision: ${decision.choice} → ${label("outcomes", decision.outcome)}${decision.comment ? ` · “${decision.comment}”` : ""}` }));
  }
  if (editable) card.append(decisionControls(item, decision));
  return card;
}

function decisionControls(item, decision) {
  const id = item.discrepancy.id;
  const scan = item.discrepancy.type === "read_from_image";
  const box = h("div");
  const error = h("span", { class: "form-error", role: "alert" });
  const overridePanel = h("div", { class: `override${decision?.choice === "override" ? "" : " hidden"}` });
  const select = h("select", { "aria-label": "Final action" },
    Object.entries(LABELS.actions).filter(([value]) => !(scan && value === "approve")).map(([value, text]) =>
      h("option", { value, text, selected: decision?.override_action === value })));
  const comment = h("textarea", { placeholder: scan ? "Which value is wrong? (required)" : "Why are you overriding? (required)", maxlength: "1000", "aria-label": "Override comment" });
  comment.value = decision?.comment ?? "";
  const save = async (body) => {
    error.textContent = "";
    try {
      await api(`/api/runs/${state.runId}/decisions/${id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      await refresh();
    } catch (err) {
      error.textContent = describeError(err);
    }
  };
  const approve = h("button", {
    class: `button small${decision?.choice === "approve" ? " selected" : ""}`, type: "button",
    disabled: !item.analysis, title: item.analysis ? "Accept the recommended action" : "No verified recommendation to approve",
    onclick: () => save({ choice: "approve" }),
  }, scan ? "Confirm: values match the original" : item.analysis ? `Approve: ${label("actions", item.analysis.recommended_action).toLowerCase()}` : "Approve");
  const reject = h("button", {
    class: `button small${decision?.choice === "reject" ? " selected" : ""}`, type: "button",
    title: "Dismiss this exception as a false positive", onclick: () => save({ choice: "reject" }),
  }, "Reject (false positive)");
  const override = h("button", {
    class: `button small${decision?.choice === "override" ? " selected" : ""}`, type: "button",
    onclick: () => overridePanel.classList.toggle("hidden"),
  }, scan ? "A value is wrong…" : "Override…");
  overridePanel.append(select, comment, h("div", {},
    h("button", {
      class: "button small primary", type: "button",
      onclick: () => {
        if (!comment.value.trim()) { error.textContent = "A comment is required to override."; return; }
        save({ choice: "override", override_action: select.value, comment: comment.value.trim() });
      },
    }, "Save override")));
  box.append(h("div", { class: "decision" }, approve, scan ? null : reject, override, error), overridePanel);
  return box;
}

function renderEmail(run) {
  const draft = run.email_draft;
  $("email-card").hidden = !draft;
  if (!draft) return;
  $("email-meta").textContent = draft.generated_by === "llm"
    ? `Written by the AI from verified facts${draft.vendor_name ? ` for ${draft.vendor_name}` : ""}.`
    : `Built from a fixed template. ${draft.fallback_reason ?? "The AI draft was unavailable."}`;
  $("email-subject").textContent = draft.subject;
  $("email-body").textContent = draft.body;
}

function renderErrors(run) {
  const items = run.errors.map((e) =>
    h("li", {}, h("strong", { text: `${label("nodes", e.node)}: ` }), `${e.error.message} `,
      h("span", { class: "muted small", text: `(${e.error.code})` })));
  $("errors-card").hidden = items.length === 0;
  $("errors").replaceChildren(...items);
}

async function loadAudit() {
  const audit = await api(`/api/runs/${state.runId}/audit`);
  $("audit-state").textContent = `${audit.records.length} records · ${audit.chain_intact ? "hash chain verified" : `chain broken at #${audit.first_broken_seq}`}`;
  $("audit").replaceChildren(
    h("thead", {}, h("tr", {}, ["#", "Time", "Actor", "Step", "Action", "Summary", "Hash"].map((t) => h("th", { text: t })))),
    h("tbody", {}, audit.records.map((r) => h("tr", {},
      h("td", { class: "num", text: String(r.seq) }),
      h("td", { text: time(r.occurred_at) }),
      h("td", { class: "mono", text: r.actor }),
      h("td", { text: label("nodes", r.node) }),
      h("td", { text: r.action }),
      h("td", { text: r.output_summary }),
      h("td", { class: "mono", title: r.record_hash, text: r.record_hash.slice(0, 10) })))),
  );
}

// -- wiring -----------------------------------------------------------------------------------
async function finalize() {
  $("finalize").disabled = true;
  $("finalize-error").textContent = "";
  try {
    await api(`/api/runs/${state.runId}/finalize`, { method: "POST" });
    if (!state.source) openStream(state.runId);
    await refresh();
  } catch (err) {
    $("finalize-error").textContent = describeError(err);
    $("finalize").disabled = false;
  }
}

async function cancelRun() {
  if (!window.confirm("Cancel this run? It cannot be resumed.")) return;
  try {
    await api(`/api/runs/${state.runId}/cancel`, { method: "POST" });
    await refresh();
  } catch (err) {
    $("finalize-error").textContent = describeError(err);
  }
}

async function copyEmail() {
  const text = `${$("email-subject").textContent}\n\n${$("email-body").textContent}`;
  try {
    await navigator.clipboard.writeText(text);
    $("copy-email").textContent = "Copied";
  } catch {
    $("copy-email").textContent = "Copy failed";
  }
  setTimeout(() => { $("copy-email").textContent = "Copy to clipboard"; }, 1500);
}

function route() {
  const runId = new URL(window.location.href).searchParams.get("run");
  if (runId && /^[0-9a-f-]{36}$/i.test(runId)) loadRun(runId);
  else {
    closeStream();
    state.runId = null;
    show("run", false);
    show("fatal", false);
    renderStart();
    // The page was hidden when the browser resolved the #anchor, so go there now.
    const target = window.location.hash && document.getElementById(window.location.hash.slice(1));
    if (target) target.scrollIntoView();
  }
}

async function main() {
  $("upload-form").addEventListener("submit", submitUpload);
  $("finalize").addEventListener("click", finalize);
  $("cancel-run").addEventListener("click", cancelRun);
  $("copy-email").addEventListener("click", copyEmail);
  $("history-clear").addEventListener("click", clearHistory);
  window.addEventListener("popstate", route);
  try {
    [state.config, state.samples] = await Promise.all([api("/api/config"), api("/api/samples")]);
  } catch (err) {
    fatal(describeError(err));
    return;
  }
  renderBanner();
  route();
}

main();
