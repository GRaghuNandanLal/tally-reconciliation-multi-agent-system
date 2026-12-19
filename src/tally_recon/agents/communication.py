"""Communication Agent: drafts (never sends) the vendor follow-up email.

The LLM draft is checked with the same citation and number rules as the analyst; if the
LLM is unavailable or its draft fails the check, a deterministic template built only from
matcher facts is used instead. There is no code path that sends anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import structlog

from tally_recon.agents.verifier import check_text
from tally_recon.errors import BudgetExceededError, ErrorInfo, LLMError
from tally_recon.llm.base import LLMRequest, StructuredLLM
from tally_recon.llm.prompts import email_prompt
from tally_recon.schemas.common import LLMUsage
from tally_recon.schemas.documents import Invoice
from tally_recon.schemas.llm import LLMEmailDraft
from tally_recon.schemas.matching import Fact, FactKind
from tally_recon.schemas.review import ApprovalDecision, CitedFact, FinalOutcome, ReviewItem
from tally_recon.schemas.run import EmailDraft

log = structlog.get_logger(__name__)

NODE = "communication"
SUBJECT_MAX, BODY_MAX = 150, 4000

ACTION_TEXT = {
    FinalOutcome.HELD: (
        "We are holding payment until you clarify this or send supporting documents."
    ),
    FinalOutcome.REJECTED: (
        "We cannot process the invoice as issued; please send a corrected invoice."
    ),
    FinalOutcome.CREDIT_NOTE_REQUESTED: "Please issue a credit note for the difference.",
}
ACTION_NAME = {
    FinalOutcome.HELD: "hold",
    FinalOutcome.REJECTED: "reject",
    FinalOutcome.CREDIT_NOTE_REQUESTED: "request_credit_note",
}


@dataclass(frozen=True)
class DraftOutcome:
    draft: EmailDraft
    usage: LLMUsage
    error: ErrorInfo | None = None
    """Set when the LLM failed and the template was used."""
    model: str | None = None


def header_facts(invoice: Invoice | None) -> dict[str, Fact]:
    """Invoice identifiers the email may quote (all read from the invoice itself)."""
    if invoice is None:
        return {}
    candidates: list[tuple[str, object, FactKind]] = [
        ("invoice.invoice_number", invoice.invoice_number, FactKind.TEXT),
        ("invoice.po_number", invoice.po_number, FactKind.TEXT),
        ("invoice.invoice_date", invoice.invoice_date, FactKind.DATE),
        ("invoice.currency", invoice.currency, FactKind.CURRENCY),
        ("invoice.total", invoice.total, FactKind.AMOUNT),
    ]
    facts = {}
    for key, value, kind in candidates:
        if value is None:
            continue
        text = value.isoformat() if hasattr(value, "isoformat") else str(value)
        if kind is FactKind.AMOUNT:
            text = f"{value:.2f}"
        facts[key] = Fact(key=key, value=text[:120], kind=kind)
    return facts


def item_facts(items: Sequence[tuple[ReviewItem, ApprovalDecision]]) -> dict[str, Fact]:
    """Each item's facts, namespaced ``item<n>.<key>`` so keys stay unique."""
    facts = {}
    for n, (item, _) in enumerate(items, start=1):
        for fact in item.discrepancy.facts:
            key = f"item{n}.{fact.key}"
            facts[key] = fact.model_copy(update={"key": key})
    return facts


def template_draft(
    items: Sequence[tuple[ReviewItem, ApprovalDecision]],
    invoice: Invoice | None,
    *,
    reason: str | None,
) -> EmailDraft:
    """Deterministic fallback: matcher summaries plus the requested action, nothing else."""
    vendor = invoice.vendor_name if invoice else None
    number = invoice.invoice_number if invoice and invoice.invoice_number else "your invoice"
    reference = f"invoice {number}" if invoice and invoice.invoice_number else "your invoice"
    po = f" (our purchase order {invoice.po_number})" if invoice and invoice.po_number else ""
    subject = f"Invoice {number}: {len(items)} item(s) need your attention"[:SUBJECT_MAX]
    opening = (
        f"Dear {vendor or 'Supplier'},\n\nWe have reviewed {reference}{po} and need your "
        "help with the following:\n"
    )
    closing = (
        "\nPlease reply to this email with the requested clarification or documents. We will "
        "continue processing the invoice once these points are resolved.\n\nRegards,\n"
        "Accounts Payable"
    )
    lines: list[str] = []
    for n, (item, decision) in enumerate(items, start=1):
        line = f"\n{n}. {item.discrepancy.summary} {ACTION_TEXT[decision.outcome]}"
        if len(opening) + len("".join(lines)) + len(line) + len(closing) + 40 > BODY_MAX:
            lines.append(f"\n... and {len(items) - n + 1} more item(s); details to follow.")
            break
        lines.append(line)
    return EmailDraft(
        vendor_name=vendor,
        subject=subject,
        body=opening + "".join(lines) + "\n" + closing,
        discrepancy_ids=tuple(item.discrepancy.id for item, _ in items),
        generated_by="template",
        fallback_reason=reason,
    )


def _prompt_context(
    items: Sequence[tuple[ReviewItem, ApprovalDecision]], invoice: Invoice | None
) -> dict[str, object]:
    namespaced = item_facts(items)
    return {
        "supplier": invoice.vendor_name if invoice else None,
        "invoice": {key: fact.value for key, fact in header_facts(invoice).items()},
        "items": [
            {
                "item": n,
                "action": ACTION_NAME[decision.outcome],
                "problem": item.discrepancy.summary,
                "facts": {k: f.value for k, f in namespaced.items() if k.startswith(f"item{n}.")},
            }
            for n, (item, decision) in enumerate(items, start=1)
        ],
    }


def email_nonce_seed(items: Sequence[tuple[ReviewItem, ApprovalDecision]]) -> str:
    """Seed for the facts fence. Discrepancy ids are content hashes, so a document cannot
    contain them (cannot forge the closing fence), and the same items always give the
    same prompt (which lets demo samples replay recorded responses)."""
    return "email|" + "|".join(sorted(item.discrepancy.id for item, _ in items))


async def draft_email(
    items: Sequence[tuple[ReviewItem, ApprovalDecision]],
    invoice: Invoice | None,
    llm: StructuredLLM,
    *,
    nonce_seed: str,
) -> DraftOutcome:
    if not items:
        raise ValueError("no follow-up items to email about")  # caller bug
    system, user = email_prompt(context=_prompt_context(items, invoice), nonce_seed=nonce_seed)
    usage = LLMUsage()
    try:
        response = await llm.complete(
            LLMRequest(schema=LLMEmailDraft, system=system, user=user, node=NODE)
        )
    except (LLMError, BudgetExceededError) as exc:
        log.warning("communication.llm_failed", code=exc.code, detail=exc.detail)
        reason = "The AI drafting service was unavailable; this draft was built from a template."
        return DraftOutcome(template_draft(items, invoice, reason=reason), usage, exc.to_info())

    usage, wire = response.usage, response.parsed
    facts = {**header_facts(invoice), **item_facts(items)}
    if invoice and invoice.vendor_name:
        facts["supplier"] = Fact(
            key="supplier", value=invoice.vendor_name[:120], kind=FactKind.TEXT
        )
    cited = [CitedFact(key=c.key, value=c.value) for c in wire.cited_facts]
    issues = check_text(f"{wire.subject}\n{wire.body}", cited, facts)
    if issues or not wire.subject.strip() or not wire.body.strip():
        log.warning("communication.draft_rejected", issues=[i.kind.value for i in issues])
        reason = (
            "The AI draft quoted a value that could not be verified; this draft was built "
            "from a template."
        )
        return DraftOutcome(
            template_draft(items, invoice, reason=reason), usage, model=response.model
        )
    draft = EmailDraft(
        vendor_name=invoice.vendor_name if invoice else None,
        subject=wire.subject.strip()[:SUBJECT_MAX],
        body=wire.body.strip()[:BODY_MAX],
        discrepancy_ids=tuple(item.discrepancy.id for item, _ in items),
        generated_by="llm",
    )
    return DraftOutcome(draft, usage, model=response.model)
