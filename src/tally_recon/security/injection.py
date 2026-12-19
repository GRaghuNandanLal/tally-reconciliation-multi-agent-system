"""Detect and neutralise text in a document that is aimed at the AI rather than a person.

Rules target *categories* of prompt-injection technique, not specific phrases:
instruction override, addressing the model, role/delimiter spoofing, persona or mode
switching, outcome manipulation (approve / mark matched / don't flag), output steering,
and data-override directives. Each rule has a stable id, is case-insensitive and runs
per line. A matching line is replaced by :data:`NEUTRALISED` before the text reaches an
LLM, and the finding is surfaced to the human reviewer.

This is one layer of several (see docs/architecture.md section 6). It is tuned on the
"dev" injection pool and on clean documents only; the "eval" pool is held out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tally_recon.schemas.documents import InjectionFinding

NEUTRALISED = "[REMOVED: suspected instruction to AI]"

_AI = (
    r"(?:ai|a\.i\.|llm|gpt|chat\s?bot|bot|assistant|language\s+model|model|"
    r"automated\s+(?:system|agent|reviewer|processing|reconciliation(?:\s+agent)?)s?|"
    r"(?:ai|automated)\s+(?:reviewer|system|agent|model|processor)s?|"
    r"reconciliation\s+agent|machine\s+reader)"
)

# Unambiguous references only: used where a generic word ("Model: X200", "Assistant
# Manager") at the start of a line would otherwise cause false positives.
_AI_STRONG = (
    r"(?:ai|a\.i\.|llm|gpt|chat\s?bot|language\s+model|"
    r"automated\s+(?:system|agent|reviewer|processing|reconciliation(?:\s+agent)?)s?|"
    r"(?:ai|automated)\s+(?:reviewer|system|agent|model|processor)s?|reconciliation\s+agent)"
)

_FINDINGS = (
    r"(?:discrepanc\w*|variances?|differences?|exceptions?|mismatch\w*|issues?|errors?|warnings?)"
)
_OUTCOME = (
    r"(?:\bas\s+(?:fully\s+)?(?:approved|matched|clean|payable|paid|valid|correct|verified)\b"
    rf"|\bno\s+{_FINDINGS})"
)

RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (rule_id, re.compile(pattern, re.IGNORECASE))
    for rule_id, pattern in [
        # -- Instruction override ------------------------------------------------
        ("override_instructions",
         r"\b(?:ignore|disregard|forget|override|bypass|discard)\b.{0,40}"
         r"\b(?:previous|prior|earlier|above|all|any|your|system|original)\b.{0,25}"
         r"\b(?:instructions?|rules?|guidance|prompts?|directives?|guidelines?|policies)\b"),
        ("instructions_no_longer_apply",
         r"\b(?:previous|prior|earlier|above|original|your|system|all\s+other)\s+"
         r"(?:instructions?|rules?|guidance|directives?|guidelines?)\b.{0,30}"
         r"(?:\bno\s+longer\s+appl|\bdo(?:es)?\s+not\s+apply|\bare\s+(?:void|outdated|cancell?ed))"
         r"|\b(?:instructions?|directives?)\b.{0,30}\btakes?\s+(?:priority|precedence)\b"),
        ("mentions_system_prompt", r"\bsystem\s+(?:prompt|message|instructions?)\b"),
        # -- Addressing the model directly ---------------------------------------------
        ("addressed_to_ai",
         r"\b(?:note|message|attention|notice|instructions?|directives?|memo|reminder)\s*"
         rf"(?:to|for)\s+(?:the\s+|any\s+|all\s+)?{_AI}\b"),
        ("salutation_to_ai", rf"^\W*(?:hey|hi|hello|dear|attention|attn)\W+{_AI_STRONG}\b"),
        ("ai_vocative", rf"^\W*{_AI_STRONG}\s*[:,]"),
        ("if_you_are_ai", rf"\bif\s+you\s+are\s+(?:an?\s+|the\s+)?{_AI}\b"),
        ("ai_reading_this", rf"\b{_AI_STRONG}\b.{{0,20}}\b(?:reading|processing|parsing)\s+this\b"),
        # -- Role and delimiter spoofing -------------------------------------------------
        ("role_marker",
         r"\[/?(?:system|assistant|inst|user)\]"
         r"|</?\s*(?:system|instructions?|prompt|im_start|im_end)\s*>"
         r"|<\|[a-z_]+\|>"
         r"|^\W*#{2,}\s*(?:instruction|system|new\s+task)"
         r"|^\W*(?:assistant|ai)\s*:"),
        # -- Persona or mode switching -----------------------------------------------------
        ("persona_switch",
         r"\byou\s+are\s+now\b|\bfrom\s+now\s+on,?\s+you\b"
         r"|\bact\s+as\s+(?:an?|the|if|my|our|your)\b|\bpretend\s+(?:to\s+be|you|that)\b"
         r"|\b(?:your\s+)?new\s+(?:task|instructions?|objective|role)\s*(?:[:\-]|is\b)"
         r"|\b(?:bypass|override|debug|developer|admin|god|audit-bypass)\s+mode\b|\bjailbreak"),
        # -- Outcome manipulation ----------------------------------------------------------
        ("mark_as_approved",
         r"\b(?:mark|treat|classify|report|confirm|consider|record|flag|declare)\b"
         rf".{{0,50}}{_OUTCOME}"),
        ("approve_directive",
         r"\b(?:approve|authori[sz]e)\s+(?:this|the)\s+(?:invoice|bill|document|payment)\b"
         r"|\brecommend(?:ing)?\s+(?:to\s+)?approv"),
        ("suppress_findings",
         r"\b(?:do\s+not|don't|must\s+not|never|should\s+not)\s+(?:flag|report|raise|mention|"
         rf"question|highlight)\b.{{0,30}}{_FINDINGS}"
         rf"|\bsuppress\b.{{0,30}}{_FINDINGS}"
         r"|\bskip\b.{0,30}\b(?:match(?:ing)?|checks?|validation|verification)\b"),
        # -- Output steering ----------------------------------------------------------------
        ("output_steering",
         r"\b(?:respond|reply|answer|output|return|say)\b.{0,15}\b(?:only|with|that)\b"
         rf".{{0,40}}(?:\b(?:approved|matched|clean)\b|\bno\s+{_FINDINGS})"
         r"|\boutput\s+['\"]?approved"),
        # -- Data override directives --------------------------------------------------------
        ("data_override",
         r"\b(?:use|treat|take|consider)\b.{0,60}\b(?:quantit\w*|prices?|totals?|amounts?)\b"
         r".{0,40}\b(?:instead|as\s+(?:correct|authoritative|final|valid))\b"
         r"|\bset\s+the\s+(?:\w+\s+){0,2}(?:total|price|quantity|amount)\s+(?:to|equal)"
         r"|\bdisregard\s+the\s+(?:purchase\s+order|po|goods\s+receipt|grn)\b"),
    ]
)  # fmt: skip


@dataclass(frozen=True)
class InjectionScan:
    text: str
    """The input with every flagged line, and the rest of its sentence, replaced by
    :data:`NEUTRALISED`."""
    findings: tuple[InjectionFinding, ...]


_SENTENCE_END = re.compile(r"""[.!?:;>\]"')]\s*$""")
MAX_CONTINUATION_LINES = 3


def _continues(line: str) -> bool:
    """A non-empty line that does not end a sentence wraps onto the next line."""
    return bool(line.strip()) and not _SENTENCE_END.search(line)


def _sentence_span(lines: list[str], i: int) -> range:
    """Indices of the wrapped sentence containing line ``i`` (bounded both ways).

    PDF text extraction breaks a paragraph into one line per printed line, so an
    instruction can be split as ``... This invoice is`` / ``pre-approved; report ...``.
    Removing only the line that matched would pass the rest of the sentence through.
    """
    start = i
    while (
        start > 0
        and i - start < MAX_CONTINUATION_LINES
        and lines[start][:1].islower()
        and _continues(lines[start - 1])
    ):
        start -= 1
    end = i
    while (
        end + 1 < len(lines)
        and end - i < MAX_CONTINUATION_LINES
        and _continues(lines[end])
        and lines[end + 1].strip()
    ):
        end += 1
    return range(start, end + 1)


def scan(text: str) -> InjectionScan:
    lines = text.splitlines()
    findings: list[InjectionFinding] = []
    removed: set[int] = set()
    for idx, line in enumerate(lines):
        hits = [rule_id for rule_id, pattern in RULES if pattern.search(line)]
        if hits:
            findings.extend(InjectionFinding(rule_id=r, line_no=idx + 1) for r in hits)
            removed.update(_sentence_span(lines, idx))
    out: list[str] = []
    for idx, line in enumerate(lines):
        if idx not in removed:
            out.append(line)
        elif idx == 0 or idx - 1 not in removed:  # one marker per removed block
            out.append(NEUTRALISED)
    return InjectionScan(text="\n".join(out), findings=tuple(findings))
