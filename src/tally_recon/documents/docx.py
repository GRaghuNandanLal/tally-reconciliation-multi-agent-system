"""Validate an uploaded Word document (.docx) and extract its text. No LLM.

A .docx is a zip of XML parts. Only the parts that hold visible text are read, in
memory, with a hard cap on how much may be unpacked. Nothing is written to disk, no
external link is followed, macros are refused, and any DTD is refused (so there are no
entities to expand).

What reaches the model is what a person sees: tracked deletions, comments and field
codes are left out, and hidden-formatted text is returned separately so it can still be
screened for instructions aimed at the AI.
"""

from __future__ import annotations

import io
import posixpath
import re
import struct
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NoReturn
from xml.parsers import expat

from tally_recon.documents.base import DocumentLimits, DocumentText, check_size, check_text
from tally_recon.errors import (
    CorruptDocumentError,
    EncryptedDocumentError,
    UnsupportedDocumentTypeError,
)

ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy .doc, or a password-protected .docx
MAX_UNPACKED_BYTES = 10 * 1024 * 1024
MAX_ENTRIES = 2_000

_CONTENT_TYPES = "[Content_Types].xml"
_DOCX_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
_ENCRYPTED_STREAM = "EncryptedPackage".encode("utf-16-le")
_USE_DOCX = "Only PDF and Word (.docx) files are supported. Save this file as .docx or PDF."

_PREFIXES = {
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main": "w",
    "http://purl.oclc.org/ooxml/wordprocessingml/main": "w",  # "Strict" documents
    "http://schemas.openxmlformats.org/markup-compatibility/2006": "mc",
}
# Moved-away text is still in the file; Fallback repeats the content of its Choice.
_SKIPPED = frozenset({"w:moveFrom", "mc:Fallback"})
_RUN_CHARS = {"w:tab": "  ", "w:ptab": "  ", "w:br": "\n", "w:cr": "\n", "w:noBreakHyphen": "-"}
_OFF = frozenset({"0", "false", "off"})
_BLANK_RUN = re.compile(r"\n{3,}")

type Attrs = dict[str, str]


def reject_ole(data: bytes) -> NoReturn:
    if _ENCRYPTED_STREAM in data:
        raise EncryptedDocumentError("encrypted office document")
    raise UnsupportedDocumentTypeError("legacy office format", message=_USE_DOCX)


def read_docx(data: bytes, limits: DocumentLimits) -> DocumentText:
    check_size(data, limits)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            visible, hidden = _Package(archive).text()
    except zipfile.BadZipFile as exc:
        if b"word/" in data:
            raise CorruptDocumentError("damaged zip container") from exc
        raise UnsupportedDocumentTypeError("zip data, not a Word document") from exc
    except (expat.ExpatError, zlib.error, struct.error, EOFError, ValueError) as exc:
        raise CorruptDocumentError(f"parser failure: {type(exc).__name__}") from exc
    return DocumentText(page_count=0, text=check_text(visible, limits), hidden_text=hidden)


# --------------------------------------------------------------------------- #
# The zip package
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Relation:
    kind: str  # last segment of the relationship type: "header", "styles" ...
    target: str


class _Package:
    def __init__(self, archive: zipfile.ZipFile) -> None:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES:
            raise CorruptDocumentError(f"zip entries={len(entries)} max={MAX_ENTRIES}")
        self._archive = archive
        self._entries = {e.filename: e for e in entries}
        if len(self._entries) != len(entries):  # readers disagree about which copy wins
            raise CorruptDocumentError("duplicate zip entry names")
        self._remaining = MAX_UNPACKED_BYTES

    def text(self) -> tuple[str, str]:
        if _CONTENT_TYPES not in self._entries:
            raise UnsupportedDocumentTypeError("zip data, not an office document")
        main = next(
            (r.target for r in self._relations("") if r.kind == "officeDocument"),
            "word/document.xml",
        )
        if self._content_type(main) != _DOCX_MAIN:  # spreadsheets, macro-enabled files ...
            raise UnsupportedDocumentTypeError("office file, not a .docx", message=_USE_DOCX)

        relations = self._relations(main)
        if any(r.kind == "aFChunk" for r in relations):  # its text would be silently missed
            raise UnsupportedDocumentTypeError("embedded foreign content", message=_USE_DOCX)

        def parts(*kinds: str) -> list[str]:
            return [r.target for r in relations if r.kind in kinds and r.target in self._entries]

        hidden_styles: frozenset[str] = frozenset()
        for styles in parts("styles")[:1]:
            hidden_styles = _hidden_styles(self._read(styles))

        visible: list[str] = []
        hidden: list[str] = []
        order = [*parts("header"), main, *parts("footnotes", "endnotes"), *parts("footer")]
        for name in order:
            collector = _TextCollector(hidden_styles)
            _parse(self._read(name), collector.start, collector.end, collector.chars)
            block = _BLANK_RUN.sub("\n\n", "\n".join(collector.lines)).strip()
            if block and block not in visible:  # first/odd/even headers often repeat
                visible.append(block)
            hidden.extend(collector.hidden_lines)
        return "\n\n".join(visible), "\n".join(hidden)

    def _read(self, name: str) -> bytes:
        entry = self._entries.get(name)
        if entry is None:
            raise CorruptDocumentError("a required part is missing")
        if entry.flag_bits & 0x1:
            raise EncryptedDocumentError("encrypted zip entry")
        if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise CorruptDocumentError(f"zip compression={entry.compress_type}")
        # Declared sizes can lie, so the cap applies to the bytes actually unpacked.
        with self._archive.open(entry) as stream:
            content = stream.read(self._remaining + 1)
        if len(content) > self._remaining:
            raise CorruptDocumentError(f"unpacked size over {MAX_UNPACKED_BYTES}")
        self._remaining -= len(content)
        return content

    def _content_type(self, part: str) -> str | None:
        found: dict[str, str] = {}

        def start(name: str, attrs: Attrs) -> None:
            if name.endswith("Override"):
                found[attrs.get("PartName", "").lstrip("/")] = attrs.get("ContentType", "")

        _parse(self._read(_CONTENT_TYPES), start)
        return found.get(part)

    def _relations(self, part: str) -> list[_Relation]:
        """Internal relationships of ``part`` ("" for the package itself)."""
        folder, name = posixpath.split(part)
        rels = posixpath.join(folder, "_rels", f"{name}.rels")
        if rels not in self._entries:
            return []
        found: list[_Relation] = []

        def start(name: str, attrs: Attrs) -> None:
            if name.endswith("Relationship") and attrs.get("TargetMode") != "External":
                target = posixpath.normpath(posixpath.join("/", folder, attrs.get("Target", "")))
                kind = attrs.get("Type", "").rsplit("/", 1)[-1]
                found.append(_Relation(kind, target.lstrip("/")))

        _parse(self._read(rels), start)
        return found


# --------------------------------------------------------------------------- #
# XML
# --------------------------------------------------------------------------- #
def _parse(
    xml: bytes,
    start: Callable[[str, Attrs], None],
    end: Callable[[str], None] | None = None,
    chars: Callable[[str], None] | None = None,
) -> None:
    def refuse_dtd(*_args: object) -> None:
        raise CorruptDocumentError("document type declaration")

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.buffer_text = True
    parser.StartDoctypeDeclHandler = refuse_dtd
    parser.StartElementHandler = start
    if end is not None:
        parser.EndElementHandler = end
    if chars is not None:
        parser.CharacterDataHandler = chars
    parser.Parse(xml, True)


def _short(name: str) -> str:
    """``"<namespace> p"`` -> ``"w:p"``; other namespaces keep their full name."""
    namespace, _, local = name.rpartition(" ")
    prefix = _PREFIXES.get(namespace)
    return f"{prefix}:{local}" if prefix else name


def _attr(attrs: Attrs, local: str) -> str | None:
    return next((v for k, v in attrs.items() if _short(k) == f"w:{local}"), None)


def _is_on(attrs: Attrs) -> bool:
    return (_attr(attrs, "val") or "true").lower() not in _OFF


def _hidden_styles(xml: bytes) -> frozenset[str]:
    """Ids of styles that hide their text, directly or through the style they build on."""
    hides: dict[str, bool] = {}
    parents: dict[str, str] = {}
    current = ""

    def start(name: str, attrs: Attrs) -> None:
        nonlocal current
        tag = _short(name)
        if tag == "w:style":
            current = _attr(attrs, "styleId") or ""
        elif tag == "w:basedOn":
            parents[current] = _attr(attrs, "val") or ""
        elif tag == "w:vanish":
            hides[current] = _is_on(attrs)

    _parse(xml, start)

    def hidden(style: str) -> bool:
        seen: set[str] = set()
        while style and style not in hides and style not in seen:
            seen.add(style)
            style = parents.get(style, "")
        return hides.get(style, False)

    return frozenset(s for s in {*hides, *parents} if s and hidden(s))


@dataclass
class _Paragraph:
    hidden: bool = False  # by its style
    text: list[str] = field(default_factory=list)
    hidden_text: list[str] = field(default_factory=list)


@dataclass
class _Cell:
    lines: list[str] = field(default_factory=list)
    has_table: bool = False


class _TextCollector:
    """Turns one part into lines: a line per paragraph, and a line per table row with
    its cells separated by ``|``. Text boxes and tables can nest, hence the stacks."""

    def __init__(self, hidden_styles: frozenset[str]) -> None:
        self.lines: list[str] = []
        self.hidden_lines: list[str] = []
        self._hidden_styles = hidden_styles
        self._path: list[str] = []
        self._skipping = 0
        self._paragraphs: list[_Paragraph] = []
        self._runs: list[bool] = []  # is the run hidden?
        self._rows: list[list[_Cell]] = []

    def start(self, name: str, attrs: Attrs) -> None:
        tag = _short(name)
        parent = self._path[-1] if self._path else ""
        owner = self._path[-2] if len(self._path) > 1 else ""
        self._path.append(tag)
        if self._skipping or tag in _SKIPPED:
            self._skipping += 1
        elif tag == "w:p":
            self._paragraphs.append(_Paragraph())
        elif tag == "w:r":
            self._runs.append(bool(self._paragraphs) and self._paragraphs[-1].hidden)
        elif tag == "w:tr":
            self._rows.append([])
        elif tag == "w:tc" and self._rows:
            self._rows[-1].append(_Cell())
        elif tag == "w:pStyle" and parent == "w:pPr" and owner == "w:p":
            self._paragraphs[-1].hidden = _attr(attrs, "val") in self._hidden_styles
        elif parent == "w:rPr" and owner == "w:r":  # not the "before" side of a tracked change
            if tag == "w:vanish":
                self._runs[-1] = _is_on(attrs)
            elif tag == "w:rStyle" and _attr(attrs, "val") in self._hidden_styles:
                self._runs[-1] = True
        elif parent == "w:r" and tag in _RUN_CHARS:
            self._add(_RUN_CHARS[tag])

    def chars(self, data: str) -> None:
        if not self._skipping and self._path[-1] == "w:t":
            self._add(data)

    def end(self, name: str) -> None:
        self._path.pop()
        if self._skipping:
            self._skipping -= 1
            return
        tag = _short(name)
        if tag == "w:r":
            self._runs.pop()
        elif tag == "w:p":
            paragraph = self._paragraphs.pop()
            self._emit("".join(paragraph.text).split("\n"))
            if hidden := "".join(paragraph.hidden_text).strip():
                self.hidden_lines.extend(hidden.split("\n"))
        elif tag == "w:tr":
            self._end_row(self._rows.pop())

    def _add(self, text: str) -> None:
        if not self._paragraphs:
            return
        hidden = bool(self._runs) and self._runs[-1]
        paragraph = self._paragraphs[-1]
        (paragraph.hidden_text if hidden else paragraph.text).append(text)

    def _emit(self, lines: list[str]) -> None:
        cell = self._open_cell()
        (self.lines if cell is None else cell.lines).extend(lines)

    def _open_cell(self) -> _Cell | None:
        return self._rows[-1][-1] if self._rows and self._rows[-1] else None

    def _end_row(self, cells: list[_Cell]) -> None:
        if any(cell.has_table for cell in cells):  # a layout table: keep the inner rows apart
            lines = [line for cell in cells for line in cell.lines]
        else:
            texts = [" ".join(" ".join(cell.lines).split()) for cell in cells]
            # Blank lines around a row keep the injection screen, which also removes the
            # lines an instruction wraps onto, from removing the rows after it.
            lines = ["", " | ".join(texts), ""] if any(texts) else []
        if (outer := self._open_cell()) is not None:
            outer.has_table = True
        self._emit(lines)
