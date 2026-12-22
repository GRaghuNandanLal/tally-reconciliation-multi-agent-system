"""Build small Word files in memory for tests (plain zip + XML, no Word needed)."""

from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
ENOUGH = "Invoice INV-1 from Acme Supplies, total 100.00"


def run(text: str, props: str = "") -> str:
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def para(*content: str, style: str = "") -> str:
    """A paragraph of raw run XML, or of plain strings."""
    runs = "".join(c if c.startswith("<") else run(c) for c in content)
    props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{props}{runs}</w:p>"


def table(rows: list[list[str]]) -> str:
    """Cells are plain text, or raw XML when they start with ``<``."""
    cells = [
        "".join(f"<w:tc>{c if c.startswith('<') else para(c)}</w:tc>" for c in row) for row in rows
    ]
    return "<w:tbl>" + "".join(f"<w:tr>{c}</w:tr>" for c in cells) + "</w:tbl>"


def part(content: str, root: str = "document") -> str:
    inner = f"<w:body>{content}</w:body>" if root == "document" else content
    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    return f'<w:{root} xmlns:w="{W}" xmlns:mc="{mc}">{inner}</w:{root}>'


def make_docx(
    body: str | None = None,
    *,
    related: dict[str, str] | None = None,
    document: str | bytes | None = None,
    content_type: str = MAIN,
    extra: dict[str, bytes] | None = None,
    compression: int = zipfile.ZIP_DEFLATED,
) -> bytes:
    """``related`` maps a relationship kind ("header", "styles" ...) to that part's XML."""
    related = related or {}
    rels = "".join(
        f'<Relationship Id="r{i}" Type="{REL}/{kind}" Target="{kind}.xml"/>'
        for i, kind in enumerate(related)
    )
    files: dict[str, str | bytes] = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Override PartName="/word/document.xml" ContentType="{content_type}"/></Types>'
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{PKG_REL}"><Relationship Id="m" '
            f'Type="{REL}/officeDocument" Target="word/document.xml"/></Relationships>'
        ),
        "word/_rels/document.xml.rels": f'<Relationships xmlns="{PKG_REL}">{rels}</Relationships>',
        "word/document.xml": document or part(para(ENOUGH) if body is None else body),
        **{f"word/{kind}.xml": xml for kind, xml in related.items()},
        **(extra or {}),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buf.getvalue()
