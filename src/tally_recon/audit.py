"""Audit trail hashing (pure functions).

Each record's ``record_hash`` is the sha256 of its canonical JSON (every field except
``record_hash`` itself), and that JSON includes ``prev_hash``, the hash of the record
before it. Changing, removing or reordering any record breaks every hash after it, which
:func:`verify_chain` detects. The database additionally rejects UPDATE and DELETE.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from tally_recon.schemas.run import AuditRecord


def _default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (UUID, Enum)):
        return str(value.value if isinstance(value, Enum) else value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"not canonicalizable: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, exact decimals."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_default, ensure_ascii=False
    )


def sha256_hex(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def record_hash(record: AuditRecord) -> str:
    return sha256_hex(record.model_dump(mode="json", exclude={"record_hash"}))


def verify_chain(records: Sequence[AuditRecord]) -> int | None:
    """Return the ``seq`` of the first record that breaks the chain, or ``None`` if intact.

    Checks contiguous sequence numbers from 1, each ``prev_hash`` link, and each hash.
    """
    prev: str | None = None
    for expected_seq, record in enumerate(records, start=1):
        if (
            record.seq != expected_seq
            or record.prev_hash != prev
            or record_hash(record) != record.record_hash
        ):
            return record.seq
        prev = record.record_hash
    return None
