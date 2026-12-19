"""Audit hashing: canonical JSON and tamper-evident chains."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

import pytest

from tally_recon.audit import canonical_json, record_hash, sha256_hex, verify_chain
from tally_recon.schemas.common import RecommendedAction
from tally_recon.schemas.run import AuditRecord

RUN = UUID(int=1)


def chain(n: int) -> list[AuditRecord]:
    records: list[AuditRecord] = []
    for seq in range(1, n + 1):
        unsigned = AuditRecord(
            id=UUID(int=seq), run_id=RUN, seq=seq,
            occurred_at=datetime(2026, 12, 18, 12, seq, tzinfo=UTC), actor="agent:matching",
            node="matching", action="completed", input_hash=sha256_hex({"seq": seq}),
            output_summary=f"step {seq}", prev_hash=records[-1].record_hash if records else None,
            record_hash="0" * 64,
        )  # fmt: skip
        records.append(unsigned.model_copy(update={"record_hash": record_hash(unsigned)}))
    return records


def test_canonical_json_is_order_and_type_stable() -> None:
    a = {"b": Decimal("1.50"), "a": [RecommendedAction.HOLD, UUID(int=2)], "s": frozenset({2, 1})}
    b = {"s": frozenset({1, 2}), "a": [RecommendedAction.HOLD, UUID(int=2)], "b": Decimal("1.50")}
    assert canonical_json(a) == canonical_json(b)
    assert '"1.50"' in canonical_json(a)  # exact decimals, no float drift
    assert sha256_hex(a) == sha256_hex(b)


def test_canonical_json_rejects_unknown_types() -> None:
    with pytest.raises(TypeError):
        canonical_json({"x": object()})


def test_intact_chain_verifies() -> None:
    assert verify_chain(chain(5)) is None
    assert verify_chain([]) is None


def test_edited_record_is_detected() -> None:
    records = chain(4)
    records[1] = records[1].model_copy(update={"output_summary": "rewritten"})
    assert verify_chain(records) == 2


def test_rehashed_edit_breaks_the_next_link() -> None:
    records = chain(4)
    forged = records[1].model_copy(update={"output_summary": "rewritten"})
    records[1] = forged.model_copy(update={"record_hash": record_hash(forged)})
    assert verify_chain(records) == 3


def test_deleted_or_reordered_records_are_detected() -> None:
    records = chain(4)
    assert verify_chain(records[:1] + records[2:]) == 3
    assert verify_chain([records[1], records[0], *records[2:]]) == 2
