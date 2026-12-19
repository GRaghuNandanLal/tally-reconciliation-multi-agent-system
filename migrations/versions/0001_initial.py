"""Initial schema: runs, documents, append-only audit trail, events, decisions, history.

Revision ID: 0001
Revises:
Create Date: 2026-12-18
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

import sqlalchemy as sa
from alembic import op

from tally_recon.persistence.models import DecimalString, UtcDateTime

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

APPEND_ONLY_MESSAGE = "audit_records is append-only"

_SQLITE_TRIGGERS = [
    f"""CREATE TRIGGER audit_records_no_{verb.lower()} BEFORE {verb} ON audit_records
        BEGIN SELECT RAISE(ABORT, '{APPEND_ONLY_MESSAGE}'); END"""
    for verb in ("UPDATE", "DELETE")
]

_POSTGRES_TRIGGERS = [
    # restrict_violation (23001) is an integrity-constraint error, like SQLite's ABORT, so
    # both databases surface tampering as IntegrityError rather than a generic failure.
    f"""CREATE FUNCTION audit_records_append_only() RETURNS trigger AS $$
        BEGIN RAISE EXCEPTION '{APPEND_ONLY_MESSAGE}' USING ERRCODE = 'restrict_violation'; END;
        $$ LANGUAGE plpgsql""",
    """CREATE TRIGGER audit_records_append_only BEFORE UPDATE OR DELETE ON audit_records
        FOR EACH ROW EXECUTE FUNCTION audit_records_append_only()""",
    # TRUNCATE bypasses row triggers in PostgreSQL, so block it separately.
    """CREATE TRIGGER audit_records_no_truncate BEFORE TRUNCATE ON audit_records
        FOR EACH STATEMENT EXECUTE FUNCTION audit_records_append_only()""",
]


ACTIVE_RUN = sa.text("status NOT IN ('failed', 'cancelled', 'interrupted')")


def _uuid() -> sa.Uuid[UUID]:
    return sa.Uuid()


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("idempotency_key", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("created_at", UtcDateTime(), nullable=False),
        sa.Column("updated_at", UtcDateTime(), nullable=False),
        sa.Column("summary", sa.String(500)),
    )
    op.create_index(
        "uq_runs_active_idempotency_key",
        "runs",
        ["idempotency_key"],
        unique=True,
        sqlite_where=ACTIVE_RUN,
        postgresql_where=ACTIVE_RUN,
    )
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", _uuid(), sa.ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("doc_type", sa.String(32), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("error_code", sa.String(64)),
        sa.Column("redaction_count", sa.Integer(), nullable=False),
        sa.Column("injection_finding_count", sa.Integer(), nullable=False),
        sa.UniqueConstraint("run_id", "doc_type", name="uq_documents_run_id"),
    )
    op.create_table(
        "audit_records",
        sa.Column("id", _uuid(), primary_key=True),
        sa.Column("run_id", _uuid(), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("occurred_at", UtcDateTime(), nullable=False),
        sa.Column("actor", sa.String(80), nullable=False),
        sa.Column("node", sa.String(64), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("output_summary", sa.String(500), nullable=False),
        sa.Column("decision", sa.String(64)),
        sa.Column("error_code", sa.String(64)),
        sa.Column("model", sa.String(64)),
        sa.Column("usage", sa.JSON()),
        sa.Column("prev_hash", sa.String(64)),
        sa.Column("record_hash", sa.String(64), nullable=False),
        sa.UniqueConstraint("run_id", "seq", name="uq_audit_records_run_id"),
    )
    op.create_table(
        "run_events",
        sa.Column(
            "run_id", _uuid(), sa.ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("seq", sa.Integer(), primary_key=True),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("at", UtcDateTime(), nullable=False),
        sa.Column("node", sa.String(64)),
        sa.Column("message", sa.String(300), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.Column("error", sa.JSON()),
    )
    op.create_table(
        "approval_decisions",
        sa.Column(
            "run_id", _uuid(), sa.ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("discrepancy_id", sa.String(18), primary_key=True),
        sa.Column("choice", sa.String(16), nullable=False),
        sa.Column("override_action", sa.String(32)),
        sa.Column("comment", sa.Text()),
        sa.Column("reviewer", sa.String(120), nullable=False),
        sa.Column("decided_at", UtcDateTime(), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
    )
    op.create_table(
        "invoice_fingerprints",
        sa.Column(
            "run_id", _uuid(), sa.ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True
        ),
        sa.Column("vendor_key", sa.String(200), nullable=False),
        sa.Column("invoice_number", sa.String(500)),
        sa.Column("invoice_date", sa.Date()),
        sa.Column("total", DecimalString()),
        sa.Column("currency", sa.String(3)),
        sa.Column("recorded_at", UtcDateTime(), nullable=False),
    )
    op.create_index("ix_invoice_fingerprints_vendor_key", "invoice_fingerprints", ["vendor_key"])
    triggers = _SQLITE_TRIGGERS if op.get_bind().dialect.name == "sqlite" else _POSTGRES_TRIGGERS
    for statement in triggers:
        op.execute(sa.text(statement))


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        op.execute(sa.text("DROP TRIGGER IF EXISTS audit_records_no_update"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS audit_records_no_delete"))
    else:
        op.execute(sa.text("DROP TRIGGER IF EXISTS audit_records_no_truncate ON audit_records"))
        op.execute(sa.text("DROP TRIGGER IF EXISTS audit_records_append_only ON audit_records"))
        op.execute(sa.text("DROP FUNCTION IF EXISTS audit_records_append_only()"))
    for table in (
        "invoice_fingerprints",
        "approval_decisions",
        "run_events",
        "audit_records",
        "documents",
        "runs",
    ):
        op.drop_table(table)
