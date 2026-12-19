"""The curated sample library and the in-process event notifier."""

from __future__ import annotations

import asyncio
import gc
from pathlib import Path
from uuid import uuid4

import pytest

from tally_recon.errors import RouteNotFoundError
from tally_recon.notify import EventNotifier
from tally_recon.samples import SampleLibrary
from tally_recon.schemas.common import DocumentType

DEMO_DIR = Path(__file__).resolve().parents[2] / "data" / "demo"


def test_library_loads_every_demo_set_with_its_files_and_history() -> None:
    library = SampleLibrary.load(DEMO_DIR)
    ids = [s.id for s in library.list()]
    assert len(ids) == 8
    assert ids[0] == "01_clean_match"
    sample = library.get("04_duplicate_invoice")
    assert {u.doc_type for u in sample.uploads} == set(DocumentType)
    assert all(u.data.startswith(b"%PDF-") for u in sample.uploads)
    assert library.history("04_duplicate_invoice"), "the duplicate needs a prior invoice"
    assert "04_duplicate_invoice" in library
    assert "nope" not in library


def test_missing_grn_sample_has_no_grn_file() -> None:
    sample = SampleLibrary.load(DEMO_DIR).get("05_missing_grn")
    assert DocumentType.GOODS_RECEIPT not in {u.doc_type for u in sample.uploads}


def test_unknown_sample_is_not_found() -> None:
    with pytest.raises(RouteNotFoundError) as raised:
        SampleLibrary.load(DEMO_DIR).get("x" * 500)
    assert raised.value.to_info().message == "That sample does not exist."
    assert len(raised.value.detail) < 100


def test_a_missing_demo_folder_gives_an_empty_library(tmp_path: Path) -> None:
    assert SampleLibrary.load(tmp_path).list() == []


async def test_notify_wakes_the_current_waiter_once() -> None:
    notifier = EventNotifier()
    run_id = uuid4()
    notifier.notify(run_id)  # nobody waiting: a no-op
    waiter = notifier.waiter(run_id)
    assert notifier.waiter(run_id) is waiter  # streams of one run share it
    assert not waiter.is_set()
    notifier.notify(run_id)
    await asyncio.wait_for(waiter.wait(), timeout=1)
    assert notifier.waiter(run_id) is not waiter  # the next read takes a fresh one


def test_abandoned_waiters_are_not_kept_alive() -> None:
    notifier = EventNotifier()
    run_id = uuid4()
    notifier.waiter(run_id)
    gc.collect()
    assert run_id not in notifier._events
