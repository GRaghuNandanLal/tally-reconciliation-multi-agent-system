"""The run lifecycle over HTTP: samples, uploads, decisions, finalize, cancel, audit."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from tally_recon.api.routes import BUDGET_NOTICE, FALLBACK_SAMPLE, REVIEWER_COOKIE
from tally_recon.llm.replay import ReplayLLM
from tests.docx_factory import make_docx
from tests.failure_modes.fake_openai import FakeOpenAI, error, times
from tests.http_support import Api, SettingsFactory, assert_error_shape, serve
from tests.image_factory import needs_tesseract, photo_of
from tests.support import MULTI, PRICE, uploads


def files_for(index: int, *slots: str) -> dict[str, tuple[str, bytes, str]]:
    chosen = {u.doc_type.value: u for u in uploads(index)}
    return {
        slot: (chosen[slot].filename, chosen[slot].data, "application/pdf")
        for slot in (slots or chosen)
    }


def replay(api: Api) -> ReplayLLM:
    assert isinstance(api.runtime.llm, ReplayLLM)
    return api.runtime.llm


# --------------------------------------------------------------------------- #
# Samples: the full journey
# --------------------------------------------------------------------------- #
async def test_sample_run_end_to_end_replays_every_model_call(api: Api) -> None:
    created = await api.client.post("/api/runs/samples/08_multiple_issues")
    assert created.status_code == 202
    body = created.json()
    assert body["sample_id"] == "08_multiple_issues"
    assert body["events_url"] == f"/api/runs/{body['run_id']}/events"

    run = await api.wait_for(body["run_id"], "awaiting_approval")
    assert [d["doc_type"] for d in run["documents"]] == [
        "purchase_order",
        "invoice",
        "goods_receipt",
    ]
    assert run["match"]["status"] == "exceptions"
    assert len(run["review_items"]) == 3
    assert all(i["status"] == "verified" for i in run["review_items"])
    assert run["usage"]["cost_usd"] == "0"  # replayed: nothing spent
    assert "text" not in run["documents"][0]  # sanitized document text stays server-side

    await api.decide_all(run)
    finalized = await api.client.post(f"/api/runs/{run['run_id']}/finalize")
    assert finalized.status_code == 202
    done = await api.wait_for(run["run_id"], "completed")

    assert done["email_draft"]["generated_by"] == "llm"
    assert done["summary"].startswith("3 exception(s) reviewed")
    assert len(done["decisions"]) == 3
    assert replay(api).misses == 0

    audit = (await api.client.get(done["audit_url"])).json()
    assert audit["chain_intact"] is True
    assert audit["first_broken_seq"] is None
    actors = {r["actor"] for r in audit["records"]}
    assert any(a.startswith("user:anon-") for a in actors)


async def test_sample_runs_are_never_deduplicated(api: Api) -> None:
    first = (await api.client.post("/api/runs/samples/01_clean_match")).json()
    second = (await api.client.post("/api/runs/samples/01_clean_match")).json()
    assert first["run_id"] != second["run_id"]
    assert first["reused"] is second["reused"] is False


async def test_clean_sample_completes_without_review(api: Api) -> None:
    created = (await api.client.post("/api/runs/samples/01_clean_match")).json()
    done = await api.wait_for(created["run_id"], "completed")
    assert done["match"]["status"] == "clean"
    assert done["review_items"] == []
    assert done["email_draft"] is None


async def test_unknown_or_malformed_sample_ids(api: Api) -> None:
    assert_error_shape(await api.client.post("/api/runs/samples/nope"), 404, "NOT_FOUND")
    bad = assert_error_shape(
        await api.client.post("/api/runs/samples/Bad.Id"), 422, "REQUEST_VALIDATION_FAILED"
    )
    assert [d["field"] for d in bad["details"]] == ["sample_id"]


async def test_run_view_before_the_first_checkpoint_shows_status_only(api: Api) -> None:
    submitted = await api.runtime.service.submit(uploads(PRICE))  # not started
    view = (await api.client.get(f"/api/runs/{submitted.run_id}")).json()
    assert view["status"] == "running"
    assert view["documents"] == view["review_items"] == []
    assert view["match"] is None


async def test_unknown_and_malformed_run_ids(api: Api) -> None:
    missing = uuid4()
    for path in ("", "/events", "/audit"):
        assert_error_shape(await api.client.get(f"/api/runs/{missing}{path}"), 404, "RUN_NOT_FOUND")
    bad = assert_error_shape(
        await api.client.get("/api/runs/not-a-uuid"), 422, "REQUEST_VALIDATION_FAILED"
    )
    assert [d["field"] for d in bad["details"]] == ["run_id"]


# --------------------------------------------------------------------------- #
# Decisions
# --------------------------------------------------------------------------- #
async def test_decisions_are_saved_with_the_cookie_reviewer_and_can_be_replaced(api: Api) -> None:
    run = await api.sample_to_review()
    api.client.cookies.set(REVIEWER_COOKIE, "anon-0123456789")
    url = f"/api/runs/{run['run_id']}/decisions/{run['review_items'][0]['discrepancy']['id']}"

    first = (await api.client.put(url, json={"choice": "reject"})).json()
    assert first["reviewer"] == "anon-0123456789"
    assert first["outcome"] == "dismissed"

    override = {"choice": "override", "override_action": "request_credit_note", "comment": "ok"}
    second = (await api.client.put(url, json=override)).json()
    assert second["outcome"] == "credit_note_requested"
    decisions = (await api.client.get(f"/api/runs/{run['run_id']}")).json()["decisions"]
    assert [d["choice"] for d in decisions] == ["override"]


async def test_a_forged_reviewer_cookie_is_replaced(api: Api) -> None:
    run = await api.sample_to_review()
    api.client.cookies.set(REVIEWER_COOKIE, "admin")
    url = f"/api/runs/{run['run_id']}/decisions/{run['review_items'][0]['discrepancy']['id']}"
    response = await api.client.put(url, json={"choice": "approve"})
    assert response.json()["reviewer"].startswith("anon-")
    assert "set-cookie" in response.headers


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"choice": "override", "override_action": "hold"}, "comment"),
        ({"choice": "override", "comment": "why"}, "override_action"),
        ({"choice": "approve", "override_action": "hold"}, "override_action"),
        ({"choice": "maybe"}, "choice"),
        ({}, "choice"),
    ],
)
async def test_invalid_decisions_get_field_level_422s(
    api: Api, body: dict[str, Any], field: str
) -> None:
    run = await api.sample_to_review()
    url = f"/api/runs/{run['run_id']}/decisions/{run['review_items'][0]['discrepancy']['id']}"
    error = assert_error_shape(
        await api.client.put(url, json=body), 422, "REQUEST_VALIDATION_FAILED"
    )
    assert field in [d["field"] for d in error["details"]]
    assert all("Value error" not in d["message"] for d in error["details"])


async def test_decision_for_an_item_not_in_the_run(api: Api) -> None:
    run = await api.sample_to_review()
    response = await api.client.put(
        f"/api/runs/{run['run_id']}/decisions/d_0000000000000000", json={"choice": "approve"}
    )
    error = assert_error_shape(response, 422, "REQUEST_VALIDATION_FAILED")
    assert error["details"] == [{"field": "discrepancy_id", "message": "No such item in this run."}]
    malformed = await api.client.put(
        f"/api/runs/{run['run_id']}/decisions/DROP-TABLE", json={"choice": "approve"}
    )
    assert_error_shape(malformed, 422, "REQUEST_VALIDATION_FAILED")


async def test_finalize_needs_every_decision_and_then_blocks_more(api: Api) -> None:
    run = await api.sample_to_review()
    early = assert_error_shape(
        await api.client.post(f"/api/runs/{run['run_id']}/finalize"), 409, "RUN_STATE_CONFLICT"
    )
    assert early["message"] == "3 item(s) still need a decision."

    await api.decide_all(run)
    assert (await api.client.post(f"/api/runs/{run['run_id']}/finalize")).status_code == 202
    await api.wait_for(run["run_id"], "completed")
    item = run["review_items"][0]["discrepancy"]["id"]
    late = await api.client.put(
        f"/api/runs/{run['run_id']}/decisions/{item}", json={"choice": "reject"}
    )
    assert_error_shape(late, 409, "RUN_STATE_CONFLICT")
    again = await api.client.post(f"/api/runs/{run['run_id']}/finalize")
    assert_error_shape(again, 409, "RUN_STATE_CONFLICT")


async def test_cancel_while_awaiting_approval(api: Api) -> None:
    run = await api.sample_to_review()
    cancelled = await api.client.post(f"/api/runs/{run['run_id']}/cancel")
    assert cancelled.json() == {"run_id": run["run_id"], "status": "cancelled"}
    item = run["review_items"][0]["discrepancy"]["id"]
    after = await api.client.put(
        f"/api/runs/{run['run_id']}/decisions/{item}", json={"choice": "approve"}
    )
    assert_error_shape(after, 409, "RUN_CANCELLED")
    twice = await api.client.post(f"/api/runs/{run['run_id']}/cancel")
    assert_error_shape(twice, 409, "RUN_STATE_CONFLICT")
    audit = (await api.client.get(f"/api/runs/{run['run_id']}/audit")).json()
    assert audit["records"][-1]["action"] == "cancelled"
    assert audit["records"][-1]["actor"].startswith("user:anon-")


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #
async def test_upload_in_mock_mode_degrades_to_llm_unavailable(api: Api) -> None:
    created = await api.client.post("/api/runs", files=files_for(PRICE))
    assert created.status_code == 202
    assert created.json()["sample_id"] is None
    run = await api.wait_for(created.json()["run_id"], "awaiting_approval")

    assert {e["error"]["code"] for e in run["extractions"]} == {"LLM_UNAVAILABLE"}
    assert {i["discrepancy"]["type"] for i in run["review_items"]} == {"processing_failed"}
    assert all(i["analysis"] is None for i in run["review_items"])
    url = f"/api/runs/{run['run_id']}/decisions/{run['review_items'][0]['discrepancy']['id']}"
    no_recommendation = await api.client.put(url, json={"choice": "approve"})
    error = assert_error_shape(no_recommendation, 422, "REQUEST_VALIDATION_FAILED")
    assert [d["field"] for d in error["details"]] == ["choice"]


async def test_identical_uploads_reuse_the_existing_run(api: Api) -> None:
    first = (await api.client.post("/api/runs", files=files_for(PRICE))).json()
    second = (await api.client.post("/api/runs", files=files_for(PRICE))).json()
    assert second["reused"] is True
    assert second["run_id"] == first["run_id"]


async def test_upload_needs_an_invoice(api: Api) -> None:
    response = await api.client.post("/api/runs", files=files_for(PRICE, "purchase_order"))
    error = assert_error_shape(response, 422, "REQUEST_VALIDATION_FAILED")
    assert [d["field"] for d in error["details"]] == ["invoice"]


async def test_upload_rejects_extra_parts(api: Api) -> None:
    files = files_for(PRICE)
    four = [*files.items(), ("invoice", files["invoice"])]
    too_many = await api.client.post("/api/runs", files=four)
    assert_error_shape(too_many, 422, "REQUEST_VALIDATION_FAILED")
    with_field = await api.client.post("/api/runs", files=files, data={"note": "hi"})
    assert_error_shape(with_field, 422, "REQUEST_VALIDATION_FAILED")


async def test_word_upload_is_accepted(api: Api) -> None:
    files = files_for(PRICE)
    files["goods_receipt"] = ("grn.docx", make_docx(), "application/octet-stream")
    run = await api.wait_for(
        (await api.client.post("/api/runs", files=files)).json()["run_id"], "awaiting_approval"
    )
    grn = next(d for d in run["documents"] if d["doc_type"] == "goods_receipt")
    assert (grn["status"], grn["error"], grn["page_count"]) == ("accepted", None, 0)


@needs_tesseract
async def test_photo_upload_is_accepted_and_marked(api: Api) -> None:
    files = files_for(PRICE)
    files["goods_receipt"] = ("grn.jpg", photo_of(PRICE, "goods_receipt"), "image/jpeg")
    run = await api.wait_for(
        (await api.client.post("/api/runs", files=files)).json()["run_id"], "awaiting_approval"
    )
    grn = next(d for d in run["documents"] if d["doc_type"] == "goods_receipt")
    assert (grn["status"], grn["error"], grn["ocr"]["pages"]) == ("accepted", None, 1)


async def test_upload_of_an_unsupported_file_is_reported_per_document(api: Api) -> None:
    files = files_for(PRICE)
    files["goods_receipt"] = ("grn.pdf", b"MZ\x90\x00 not a pdf", "application/pdf")
    run = await api.wait_for(
        (await api.client.post("/api/runs", files=files)).json()["run_id"], "awaiting_approval"
    )
    grn = next(d for d in run["documents"] if d["doc_type"] == "goods_receipt")
    assert grn["status"] == "rejected"
    assert grn["error"]["code"] == "DOC_UNSUPPORTED_TYPE"


# --------------------------------------------------------------------------- #
# Demo budget: a spent day falls back to a cached sample instead of a live call
# --------------------------------------------------------------------------- #
def live_settings(make_settings: SettingsFactory, **overrides: Any) -> Any:
    return make_settings(
        llm_provider="openai",
        openai_api_key="sk-test-not-real",
        openai_model="primary-model",
        llm_input_price_per_mtok_usd="1.00",
        llm_output_price_per_mtok_usd="4.00",
        **overrides,
    )


async def test_spent_daily_budget_falls_back_to_the_cached_sample(
    make_settings: SettingsFactory,
) -> None:
    fake = FakeOpenAI()  # no scripted replies: any live call would fail the test
    settings = live_settings(make_settings, daily_spend_cap_usd="0")
    async with serve(settings, provider=fake.provider()) as api:
        assert (await api.client.get("/api/config")).json()["live_llm"] is True
        created = (await api.client.post("/api/runs", files=files_for(MULTI))).json()
        assert created["sample_id"] == FALLBACK_SAMPLE
        assert created["notice"] == BUDGET_NOTICE
        await api.wait_for(created["run_id"], "awaiting_approval")
    assert fake.requests == []


async def test_with_budget_left_uploads_go_to_the_live_model(
    make_settings: SettingsFactory,
) -> None:
    """Even byte-identical copies of a sample's files: uploads never replay the cache."""
    fake = FakeOpenAI().script(*times(error(400), 10))  # rejected: fails fast, no retries
    async with serve(live_settings(make_settings), provider=fake.provider()) as api:
        created = (await api.client.post("/api/runs", files=files_for(MULTI))).json()
        assert created["notice"] is None
        run = await api.wait_for(created["run_id"], "awaiting_approval")
        assert replay(api).hits == replay(api).misses == 0
    systems = [r["messages"][0]["content"] for r in fake.requests]
    assert sum("transcribe fields" in text for text in systems) == 3  # one per document
    assert {e["error"]["code"] for e in run["extractions"]} == {"LLM_REQUEST_REJECTED"}
