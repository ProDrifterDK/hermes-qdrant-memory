"""The capture distiller: the second signal of lane A (``capture_distill_*``).

Failure modes, each pinned by a test below:
- with the distiller off, the run calls an endpoint or queues anything different from main
  (fact, write, keys of the queued event);
- the endpoint is down, times out, answers an HTTP error, or returns invalid JSON or a verdict
  that breaks the schema, and the candidate is dropped, auto-applied, or queued with a
  half-made distillation instead of going to review exactly as without the distiller;
- the failure is not recorded in the run report;
- a dropped candidate reaches the queue or a Qdrant write, or the report carries its text
  (the model's free text included: the drop reason must be an enum);
- a kept candidate queues the message instead of the distilled sentence, loses the original
  message as its citation, changes its candidate id (dedupe then fails on a rerun), or
  carries no prompt version;
- approve without ``fact`` stores the message instead of the distilled sentence, or the stored
  point and the audit do not say the text was distilled (``capture_fact_edited``,
  ``capture_original_fact_sha256`` must name the message, also after a second edit);
- a secret-bearing message, or a secret in a context row, reaches the endpoint;
- the context slice misses the preceding assistant turn or the next user turn, includes
  another session's rows or host text, or writes to ``state.db``;
- calls run concurrently, exceed the per-run cap, or keep waiting on a dead endpoint;
- the verdict passes the auto rule while it is task-scoped, reversed, below 0.9, of a kind
  outside the auto kinds, or names a sensitive category; or the rule's other checks
  (sensitive regex, cap, ``capture_auto_apply``) stop holding;
- the digest shows the message instead of the distilled sentence;
- a rerun of the same rows calls the endpoint again for already queued items.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import pytest

from capture_support import (
    FakeChat, MemQdrant, add_message, add_session, closed_port_url, make_db, make_provider, verdict,
)
from qdrant_memory import capture_queue as cq
from qdrant_memory import capture_run as crun
from qdrant_memory.capture_distill import PROMPT_VERSION
from qdrant_memory.capture_reader import cursor_path, save_cursor
from qdrant_memory.session_origin import resolve_span

NOW = 1_794_100_000.0

ASK = "Which disk should the nightly backup job write to?"
RULE = "From now on keep the nightly backups on the second disk only."
RULE_FACT = "Nightly backups go to the second disk only."
NEXT = "Thanks, that is all for tonight."
PAST = "Yesterday I always forgot to close the laptop before the train."
PREF = "Prefiero que los resúmenes de estado sean cortos y en español."
PREF_FACT = "Los resúmenes de estado deben ser cortos y en español."
MONEY = "Never invest more than the monthly budget in a single payment."
HOST = "[IMPORTANT: Background process proc_7 completed normally] exit 0"


def _fake_key() -> str:
    return "sk-" + "abcdefghij" * 3 + "0123456789"  # scanner-shaped, built at runtime


@pytest.fixture
def world(tmp_path):
    db = tmp_path / "state" / "state.db"
    conn = make_db(db)
    ids = {}
    add_session(conn, "dm")
    ids["ask"] = add_message(conn, "dm", "assistant", ASK, 1)
    ids["host"] = add_message(conn, "dm", "user", HOST, 1.5)
    ids["rule"] = add_message(conn, "dm", "user", RULE, 2)
    ids["rule_answer"] = add_message(conn, "dm", "assistant", "Noted.", 3)
    ids["next"] = add_message(conn, "dm", "user", NEXT, 4)
    ids["past"] = add_message(conn, "dm", "user", PAST, 5)
    ids["pref"] = add_message(conn, "dm", "user", PREF, 6)
    ids["secret"] = add_message(conn, "dm", "user", "Remember my api key is " + _fake_key(), 7)
    ids["money"] = add_message(conn, "dm", "user", MONEY, 8)
    add_session(conn, "other")
    ids["other"] = add_message(conn, "other", "user", "Unrelated words in another session entirely.", 9)
    conn.commit()
    conn.close()
    home = tmp_path / "home"
    home.mkdir()
    return {"db": db, "home": home, "ids": ids, "qdrant": MemQdrant()}


@pytest.fixture
def chat():
    servers = []

    def make(reply=None):
        server = FakeChat(reply)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


def replies(by_text: dict[str, object], default=None):
    """A reply function choosing by which candidate message the request carries."""
    def reply(user: str):
        message = json.loads(user)["message"]
        for needle, answer in by_text.items():
            if needle in message:
                return answer
        return default if default is not None else verdict(decision="drop", fact="", drop_reason="not_a_rule")
    return reply


GOOD = {RULE: verdict(fact=RULE_FACT), PREF: verdict(fact=PREF_FACT, kind="preference"),
        PAST: verdict(decision="drop", fact="", drop_reason="past_event"),
        MONEY: verdict(fact="Single payments never exceed the monthly budget.", sensitive_category="money")}


def _provider(world, url="", **config):
    settings = {"capture_distill_enabled": bool(url), "capture_distill_url": url,
                "capture_distill_model": "test-model", "capture_distill_timeout_s": 2.0} if url else {}
    return make_provider(world["home"], world["db"], world["qdrant"], session_id="cli", **{**settings, **config})


def _run(world, provider, *, apply=True, now=NOW):
    return crun.run_capture(provider, apply=apply, now=now)


def _queued(world):
    return {e["msg_id"]: e for e in cq.CaptureQueue(str(world["home"])).events() if e["event"] == "queued"}


def _report_blob(world, result):
    return cq.run_report_path(str(world["home"]), result["report"]["run_id"]).read_text()


# --- off ---------------------------------------------------------------------------------------


def test_off_calls_nothing_and_queues_what_main_queues(world, chat):
    server = chat(replies(GOOD))
    provider = _provider(world, capture_distill_url=server.url, capture_distill_model="m")  # enabled flag off
    result = _run(world, provider)

    assert server.requests == []
    queued = _queued(world)
    assert set(queued) == {world["ids"][k] for k in ("rule", "past", "pref", "money")}
    for event in queued.values():
        assert "distill" not in event and "original_fact" not in event
        payload = event["write"]["candidate"]["proposed_payload"]
        assert event["fact"] == payload["text"]
        assert "capture_fact_edited" not in payload
    assert queued[world["ids"]["rule"]]["fact"] == RULE
    assert "distill" not in result["report"]


def test_enabled_without_url_or_model_runs_as_off_and_says_so(world, chat):
    result = _run(world, _provider(world, capture_distill_enabled=True))
    assert result["report"]["distill"]["status"] == "misconfigured"
    assert _queued(world)[world["ids"]["rule"]]["fact"] == RULE


# --- failures go to review exactly as today ------------------------------------------------------


def _stable(write):
    """A write without the clock fields ``build_payload`` stamps (created_at, last_accessed)."""
    out = json.loads(json.dumps(write))
    for key in ("created_at", "last_accessed"):
        out["candidate"]["proposed_payload"].pop(key, None)
    return out


def _expected_review(world):
    """What main queues for the rule row: the message as the fact, the heuristic write."""
    ids = world["ids"]
    cid = cq.capture_id("dm", ids["rule"], "invariant", RULE)
    return cid, cq.heuristic_write(session_id="dm", msg_id=ids["rule"], kind="invariant", fact=RULE,
                                   rule_ids=["from_now_on"], source="local")


@pytest.mark.parametrize("answer,reason", [
    (("sleep", 4.0), "timeout"),
    ("this is not json at all", "invalid_json"),
    ("```json\n{\"decision\": \"keep\"}\n```", "invalid_verdict"),
    (json.dumps({**verdict(), "durable_confidence": 1.5}), "invalid_verdict"),
    (json.dumps({**verdict(), "sensitive_category": "spicy"}), "invalid_verdict"),
    (json.dumps({**verdict(), "extra": "field"}), "invalid_verdict"),
    (json.dumps({**verdict(), "task_scoped": "no"}), "invalid_verdict"),
    (json.dumps(verdict(fact="")), "invalid_verdict"),
    (json.dumps(verdict(decision="drop", fact="", drop_reason="because I said so")), "invalid_verdict"),
    (json.dumps(verdict(fact="Keep the key " + _fake_key() + " in the vault.")), "invalid_verdict"),
    (("status", 500), "http_500"),
    (("close", None), "unavailable"),
])
def test_a_failed_distillation_queues_the_message_for_review_never_auto_never_dropped(world, chat, answer, reason):
    server = chat(replies({RULE: answer}, default=verdict(fact=RULE_FACT)))
    provider = _provider(world, server.url, capture_auto_apply=True, capture_distill_timeout_s=1.0)
    result = _run(world, provider)

    cid, write = _expected_review(world)
    event = _queued(world)[world["ids"]["rule"]]
    assert event["candidate_id"] == cid and event["route"] == "review"
    assert event["fact"] == RULE and _stable(event["write"]) == _stable(write) and "original_fact" not in event
    assert event["distill"]["status"] == "error" and event["distill"]["reason"].startswith(reason)
    assert world["qdrant"].collection("memory") == {} or all(
        p["payload"].get("capture_candidate_id") != cid for p in world["qdrant"].collection("memory").values())
    (row,) = [c for c in result["report"]["candidates"] if c.get("candidate_id") == cid]
    assert row["route"] == "review" and row["distill"]["status"] == "error"
    assert result["report"]["distill"]["failed"][row["distill"]["reason"]] >= 1


def test_a_dead_endpoint_fails_every_candidate_to_review_and_stops_calling(world):
    provider = _provider(world, closed_port_url(), capture_auto_apply=True)
    started = time.monotonic()
    result = _run(world, provider)

    assert time.monotonic() - started < 10
    routes = {e["msg_id"]: e["route"] for e in _queued(world).values()}
    assert set(routes.values()) == {"review"} and world["ids"]["rule"] in routes and world["ids"]["past"] in routes
    assert world["qdrant"].writes == []
    stats = result["report"]["distill"]
    assert stats["calls"] <= 3 and stats["skipped"].get("endpoint_unavailable", 0) >= 1


# --- drop and keep -----------------------------------------------------------------------------


def test_a_dropped_candidate_never_reaches_the_queue_or_a_write_and_the_report_has_no_text(world, chat):
    server = chat(replies(GOOD))
    result = _run(world, _provider(world, server.url, capture_auto_apply=True))

    past_cid = cq.capture_id("dm", world["ids"]["past"], "invariant", PAST)
    assert world["ids"]["past"] not in _queued(world)
    assert not any(e["candidate_id"] == past_cid for e in cq.CaptureQueue(str(world["home"])).events())
    assert not any(p["payload"].get("capture_candidate_id") == past_cid
                   for p in world["qdrant"].collection("memory").values())
    (row,) = [c for c in result["report"]["candidates"] if c.get("candidate_id") == past_cid]
    assert row["route"] == "drop" and row["reason"] == "distill_drop:past_event"
    assert set(row) <= {"candidate_id", "route", "reason", "lane", "distill"}
    assert result["report"]["counts"]["drops"]["distill_drop:past_event"] == 1
    blob = _report_blob(world, result)
    for text in (PAST, RULE, RULE_FACT, PREF_FACT, "laptop", "backups"):
        assert text not in blob


def test_a_kept_candidate_queues_the_distilled_sentence_cited_to_the_message(world, chat):
    server = chat(replies(GOOD))
    _run(world, _provider(world, server.url))

    ids = world["ids"]
    event = _queued(world)[ids["rule"]]
    assert event["candidate_id"] == cq.capture_id("dm", ids["rule"], "invariant", RULE)
    assert event["fact"] == RULE_FACT and event["fact_sha256"] == cq.sha256_text(RULE_FACT)
    assert event["original_fact"] == RULE and event["original_fact_sha256"] == cq.sha256_text(RULE)
    payload = event["write"]["candidate"]["proposed_payload"]
    assert payload["text"] == RULE_FACT and payload["capture_fact_edited"] is True
    assert payload["capture_original_fact_sha256"] == cq.sha256_text(RULE)
    assert payload["capture_candidate_id"] == event["candidate_id"]
    pinned = resolve_span(str(world["db"]), "dm", ids["rule"], ids["rule"], basis="extractor_source_line")
    assert event["citation"] == cq.citation_ids(pinned)
    assert event["distill"]["prompt_version"] == PROMPT_VERSION and event["distill"]["model"] == "test-model"
    assert event["distill"]["decision"] == "keep" and event["distill"]["durable_confidence"] == 0.95
    assert _queued(world)[ids["pref"]]["fact"] == PREF_FACT


def test_every_queued_heuristic_item_records_the_prompt_version(world, chat):
    server = chat(replies({RULE: "garbage"}, default=verdict(fact="A distilled sentence for this row.")))
    _run(world, _provider(world, server.url))
    events = [e for e in _queued(world).values() if e["lane"] == "heuristic"]
    assert events and all(e["distill"]["prompt_version"] == PROMPT_VERSION for e in events)


def test_approve_without_fact_stores_the_distilled_sentence_bound_to_the_source_row(world, chat):
    server = chat(replies(GOOD))
    provider = _provider(world, server.url)
    _run(world, provider)
    event = _queued(world)[world["ids"]["rule"]]
    cid = event["candidate_id"]

    preview = json.loads(provider.capture_approve(cid))
    assert preview["dry_run"] is True and preview["fact"] == RULE_FACT and preview["fact_edited"] is True
    stored = json.loads(provider.capture_approve(cid, dry_run=False, approve=True))
    assert stored["saved"] is True, stored

    point = world["qdrant"].collection("memory")[stored["point_id"]]
    payload = point["payload"]
    assert payload["text"] == RULE_FACT and RULE not in json.dumps(payload)
    assert payload["capture_fact_edited"] is True
    assert payload["capture_original_fact_sha256"] == cq.sha256_text(RULE)
    (citation,) = payload["session_origin"]["citations"]
    assert citation["first_msg_id"] == citation["last_msg_id"] == world["ids"]["rule"]
    for key in ("session_id", "span_sha256", "content_sha256", "uids_sha256"):
        assert citation[key] == event["citation"][key]
    audit = [e for e in cq.CaptureQueue(str(world["home"])).events() if e["candidate_id"] == cid][1:]
    assert [e["event"] for e in audit] == ["approved", "applied"]
    assert all(e["fact_edited"] is True and e["original_fact_sha256"] == cq.sha256_text(RULE) for e in audit)
    assert audit[1]["fact_sha256"] == cq.sha256_text(RULE_FACT)


def test_a_second_edit_of_a_distilled_item_still_names_the_message_as_the_original(world, chat):
    server = chat(replies(GOOD))
    provider = _provider(world, server.url)
    _run(world, provider)
    cid = _queued(world)[world["ids"]["rule"]]["candidate_id"]
    mine = "Nightly backups are written to the second disk and nowhere else."
    provider.capture_approve(cid, fact=mine)
    stored = json.loads(provider.capture_approve(cid, dry_run=False, approve=True, fact=mine))
    payload = world["qdrant"].collection("memory")[stored["point_id"]]["payload"]
    assert payload["text"] == mine and payload["capture_original_fact_sha256"] == cq.sha256_text(RULE)


def test_approval_refuses_a_distilled_item_whose_source_row_changed(world, chat):
    server = chat(replies(GOOD))
    provider = _provider(world, server.url)
    _run(world, provider)
    cid = _queued(world)[world["ids"]["rule"]]["candidate_id"]
    conn = sqlite3.connect(world["db"])
    conn.execute("UPDATE messages SET content = ? WHERE id = ?", (RULE + " Except on Sundays.", world["ids"]["rule"]))
    conn.commit()
    conn.close()
    assert "error" in json.loads(provider.capture_approve(cid))
    assert world["qdrant"].collection("memory") == {}


# --- what reaches the endpoint -----------------------------------------------------------------


def test_a_secret_bearing_message_never_reaches_the_endpoint(world, chat):
    server = chat(replies(GOOD))
    _run(world, _provider(world, server.url))
    assert server.requests
    blob = json.dumps(server.requests)
    assert _fake_key() not in blob and "api key is" not in blob


def test_a_secret_in_a_context_row_is_left_out_of_the_request(world, chat):
    conn = sqlite3.connect(world["db"])
    add_session(conn, "ctx")
    add_message(conn, "ctx", "assistant", "Use token=" + _fake_key() + " to log in.", 20)
    add_message(conn, "ctx", "user", "From now on rotate the deploy credentials every month please.", 21)
    conn.commit()
    conn.close()
    server = chat(replies(GOOD, default=verdict(fact="Deploy credentials rotate monthly.")))
    _run(world, _provider(world, server.url))
    assert any("rotate the deploy" in u for u in server.user_contents())
    assert _fake_key() not in json.dumps(server.requests)


def test_the_context_slice_holds_the_prior_assistant_turn_and_the_next_user_turn_only(world, chat):
    server = chat(replies(GOOD))
    listing = sorted(os.listdir(world["db"].parent))
    digest = hashlib.sha256(world["db"].read_bytes()).hexdigest()
    _run(world, _provider(world, server.url))

    (user,) = [json.loads(u) for u in server.user_contents() if RULE in json.loads(u)["message"]]
    before = [(r["role"], r["text"]) for r in user["context"]["before"]]
    after = [(r["role"], r["text"]) for r in user["context"]["after"]]
    assert ("assistant", ASK) in before
    assert ("user", NEXT) in after and ("assistant", "Noted.") in after
    blob = json.dumps(user)
    assert "Background process" not in blob and "another session" not in blob
    assert sorted(os.listdir(world["db"].parent)) == listing
    assert hashlib.sha256(world["db"].read_bytes()).hexdigest() == digest


def test_requests_are_sequential_capped_and_carry_the_configured_model(world, chat):
    server = chat(replies(GOOD, default=verdict(fact="A distilled sentence for this row.")))
    result = _run(world, _provider(world, server.url, capture_distill_max_calls=2, capture_distill_api_key="k-1"))

    assert len(server.requests) == 2 and server.max_active == 1
    assert {r["model"] for r in server.requests} == {"test-model"}
    assert {r["temperature"] for r in server.requests} == {0}
    assert {r["_path"] for r in server.requests} == {"/v1/chat/completions"}
    assert {r["_auth"] for r in server.requests} == {"Bearer k-1"}
    stats = result["report"]["distill"]
    assert stats["calls"] == 2 and stats["skipped"]["call_cap"] >= 1
    capped = [e for e in _queued(world).values() if e.get("distill", {}).get("status") == "skipped"]
    assert capped and all(e["route"] == "review" and "original_fact" not in e for e in capped)


def test_a_rerun_of_queued_rows_does_not_call_the_endpoint_again(world, chat):
    server = chat(replies(GOOD))
    provider = _provider(world, server.url)
    _run(world, provider)
    calls = len(server.requests)
    save_cursor(cursor_path(str(world["home"])), str(world["db"]), 0)
    rerun = _run(world, provider)
    assert len(server.requests) - calls == 1  # only the dropped row is judged again
    assert rerun["report"]["counts"]["drops"]["duplicate_id"] >= 3


def test_a_dry_run_distills_but_writes_nothing(world, chat):
    server = chat(replies(GOOD))
    result = _run(world, _provider(world, server.url), apply=False)
    assert server.requests and not cq.CaptureQueue(str(world["home"])).path.exists()
    assert world["qdrant"].writes == []
    routes = {c.get("candidate_id"): c["route"] for c in result["report"]["candidates"]}
    assert routes[cq.capture_id("dm", world["ids"]["past"], "invariant", PAST)] == "drop"


# --- the auto rule -----------------------------------------------------------------------------


def test_a_confident_durable_verdict_auto_applies_the_distilled_sentence(world, chat):
    server = chat(replies(GOOD))
    result = _run(world, _provider(world, server.url, capture_auto_apply=True))

    routes = {c.get("candidate_id"): c for c in result["report"]["candidates"]}
    rule_cid = cq.capture_id("dm", world["ids"]["rule"], "invariant", RULE)
    assert routes[rule_cid]["route"] == "auto" and routes[rule_cid]["outcome"] == "applied"
    point = world["qdrant"].collection("memory")[cq.point_id_for(rule_cid)]
    assert point["payload"]["text"] == RULE_FACT and point["payload"]["capture_fact_edited"] is True
    applied = [e for e in cq.CaptureQueue(str(world["home"])).events()
               if e["event"] == "applied" and e["candidate_id"] == rule_cid]
    assert applied[0]["fact_edited"] is True and applied[0]["original_fact_sha256"] == cq.sha256_text(RULE)
    money_cid = cq.capture_id("dm", world["ids"]["money"], "invariant", MONEY)
    assert routes[money_cid]["route"] == "review"  # money stays excluded


@pytest.mark.parametrize("override,why", [
    ({"durable_confidence": 0.89}, "second_signal_below_0.9"),
    ({"task_scoped": True}, "task_scope"),
    ({"reversed": True}, "reversal_in_lookahead"),
    ({"kind": "fact"}, "kind_not_auto"),
    ({"sensitive_category": "health"}, "sensitive_category:health"),
    ({"sensitive_category": "family"}, "sensitive_category:family"),
])
def test_the_auto_rule_holds_on_the_verdict(world, chat, override, why):
    server = chat(replies({RULE: {**verdict(fact=RULE_FACT), **override}}))
    result = _run(world, _provider(world, server.url, capture_auto_apply=True))
    (row,) = [c for c in result["report"]["candidates"]
              if c.get("candidate_id") == cq.capture_id("dm", world["ids"]["rule"], "invariant", RULE)]
    assert row["route"] == "review" and row["auto_verdict"] == why
    assert world["qdrant"].writes == []


def test_the_auto_switch_off_keeps_every_kept_verdict_in_review(world, chat):
    server = chat(replies(GOOD))
    _run(world, _provider(world, server.url))
    assert {e["route"] for e in _queued(world).values()} == {"review"}
    assert world["qdrant"].writes == []


def test_the_daily_cap_still_holds_with_the_distiller(world, chat):
    server = chat(replies(GOOD))
    result = _run(world, _provider(world, server.url, capture_auto_apply=True, capture_daily_auto_cap=1))
    assert sum(c["route"] == "auto" for c in result["report"]["candidates"]) == 1
    assert len(world["qdrant"].collection("memory")) == 1


# --- digest ------------------------------------------------------------------------------------


def test_the_digest_shows_the_distilled_sentence(world, chat):
    from qdrant_memory.capture_digest import digest

    server = chat(replies(GOOD))
    _run(world, _provider(world, server.url))
    text = digest(str(world["home"]), now=NOW)
    assert RULE_FACT in text and RULE not in text
