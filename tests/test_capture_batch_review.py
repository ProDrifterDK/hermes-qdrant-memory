"""Batch review: ``qdrant_capture_approve`` / ``qdrant_capture_reject`` and the CLI take a list of ids.

Failure modes, each pinned by a test below:
- a live batch decides an id that had no matching dry run (in the same process);
- a live batch without any dry run writes or appends anything at all;
- one bad id aborts the whole batch, or its error is lost instead of reported per id;
- a batch approve skips the citation re-check (a row edited after the dry run is stored);
- a dry run of the batch for one fact (or none) authorizes a live call with another;
- ``fact`` is accepted for several ids at once (one sentence stored under many items);
- ``id`` and ``ids`` together, an empty list or an oversized list are accepted;
- a cron session decides a batch;
- the refusal for a missing dry run does not say what to do next (single id and batch);
- the CLI does not take several ids, or takes ``--fact`` with several.
"""
from __future__ import annotations

import io
import json
import sqlite3
from argparse import Namespace

import pytest

from capture_support import MemQdrant, add_message, add_session, call, make_db, make_provider
from qdrant_memory import capture_queue as cq
from qdrant_memory.session_origin import resolve_span

TEXTS = ("From now on the staging deploys run on Tuesdays only.",
         "Remember that the archive bucket keeps ninety days of logs.",
         "I prefer short status updates with the commands at the end.")


@pytest.fixture
def world(tmp_path):
    db = tmp_path / "state" / "state.db"
    conn = make_db(db)
    add_session(conn, "captured")
    ids = [add_message(conn, "captured", "user", text, n) for n, text in enumerate(TEXTS)]
    add_session(conn, "approver-session")
    conn.commit()
    conn.close()
    home = tmp_path / "home"
    home.mkdir()
    queue = cq.CaptureQueue(str(home))
    cids = []
    for msg_id, text in zip(ids, TEXTS):
        citation = resolve_span(str(db), "captured", msg_id, msg_id, basis="extractor_source_line")
        event = cq.queued_event(run_id="run-test", lane="heuristic", kind="invariant", route="review",
                                session_id="captured", msg_id=msg_id, fact=text, citation=citation,
                                rule_ids=["remember"],
                                write=cq.heuristic_write(session_id="captured", msg_id=msg_id, kind="invariant",
                                                         fact=text, rule_ids=["remember"]))
        queue.append(event)
        cids.append(event["candidate_id"])
    return {"db": db, "home": home, "msg_ids": ids, "cids": cids, "qdrant": MemQdrant(), "queue": queue}


def _provider(world, **kw):
    return make_provider(world["home"], world["db"], world["qdrant"], **kw)


def _events(world):
    return world["queue"].path.read_bytes()


def _by_id(result):
    return {r["id"]: r for r in result["results"]}


def test_a_batch_dry_run_then_the_same_live_batch_approves_every_id(world):
    provider = _provider(world)
    short = [cid[:12] for cid in world["cids"]]

    preview = call(provider, "qdrant_capture_approve", ids=short)
    assert preview["dry_run"] is True and preview["ok"] == 3 and preview["failed"] == 0
    assert [r["short_id"] for r in preview["results"]] == short
    live = call(provider, "qdrant_capture_approve", ids=short, dry_run=False, approve=True)

    assert live["ok"] == 3 and all(r["saved"] for r in live["results"])
    assert len(world["qdrant"].collection("memory")) == 3
    statuses = {cid: item.status for cid, item in world["queue"].items().items()}
    assert set(statuses.values()) == {"applied"}


def test_a_live_batch_without_a_dry_run_is_refused_per_id_and_changes_nothing(world):
    provider = _provider(world)
    before = _events(world)
    for tool in ("qdrant_capture_approve", "qdrant_capture_reject"):
        live = call(provider, tool, ids=world["cids"], dry_run=False, approve=True)
        assert "error" not in live and live["ok"] == 0 and live["failed"] == 3
        for result in live["results"]:
            assert "dry_run=true" in result["error"] and "same" in result["error"]
    assert _events(world) == before
    assert world["qdrant"].writes == []


def test_only_ids_with_a_matching_dry_run_are_decided(world):
    provider = _provider(world)
    first, second, third = world["cids"]
    call(provider, "qdrant_capture_reject", ids=[first, second])
    live = call(provider, "qdrant_capture_reject", ids=[first, second, third], dry_run=False, approve=True)

    got = _by_id(live)
    assert got[first]["rejected"] and got[second]["rejected"]
    assert "dry_run=true" in got[third]["error"]
    statuses = {cid: item.status for cid, item in world["queue"].items().items()}
    assert statuses == {first: "rejected", second: "rejected", third: "pending"}
    # A dry run authorizes one live call: a repeat of the live batch needs a new dry run.
    again = call(provider, "qdrant_capture_reject", ids=[first], dry_run=False, approve=True)
    assert again["failed"] == 1


def test_a_batch_approve_rechecks_each_citation_and_reports_per_id(world):
    provider = _provider(world)
    first, second, third = world["cids"]
    call(provider, "qdrant_capture_approve", ids=world["cids"])
    conn = sqlite3.connect(world["db"])
    conn.execute("UPDATE messages SET content = ? WHERE id = ?", (TEXTS[1] + " Edited.", world["msg_ids"][1]))
    conn.commit()
    conn.close()

    live = call(provider, "qdrant_capture_approve", ids=world["cids"], dry_run=False, approve=True)
    got = _by_id(live)
    assert got[first]["saved"] and got[third]["saved"]
    assert "changed or is gone" in got[second]["error"]
    stored = {p["payload"]["capture_candidate_id"] for p in world["qdrant"].collection("memory").values()}
    assert stored == {first, third}
    assert world["queue"].items()[second].status == "pending"


def test_a_bad_id_does_not_stop_the_batch(world):
    provider = _provider(world)
    ids = [world["cids"][0], "0" * 12, world["cids"][0][:12]]
    preview = call(provider, "qdrant_capture_reject", ids=ids)
    assert preview["ok"] == 1 and preview["failed"] == 1  # the short id repeats the first: decided once
    assert "no capture item" in _by_id(preview)["0" * 12]["error"]


@pytest.mark.parametrize("args,needle", [
    ({"ids": ["a" * 12, "b" * 12], "fact": "One sentence."}, "one id"),
    ({"id": "a" * 12, "ids": ["b" * 12]}, "not both"),
    ({"ids": []}, "at least one"),
    ({"ids": ["a" * 12] * 0 + [f"{n:012x}" for n in range(51)]}, "at most 50"),
    ({"ids": "abc"}, "list"),
])
def test_malformed_batches_are_refused(world, args, needle):
    result = call(_provider(world), "qdrant_capture_approve", **args)
    assert needle in result["error"]


def test_a_cron_session_cannot_decide_a_batch(world):
    cron = _provider(world, platform="cron")
    for tool in ("qdrant_capture_approve", "qdrant_capture_reject"):
        assert "cron" in call(cron, tool, ids=world["cids"])["error"]


def test_the_single_id_refusal_says_what_to_do_next(world):
    provider = _provider(world)
    refused = call(provider, "qdrant_capture_approve", id=world["cids"][0], dry_run=False, approve=True)
    assert "dry_run=true" in refused["error"] and "then" in refused["error"]
    refused = call(provider, "qdrant_capture_reject", id=world["cids"][0], dry_run=False, approve=True)
    assert "dry_run=true" in refused["error"] and "then" in refused["error"]


def test_a_single_fact_dry_run_does_not_authorize_a_batch_without_it(world):
    provider = _provider(world)
    cid = world["cids"][0]
    call(provider, "qdrant_capture_approve", id=cid, fact="Staging deploys run on Tuesdays.")
    live = call(provider, "qdrant_capture_approve", ids=[cid], dry_run=False, approve=True)
    assert live["failed"] == 1 and world["qdrant"].writes == []


def test_the_schemas_offer_ids(world):
    from qdrant_memory.tools import CAPTURE_APPROVE_SCHEMA, CAPTURE_REJECT_SCHEMA

    for schema in (CAPTURE_APPROVE_SCHEMA, CAPTURE_REJECT_SCHEMA):
        params = schema["parameters"]
        assert params["properties"]["ids"]["type"] == "array"
        assert "required" not in params or "id" not in params["required"]
        assert "dry run" in schema["description"] and "ids" in schema["description"]


# --- CLI ---------------------------------------------------------------------------------------


def _cli(provider, sub, ids, **flags):
    from qdrant_memory.cli_core import _execute_capture_decision

    out = io.StringIO()
    args = Namespace(capture_subcommand=sub, id=ids, json=True, dry_run=flags.get("dry_run", True),
                     approve=flags.get("approve", False), fact=flags.get("fact"))
    code = _execute_capture_decision(args, out, lambda: provider)
    return code, (json.loads(out.getvalue()) if out.getvalue().strip() else None)


def test_the_cli_takes_several_ids(world):
    provider = _provider(world, session_id="cli")
    code, payload = _cli(provider, "approve", world["cids"][:2], dry_run=False, approve=True)
    assert code == 0 and payload["ok"] == 2
    assert len(world["qdrant"].collection("memory")) == 2
    code, payload = _cli(provider, "reject", [world["cids"][2]], dry_run=False, approve=True)
    assert code == 0 and payload["rejected"] is True  # one id: the single-item output as before


def test_the_cli_refuses_fact_with_several_ids(world):
    code, _ = _cli(_provider(world), "approve", world["cids"][:2], fact="One sentence.", dry_run=False, approve=True)
    assert code != 0 and world["qdrant"].writes == []


def test_the_cli_parser_accepts_several_ids():
    import argparse
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("qdrant_plugin_cli_batch_test",
                                                  Path(__file__).resolve().parents[1] / "cli.py")
    plugin_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin_cli)
    parser = argparse.ArgumentParser(prog="hermes")
    qdrant = parser.add_subparsers(dest="command", required=True).add_parser("qdrant")
    plugin_cli.register_cli(qdrant)
    args = parser.parse_args(["qdrant", "capture", "reject", "aaaaaaaaaaaa", "bbbbbbbbbbbb", "--no-dry-run",
                              "--approve"])
    assert args.id == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"] and args.dry_run is False and args.approve is True
    single = parser.parse_args(["qdrant", "capture", "approve", "aaaaaaaaaaaa", "--fact", "One sentence here."])
    assert single.id == ["aaaaaaaaaaaa"] and single.fact == "One sentence here."
