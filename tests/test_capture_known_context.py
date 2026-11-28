"""Capture round 2: known-context dedupe (``capture_known_context``) and the dense dedupe fix.

A lane A candidate whose content is already in a source this user actually has is marked
known and never queued: the plugin's collection (live points of any kind), the built-in
``memories/MEMORY.md`` and ``memories/USER.md`` of the run's HERMES_HOME, ``SOUL.md``, and the
files listed in ``capture_known_context_files``.

Failure modes, each pinned by a test below:
- with every source missing or empty (a fresh install), the step changes anything: what is
  queued, what the report says per candidate, or the run fails;
- a missing, unreadable, binary or non-file source breaks the run instead of being skipped;
- a quarantined, superseded, deprecated, ``superseded_by``-linked or lineage-record point, or
  a conversation-turn transcript (the candidate's own words), makes a candidate known;
- a known candidate is queued anyway, or sent to the distiller (a wasted call);
- a match on a stored point does not merge the citation into that point;
- the report carries the message or the matched source text instead of the source kind;
- the reranker, when configured, cannot confirm a match below the dense threshold; or a
  reranker failure breaks the run instead of falling back to dense only;
- a failing collection search marks the candidate known (it must go on, to review);
- the dense dedupe after distillation compares only the distilled sentence, so a raw
  message that near-duplicates a stored capture no longer merges (reviewer m1).
"""
from __future__ import annotations

import json
import os
import sqlite3

import pytest

from capture_support import BagEmbedding, FakeChat, MemQdrant, add_message, add_session, make_db, make_provider, verdict
from qdrant_memory import capture_known as ck
from qdrant_memory import capture_queue as cq
from qdrant_memory import capture_run as crun

NOW = 1_794_100_000.0
RULE = "From now on keep the nightly backups on the second disk only."
PREF = "I prefer short status reports written in Spanish from now on."
OTHER = "Always label the deploy tickets with the owning team name."
KNOWN_RULE = "Keep the nightly backups on the second disk only."  # what a source already says
UNRELATED = "Project gamma uses port 8123 for its local dashboard."


@pytest.fixture
def world(tmp_path):
    db = tmp_path / "state" / "state.db"
    conn = make_db(db)
    ids = {}
    add_session(conn, "dm")
    ids["rule"] = add_message(conn, "dm", "user", RULE, 1)
    ids["pref"] = add_message(conn, "dm", "user", PREF, 2)
    ids["other"] = add_message(conn, "dm", "user", OTHER, 3)
    conn.commit()
    conn.close()
    home = tmp_path / "home"
    home.mkdir()
    return {"db": db, "home": home, "ids": ids, "qdrant": MemQdrant(), "tmp": tmp_path}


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


def _provider(world, **config):
    return make_provider(world["home"], world["db"], world["qdrant"], session_id="cli", **config)


def _run(provider, apply=True):
    return crun.run_capture(provider, apply=apply, now=NOW)


def _queued(world):
    return {e["msg_id"]: e for e in cq.CaptureQueue(str(world["home"])).events() if e["event"] == "queued"}


def _stable(result, world):
    """Per-candidate report rows and queued events without clocks and run ids."""
    rows = [{k: v for k, v in c.items()} for c in result["report"]["candidates"]]
    events = []
    for e in cq.CaptureQueue(str(world["home"])).events():
        events.append({k: v for k, v in e.items() if k not in ("at", "run_id", "expires_at", "write")})
    return rows, events, result["report"]["counts"]


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _point(world, pid, text, **payload):
    world["qdrant"].upsert("memory", [{"id": pid, "vector": BagEmbedding().embed_document(text),
                                       "payload": {"text": text, **payload}}])


# --- a user with nothing ---------------------------------------------------------------------------


def test_all_sources_missing_changes_nothing(world, tmp_path):
    on = _run(_provider(world))
    on_view = _stable(on, world)
    # the same world with the step off
    other = tmp_path / "off"
    other.mkdir()
    (other / "home").mkdir()
    off_world = {**world, "home": other / "home", "qdrant": MemQdrant()}
    off = _run(_provider(off_world, capture_known_context=False))
    assert on_view == _stable(off, off_world)
    block = on["report"]["known_context"]
    assert block["status"] == "on" and block["sources"] == {} and block["known"] == 0
    assert "known_context" not in off["report"] or off["report"]["known_context"]["status"] == "off"


def test_empty_and_whitespace_sources_change_nothing(world):
    _write(world["home"] / "memories" / "MEMORY.md", "")
    _write(world["home"] / "memories" / "USER.md", "\n§\n  \n")
    _write(world["home"] / "SOUL.md", "   \n")
    result = _run(_provider(world))
    assert set(_queued(world)) == set(world["ids"].values())
    assert result["report"]["known_context"]["known"] == 0


@pytest.mark.parametrize("make_bad", ["directory", "binary", "unreadable"])
def test_a_broken_source_is_skipped_silently(world, make_bad):
    path = world["home"] / "memories" / "MEMORY.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if make_bad == "directory":
        path.mkdir()
    elif make_bad == "binary":
        path.write_bytes(b"\xff\xfe\x00\x81" * 64)
    else:
        path.write_text(KNOWN_RULE, encoding="utf-8")
        os.chmod(path, 0)
    try:
        result = _run(_provider(world))
    finally:
        if make_bad == "unreadable":
            os.chmod(path, 0o600)
    assert set(_queued(world)) == set(world["ids"].values()) or make_bad == "unreadable" and os.geteuid() == 0
    assert result["report"]["known_context"]["status"] == "on"


# --- sources that know --------------------------------------------------------------------------------


@pytest.mark.parametrize("relative,kind", [
    ("memories/MEMORY.md", "builtin_memory"),
    ("memories/USER.md", "builtin_user"),
    ("SOUL.md", "soul"),
])
def test_a_candidate_known_by_a_file_is_not_queued_and_the_report_names_only_the_kind(world, chat, relative, kind):
    _write(world["home"] / relative, f"{UNRELATED}\n§\n{KNOWN_RULE}\n§\nSomething else entirely here.")
    server = chat(lambda user: verdict(fact="A distilled sentence for this row."))
    result = _run(_provider(world, capture_distill_enabled=True, capture_distill_url=server.url,
                            capture_distill_model="m", capture_distill_timeout_s=2.0))

    assert world["ids"]["rule"] not in _queued(world)
    assert world["ids"]["pref"] in _queued(world) and world["ids"]["other"] in _queued(world)
    assert not any(RULE in json.loads(u)["message"] for u in server.user_contents())  # no call spent
    (row,) = [c for c in result["report"]["candidates"] if c.get("reason") == f"known_context:{kind}"]
    assert row["route"] == "drop" and row["known"]["kind"] == kind and row["known"]["method"] in ("dense", "rerank")
    assert result["report"]["known_context"]["by_kind"] == {kind: 1}
    blob = cq.run_report_path(str(world["home"]), result["report"]["run_id"]).read_text()
    for text in (RULE, KNOWN_RULE, UNRELATED, "nightly"):
        assert text not in blob


def test_a_listed_context_file_counts_and_a_missing_one_is_skipped(world, tmp_path):
    listed = tmp_path / "AGENTS.md"
    _write(listed, f"# Rules\n\n{KNOWN_RULE}\n")
    result = _run(_provider(world, capture_known_context_files=[str(listed), str(tmp_path / "missing.md")]))
    assert world["ids"]["rule"] not in _queued(world)
    assert result["report"]["known_context"]["by_kind"] == {"context_file": 1}


def test_a_match_on_a_stored_point_merges_the_citation_into_it(world):
    pid = "00000000-0000-0000-0000-0000000000a1"
    _point(world, pid, KNOWN_RULE, source_type="indexed_file", memory_kind="source_chunk")
    result = _run(_provider(world))

    (cand,) = [c for c in result["candidates"] if c["msg_id"] == world["ids"]["rule"]]
    assert cand["route"] == "merge_point" and cand["into"] == pid and cand["outcome"] == "merged"
    assert cand["known"]["kind"] == "collection"
    point = world["qdrant"].collection("memory")[pid]
    cited = [c["first_msg_id"] for c in point["payload"]["session_origin"]["citations"]]
    assert cited == [world["ids"]["rule"]] and point["payload"]["text"] == KNOWN_RULE
    assert world["ids"]["rule"] not in _queued(world)
    merged = [e for e in cq.CaptureQueue(str(world["home"])).events() if e["event"] == "merged"]
    assert [e["rule"] for e in merged] == ["dedupe:known_context"]


@pytest.mark.parametrize("flags", [
    {"consolidation_quarantined": True},
    {"fact_status": "superseded"},
    {"fact_status": "deprecated"},
    {"superseded_by": ["00000000-0000-0000-0000-0000000000ff"]},
    {"lineage_record": True},
    {"lineage_pending": True},
    {"source_type": "conversation", "memory_kind": "conversation_turn"},
])
def test_a_retired_point_or_a_transcript_never_makes_a_candidate_known(world, flags):
    _point(world, "00000000-0000-0000-0000-0000000000b2", RULE, **flags)  # the very words
    result = _run(_provider(world, capture_dedupe_threshold=1.01))  # isolate the known step
    assert world["ids"]["rule"] in _queued(world)
    assert result["report"]["known_context"]["known"] == 0


def test_a_failing_collection_search_never_marks_known(world):
    class Broken(MemQdrant):
        def search(self, *args, **kwargs):
            raise RuntimeError("search down")

    world["qdrant"] = Broken()
    result = _run(_provider(world))
    assert set(_queued(world)) == set(world["ids"].values())
    assert any("known context" in e for e in result["report"]["errors"])


# --- the reranker ----------------------------------------------------------------------------------------


def test_the_reranker_confirms_a_match_below_the_dense_threshold(world, monkeypatch):
    _write(world["home"] / "memories" / "MEMORY.md", f"{UNRELATED}\n§\nBackups: second disk, nightly.")
    seen = []

    def fake_rerank(url, query, documents, timeout):
        seen.append(url)
        return sorted(((i, 3.0 if "second disk" in d and "disk only" in query else -5.0)
                       for i, d in enumerate(documents)), key=lambda p: -p[1])

    monkeypatch.setattr(ck, "rerank", fake_rerank)
    result = _run(_provider(world, session_recall_rerank_url="http://127.0.0.1:9", capture_known_dense_threshold=0.99))
    assert world["ids"]["rule"] not in _queued(world) and seen
    (row,) = [c for c in result["report"]["candidates"] if c.get("reason", "").startswith("known_context")]
    assert row["known"]["method"] == "rerank" and row["known"]["kind"] == "builtin_memory"


def test_a_reranker_failure_never_marks_known_and_dense_still_holds(world, monkeypatch):
    _write(world["home"] / "memories" / "MEMORY.md", f"Backups: second disk, nightly.\n§\n{PREF}")

    def down(url, query, documents, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(ck, "rerank", down)
    result = _run(_provider(world, session_recall_rerank_url="http://127.0.0.1:9"))
    assert world["ids"]["rule"] in _queued(world)  # below the dense threshold, unconfirmed: goes on
    assert world["ids"]["pref"] not in _queued(world)  # a dense match needs no reranker
    block = result["report"]["known_context"]
    assert block["rerank_errors"] >= 1 and block["by_method"] == {"dense": 1}


def test_the_step_off_marks_nothing(world):
    _write(world["home"] / "memories" / "MEMORY.md", KNOWN_RULE)
    result = _run(_provider(world, capture_known_context=False))
    assert world["ids"]["rule"] in _queued(world)
    assert result["report"]["known_context"]["status"] == "off"


def test_excluded_capture_ids_are_not_known_sources():
    """The harness excludes labelled captures (stored after approval) from the sources."""
    flt = ck.collection_filter(exclude_candidate_ids=["abc"])
    assert {"key": "capture_candidate_id", "match": {"any": ["abc"]}} in flt["must_not"]


# --- m1: the dense dedupe sees the raw message too -----------------------------------------------------


def test_a_raw_near_duplicate_of_a_stored_capture_still_merges_after_distillation(world, chat):
    pid = "00000000-0000-0000-0000-0000000000c3"
    _point(world, pid, RULE + " Thanks.", capture_lane="heuristic", source_type="source_extraction")
    server = chat(lambda user: verdict(fact="Le disque secondaire reçoit chaque sauvegarde nocturne."))
    result = _run(_provider(world, capture_known_context=False, capture_distill_enabled=True,
                            capture_distill_url=server.url, capture_distill_model="m", capture_distill_timeout_s=2.0))
    (cand,) = [c for c in result["candidates"] if c["msg_id"] == world["ids"]["rule"]]
    assert cand["route"] == "merge_point" and cand["into"] == pid
    assert world["ids"]["rule"] not in _queued(world)
