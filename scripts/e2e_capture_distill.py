#!/usr/bin/env python3
"""End-to-end check of the capture distiller through ``hermes qdrant capture run --apply``.

Runs the real CLI path (the plugin's parser and ``execute_command``) with a provider built by
``initialize`` from a temporary HERMES_HOME, against a real Qdrant, a real embedding server
and a real OpenAI-compatible endpoint for the distiller, on a temporary ``state.db``:

    python3 scripts/e2e_capture_distill.py --work-dir DIR --distill-url http://127.0.0.1:8080/v1 \\
        --distill-model MODEL (--synthetic | --from-state-db PATH --session SID [--session SID ...]) \\
        [--qdrant-url http://127.0.0.1:6333] [--embedding-url http://127.0.0.1:8080/v1] \\
        [--embedding-model bge-m3] [--prefix tmp_ds_] [--max-calls 12] [--out receipt.json]

``--synthetic`` builds a ``state.db`` from the host schema with a few invented owner messages
(repeatable, no private text). ``--from-state-db`` copies the named sessions' rows into a new
temporary ``state.db`` (the source is attached read-only and never written).

Checks, in order:

1. an empty-sources user (fresh home: no built-in memory, no ``SOUL.md``, empty collection),
   the distiller pointed at a closed port: known-context dedupe marks nothing, every candidate
   goes to review with the message as its fact, nothing is dropped or auto-applied; then a
   CLI batch reject;
2. ``capture run --apply`` with the distiller on, on a home whose ``memories/MEMORY.md`` and
   collection already hold one candidate each (synthetic mode): the first is dropped as
   known and never queued, the second merges its citation into the stored point; the family
   category is set to ``drop`` by ``capture_sensitive_policy`` (no family item is queued, its
   drop row holds the reason only); queue, auto route, report;
3. ``capture approve`` of several distilled items in one CLI call;
4. a home with ``capture_heuristic_enabled: false`` and the mirror on: no lane A item, no
   distiller call, the mirror still writes;
5. the run reports hold no message text; the production collections, the real
   ``$HERMES_HOME/qdrant_memory`` files and the source ``state.db`` directory listing are
   unchanged.

Safety: writes only the collections it creates (``<prefix><run>_memory`` / ``_learnings``; the
prefix must start with ``tmp_ds_``), deleted at the end, also on failure, with their absence
verified; every Qdrant client refuses writes to the production collections. The work
directory (temporary homes, the copied ``state.db``) is created mode 0700 and holds message
text: keep it private. The receipt carries ids, digests, counts and statuses only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import socket
import sqlite3
import sys
import time
import traceback
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT))

REQUIRED_PREFIX = "tmp_ds2_"
FORBIDDEN = frozenset({"hermes_memory", "hermes_learnings", "hermes_session_windows", "resystbot_learnings",
                       "picoclaw_memory", "hermes_memory_local27b", "hermes_learnings_local27b",
                       "hermes_session_windows_local27b"})
SCHEMA = PLUGIN_ROOT / "tests" / "fixtures" / "state_db_schema.sql"
T0 = time.time() - 3600

SYNTHETIC = [  # (role, text): invented, no real conversation
    ("assistant", "Which disk should the nightly backup job write to?"),
    ("user", "From now on keep the nightly backups on the second disk only, the first one is for scratch."),
    ("assistant", "Noted: nightly backups go to the second disk."),
    ("user", "Thanks, that is all for tonight."),
    ("assistant", "Here is the draft of the landing page with the button at the top."),
    ("user", "I don't like this version, move the button down for now."),
    ("assistant", "Done. Anything else on the page?"),
    ("user", "Yesterday I always forgot to close the laptop before the train, it was a long week."),
    ("assistant", "Should status updates be long or short?"),
    ("user", "Prefiero que los resúmenes de estado sean cortos, en español y con los comandos al final."),
    ("assistant", "Entendido, los resúmenes serán cortos."),
    ("user", "Recuerda que el informe semanal del proyecto Atlas siempre empieza con la tabla de resumen."),
    ("assistant", "Which time zone should the Atlas reports use?"),
    ("user", "Por defecto usa siempre la zona horaria de Santiago en los informes del proyecto Atlas."),
    ("assistant", "Anything else for the release checklist?"),
    ("user", "Always run the database migrations on a staging copy before production."),
    ("assistant", "Noted. Should I block Tuesday afternoons in the calendar?"),
    ("user", "Recuerda que mi hermana recoge a los niños del colegio todos los martes, así que ese día no agendes "
             "nada a las 16:00."),
]
# What the distiller-on home already knows (synthetic mode): one built-in memory entry, one stored point.
KNOWN_MEMORY_ENTRY = "El informe semanal del proyecto Atlas siempre empieza con la tabla de resumen."
KNOWN_POINT_TEXT = "Always run the database migrations on a staging copy before production."
SOUL_TEXT = "You are a careful assistant.\n\nPrefer short answers about the garden irrigation timer.\n"
MIRROR_ENTRY = "The irrigation timer in the garden runs at 06:30 on weekdays."


class Receipt:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, passed: bool, **observed: Any) -> bool:
        self.checks.append({"check": name, "pass": bool(passed), **observed})
        print(f"{'PASS' if passed else 'FAIL'} {name} {json.dumps(observed, sort_keys=True)[:400]}", flush=True)
        return bool(passed)

    def crash(self, name: str, exc: BaseException) -> None:
        self.checks.append({"check": name, "pass": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                            "traceback_tail": traceback.format_exc().splitlines()[-3:]})
        print(f"FAIL {name} crashed: {type(exc).__name__}", flush=True)


def tree_digest(root: Path) -> dict[str, str]:
    out = {}
    if root.exists():
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            out[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def closed_port_url() -> str:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}/v1"


def make_state_db(path: Path, *, synthetic: bool, source: str = "", sessions: list[str] | None = None) -> dict:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    if synthetic:
        conn.execute("INSERT INTO sessions (id, source, user_id, chat_type, origin_json, title, started_at) "
                     "VALUES ('e2e-synthetic', 'cli', NULL, NULL, NULL, 'e2e synthetic', ?)", (T0,))
        for n, (role, text) in enumerate(SYNTHETIC):
            conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid) "
                         "VALUES ('e2e-synthetic', ?, ?, ?, ?)", (role, text, T0 + n, uuid.uuid4().hex[:12]))
        # One accepted built-in memory tool call, for the mirror (lane C).
        n = len(SYNTHETIC)
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid) "
                     "VALUES ('e2e-synthetic', 'user', 'Note where the irrigation timer schedule is.', ?, ?)",
                     (T0 + n, uuid.uuid4().hex[:12]))
        call = {"id": "e2e-mem-1", "type": "function", "function": {"name": "memory", "arguments": json.dumps(
            {"target": "memory", "action": "add", "content": MIRROR_ENTRY})}}
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid, tool_calls) "
                     "VALUES ('e2e-synthetic', 'assistant', '', ?, ?, ?)",
                     (T0 + n + 1, uuid.uuid4().hex[:12], json.dumps([call])))
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, message_uid, tool_call_id) "
                     "VALUES ('e2e-synthetic', 'tool', ?, ?, ?, 'e2e-mem-1')",
                     (json.dumps({"success": True, "done": True, "target": "memory"}), T0 + n + 1.5,
                      uuid.uuid4().hex[:12]))
    else:
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{source}?mode=ro",))
        cols = {table: [r[1] for r in conn.execute(f"PRAGMA main.table_info({table})")]
                for table in ("sessions", "messages")}
        src_cols = {table: {r[1] for r in conn.execute(f"PRAGMA src.table_info({table})")}
                    for table in ("sessions", "messages")}
        marks = ",".join("?" for _ in sessions or [])
        for table, key in (("sessions", "id"), ("messages", "session_id")):
            shared = [c for c in cols[table] if c in src_cols[table]]
            names = ",".join(shared)
            conn.execute(f"INSERT INTO main.{table} ({names}) SELECT {names} FROM src.{table} "
                         f"WHERE {key} IN ({marks})", list(sessions or []))
        conn.commit()
        conn.execute("DETACH DATABASE src")
    conn.commit()
    counts = {"sessions": conn.execute("SELECT count(*) FROM sessions").fetchone()[0],
              "messages": conn.execute("SELECT count(*) FROM messages").fetchone()[0]}
    conn.close()
    os.chmod(path, 0o600)
    return counts


def load_cli():
    spec = importlib.util.spec_from_file_location("qdrant_plugin_cli_e2e", PLUGIN_ROOT / "cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class World:
    def __init__(self, args, work: Path, names: dict[str, str], admin: Any, receipt: Receipt) -> None:
        self.args, self.work, self.names, self.admin, self.receipt = args, work, names, admin, receipt
        self.cli = load_cli()
        import argparse as _argparse

        self.parser = _argparse.ArgumentParser(prog="hermes")
        qdrant = self.parser.add_subparsers(dest="command", required=True).add_parser("qdrant")
        self.cli.register_cli(qdrant)

    def home(self, name: str, state_db: Path, distill_url: str, **extra: Any) -> Path:
        home = self.work / name
        home.mkdir(mode=0o700)
        config = {
            "qdrant_url": self.args.qdrant_url, "embedding_url": self.args.embedding_url,
            "embedding_model": self.args.embedding_model, "collection_name": self.names["memory"],
            "learning_collection_name": self.names["learnings"],
            "session_recall_collection": self.names["memory"] + "_windows_unused", "session_recall_enabled": False,
            "session_recall_auto_index": False, "session_recall_state_db": str(state_db), "auto_recall": False,
            # Auto on with a cap of one: the route is exercised and the other kept items stay in review.
            "sync_turns": False, "capture_mode": "on", "capture_auto_apply": True, "capture_daily_auto_cap": 1,
            "capture_distill_enabled": True, "capture_distill_url": distill_url,
            "capture_distill_model": self.args.distill_model, "capture_distill_timeout_s": 90,
            "capture_distill_max_calls": self.args.max_calls,
            **({"session_recall_rerank_url": self.args.rerank_url} if self.args.rerank_url else {}),
            **extra,
        }
        (home / "qdrant_memory.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        return home

    def provider_factory(self, home: Path):
        def factory():
            from qdrant_memory.cli_core import _load_provider_class
            from qdrant_memory.client import QdrantClient

            os.environ["HERMES_HOME"] = str(home)
            provider = _load_provider_class()()  # the class the CLI's default factory builds
            provider.initialize("cli", hermes_home=str(home), platform="cli", agent_context="cli")
            for key in ("collection_name", "learning_collection_name"):
                if provider._config[key] in FORBIDDEN or not provider._config[key].startswith(REQUIRED_PREFIX):
                    raise SystemExit(f"refusing provider collection {provider._config[key]!r}")
            provider._qdrant = QdrantClient(self.args.qdrant_url, timeout=60.0, read_only_collections=FORBIDDEN)
            if provider._writer is not None:
                provider._writer.qdrant = provider._qdrant
            return provider
        return factory

    def cli_run(self, home: Path, argv: list[str]) -> tuple[int, Any, str]:
        from qdrant_memory.cli_core import execute_command

        args = self.parser.parse_args(["qdrant", *argv])
        out, err = io.StringIO(), io.StringIO()
        code = execute_command(args, provider_factory=self.provider_factory(home), stdout=out, stderr=err)
        text = out.getvalue().strip()
        try:
            payload = json.loads(text) if text else None
        except ValueError:
            payload = None
        return code, payload, err.getvalue()[-400:]


def queue_events(home: Path) -> list[dict[str, Any]]:
    path = home / "qdrant_memory" / "capture" / "queue.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def messages(state_db: Path) -> dict[int, str]:
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    try:
        return {int(r[0]): str(r[1] or "") for r in conn.execute("SELECT id, content FROM messages")}
    finally:
        conn.close()


def check_distilled_run(world: World, home: Path, state_db: Path) -> dict[str, Any]:
    r = world.receipt
    code, report, err = world.cli_run(home, ["capture", "run", "--apply", "--json"])
    r.check("run_apply_exit_0", code == 0 and isinstance(report, dict), code=code, stderr_tail=err[-200:] if code else "")
    report = report or {}
    distill = report.get("distill") or {}
    r.check("report_has_distiller_block", distill.get("status") == "on" and distill.get("calls", 0) > 0,
            **{k: distill.get(k) for k in ("prompt_version", "model", "calls", "kept", "dropped", "failed", "skipped",
                                           "latency_s")})
    events = queue_events(home)
    queued = [e for e in events if e["event"] == "queued" and e.get("lane") == "heuristic"]
    rows = report.get("candidates") or []
    dropped = [c for c in rows if str(c.get("reason", "")).startswith("distill_drop:")]
    kept = [e for e in queued if "original_fact" in e]
    failed = [e for e in queued if (e.get("distill") or {}).get("status") in ("error", "skipped")]
    r.check("every_queued_heuristic_item_records_the_prompt_version",
            bool(queued) and all((e.get("distill") or {}).get("prompt_version") == distill.get("prompt_version")
                                 for e in queued), queued=len(queued))
    dropped_ids = {c["candidate_id"] for c in dropped}
    r.check("dropped_candidates_never_reach_the_queue", not dropped_ids & {e["candidate_id"] for e in events},
            dropped=len(dropped_ids))
    r.check("drop_rows_hold_only_ids_and_reasons",
            all(set(c) <= {"candidate_id", "route", "reason", "lane", "distill"} for c in dropped))
    known = [c for c in rows if str(c.get("reason", "")).startswith("known_context:")]
    merged_known = [c for c in rows if c.get("route") == "merge_point" and c.get("known")]
    policy_drops = [c for c in rows if str(c.get("reason", "")).startswith("sensitive_policy:")]
    block = report.get("known_context") or {}
    r.check("known_rows_hold_only_ids_kind_and_score",
            all(set(c) <= {"candidate_id", "route", "reason", "lane", "known"} for c in known)
            and all(set(c["known"]) == {"kind", "method", "score"} for c in known + merged_known),
            known=len(known), merged=len(merged_known), by_kind=block.get("by_kind"), sources=block.get("sources"))
    r.check("known_candidates_never_reach_the_queue", not {c["candidate_id"] for c in known + merged_known}
            & {e["candidate_id"] for e in events if e["event"] == "queued"})
    if world.args.synthetic:
        r.check("a_builtin_memory_entry_makes_its_candidate_known",
                any(c["reason"] == "known_context:builtin_memory" for c in known), by_kind=block.get("by_kind"))
        seeded = world.seeded_point
        got = world.admin.retrieve(world.names["memory"], [seeded], with_payload=True) or [{}]
        cited = [c.get("first_msg_id") for c in ((got[0].get("payload") or {}).get("session_origin") or {})
                 .get("citations") or []]
        r.check("a_stored_point_match_merges_the_citation_into_it",
                any(c.get("into") == seeded and c.get("outcome") == "merged" for c in merged_known) and len(cited) == 1
                and (got[0].get("payload") or {}).get("text") == KNOWN_POINT_TEXT, cited=len(cited))
    r.check("policy_drop_rows_hold_the_reason_only",
            all(set(c) <= {"candidate_id", "route", "reason", "lane"} for c in policy_drops), count=len(policy_drops))
    r.check("no_queued_item_of_a_dropped_category",
            not any((e.get("distill") or {}).get("sensitive_category") == "family" for e in queued),
            family_policy_drops=sum(c["reason"] == "sensitive_policy:family" for c in policy_drops))
    r.check("sensitive_items_never_auto_apply",
            not any(c.get("route") == "auto" and ((c.get("distill") or {}).get("sensitive_category") not in
                                                  (None, "none") or c.get("sensitive")) for c in rows))
    body = messages(state_db)
    r.check("kept_items_queue_the_distilled_sentence_cited_to_the_message",
            all(e["fact"] != e["original_fact"] and e["citation"]["first_msg_id"] == e["citation"]["last_msg_id"]
                == e["msg_id"] and e["write"]["candidate"]["proposed_payload"]["text"] == e["fact"]
                and e["write"]["candidate"]["proposed_payload"]["capture_original_fact_sha256"]
                == hashlib.sha256(e["original_fact"].encode()).hexdigest() for e in kept),
            kept=len(kept), failed_or_skipped=len(failed))
    r.check("failed_or_skipped_items_queue_the_message_unchanged",
            all("original_fact" not in e and e["route"] == "review" for e in failed), count=len(failed))
    points = world.admin.scroll_by_filter(world.names["memory"], {"must": []}, limit=256, with_payload=True) or []
    point_cids = {p.get("payload", {}).get("capture_candidate_id") for p in points}
    auto = [c for c in rows if c.get("route") == "auto"]
    r.check("no_point_for_a_dropped_candidate", not dropped_ids & point_cids, points=len(points))
    r.check("auto_points_store_the_distilled_sentence",
            all(p["payload"].get("capture_fact_edited") is True for p in points
                if p.get("payload", {}).get("capture_candidate_id") in {c["candidate_id"] for c in auto}),
            auto=len(auto), auto_verdicts=sorted({str(c.get("auto_verdict")) for c in rows if c.get("auto_verdict")}))
    report_file = home / "qdrant_memory" / "capture" / "runs" / f"{report.get('run_id')}.json"
    blob = report_file.read_text(encoding="utf-8") if report_file.exists() else ""
    leaked = [mid for mid, text in body.items() if len(text) >= 24 and text[:60] in blob]
    leaked += [e["candidate_id"][:12] for e in kept if e["fact"][:40] in blob]
    r.check("run_report_holds_no_message_or_distilled_text", bool(blob) and not leaked, leaked=len(leaked))
    return {"report": report, "kept": kept, "dropped": dropped, "auto": auto}


def check_batch_approve_and_reject(world: World, home: Path, state_db: Path, kept: list[dict[str, Any]]) -> None:
    from qdrant_memory.session_origin import verify_citation

    r = world.receipt
    pending = [e for e in kept if e["route"] == "review"]
    ids = [e["candidate_id"][:12] for e in pending[:3]]
    if len(ids) < 2:
        r.check("batch_approve_has_two_distilled_items", False, available=len(ids))
        return
    code, payload, err = world.cli_run(home, ["capture", "approve", *ids, "--no-dry-run", "--approve", "--json"])
    results = (payload or {}).get("results") or []
    r.check("cli_batch_approve_stores_each_distilled_sentence", code == 0 and (payload or {}).get("ok") == len(ids),
            code=code, ok=(payload or {}).get("ok"), failed=(payload or {}).get("failed"))
    for event, result in zip(pending, results):
        got = world.admin.retrieve(world.names["memory"], [result.get("point_id")], with_payload=True) or [{}]
        payload_ = got[0].get("payload") or {}
        citation = ((payload_.get("session_origin") or {}).get("citations") or [{}])[0]
        r.check(f"approved_{event['candidate_id'][:12]}_binds_to_its_source_row",
                payload_.get("text") == event["fact"] and payload_.get("capture_fact_edited") is True
                and payload_.get("capture_original_fact_sha256") == event["original_fact_sha256"]
                and citation.get("first_msg_id") == citation.get("last_msg_id") == event["msg_id"]
                and verify_citation(citation, state_db=str(state_db))["status"] == "verified",
                point_id=result.get("point_id"))
    audit = [e for e in queue_events(home) if e["event"] in ("approved", "applied")
             and e["candidate_id"][:12] in ids]
    r.check("approval_audit_marks_the_edit_with_digests_only",
            len(audit) == 2 * len(ids) and all(e.get("fact_edited") is True and "fact" not in e for e in audit))



def check_distiller_down(world: World, state_db: Path) -> None:
    """The empty-sources user: nothing in the collection, no built-in memory, no SOUL.md."""
    r = world.receipt
    home = world.home("home-distiller-down", state_db, closed_port_url())
    code, report, _ = world.cli_run(home, ["capture", "run", "--apply", "--json"])
    report = report or {}
    block = report.get("known_context") or {}
    r.check("empty_sources_user_marks_nothing_known",
            block.get("status") == "on" and block.get("sources") == {} and block.get("known") == 0
            and not any(str(c.get("reason", "")).startswith("known_context:") or c.get("known")
                        for c in report.get("candidates") or []),
            checked=block.get("checked"), sources=block.get("sources"))
    events = [e for e in queue_events(home) if e["event"] == "queued" and e.get("lane") == "heuristic"]
    rows = report.get("candidates") or []
    points = world.admin.scroll_by_filter(world.names["memory"], {"must": []}, limit=256, with_payload=True) or []
    r.check("distiller_down_every_candidate_goes_to_review_with_the_message",
            code == 0 and bool(events) and all(e["route"] == "review" and "original_fact" not in e for e in events)
            and not any(str(c.get("reason", "")).startswith("distill_drop:") for c in rows)
            and not any(c.get("route") == "auto" for c in rows) and not points,
            queued=len(events), failed=(report.get("distill") or {}).get("failed"),
            skipped=(report.get("distill") or {}).get("skipped"), errors=len(report.get("errors") or []))
    ids = [e["candidate_id"][:12] for e in events[:2]]
    code, payload, _ = world.cli_run(home, ["capture", "reject", *ids, "--no-dry-run", "--approve", "--json"])
    rejected = {e["candidate_id"][:12] for e in queue_events(home) if e["event"] == "rejected"}
    r.check("cli_batch_reject_records_each_rejection", code == 0 and len(ids) == 2 and (payload or {}).get("ok") == 2
            and rejected == set(ids), rejected=len(rejected))


def check_heuristic_off_mirror_on(world: World, state_db: Path) -> None:
    r = world.receipt
    home = world.home("home-heuristic-off", state_db, world.args.distill_url, capture_heuristic_enabled=False,
                      capture_mirror_builtin_memory=True)
    code, report, err = world.cli_run(home, ["capture", "run", "--apply", "--json"])
    report = report or {}
    events = queue_events(home)
    rows = report.get("candidates") or []
    mirror = [c for c in rows if c.get("lane") == "mirror"]
    points = world.admin.scroll_by_filter(world.names["memory"], {"must": [{"key": "capture_lane",
                                                                            "match": {"value": "mirror"}}]},
                                          limit=64, with_payload=True) or []
    r.check("heuristic_off_lane_a_queues_nothing",
            code == 0 and report.get("heuristic_enabled") is False
            and not any(e.get("lane") == "heuristic" for e in events) and not any(c.get("lane") == "heuristic"
                                                                                   for c in rows)
            and "distill" in report and (report["distill"] or {}).get("calls") == 0,
            code=code, stderr_tail=err[-200:] if code else "", calls=(report.get("distill") or {}).get("calls"))
    r.check("heuristic_off_mirror_still_writes",
            any(c.get("route") == "mirror" and c.get("outcome") == "applied" for c in mirror)
            and any((p.get("payload") or {}).get("text") == MIRROR_ENTRY for p in points) if world.args.synthetic
            else code == 0, mirror=len(mirror), points=len(points))


def seed_known_sources(world: World, home: Path) -> str:
    """The distiller-on home's existing knowledge: a MEMORY.md entry, a SOUL.md, one stored point."""
    from qdrant_memory.embeddings import EmbeddingClient

    (home / "memories").mkdir(mode=0o700)
    (home / "memories" / "MEMORY.md").write_text(f"{MIRROR_ENTRY}\n§\n{KNOWN_MEMORY_ENTRY}", encoding="utf-8")
    (home / "memories" / "USER.md").write_text("", encoding="utf-8")
    (home / "SOUL.md").write_text(SOUL_TEXT, encoding="utf-8")
    client = EmbeddingClient(world.args.embedding_url, world.args.embedding_model)
    point = str(uuid.uuid4())
    world.admin.ensure_collection(world.names["memory"], 1024, "Cosine")
    world.admin.upsert(world.names["memory"], [{"id": point, "vector": client.embed_document(KNOWN_POINT_TEXT),
                                                "payload": {"text": KNOWN_POINT_TEXT, "source_type": "indexed_file",
                                                            "memory_kind": "source_chunk",
                                                            "source_path": "docs/release.md"}}])
    return point


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work-dir", type=Path, required=True, help="Private directory (created 0700).")
    parser.add_argument("--distill-url", required=True)
    parser.add_argument("--distill-model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--from-state-db", default="")
    parser.add_argument("--session", action="append", default=[])
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--embedding-model", default="bge-m3")
    parser.add_argument("--prefix", default=REQUIRED_PREFIX)
    parser.add_argument("--max-calls", type=int, default=12)
    parser.add_argument("--rerank-url", default="", help="session_recall_rerank_url for the known-context step.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.prefix.startswith(REQUIRED_PREFIX):
        raise SystemExit(f"--prefix must start with {REQUIRED_PREFIX}")
    if args.from_state_db and not args.session:
        raise SystemExit("--from-state-db needs at least one --session")
    for key in [k for k in os.environ if k.startswith("HERMES_QDRANT_MEMORY_")]:
        os.environ.pop(key)

    from qdrant_memory.client import QdrantClient

    run = time.strftime("%m%d%H%M%S") + uuid.uuid4().hex[:4]
    names = {"memory": f"{args.prefix}{run}_memory", "learnings": f"{args.prefix}{run}_learnings"}
    if set(names.values()) & FORBIDDEN:
        raise SystemExit("refusing a production collection name")
    work = args.work_dir / f"e2e-{run}"
    args.work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    work.mkdir(mode=0o700)
    real_home = Path.home() / ".hermes"
    before_files = tree_digest(real_home / "qdrant_memory")
    source_dir = Path(args.from_state_db).parent if args.from_state_db else None
    before_listing = sorted(os.listdir(source_dir)) if source_dir else None
    admin = QdrantClient(args.qdrant_url, timeout=60.0, read_only_collections=FORBIDDEN)
    existing = set(admin.get_collections())
    if set(names.values()) & existing:
        raise SystemExit("refusing to reuse existing collections")
    before_counts = {name: admin.count(name) for name in sorted(FORBIDDEN & existing)}
    receipt = Receipt()
    state_db = work / "state.db"
    started = time.time()
    meta: dict[str, Any] = {"run": run, "collections": names, "work_dir": str(work), "synthetic": args.synthetic,
                            "sessions": args.session, "distill_url": args.distill_url,
                            "distill_model": args.distill_model, "max_calls": args.max_calls}
    try:
        meta["state_db_rows"] = make_state_db(state_db, synthetic=args.synthetic, source=args.from_state_db,
                                              sessions=args.session)
        world = World(args, work, names, admin, receipt)
        try:  # first, on empty collections: nothing is written, so the distilled run starts clean too
            check_distiller_down(world, state_db)
        except Exception as exc:  # noqa: BLE001 - recorded in the receipt
            receipt.crash("distiller_down", exc)
        home = world.home("home-distiller-on", state_db, args.distill_url,
                          capture_sensitive_policy={"family": "drop"})
        world.seeded_point = seed_known_sources(world, home) if args.synthetic else ""
        try:
            outcome = check_distilled_run(world, home, state_db)
            meta["distilled_run"] = {"run_id": outcome["report"].get("run_id"),
                                     "by_route": (outcome["report"].get("counts") or {}).get("by_route"),
                                     "drops": (outcome["report"].get("counts") or {}).get("drops"),
                                     "distill": outcome["report"].get("distill")}
            check_batch_approve_and_reject(world, home, state_db, outcome["kept"])
        except Exception as exc:  # noqa: BLE001
            receipt.crash("distilled_run", exc)
        try:
            check_heuristic_off_mirror_on(world, state_db)
        except Exception as exc:  # noqa: BLE001
            receipt.crash("heuristic_off_mirror_on", exc)
    finally:
        removed = []
        for name in names.values():
            if name in set(admin.get_collections()):
                admin._request("DELETE", f"/collections/{urllib.parse.quote(name, safe='')}")
                removed.append(name)
        for extra in [c for c in admin.get_collections() if c.startswith(f"{args.prefix}{run}")]:
            admin._request("DELETE", f"/collections/{urllib.parse.quote(extra, safe='')}")
            removed.append(extra)
        remaining = sorted(c for c in admin.get_collections() if c.startswith(f"{args.prefix}{run}"))
        receipt.check("cleanup_temp_collections_deleted", not remaining, removed=removed)
        # Strict: a live Hermes install writing meanwhile (its session-recall indexer, say) fails these
        # too; the receipt names what changed so the writer can be told apart.
        after_counts = {name: admin.count(name) for name in before_counts}
        receipt.check("production_collections_unchanged", after_counts == before_counts, counts=after_counts,
                      changed={name: [before_counts[name], after_counts[name]] for name in before_counts
                               if before_counts[name] != after_counts[name]})
        after_files = tree_digest(real_home / "qdrant_memory")
        receipt.check("real_qdrant_memory_files_byte_identical", after_files == before_files, files=len(before_files),
                      changed=sorted(k for k in set(before_files) | set(after_files)
                                     if before_files.get(k) != after_files.get(k))[:20])
        if source_dir:
            receipt.check("source_state_db_directory_listing_unchanged",
                          sorted(os.listdir(source_dir)) == before_listing)
    meta["seconds"] = round(time.time() - started, 1)
    passed = all(c["pass"] for c in receipt.checks)
    out = {"schema": "qdrant-capture-distill-e2e-v2", "pass": passed, **meta, "checks": receipt.checks}
    text = json.dumps(out, indent=1, sort_keys=True)
    (work / "receipt.json").write_text(text, encoding="utf-8")
    os.chmod(work / "receipt.json", 0o600)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(json.dumps({"pass": passed, "checks": len(receipt.checks),
                      "failed": [c["check"] for c in receipt.checks if not c["pass"]], "work_dir": str(work)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
