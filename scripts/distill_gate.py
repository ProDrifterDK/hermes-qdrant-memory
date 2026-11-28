#!/usr/bin/env python3
"""Offline gate of the capture distiller over a labelled set of heuristic candidates.

Runs ``qdrant_memory.capture_distill`` (the same prompt, context slice, schema validation and
bounds as ``capture run``) on every labelled candidate, sequentially, and reports per split
how many approvals the distiller kept and how many rejects it dropped.

Usage::

    python scripts/distill_gate.py LABELS.json --out-dir DIR --url http://127.0.0.1:8080/v1 \\
        --model MODEL [--sha256 HEX] [--state-db PATH] [--runs 3] [--split all|dev|holdout]

Labels file (JSON list; never commit one: it holds real conversation text). Each item:

- ``candidate_id``: the capture candidate id (hex); its first character fixes the split:
  ``0``-``7`` is ``dev`` (prompt work may look at it), ``8``-``f`` is ``holdout`` (evaluate it
  only with the final prompt);
- ``kind``, ``rule_ids``: what the heuristic said;
- ``session_id``, ``msg_id``: the cited ``state.db`` row (read-only, for the message and its
  context slice);
- ``queued_text``: the text the queue held (used only when the row is gone from ``state.db``);
- ``label``: ``approve`` or ``reject`` (the owner's decision);
- ``approved_fact``: for approvals, the sentence the owner stored;
- ``gate_role`` (optional): ``must_keep``, ``must_drop`` or ``excluded_from_distiller_gate``
  (not sent unless ``--include-excluded``; never scored). Without it, ``approve`` is
  ``must_keep`` and ``reject`` is ``must_drop``.

Outputs, all under ``--out-dir/<run-id>/`` (directory 0700, files 0600, private):
``results-<n>.jsonl`` (one line per item and run, with the distilled sentence next to the
owner's ``approved_fact``) and ``summary.json`` (counts per run and split, the gate, and the
kept approvals' sentences side by side). Standard output carries counts and ids only, never
message text, so it can go into a report.

Counting follows ``capture run``'s routing with the given ``--policy`` (default: every
category ``review``): an item is kept when it would reach review with a verdict (``keep``, or
a sensitivity drop that the ``review`` policy sends to review), dropped when it would never be
queued (a ``drop`` verdict, or its category's policy is ``drop``). A failure (endpoint,
timeout, invalid answer) is neither and is counted apart (in production it goes to review as
without the distiller). A message holding a secret is never sent and counts as a failure
(``possible_secret``). The gate holds when every run meets the thresholds, i.e. on the worst
run. ``--call-ledger`` keeps a per-model count of calls across invocations and refuses a run
that could pass ``--max-ledger-calls`` for ``--ledger-model``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdrant_memory.capture_distill import (  # noqa: E402
    PROMPT_VERSION,
    DistillError,
    Distiller,
    DistillSettings,
    conversation_slice,
)
from qdrant_memory.capture_reader import _context, _select_sql, classify_row  # noqa: E402
from qdrant_memory.session_origin import _Unavailable, _read_retrying  # noqa: E402

DEFAULT_GATE = {"holdout": {"approve_kept": 6, "approve_total": 7, "reject_dropped": 10, "reject_total": 13},
                "all": {"approve_kept": 16, "approve_total": 18, "reject_dropped": 22, "reject_total": 31}}
EXCLUDED = "excluded_from_distiller_gate"


def role_of(item: dict) -> str:
    role = str(item.get("gate_role") or "")
    if role:
        return role
    return "must_keep" if item.get("label") == "approve" else "must_drop"


def route_of(verdict: dict, policy: dict) -> str:
    """``kept`` or ``dropped`` as ``capture run`` routes a verdict (capture_run.route_lane_a)."""
    category = str(verdict.get("sensitive_category") or "none")
    if policy.get(category) == "drop":
        return "dropped"
    if verdict.get("decision") == "drop" and verdict.get("drop_reason") != "personal_data":
        return "dropped"
    return "kept"


def split_of(candidate_id: str) -> str:
    return "dev" if str(candidate_id)[:1].lower() in "01234567" else "holdout"


def message_for(state_db: str, item: dict) -> tuple[str, str]:
    """The candidate's message as ``capture run`` sees it (envelopes stripped, one line), and where
    it came from (``state_db`` or ``label`` when the row is gone)."""
    def work(conn):
        sql = _select_sql(conn, "m.session_id = ? AND m.id = ?")
        return conn.execute(sql, [item["session_id"], int(item["msg_id"]), 1]).fetchall()

    try:
        rows = _read_retrying(state_db, work)
    except _Unavailable:
        rows = []
    if rows:
        body = classify_row(_context(rows[0])).body
        return " ".join(body.split()), "state_db"
    return " ".join(str(item.get("queued_text") or "").split()), "label"


def private_dir(base: Path, run_id: str) -> Path:
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = base / run_id
    path.mkdir(exist_ok=False, mode=0o700)
    os.chmod(path, 0o700)
    return path


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, 0o600)


def score(rows: list[dict], split: str) -> dict:
    chosen = [r for r in rows if (split == "all" or r["split"] == split) and r["role"] != EXCLUDED]
    approvals = [r for r in chosen if r["role"] == "must_keep"]
    rejects = [r for r in chosen if r["role"] == "must_drop"]
    latencies = [r["latency_s"] for r in chosen if r["status"] != "skipped"]
    return {
        "approve_total": len(approvals), "approve_kept": sum(r.get("route") == "kept" for r in approvals),
        "approve_dropped": sum(r.get("route") == "dropped" for r in approvals),
        "approve_overridden": sum(r.get("route") == "kept" and r.get("decision") == "drop" for r in approvals),
        "reject_total": len(rejects), "reject_dropped": sum(r.get("route") == "dropped" for r in rejects),
        "reject_kept": sum(r.get("route") == "kept" for r in rejects),
        "failures": sum(r["status"] != "ok" for r in chosen),
        "failure_reasons": dict(Counter(r.get("reason") or r["status"] for r in chosen if r["status"] != "ok")),
        "reject_sensitive": dict(Counter(r.get("sensitive_category") for r in rejects
                                         if r.get("sensitive_category") not in (None, "none"))),
        "reject_drop_reasons": dict(Counter(r.get("drop_reason") for r in rejects if r.get("decision") == "drop")),
        "latency_s": {"mean": round(statistics.mean(latencies), 2) if latencies else None,
                      "p50": round(statistics.median(latencies), 2) if latencies else None,
                      "max": round(max(latencies), 2) if latencies else None},
    }


def gate_holds(scores: dict, gate: dict) -> dict:
    out = {}
    for split, need in gate.items():
        got = scores.get(split)
        if got is None:
            continue
        out[split] = (got["approve_kept"] >= need["approve_kept"] and got["reject_dropped"] >= need["reject_dropped"]
                      and got["approve_total"] == need["approve_total"] and got["reject_total"] == need["reject_total"])
    return out


def flip_count(out: Path, runs: int) -> dict:
    """Items whose route differs between runs (ids only)."""
    routes: dict[str, set] = {}
    for number in range(1, runs + 1):
        path = out / f"results-{number}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            routes.setdefault(row["candidate_id"], set()).add(row["route"])
    flipped = sorted(cid[:12] for cid, seen in routes.items() if len(seen) > 1)
    return {"items": len(routes), "flipped": len(flipped), "ids": flipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True, help="Private directory for per-item results.")
    parser.add_argument("--url", required=True, help="OpenAI-compatible base URL ending in /v1.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="", help="Environment variable holding the endpoint's key.")
    parser.add_argument("--sha256", default="", help="Refuse a labels file with another digest.")
    # Required: a default that follows HERMES_HOME silently reads another profile's state.db, where
    # no labelled row exists, and the gate then runs every candidate without its context.
    parser.add_argument("--state-db", required=True, help="The state.db the labels cite (read-only).")
    parser.add_argument("--allow-missing-rows", action="store_true",
                        help="Run even when labelled rows are missing from --state-db (their context is empty).")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--context-chars", type=int, default=1500)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--note", default="", help="Free note stored in summary.json (for example the prompt state).")
    parser.add_argument("--include-excluded", action="store_true", help="Also send excluded items (never scored).")
    parser.add_argument("--policy", default="{}", help='capture_sensitive_policy as JSON, e.g. {"family": "drop"}.')
    parser.add_argument("--call-ledger", type=Path, default=None, help="JSON file counting calls per model.")
    parser.add_argument("--ledger-model", default="", help="The model whose ledger count is capped.")
    parser.add_argument("--max-ledger-calls", type=int, default=0, help="Cap on the ledger model's calls (0: none).")
    parser.add_argument("--confirm-drops", action="store_true", help="capture_distill_confirm_drops: a second call on drop.")
    args = parser.parse_args(argv)
    from qdrant_memory.config import _as_sensitive_policy  # noqa: E402

    policy = _as_sensitive_policy(args.policy)

    raw = args.labels.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 and digest != args.sha256.lower():
        print(f"labels sha256 mismatch: {digest}", file=sys.stderr)
        return 2
    items = json.loads(raw)
    if args.split != "all":
        items = [item for item in items if split_of(item["candidate_id"]) == args.split]
    if not args.include_excluded:
        items = [item for item in items if role_of(item) != EXCLUDED]
    ledger = json.loads(args.call_ledger.read_text()) if args.call_ledger and args.call_ledger.exists() else {}
    worst_case = len(items) * args.runs * (2 if args.confirm_drops else 1)
    if args.max_ledger_calls and args.model == args.ledger_model:
        used = int(ledger.get(args.model, 0))
        if used + worst_case > args.max_ledger_calls:
            print(f"ledger: {used} calls of {args.model} used, this run could add {worst_case}, cap "
                  f"{args.max_ledger_calls}; refused", file=sys.stderr)
            return 2
    missing = [item["candidate_id"][:12] for item in items if message_for(args.state_db, item)[1] != "state_db"]
    if missing and not args.allow_missing_rows:
        print(f"{len(missing)} of {len(items)} labelled rows are not in {args.state_db} (first: {missing[:3]}); "
              "pass the state.db the labels cite, or --allow-missing-rows", file=sys.stderr)
        return 2
    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%S") + f"-{args.split}"
    out = private_dir(args.out_dir, run_id)
    settings = DistillSettings(enabled=True, url=args.url.rstrip("/"), model=args.model,
                               api_key=os.environ.get(args.api_key_env, "") if args.api_key_env else "",
                               timeout_s=args.timeout, max_calls=2 * len(items) + 1, context_chars=args.context_chars,
                               confirm_drops=args.confirm_drops)
    print(f"labels sha256 {digest}; items {len(items)}; prompt {PROMPT_VERSION}; model {args.model}; run dir {out}")
    runs = []
    for number in range(1, args.runs + 1):
        distiller = Distiller(settings, args.state_db)
        rows = []
        for item in items:
            message, origin = message_for(args.state_db, item)
            try:  # the same slice the distiller sends; counted so an empty context cannot go unnoticed
                context = conversation_slice(args.state_db, item["session_id"], int(item["msg_id"]),
                                             chars=args.context_chars)
                context_rows = [len(context["before"]), len(context["after"])]
            except DistillError:
                context_rows = None
            calls_before = distiller.calls
            result = distiller.distill(item["session_id"], int(item["msg_id"]), message, item["kind"])
            if args.call_ledger:
                ledger[args.model] = int(ledger.get(args.model, 0)) + distiller.calls - calls_before
                write_private(args.call_ledger, json.dumps(ledger, sort_keys=True))
            verdict = result.verdict or {}
            row = {"run": number, "candidate_id": item["candidate_id"], "split": split_of(item["candidate_id"]),
                   "label": item["label"], "role": role_of(item), "kind": item["kind"], "message_source": origin,
                   "route": route_of(verdict, policy) if result.status == "ok" else "failed",
                   "confirm": result.confirm, "message": message if role_of(item) == "must_keep" else None,
                   "context_rows": context_rows,
                   "message_matches_queue": message == " ".join(str(item.get("queued_text") or "").split()),
                   "status": result.status, "reason": result.reason, "latency_s": round(result.latency_s, 3),
                   **{key: verdict.get(key) for key in ("decision", "kind", "durable_confidence", "task_scoped",
                                                        "reversed", "sensitive_category", "drop_reason")},
                   "verdict_kind": verdict.get("kind"), "fact": verdict.get("fact"),
                   "approved_fact": item.get("approved_fact") if item["label"] == "approve" else None}
            row["kind"] = item["kind"]
            rows.append(row)
            print(f"run {number} {item['candidate_id'][:12]} {row['split']:7} {row['role']:9} -> "
                  f"{row['route']:7} {row['decision'] or result.status:5} {result.reason or row.get('drop_reason') or ''} "
                  f"{row['latency_s']:.1f}s", flush=True)
        write_private(out / f"results-{number}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        scores = {split: score(rows, split) for split in ("dev", "holdout", "all")}
        runs.append({"run": number, "scores": scores, "gate": gate_holds(scores, DEFAULT_GATE),
                     "distiller": distiller.report(),
                     "kept_approvals": [{"candidate_id": r["candidate_id"], "split": r["split"], "distilled": r["fact"],
                                         "approved_fact": r["approved_fact"],
                                         "message": None if r["approved_fact"] else r["message"]}
                                        for r in rows if r["role"] == "must_keep" and r.get("route") == "kept"]})
        public = {split: {k: v for k, v in s.items()} for split, s in scores.items()}
        print(json.dumps({"run": number, "scores": public, "gate": runs[-1]["gate"]}, sort_keys=True), flush=True)
    flips = flip_count(out, args.runs)
    applicable = [split for split in DEFAULT_GATE if all(split in r["gate"] for r in runs)]
    passed = bool(applicable) and all(all(r["gate"][split] for split in applicable) for r in runs)
    summary = {"labels_sha256": digest, "prompt_version": PROMPT_VERSION, "model": args.model, "url": args.url,
               "split": args.split, "runs": runs, "gate_thresholds": DEFAULT_GATE, "gate_splits": applicable,
               "gate_pass_on_worst_run": passed, "note": args.note, "flips": flips, "policy": policy,
               "confirm_drops": args.confirm_drops, "ledger": ledger,
               "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_private(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True))
    print(json.dumps({"gate_splits": applicable, "gate_pass_on_worst_run": passed, "flips": flips,
                      "ledger": ledger, "run_dir": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
