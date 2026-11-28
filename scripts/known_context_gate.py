#!/usr/bin/env python3
"""Measure the known-context dedupe (``qdrant_memory.capture_known``) on a labelled set, read-only.

    python scripts/known_context_gate.py LABELS.json --out-dir DIR --hermes-home HOME \\
        --state-db PATH --collection NAME [--qdrant-url URL] [--embedding-url URL] \\
        [--embedding-model bge-m3] [--rerank-url URL] [--sha256 HEX] [--run-id ID]

The sources are the ones ``capture run`` would read for ``--hermes-home`` (its
``memories/MEMORY.md`` and ``USER.md``, ``SOUL.md``) and ``--collection``; nothing is written
anywhere but the private run directory (0700, files 0600). Every Qdrant request is read-only
(the client refuses writes to ``--collection``). Labelled candidates' own captures
(``capture_candidate_id`` in the labels) are excluded from the sources: they were stored after
approval and would otherwise make every approved item "known".

Labels: the ``distill_gate.py`` format; ``gate_role`` and ``reject_reason`` name the groups
(``redundant_known`` items are the ones the step should mark known; every ``must_keep`` item
should stay unknown). For each item the run records the best dense cosine and the best rerank
score over the same pool ``capture run`` builds, the source kind of each, and the decision at
the configured thresholds (checked against ``KnownContext.match``). A ``must_keep`` hit also
records whether the matched source postdates the candidate (a collection point created after
it was queued) or reads like the owner's approved fact (cosine to ``approved_fact``), so a
leak can be told from a real duplicate. Standard output carries counts and ids only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from distill_gate import message_for, private_dir, split_of, write_private  # noqa: E402
from qdrant_memory import capture_known as ck  # noqa: E402
from qdrant_memory.client import QdrantClient  # noqa: E402
from qdrant_memory.embeddings import EmbeddingClient  # noqa: E402

THRESHOLDS = {"dense": [0.70, 0.75, 0.80, 0.85, 0.90], "rerank": [0.0, 0.5, 1.0, 1.5, 2.0]}


class _Provider:
    def __init__(self, qdrant, embeddings):
        self._qdrant, self._embeddings = qdrant, embeddings


def group_of(item: dict) -> str:
    role = item.get("gate_role") or ("must_keep" if item.get("label") == "approve" else "must_drop")
    reason = str(item.get("reject_reason") or "")
    if role == "excluded_from_distiller_gate":
        return reason or "excluded"
    return f"{role}:{reason}" if reason and reason != "None" else role


def _cos(a, b):
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hermes-home", required=True)
    parser.add_argument("--state-db", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:6333")
    parser.add_argument("--embedding-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--embedding-model", default="bge-m3")
    parser.add_argument("--rerank-url", default="")
    parser.add_argument("--dense-threshold", type=float, default=0.80)
    parser.add_argument("--rerank-threshold", type=float, default=1.0)
    parser.add_argument("--sha256", default="")
    parser.add_argument("--run-id", default="")
    args = parser.parse_args(argv)

    raw = args.labels.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 and digest != args.sha256.lower():
        print(f"labels sha256 mismatch: {digest}", file=sys.stderr)
        return 2
    items = json.loads(raw)
    out = private_dir(args.out_dir, args.run_id or time.strftime("%Y%m%dT%H%M%S") + "-known")
    qdrant = QdrantClient(args.qdrant_url, timeout=60.0, read_only_collections={args.collection})
    embeddings = EmbeddingClient(args.embedding_url, args.embedding_model)
    config = {"collection_name": args.collection, "capture_known_dense_threshold": args.dense_threshold,
              "capture_known_rerank_threshold": args.rerank_threshold, "session_recall_rerank_url": args.rerank_url}
    errors: list[str] = []
    known = ck.KnownContext(_Provider(qdrant, embeddings), config, args.hermes_home,
                            exclude_candidate_ids=[i["candidate_id"] for i in items], errors=errors)
    started = time.time()
    known._load()
    print(f"labels sha256 {digest}; items {len(items)}; sources {known.sources}; "
          f"collection {args.collection}; rerank {'on' if args.rerank_url else 'off'}; run dir {out}", flush=True)
    rows = []
    for item in items:
        message, origin = message_for(args.state_db, item)
        query = embeddings.embed_query(message)
        pool = known._pool(query)
        best_dense = max(pool, key=lambda e: e[2]) if pool else None
        ranked = []
        if args.rerank_url and pool:
            try:
                ranked = ck.rerank(args.rerank_url, message, [e[1][: ck.MAX_RERANK_DOC_CHARS] for e in pool], 30.0)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"rerank: {type(exc).__name__}")
        best_rerank = (pool[ranked[0][0]], ranked[0][1]) if ranked else None
        match = known.match(message)
        row = {"candidate_id": item["candidate_id"], "split": split_of(item["candidate_id"]), "group": group_of(item),
               "message_source": origin,
               "dense": {"score": round(best_dense[2], 4), "kind": best_dense[0], "text": best_dense[1][:300],
                         "point_id": best_dense[3]} if best_dense else None,
               "rerank": {"score": round(best_rerank[1], 3), "kind": best_rerank[0][0],
                          "text": best_rerank[0][1][:300], "point_id": best_rerank[0][3]} if best_rerank else None,
               "known": match.summary() if match else None}
        if match is not None and str(item.get("gate_role")) == "must_keep":
            source = match.payload or {}
            row["leak_check"] = {
                "point_created_at": source.get("created_at"), "queued_at": item.get("queued_at"),
                "point_postdates_candidate": bool(source.get("created_at") and item.get("queued_at")
                                                  and str(source["created_at"]) > str(item["queued_at"])),
                "match_vs_approved_fact_cosine": round(_cos(embeddings.embed_document(match.text),
                                                            embeddings.embed_document(item["approved_fact"])), 4)
                if item.get("approved_fact") and match.text else None}
        rows.append(row)
        print(f"{item['candidate_id'][:12]} {row['split']:7} {row['group']:32} dense "
              f"{row['dense']['score'] if row['dense'] else '-'} rerank {row['rerank']['score'] if row['rerank'] else '-'} "
              f"-> {(match.kind + ':' + match.method) if match else 'unknown'}", flush=True)
    write_private(out / "results.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    groups = sorted({r["group"] for r in rows})
    table = {}
    for g in groups:
        chosen = [r for r in rows if r["group"] == g]
        table[g] = {"n": len(chosen), "known": sum(r["known"] is not None for r in chosen),
                    "by_kind": dict(Counter(r["known"]["kind"] for r in chosen if r["known"])),
                    "ids": [r["candidate_id"][:12] for r in chosen if r["known"]]}
    sweep = {}
    for dense in THRESHOLDS["dense"]:
        for rr in THRESHOLDS["rerank"] + [None]:
            key = f"dense>={dense}" + (f",rerank>={rr}" if rr is not None else ",no_rerank")
            hit = lambda r: (r["dense"] and r["dense"]["score"] >= dense) or (  # noqa: E731
                rr is not None and r["rerank"] and r["rerank"]["score"] >= rr)
            sweep[key] = {g: sum(bool(hit(r)) for r in rows if r["group"] == g) for g in groups}
    must_keep_hits = [{"candidate_id": r["candidate_id"][:12], "kind": r["known"]["kind"],
                       "method": r["known"]["method"], **(r.get("leak_check") or {})}
                      for r in rows if r["known"] and r["group"].startswith("must_keep")]
    summary = {"labels_sha256": digest, "hermes_home": args.hermes_home, "collection": args.collection,
               "sources": known.sources, "thresholds": {"dense": args.dense_threshold, "rerank": args.rerank_threshold},
               "rerank_url": args.rerank_url, "table": table, "sweep": sweep, "must_keep_hits": must_keep_hits,
               "report_block": known.report(), "errors": errors, "seconds": round(time.time() - started, 1)}
    write_private(out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True))
    public = {k: v for k, v in summary.items() if k not in ("hermes_home",)}
    print(json.dumps({"table": table, "must_keep_hits": must_keep_hits, "sources": known.sources,
                      "errors": errors[:5], "run_dir": str(out)}, sort_keys=True))
    write_private(out / "public.json", json.dumps(public, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
