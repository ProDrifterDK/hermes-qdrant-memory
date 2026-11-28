#!/usr/bin/env python3
"""Combine ``distill_gate.py`` run directories into one gate verdict.

A slow model may need one ``distill_gate.py`` invocation per split and run (each bounded by
a wall-clock limit); this reads their ``results-<n>.jsonl`` files and scores them as one gate:

    python scripts/distill_gate_combine.py --out DIR/combined.json RUN=DIR [RUN=DIR ...]

``RUN`` is the gate run number the directory's ``results-1.jsonl`` belongs to (``1``, ``2``,
...). Rows of the same run number from several directories are merged (a candidate must not
appear twice in one run). The output (``--out``, mode 0600) holds per-run, per-split scores,
the gate on the worst run, flips between runs, and the kept must-keep items' sentences next to
the owner's approved fact (or the message, for policy relabels): it is private. Standard
output carries counts and ids only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from distill_gate import DEFAULT_GATE, gate_holds, score, write_private  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dirs", nargs="+", help="RUN=DIR pairs.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    by_run: dict[int, list[dict]] = {}
    for pair in args.dirs:
        number, _, directory = pair.partition("=")
        rows = [json.loads(line) for line in (Path(directory) / "results-1.jsonl").read_text().splitlines()]
        bucket = by_run.setdefault(int(number), [])
        seen = {r["candidate_id"] for r in bucket}
        if seen & {r["candidate_id"] for r in rows}:
            print(f"run {number}: {directory} repeats candidates", file=sys.stderr)
            return 2
        bucket += rows
    runs = []
    routes: dict[str, set] = {}
    for number in sorted(by_run):
        rows = by_run[number]
        for row in rows:
            routes.setdefault(row["candidate_id"], set()).add(row["route"])
        scores = {split: score(rows, split) for split in ("dev", "holdout", "all")}
        runs.append({"run": number, "scores": scores, "gate": gate_holds(scores, DEFAULT_GATE),
                     "kept_must_keep": [{"candidate_id": r["candidate_id"], "split": r["split"], "distilled": r["fact"],
                                         "approved_fact": r.get("approved_fact"),
                                         "message": None if r.get("approved_fact") else r.get("message")}
                                        for r in rows if r["role"] == "must_keep" and r["route"] == "kept"]})
    flipped = sorted(cid[:12] for cid, seen in routes.items() if len(seen) > 1)
    passed = all(all(r["gate"].get(split) for split in DEFAULT_GATE) for r in runs)
    worst = {split: {key: min(r["scores"][split][key] for r in runs) for key in ("approve_kept", "reject_dropped")}
             for split in ("dev", "holdout", "all")}
    summary = {"runs": runs, "gate_thresholds": DEFAULT_GATE, "gate_pass_on_worst_run": passed, "worst": worst,
               "flips": {"items": len(routes), "flipped": len(flipped), "ids": flipped}, "sources": args.dirs}
    write_private(args.out, json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True))
    for r in runs:
        print(json.dumps({"run": r["run"], "gate": r["gate"],
                          "scores": {s: {k: v[k] for k in ("approve_kept", "approve_total", "reject_dropped",
                                                           "reject_total", "failures", "failure_reasons")}
                                     for s, v in r["scores"].items()}}, sort_keys=True))
    print(json.dumps({"gate_pass_on_worst_run": passed, "worst": worst, "flips": summary["flips"], "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
