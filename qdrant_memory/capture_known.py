"""Known-context dedupe for capture lane A (``capture_known_context``, on by default).

A heuristic candidate whose content this user's setup already holds is not queued for review.
The sources are whatever exists for the run's HERMES_HOME, each skipped silently when it is
missing, empty, unreadable or not text:

- ``collection``: the plugin's memory collection, every live point of any kind (captures,
  manual stores, indexed files of any ``index_dirs``, summaries). Not live, and never a
  source: quarantined points, ``fact_status`` superseded or deprecated, a ``superseded_by``
  link, lineage records and pending chunks, and conversation-turn transcripts
  (``source_type: conversation``), which hold the candidate's own words rather than knowledge;
- ``builtin_memory`` / ``builtin_user``: the host's built-in memory, ``memories/MEMORY.md`` and
  ``memories/USER.md`` (entries split on the host's ``§`` delimiter);
- ``soul``: ``SOUL.md``;
- ``context_file``: each file listed in ``capture_known_context_files``.

Method, measured on a labelled set (docs/capture.md "Known context"): file entries are split
into sentence chunks (whole entries dilute the vector of a one-line rule); the candidate's
message is embedded as a query and compared with the chunks (cosine) and the collection
(dense search). It is known when the best cosine reaches ``capture_known_dense_threshold``, or,
when ``session_recall_rerank_url`` names a cross-encoder reranker, when the reranker scores one
of the dense pool at ``capture_known_rerank_threshold`` or more. A failing search or reranker
never marks a candidate known: the candidate goes on as without this step.

The match's source kind, method and score go to the run report; neither the message nor the
matched text does.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from qdrant_memory.session_recall import rerank

SOURCE_KINDS = ("collection", "builtin_memory", "builtin_user", "soul", "context_file")
ENTRY_DELIMITER = "\n§\n"  # the host's built-in memory entry separator
MAX_FILE_BYTES = 2_000_000
MAX_CHUNKS = 6000
MIN_CHUNK_WORDS = 4
MAX_CHUNK_CHARS = 400
POOL_FILE_CHUNKS = 15
POOL_POINTS = 10
MAX_RERANK_DOC_CHARS = 2000
EMBED_BATCH = 32
RETIRED_FACT_STATUSES = ("superseded", "deprecated")
TRANSCRIPT_SOURCE_TYPES = ("conversation",)
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+")


def collection_filter(exclude_candidate_ids: Iterable[str] = ()) -> dict[str, Any]:
    """The Qdrant filter of live, non-transcript points (``live_point`` re-checks each hit)."""
    must_not: list[dict[str, Any]] = [
        {"key": "consolidation_quarantined", "match": {"value": True}},
        {"key": "fact_status", "match": {"any": list(RETIRED_FACT_STATUSES)}},
        {"key": "lineage_record", "match": {"value": True}},
        {"key": "lineage_pending", "match": {"value": True}},
        {"key": "source_type", "match": {"any": list(TRANSCRIPT_SOURCE_TYPES)}},
    ]
    excluded = sorted({str(cid) for cid in exclude_candidate_ids if cid})
    if excluded:
        must_not.append({"key": "capture_candidate_id", "match": {"any": excluded}})
    return {"must_not": must_not}


def live_point(payload: Any, excluded: frozenset[str] = frozenset()) -> bool:
    if not isinstance(payload, Mapping):
        return False
    if payload.get("consolidation_quarantined") is True or payload.get("lineage_record") or payload.get("lineage_pending"):
        return False
    if str(payload.get("fact_status") or "").strip() in RETIRED_FACT_STATUSES or payload.get("superseded_by"):
        return False
    if str(payload.get("source_type") or "").strip() in TRANSCRIPT_SOURCE_TYPES:
        return False
    if excluded and str(payload.get("capture_candidate_id") or "") in excluded:
        return False
    return bool(point_text(payload))


def point_text(payload: Mapping[str, Any]) -> str:
    return str(payload.get("text") or payload.get("content") or "").strip()


def chunks(text: str, *, entries: bool) -> list[str]:
    """Sentence chunks of a file: entries (``§``) or paragraphs, then lines, then sentences."""
    parts = text.split(ENTRY_DELIMITER) if entries else re.split(r"\n\s*\n", text)
    out: list[str] = []
    for part in parts:
        for line in part.splitlines():
            line = line.strip().lstrip("-*#>|").strip()
            for sentence in _SENTENCE_END.split(line):
                sentence = sentence.strip()
                if len(sentence.split()) >= MIN_CHUNK_WORDS:
                    out.append(sentence[:MAX_CHUNK_CHARS])
    return out


def file_sources(home: str, extra: Iterable[str] = ()) -> list[tuple[str, Path]]:
    base = Path(home)
    found = [("builtin_memory", base / "memories" / "MEMORY.md"), ("builtin_user", base / "memories" / "USER.md"),
             ("soul", base / "SOUL.md")]
    found += [("context_file", Path(str(path)).expanduser()) for path in extra if str(path).strip()]
    return found


def _read_text(path: Path) -> str:
    """The file's text, or "" when it is missing, not a regular file, too big, unreadable or binary."""
    try:
        if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            return ""
        raw = path.read_bytes()
    except OSError:
        return ""
    if b"\x00" in raw:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _cosine(a: list[float], b: list[float], nb: float) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    return sum(x * y for x, y in zip(a, b)) / (na * (nb or 1.0))


@dataclass(frozen=True)
class KnownMatch:
    kind: str
    method: str  # dense | rerank
    score: float
    point_id: str = ""
    payload: Mapping[str, Any] | None = None
    text: str = ""  # the matched source text: for measurement only, never in a report

    def summary(self) -> dict[str, Any]:
        """Ids-and-numbers form for the run report (no text)."""
        return {"kind": self.kind, "method": self.method, "score": round(float(self.score), 4)}


class KnownContext:
    """One run's known-context sources, loaded on the first candidate that needs them."""

    def __init__(self, provider: Any, config: Mapping[str, Any], home: str, *,
                 exclude_candidate_ids: Iterable[str] = (), errors: list[str] | None = None) -> None:
        self.provider = provider
        self.collection = str(config.get("collection_name") or "")
        self.home = str(home)
        self.extra_files = [str(p) for p in (config.get("capture_known_context_files") or [])]
        self.dense_threshold = float(config.get("capture_known_dense_threshold", 0.80))
        self.rerank_threshold = float(config.get("capture_known_rerank_threshold", 1.0))
        self.rerank_url = str(config.get("session_recall_rerank_url") or "").strip()
        self.rerank_timeout = float(config.get("session_recall_rerank_timeout_s", 30.0) or 30.0)
        self.excluded = frozenset(str(c) for c in exclude_candidate_ids if c)
        self.errors = errors if errors is not None else []
        self._chunks: list[tuple[str, str]] | None = None
        self._vectors: list[tuple[list[float], float]] = []
        self.checked = 0
        self.by_kind: dict[str, int] = {}
        self.by_method: dict[str, int] = {}
        self.rerank_calls = 0
        self.rerank_errors = 0
        self.sources: dict[str, int] = {}

    # --- sources ----------------------------------------------------------------------------

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.provider._embeddings
        batch = getattr(embeddings, "embed_batch", None)
        if batch is None:
            return [embeddings.embed_document(text) for text in texts]
        prefix = str(getattr(embeddings, "document_prefix", "") or "")
        out: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            out += batch([prefix + text for text in texts[start:start + EMBED_BATCH]])
        return out

    def _load(self) -> None:
        if self._chunks is not None:
            return
        loaded: list[tuple[str, str]] = []
        for kind, path in file_sources(self.home, self.extra_files):
            found = chunks(_read_text(path), entries=kind in ("builtin_memory", "builtin_user"))
            found = found[: max(0, MAX_CHUNKS - len(loaded))]
            if found:
                self.sources[kind] = self.sources.get(kind, 0) + len(found)
                loaded += [(kind, text) for text in found]
        self._chunks = loaded
        if not loaded:
            return
        try:
            vectors = self._embed_documents([text for _, text in loaded])
        except Exception as exc:
            self.errors.append(f"known context: file sources not embedded: {type(exc).__name__}")
            self._chunks, self.sources = [], {}
            return
        self._vectors = [(v, math.sqrt(sum(x * x for x in v))) for v in vectors]

    # --- matching ---------------------------------------------------------------------------

    def _pool(self, query: list[float]) -> list[tuple[str, str, float, str, Mapping[str, Any] | None]]:
        """(kind, text, cosine, point id, payload) for the nearest file chunks and live points."""
        pool: list[tuple[str, str, float, str, Mapping[str, Any] | None]] = []
        if self._chunks:
            scored = sorted(((_cosine(query, v, n), i) for i, (v, n) in enumerate(self._vectors)), reverse=True)
            pool += [(self._chunks[i][0], self._chunks[i][1], s, "", None) for s, i in scored[:POOL_FILE_CHUNKS]]
        if self.collection:
            try:
                hits = self.provider._qdrant.search(self.collection, query, limit=POOL_POINTS,
                                                    filter=collection_filter(self.excluded), with_payload=True)
            except Exception as exc:
                self.errors.append(f"known context: collection search failed: {type(exc).__name__}")
                hits = []
            for hit in hits or []:
                payload = dict(hit.get("payload") or {})
                if live_point(payload, self.excluded):
                    pool.append(("collection", point_text(payload), float(hit.get("score", 0.0)), str(hit.get("id")),
                                 payload))
        return pool

    def match(self, text: str) -> KnownMatch | None:
        """The source that already holds ``text``, or ``None``."""
        self.checked += 1
        self._load()
        embeddings = self.provider._embeddings
        try:
            embed = getattr(embeddings, "embed_query", None) or embeddings.embed_document
            query = embed(text)
        except Exception as exc:
            self.errors.append(f"known context: message not embedded: {type(exc).__name__}")
            return None
        pool = self._pool(query)
        if not pool:
            return None
        found = None
        best = max(pool, key=lambda entry: entry[2])
        if best[2] >= self.dense_threshold:
            found = KnownMatch(best[0], "dense", best[2], best[3], best[4], best[1])
        elif self.rerank_url:
            self.rerank_calls += 1
            try:
                ranked = rerank(self.rerank_url, text, [entry[1][:MAX_RERANK_DOC_CHARS] for entry in pool],
                                self.rerank_timeout)
            except Exception as exc:
                self.rerank_errors += 1
                self.errors.append(f"known context: reranker unavailable: {type(exc).__name__}")
                ranked = []
            if ranked and ranked[0][1] >= self.rerank_threshold:
                entry = pool[ranked[0][0]]
                found = KnownMatch(entry[0], "rerank", ranked[0][1], entry[3], entry[4], entry[1])
        if found is not None:
            self.by_kind[found.kind] = self.by_kind.get(found.kind, 0) + 1
            self.by_method[found.method] = self.by_method.get(found.method, 0) + 1
        return found

    def report(self) -> dict[str, Any]:
        return {"status": "on", "sources": dict(self.sources), "checked": self.checked,
                "known": sum(self.by_kind.values()), "by_kind": dict(self.by_kind), "by_method": dict(self.by_method),
                "dense_threshold": self.dense_threshold,
                "rerank": {"configured": bool(self.rerank_url), "threshold": self.rerank_threshold,
                           "calls": self.rerank_calls},
                "rerank_errors": self.rerank_errors}
