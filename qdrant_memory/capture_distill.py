"""The capture distiller: lane A's second signal (``capture_distill_*``, off by default).

The heuristic detector (capture_detect) says a person's message probably states something
durable; it cannot say whether it does, and it cannot rewrite the message into a fact. The
distiller asks a configured OpenAI-compatible chat-completions endpoint, once per heuristic
candidate, for a strict JSON verdict on the message and a bounded slice of the conversation
around it (``conversation_slice``: the turns before it and the next user turns, so context
and a later reversal are visible):

- ``decision``: ``keep`` or ``drop``;
- ``fact``: one or two self-contained sentences in the message's language (``keep``);
- ``kind``: one of the capture kinds (``capture_queue.KIND_TYPES``);
- ``durable_confidence`` (0 to 1), ``task_scoped`` and ``reversed``: the auto rule's inputs;
- ``sensitive_category``: ``SENSITIVE_CATEGORIES``;
- ``drop_reason``: ``DROP_REASONS`` (an enum, so the run report can carry it: it never
  holds the model's free text).

``parse_verdict`` validates the answer against that schema and refuses anything else (a
missing or extra key, a wrong type, a value outside its enum or range, an empty or
over-long fact, a fact of more than ``MAX_FACT_SENTENCES`` sentences, a fact holding a
secret). Every failure (endpoint down, timeout, HTTP error, invalid JSON, a verdict outside
the schema) is a ``DistillError`` with a short
reason; the caller (capture_run) then queues the candidate for review exactly as without the
distiller. Nothing here writes anywhere; ``state.db`` is read through the C' read-only reader.

Bounds: one call at a time (the caller is a loop), a per-call timeout, at most
``capture_distill_max_calls`` calls per run, and after ``MAX_CONSECUTIVE_FAILURES`` transport
failures in a row the rest of the run is not sent (the endpoint is treated as down).

Never sent: a message with a secret (capture_run drops it before this step), and any context
row whose text holds a secret (replaced by a placeholder here). Host text in the context
slice (notices, compaction summaries) is left out; envelopes are stripped as for capture.
"""
from __future__ import annotations

import json
import re
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from qdrant_memory.capture_queue import KIND_TYPES
from qdrant_memory.capture_reader import CLASS_HOST, _context, _select_sql, classify_row
from qdrant_memory.lesson_extractor import contains_secret
from qdrant_memory.session_origin import _Unavailable, _read_retrying

# Bump on any change to SYSTEM_PROMPT, the user payload or the schema: every queued item
# records the version that judged it.
PROMPT_VERSION = "capture-distill-v10"
DECISIONS = ("keep", "drop")
KINDS = tuple(KIND_TYPES)
SENSITIVE_CATEGORIES = ("none", "identity", "money", "security", "health", "family", "third_party")
DROP_REASONS = ("past_event", "missing_context", "personal_data", "raw_dump", "bug_report", "project_feedback",
                "task_scoped", "reversed", "not_a_rule", "other")
VERDICT_KEYS = frozenset({"decision", "fact", "kind", "durable_confidence", "task_scoped", "reversed",
                          "sensitive_category", "drop_reason"})
MAX_FACT_CHARS = 500  # capture_apply.MAX_EDITED_FACT_CHARS: what an approval may store
MIN_FACT_WORDS = 3
# Two sentences, so a message stating two rules keeps both in one reviewable item (one
# message, one citation, one candidate id); a third is a paragraph and is refused.
MAX_FACT_SENTENCES = 2
_ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "sr", "sra", "srta", "st", "vs", "etc", "e.g", "i.e", "ej",
                            "p.ej", "approx", "aprox", "no", "nr", "fig", "inc", "ltd", "cf"})
_BOUNDARY = re.compile(r"(\S*)[.!?]\s+(?=[\"'(¿¡«]?[A-ZÁÉÍÓÚÑÜ])")
MAX_CONSECUTIVE_FAILURES = 3
# Context slice: rows before the message, user turns after it, and a ceiling on rows after.
BEFORE_ROWS = 2
AFTER_USER_TURNS = 2
AFTER_ROWS = 4
_LOOK = 12  # rows fetched on each side to find the non-host ones
MAX_RESPONSE_BYTES = 1_000_000
SECRET_PLACEHOLDER = "[omitted: this message may hold a secret]"

SYSTEM_PROMPT = """\
You review candidate memories for a personal AI assistant. A keyword heuristic flagged one \
message the user wrote, because it contains words such as "always", "never", "remember", \
"save", "I prefer", "by default" or "from now on". Most flagged messages are not worth \
keeping: the words are there, but the message asks for something now. Read the message with \
the conversation around it and decide whether it tells the assistant something it should \
still know in a new conversation weeks from now. If so, write it as a short self-contained \
fact. The user reviews every kept item before it is stored.

KEEP when the message states something lasting:
- a standing rule or preference for how the assistant should work, or for all future work \
on a named project, product, tool or place: a default ("by default", "always", "from now \
on"), a constraint, an approval the user wants before something is done, how a feature must \
behave, a design rule with a reason that keeps holding (because ...). It counts even when it \
is said while working on that project or inside feedback on a draft, as long as it will \
still apply to later work. An answer to the assistant's question that settles how a product \
or feature should work from now on (an option to turn off, a behaviour it must have), \
especially with a lasting reason, is such a rule, also when it is one point of a numbered \
list of answers;
- a request to save a choice as the preferred one for a recurring purpose that the message \
itself names ("save this spot as my preferred one when I ask to go to X"): keep it and say \
that the exact details are in the cited conversation. "Save this location" or "save it" \
without such a purpose in the message is a task, even when the context shows what it is;
- a lasting fact about the user's life, work, schedule, family, health, money, accounts or \
belongings, including a recurring situation ("this always happens", "nobody ever tells \
me"), how the user always does something themselves and what it costs, a constraint on \
their time, or the user correcting the assistant about such a fact ("no, the account I pay \
into is ..."). Keep these even when they are personal or \
sensitive, and name the category in sensitive_category: the user decides what happens to \
sensitive items, you do not.
The test: would this fact help the assistant in a new conversation next month? If yes, keep.

DROP when any of these holds (drop_reason in brackets):
- it asks for something now, however it is worded: an instruction or a reminder for the \
current task ("remember to use X", "don't forget Y", "you can also ask Z"), "save this", \
"note this", "keep track of it", a choice among the options on the table ("I prefer to do \
both together", "I prefer to pass"), a decision about what to do next, or a request to \
build, redesign, prepare, check or fix something. The background the user gives for such a \
request (their setup, files, accounts, situation, audience) and the constraints of the thing \
requested (what it must keep, what may change) belong to the task too [task_scoped];
- "save that", "save this location", "the second one", "yes, do that", "I handle it and you \
review" when neither the message nor the context says what lasting purpose it serves \
[missing_context];
- a one-time event, an appointment, a plan for today or tomorrow, a status or news \
[past_event];
- feedback on the current draft, build or iteration that asks to change it now ("move the \
button down", "I don't like this change", "it is missing colours", "that already exists"), \
including a list of UI, game or product feedback meant for a ticket [project_feedback];
- a bug, an error or a wrong behaviour to fix, including a correction of what the assistant \
just saw, did or misunderstood in the current work ("there is no snow there, your vision is \
wrong", "no, I meant take me there today") [bug_report];
- pasted text, logs, command output or a data dump, even with a short instruction around \
it [raw_dump];
- it relays what another person, session or agent said ("X says: ...") rather than the \
user's own rule [not_a_rule];
- the following messages withdraw or contradict it [reversed];
- the trigger words carry no lasting content: rhetoric, a question, a joke, an exclamation \
[not_a_rule];
- any other reason [other].
Sensitivity alone is never a reason to drop.
A lasting project rule (keep) says how something should always or by default be, or gives a \
reason that keeps holding; iteration feedback (drop) only asks to change the current draft. \
One message may mix a request for now with a lasting rule or fact: keep it and write only \
the lasting part.

The fact (only when keep): one sentence, or two when the message states two lasting rules \
(never more than two sentences; join details with commas or semicolons), in the same \
language as the message, stating what holds from now on. Leave \
out greetings, praise, thanks and the request itself. Name the project, product, tool, place \
or person it applies to, taking the name from the context when the message does not say it, \
so the fact is understandable on its own. Write it in the third person about the user or \
the assistant (for example "The user prefers ..." or "El usuario prefiere ..."). Never \
include credentials or secrets. Use "" when dropping.

Fields:
- decision: "keep" or "drop".
- fact: the fact, or "".
- kind: "preference", "invariant", "correction", "decision", "fact" or "procedure".
- durable_confidence: 0 to 1, how sure you are that the statement holds beyond this \
conversation.
- task_scoped: true when it applies only to the current task or session.
- reversed: true when the following messages withdraw or contradict it.
- sensitive_category: "none", "identity", "money", "security", "health", "family" or \
"third_party".
- drop_reason: one of the bracketed reasons above, or "" when keeping.

Answer with exactly one JSON object with these eight keys and nothing else."""


class DistillError(RuntimeError):
    """The endpoint or its answer failed; ``reason`` is short and holds no message text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _number(value: Any, default: float) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return default if number != number else number


@dataclass(frozen=True)
class DistillSettings:
    enabled: bool = False
    url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_s: float = 60.0
    max_calls: int = 40
    context_chars: int = 1500
    # A ``drop`` verdict is applied only when a second, identical call agrees (reviewer M3:
    # decisions flip at temperature 0, and a drop is the irreversible side).
    confirm_drops: bool = False
    # Room for a reasoning model's thinking before the JSON (reasoning counts against it).
    max_tokens: int = 8192

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "DistillSettings":
        return cls(
            enabled=bool(config.get("capture_distill_enabled")),
            url=str(config.get("capture_distill_url") or "").strip().rstrip("/"),
            model=str(config.get("capture_distill_model") or "").strip(),
            api_key=str(config.get("capture_distill_api_key") or ""),
            timeout_s=max(1.0, min(600.0, _number(config.get("capture_distill_timeout_s"), 60.0))),
            max_calls=max(0, int(_number(config.get("capture_distill_max_calls"), 40))),
            context_chars=max(200, min(8000, int(_number(config.get("capture_distill_context_chars"), 1500)))),
            confirm_drops=bool(config.get("capture_distill_confirm_drops")),
        )

    @property
    def usable(self) -> bool:
        return self.enabled and bool(self.url) and bool(self.model)


# --- context -----------------------------------------------------------------------------------


def _clip(text: str, limit: int, *, keep_tail: bool) -> str:
    flat = str(text or "").strip()
    if len(flat) <= limit:
        return flat
    return "…" + flat[-(limit - 1):] if keep_tail else flat[: limit - 1] + "…"


def _row_text(ctx: Any, limit: int, *, keep_tail: bool) -> dict[str, str] | None:
    verdict = classify_row(ctx)
    if verdict.classification == CLASS_HOST or not verdict.body.strip():
        return None
    body = SECRET_PLACEHOLDER if contains_secret(ctx.content) or contains_secret(verdict.body) else verdict.body
    return {"role": ctx.role, "text": _clip(body, limit, keep_tail=keep_tail)}


def conversation_slice(state_db: str, session_id: str, msg_id: int, *, chars: int = 1500) -> dict[str, list]:
    """The non-host rows around ``msg_id`` in its session, read-only.

    ``before``: the last ``BEFORE_ROWS`` rows before it (oldest first; the tail of each, where
    a question usually is). ``after``: the following rows up to the ``AFTER_USER_TURNS``-th
    user turn, at most ``AFTER_ROWS`` (the head of each). Raises ``DistillError`` when
    ``state.db`` cannot be read.
    """
    def work(conn: sqlite3.Connection) -> tuple[list, list]:
        before_sql = _select_sql(conn, "m.session_id = ? AND m.id < ?", newest_first=True)
        after_sql = _select_sql(conn, "m.session_id = ? AND m.id > ?")
        return (conn.execute(before_sql, [session_id, int(msg_id), _LOOK]).fetchall(),
                conn.execute(after_sql, [session_id, int(msg_id), _LOOK]).fetchall())

    try:
        raw_before, raw_after = _read_retrying(state_db, work)
    except _Unavailable as exc:
        raise DistillError(f"state_db_unreadable:{exc.reason}") from exc
    before: list[dict[str, str]] = []
    for raw in raw_before:
        row = _row_text(_context(raw), chars, keep_tail=True)
        if row is not None:
            before.insert(0, row)
            if len(before) >= BEFORE_ROWS:
                break
    after: list[dict[str, str]] = []
    users = 0
    for raw in raw_after:
        row = _row_text(_context(raw), chars, keep_tail=False)
        if row is None:
            continue
        after.append(row)
        users += row["role"] == "user"
        if users >= AFTER_USER_TURNS or len(after) >= AFTER_ROWS:
            break
    return {"before": before, "after": after}


def user_payload(message: str, context: Mapping[str, Any], heuristic_kind: str) -> str:
    """The user turn sent to the endpoint: JSON, so message text cannot pose as instructions."""
    return json.dumps({"message": message, "heuristic_kind": heuristic_kind,
                       "context": {"before": list(context.get("before") or []),
                                   "after": list(context.get("after") or [])}},
                      ensure_ascii=False, indent=1)


# --- the verdict -------------------------------------------------------------------------------


_FENCE = re.compile(r"\A```(?:json)?\s*\n?(.*?)\n?```\s*\Z", re.S)


def sentence_count(text: str) -> int:
    """Sentences in ``text``: a ``.``/``!``/``?`` and a space before a capital, except after a
    common abbreviation or an initial (decimals and lowercase continuations never count)."""
    count = 1
    for match in _BOUNDARY.finditer(text):
        word = match.group(1).strip("\"'()«»").lower().rstrip(".")
        if word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
            continue
        count += 1
    return count


def parse_verdict(content: Any) -> dict[str, Any]:
    """The validated verdict from the model's message content; ``DistillError`` otherwise."""
    if not isinstance(content, str) or not content.strip():
        raise DistillError("invalid_json:empty")
    text = content.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise DistillError("invalid_json") from exc
    if not isinstance(data, dict):
        raise DistillError("invalid_verdict:not_object")
    missing, extra = VERDICT_KEYS - set(data), set(data) - VERDICT_KEYS
    if missing:
        raise DistillError("invalid_verdict:missing_" + ",".join(sorted(missing)))
    if extra:
        raise DistillError(f"invalid_verdict:extra_keys:{len(extra)}")
    for key in ("decision", "fact", "kind", "sensitive_category", "drop_reason"):
        if not isinstance(data[key], str):
            raise DistillError(f"invalid_verdict:{key}_type")
    for key in ("task_scoped", "reversed"):
        if not isinstance(data[key], bool):
            raise DistillError(f"invalid_verdict:{key}_type")
    confidence = data["durable_confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        raise DistillError("invalid_verdict:durable_confidence")
    decision = data["decision"].strip().lower()
    if decision not in DECISIONS:
        raise DistillError("invalid_verdict:decision")
    kind = data["kind"].strip().lower()
    if kind not in KINDS:
        if decision != "drop":
            raise DistillError("invalid_verdict:kind")
        kind = ""  # a drop's kind is never used
    category = data["sensitive_category"].strip().lower()
    if category not in SENSITIVE_CATEGORIES:
        raise DistillError("invalid_verdict:sensitive_category")
    reason = data["drop_reason"].strip().lower()
    fact = " ".join(data["fact"].split())
    if decision == "keep":
        if reason not in ("", "none"):
            raise DistillError("invalid_verdict:drop_reason_on_keep")
        reason = ""
        if len(fact.split()) < MIN_FACT_WORDS or len(fact) > MAX_FACT_CHARS:
            raise DistillError("invalid_verdict:fact_length")
        if sentence_count(fact) > MAX_FACT_SENTENCES:
            raise DistillError("invalid_verdict:fact_sentences")
        if contains_secret(fact):
            raise DistillError("invalid_verdict:fact_secret")
    else:
        if reason not in DROP_REASONS:
            raise DistillError("invalid_verdict:drop_reason")
        fact = ""
    return {"decision": decision, "fact": fact, "kind": kind, "durable_confidence": float(confidence),
            "task_scoped": data["task_scoped"], "reversed": data["reversed"], "sensitive_category": category,
            "drop_reason": reason}


def opinion(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """The verdict as the auto rule's second signal (capture_run.auto_verdict)."""
    return {"confidence": float(verdict["durable_confidence"]), "scope": "task" if verdict["task_scoped"] else "global",
            "reversal": bool(verdict["reversed"]), "kind": verdict["kind"],
            "sensitive_category": verdict["sensitive_category"]}


# --- the endpoint ------------------------------------------------------------------------------


Transport = Callable[[str, bytes, Mapping[str, str], float], bytes]


def http_transport(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured URL
        return response.read(MAX_RESPONSE_BYTES + 1)


def chat_request(settings: DistillSettings, message: str, context: Mapping[str, Any], heuristic_kind: str) -> dict:
    return {"model": settings.model, "temperature": 0, "max_tokens": settings.max_tokens, "stream": False,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user_payload(message, context, heuristic_kind)}]}


def _within_deadline(send: Transport, url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> bytes:
    """``send`` with a total deadline: the socket timeout bounds each read, not the whole answer
    (a server that drips bytes would outlast it). Past ``timeout`` plus a second the call counts
    as a timeout and the run moves on; the abandoned daemon thread ends with its socket."""
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["raw"] = send(url, body, headers, timeout)
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=work, name="capture-distill-call", daemon=True)
    worker.start()
    worker.join(timeout + 1.0)
    if worker.is_alive():
        raise TimeoutError("capture distill call passed its deadline")
    if "error" in box:
        raise box["error"]
    return box["raw"]


def call_endpoint(settings: DistillSettings, request: Mapping[str, Any], transport: Transport | None = None) -> str:
    """POST the request; the first choice's message content. ``DistillError`` on any failure."""
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    body = json.dumps(request, ensure_ascii=False).encode("utf-8")
    send = transport or http_transport
    try:
        raw = _within_deadline(send, settings.url + "/chat/completions", body, headers, settings.timeout_s)
    except urllib.error.HTTPError as exc:
        raise DistillError(f"http_{exc.code}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise DistillError("timeout") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise DistillError("timeout") from exc
        raise DistillError("unavailable") from exc
    except (OSError, ValueError) as exc:  # connection reset, remote closed, bad URL
        raise DistillError("unavailable") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise DistillError("invalid_json:response_too_large")
    try:
        data = json.loads(raw.decode("utf-8"))
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError, UnicodeDecodeError) as exc:
        raise DistillError("invalid_json:envelope") from exc
    if choice.get("finish_reason") == "length":
        raise DistillError("invalid_json:truncated")
    return content


# --- one run's distiller -----------------------------------------------------------------------

_TRANSPORT_REASONS = ("timeout", "unavailable", "http_")


@dataclass
class DistillResult:
    status: str  # ok | error | skipped
    verdict: dict[str, Any] | None = None
    reason: str = ""
    latency_s: float = 0.0
    confirm: str = ""  # agreed | disagreed | failed, when a drop was sent a second time

    def summary(self, settings: DistillSettings) -> dict[str, Any]:
        """Ids-and-numbers form for queue events and run reports (no fact text)."""
        out: dict[str, Any] = {"status": self.status, "prompt_version": PROMPT_VERSION, "model": settings.model}
        if self.reason:
            out["reason"] = self.reason
        if self.confirm:
            out["confirm"] = self.confirm
        if self.status != "skipped":
            out["latency_ms"] = int(round(self.latency_s * 1000))
        if self.verdict is not None:
            out.update({key: self.verdict[key] for key in ("decision", "kind", "durable_confidence", "task_scoped",
                                                            "reversed", "sensitive_category")})
            if self.verdict["drop_reason"]:
                out["drop_reason"] = self.verdict["drop_reason"]
        return out


@dataclass
class Distiller:
    """Sequential, capped calls for one capture run, with the run's counters."""

    settings: DistillSettings
    state_db: str
    transport: Transport | None = None
    calls: int = 0
    consecutive_failures: int = 0
    kept: int = 0
    dropped: int = 0
    overridden: int = 0  # sensitivity drops sent to review by the owner's policy (capture_run)
    failed: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    latency_total_s: float = 0.0
    latency_max_s: float = 0.0
    confirmations: dict[str, int] = field(default_factory=dict)

    def distill(self, session_id: str, msg_id: int, message: str, heuristic_kind: str) -> DistillResult:
        if self.calls >= self.settings.max_calls:
            return self._skip("call_cap")
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            return self._skip("endpoint_unavailable")
        if contains_secret(message):  # capture_run dropped it already; never send one regardless
            return self._skip("possible_secret")
        started = time.monotonic()
        try:
            context = conversation_slice(self.state_db, session_id, msg_id, chars=self.settings.context_chars)
            request = chat_request(self.settings, message, context, heuristic_kind)
            verdict = self._ask(request)
        except DistillError as exc:
            return self._failed(exc, started)
        confirm = ""
        if verdict["decision"] == "drop" and self.settings.confirm_drops:
            if self.calls >= self.settings.max_calls:  # no room to confirm: never drop unconfirmed
                self._latency(time.monotonic() - started)
                return self._skip("confirm_call_cap")
            try:
                second = self._ask(request)
            except DistillError as exc:
                self.confirmations["failed"] = self.confirmations.get("failed", 0) + 1
                failed = self._failed(exc, started)
                failed.reason, failed.confirm = f"confirm:{exc.reason}", "failed"
                return failed
            confirm = "agreed" if second["decision"] == "drop" else "disagreed"
            self.confirmations[confirm] = self.confirmations.get(confirm, 0) + 1
            if confirm == "disagreed":
                verdict = second
        elapsed = time.monotonic() - started
        self._latency(elapsed)
        self.consecutive_failures = 0
        if verdict["decision"] == "keep":
            self.kept += 1
        else:
            self.dropped += 1
        return DistillResult("ok", verdict=verdict, latency_s=elapsed, confirm=confirm)

    def _ask(self, request: Mapping[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return parse_verdict(call_endpoint(self.settings, request, self.transport))

    def _failed(self, exc: DistillError, started: float) -> DistillResult:
        elapsed = time.monotonic() - started
        self._latency(elapsed)
        self.failed[exc.reason] = self.failed.get(exc.reason, 0) + 1
        if exc.reason.startswith(_TRANSPORT_REASONS):
            self.consecutive_failures += 1
        else:
            self.consecutive_failures = 0
        return DistillResult("error", reason=exc.reason, latency_s=elapsed)

    def _skip(self, reason: str) -> DistillResult:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1
        return DistillResult("skipped", reason=reason)

    def _latency(self, seconds: float) -> None:
        self.latency_total_s += seconds
        self.latency_max_s = max(self.latency_max_s, seconds)

    def report(self) -> dict[str, Any]:
        return {"status": "on", "prompt_version": PROMPT_VERSION, "model": self.settings.model,
                "max_calls": self.settings.max_calls, "timeout_s": self.settings.timeout_s, "calls": self.calls,
                "kept": self.kept, "dropped": self.dropped, "overridden": self.overridden, "failed": dict(self.failed),
                "skipped": dict(self.skipped), "confirm_drops": self.settings.confirm_drops,
                **({"confirm": dict(self.confirmations)} if self.settings.confirm_drops else {}), "latency_s": {"total": round(self.latency_total_s, 3),
                                                              "max": round(self.latency_max_s, 3)}}
