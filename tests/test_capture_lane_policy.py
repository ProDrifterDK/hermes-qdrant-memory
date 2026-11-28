"""Capture round 2: the heuristic lane switch, the sensitive-category policy, the fact schema.

Failure modes, each pinned by a test below:
- ``capture_heuristic_enabled: false`` still queues lane A items, still calls the distiller,
  or also stops the mirror (lane C must keep writing);
- the switch's default is not today's behaviour (lane A runs);
- policy ``review`` (the default for every category) lets a sensitive item be dropped: the
  distiller's sensitivity reason (``personal_data``) removes it instead of sending the message
  to review;
- policy ``review`` lets a sensitive item auto-apply;
- policy ``drop`` keeps the item, queues it, or leaves more than the reason (text, the kind,
  the distiller block) in the run report;
- a typo or an unknown value in the policy drops (it must fall back to ``review``), or a
  value such as ``auto`` relaxes the auto rule's hard exclusions (identity, money, security);
- the secret drop stops holding;
- the distiller's ``fact`` refuses the second of two co-stated rules (one-sentence schema), or
  accepts a paragraph;
- with ``capture_distill_confirm_drops`` (reviewer M3), a drop is applied on one call, a keep
  is sent twice, a disagreeing or failed confirmation drops the item, or the confirmation
  call escapes the per-run cap; without it, a drop costs a second call.
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from capture_support import FakeChat, MemQdrant, add_message, add_session, make_db, make_provider, memory_call, verdict
from qdrant_memory import capture_queue as cq
from qdrant_memory import capture_run as crun
from qdrant_memory.capture_distill import DistillError, parse_verdict
from qdrant_memory.config import _coerce

NOW = 1_794_100_000.0
RULE = "From now on keep the nightly backups on the second disk only."
FAMILY = "Remember that my sister picks the kids up from school every Tuesday."
MONEY = "Never invest more than the monthly budget in a single payment."
ENTRY = "The backup server lives on host alpha-01 and runs restic nightly."
OK = {"success": True, "done": True, "target": "memory"}


@pytest.fixture
def world(tmp_path):
    db = tmp_path / "state" / "state.db"
    conn = make_db(db)
    ids = {}
    add_session(conn, "dm")
    ids["rule"] = add_message(conn, "dm", "user", RULE, 1)
    ids["family"] = add_message(conn, "dm", "user", FAMILY, 2)
    ids["money"] = add_message(conn, "dm", "user", MONEY, 3)
    ids["human"] = add_message(conn, "dm", "user", "Please note where the backup server lives.", 4)
    ids["call"] = add_message(conn, "dm", "assistant", "", 5, tool_calls=[memory_call(
        "c-add", {"target": "memory", "action": "add", "content": ENTRY})])
    add_message(conn, "dm", "tool", json.dumps(OK), 5.5, tool_call_id="c-add")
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


def _fake_key() -> str:
    return "sk-" + "abcdefghij" * 3 + "0123456789"  # scanner-shaped, built at runtime


def _by_message(table, default):
    def reply(user):
        message = json.loads(user)["message"]
        for needle, answer in table.items():
            if needle in message:
                return answer
        return default
    return reply


def _provider(world, url="", **config):
    settings = {"capture_distill_enabled": True, "capture_distill_url": url, "capture_distill_model": "m",
                "capture_distill_timeout_s": 2.0} if url else {}
    return make_provider(world["home"], world["db"], world["qdrant"], session_id="cli", **{**settings, **config})


def _run(provider, apply=True):
    return crun.run_capture(provider, apply=apply, now=NOW)


def _events(world):
    return cq.CaptureQueue(str(world["home"])).events()


def _row(result, msg_id):
    return [c for c in result["report"]["candidates"] if c.get("msg_id") == msg_id]


# --- the heuristic lane switch ------------------------------------------------------------------


def test_the_switch_defaults_to_today_lane_a_runs(world):
    result = _run(_provider(world))
    assert {c["lane"] for c in result["candidates"]} == {"heuristic"}
    assert result["report"]["heuristic_enabled"] is True


def test_heuristic_off_mirror_on_lane_a_queues_nothing_and_lane_c_still_writes(world, chat):
    server = chat(_by_message({}, verdict(fact="A distilled sentence for this row.")))
    provider = _provider(world, server.url, capture_heuristic_enabled=False, capture_mirror_builtin_memory=True)
    result = _run(provider)

    assert server.requests == []  # the distiller only serves lane A
    assert not any(e.get("lane") == "heuristic" for e in _events(world))
    assert not any(c["lane"] == "heuristic" for c in result["report"]["candidates"])
    mirror = [c for c in result["candidates"] if c["lane"] == "mirror"]
    assert [(c["fact"], c["route"], c.get("outcome")) for c in mirror] == [(ENTRY, "mirror", "applied")]
    stored = [p["payload"] for p in world["qdrant"].collection("memory").values()]
    assert [p["text"] for p in stored] == [ENTRY] and stored[0]["capture_lane"] == "mirror"
    assert result["report"]["heuristic_enabled"] is False and result["report"]["mirror_enabled"] is True
    assert result["report"]["rows"].get("detected", 0) == 0


def test_heuristic_off_still_advances_the_cursor(world):
    result = _run(_provider(world, capture_heuristic_enabled="false"))
    assert result["report"]["cursor"]["advanced"] is True and result["candidates"] == []


# --- the sensitive-category policy ---------------------------------------------------------------


def test_policy_coercion_falls_back_to_review_and_never_relaxes_anything():
    got = _coerce("capture_sensitive_policy", {"money": "drop", "family": "DROP ", "health": "auto",
                                                "identity": "keep", "spicy": "drop", "security": 3})
    assert got == {"money": "drop", "family": "drop"}  # everything else: review, by absence
    assert _coerce("capture_sensitive_policy", '{"health": "drop"}') == {"health": "drop"}
    assert _coerce("capture_sensitive_policy", "not json") == {}
    assert _coerce("capture_sensitive_policy", ["drop"]) == {}
    assert _coerce("capture_sensitive_policy", None) == {}


def test_policy_review_never_drops_a_sensitive_item_the_distiller_dropped(world, chat):
    server = chat(_by_message({FAMILY: verdict(decision="drop", fact="", sensitive_category="family",
                                               drop_reason="personal_data")},
                              verdict(fact="Nightly backups go to the second disk only.")))
    result = _run(_provider(world, server.url, capture_auto_apply=True))

    (event,) = [e for e in _events(world) if e["event"] == "queued" and e["msg_id"] == world["ids"]["family"]]
    assert event["route"] == "review" and event["fact"] == FAMILY and "original_fact" not in event
    assert event["distill"]["status"] == "overridden" and event["distill"]["reason"] == "sensitive_review"
    (row,) = _row(result, world["ids"]["family"])
    assert row["route"] == "review"
    assert not any(k.startswith("distill_drop") for k in result["report"]["counts"]["drops"])


@pytest.mark.parametrize("category", ["identity", "money", "security", "health", "family", "third_party"])
def test_policy_review_never_auto_applies_a_sensitive_category(world, chat, category):
    server = chat(_by_message({RULE: verdict(fact="Nightly backups go to the second disk only.",
                                             sensitive_category=category)},
                              verdict(decision="drop", fact="", drop_reason="not_a_rule")))
    result = _run(_provider(world, server.url, capture_auto_apply=True,
                            capture_sensitive_policy={c: "review" for c in ("health", "family")}))
    (row,) = _row(result, world["ids"]["rule"])
    assert row["route"] == "review" and row["auto_verdict"] == f"sensitive_category:{category}"
    assert world["qdrant"].writes == []


def test_policy_drop_drops_with_the_reason_only(world, chat):
    server = chat(_by_message({FAMILY: verdict(fact="The owner's sister picks the kids up every Tuesday.",
                                               kind="fact", sensitive_category="family")},
                              verdict(fact="Nightly backups go to the second disk only.")))
    result = _run(_provider(world, server.url, capture_sensitive_policy={"family": "drop"}))

    assert not any(e.get("msg_id") == world["ids"]["family"] for e in _events(world))
    rows = [c for c in result["report"]["candidates"] if c.get("reason") == "sensitive_policy:family"]
    assert len(rows) == 1 and set(rows[0]) <= {"candidate_id", "lane", "route", "reason"}
    assert result["report"]["counts"]["drops"]["sensitive_policy:family"] == 1
    blob = cq.run_report_path(str(world["home"]), result["report"]["run_id"]).read_text()
    for text in (FAMILY, "sister", "Tuesday"):
        assert text not in blob
    # the other categories stay in review
    assert any(e.get("msg_id") == world["ids"]["rule"] for e in _events(world))


def test_policy_drop_applies_to_the_category_also_when_the_distiller_dropped_for_sensitivity(world, chat):
    server = chat(_by_message({MONEY: verdict(decision="drop", fact="", sensitive_category="money",
                                              drop_reason="personal_data")},
                              verdict(fact="Nightly backups go to the second disk only.")))
    result = _run(_provider(world, server.url, capture_sensitive_policy={"money": "drop"}))
    assert result["report"]["counts"]["drops"].get("sensitive_policy:money") == 1
    assert not any(e.get("msg_id") == world["ids"]["money"] for e in _events(world))


def test_an_unknown_policy_value_keeps_review_and_auto_exclusions_hold(world, chat):
    server = chat(_by_message({MONEY: verdict(fact="Single payments never exceed the monthly budget.",
                                              sensitive_category="none")},
                              verdict(fact="Nightly backups go to the second disk only.")))
    result = _run(_provider(world, server.url, capture_auto_apply=True,
                            capture_sensitive_policy={"money": "auto", "identity": "auto", "security": "auto"}))
    (row,) = _row(result, world["ids"]["money"])
    assert row["route"] == "review" and row["auto_verdict"] == "sensitive:money"  # the regex exclusion
    assert "money" in row["sensitive"]


def test_the_secret_drop_holds_whatever_the_policy(world, chat):
    conn = sqlite3.connect(world["db"])
    add_message(conn, "dm", "user", "Remember my api key is " + _fake_key(), 9)
    conn.commit()
    conn.close()
    server = chat(_by_message({}, verdict(fact="A distilled sentence for this row.")))
    result = _run(_provider(world, server.url, capture_sensitive_policy={c: "review" for c in
                                                                         ("identity", "money", "security")}))
    assert "abcdefghij" not in json.dumps(server.requests)
    assert result["report"]["counts"]["drops"]["possible_secret"] == 1


# --- the fact schema --------------------------------------------------------------------------------


def _answer(fact):
    return json.dumps(verdict(fact=fact))


def test_a_fact_may_carry_two_sentences():
    two = "Nightly backups go to the second disk only. Restores are tested every month."
    assert parse_verdict(_answer(two))["fact"] == two


def test_a_fact_of_three_sentences_is_refused():
    three = "Backups go to disk two. Restores are tested monthly. Logs stay a year."
    with pytest.raises(DistillError) as err:
        parse_verdict(_answer(three))
    assert err.value.reason == "invalid_verdict:fact_sentences"


def test_abbreviations_and_decimals_do_not_count_as_sentences():
    fact = "The owner runs v2.5 of the tool, e.g. on the laptop. Default port is 8.080 on Mr. Smith's box."
    assert parse_verdict(_answer(fact))["fact"] == fact


# --- M3: a drop needs a second agreeing call -------------------------------------------------------


class _Sequence:
    """Answers per candidate message, in call order (the last answer repeats)."""

    def __init__(self, table, default):
        self.table, self.default, self.seen = table, default, {}

    def __call__(self, user):
        message = json.loads(user)["message"]
        for needle, answers in self.table.items():
            if needle in message:
                n = self.seen.get(needle, 0)
                self.seen[needle] = n + 1
                return answers[min(n, len(answers) - 1)]
        return self.default


DROP = verdict(decision="drop", fact="", drop_reason="task_scoped")
KEEP = verdict(fact="Nightly backups go to the second disk only.")


def _confirm_run(world, chat, answers, **config):
    server = chat(_Sequence({RULE: answers}, verdict(fact="A distilled sentence for this row.")))
    result = _run(_provider(world, server.url, capture_distill_confirm_drops=True, **config))
    calls = sum(RULE in json.loads(u)["message"] for u in server.user_contents())
    queued = [e for e in _events(world) if e["event"] == "queued" and e["msg_id"] == world["ids"]["rule"]]
    return result, calls, queued


def test_confirm_off_a_drop_costs_one_call(world, chat):
    server = chat(_Sequence({RULE: [DROP, KEEP]}, verdict(fact="A distilled sentence for this row.")))
    result = _run(_provider(world, server.url))
    assert sum(RULE in json.loads(u)["message"] for u in server.user_contents()) == 1
    assert result["report"]["counts"]["drops"]["distill_drop:task_scoped"] == 1


def test_confirm_two_agreeing_drops_drop(world, chat):
    result, calls, queued = _confirm_run(world, chat, [DROP, DROP])
    assert calls == 2 and queued == []
    assert result["report"]["counts"]["drops"]["distill_drop:task_scoped"] == 1
    assert result["report"]["distill"]["confirm"] == {"agreed": 1}


def test_confirm_a_disagreeing_second_call_keeps_with_its_fact(world, chat):
    result, calls, queued = _confirm_run(world, chat, [DROP, KEEP])
    assert calls == 2 and len(queued) == 1
    assert queued[0]["fact"] == KEEP["fact"] and queued[0]["distill"]["confirm"] == "disagreed"
    assert result["report"]["distill"]["confirm"] == {"disagreed": 1}


@pytest.mark.parametrize("second", ["not json", ("status", 500)])
def test_confirm_a_failed_second_call_sends_the_message_to_review(world, chat, second):
    result, calls, queued = _confirm_run(world, chat, [DROP, second])
    assert calls == 2 and len(queued) == 1
    assert queued[0]["fact"] == RULE and "original_fact" not in queued[0]
    assert queued[0]["distill"]["status"] == "error"


def test_confirm_a_keep_is_never_sent_twice(world, chat):
    _, calls, queued = _confirm_run(world, chat, [KEEP, DROP])
    assert calls == 1 and queued[0]["fact"] == KEEP["fact"]


def test_confirm_counts_against_the_call_cap_and_never_drops_unconfirmed(world, chat):
    result, calls, queued = _confirm_run(world, chat, [DROP, DROP], capture_distill_max_calls=1)
    assert calls == 1 and len(queued) == 1 and queued[0]["fact"] == RULE  # no room to confirm: review
    assert result["report"]["distill"]["calls"] == 1


# --- the kind of a drop does not matter --------------------------------------------------------------


@pytest.mark.parametrize("kind", ["none", "", "request"])
def test_a_drop_with_a_kind_outside_the_enum_is_still_a_drop(kind):
    got = parse_verdict(json.dumps({**verdict(decision="drop", fact="", drop_reason="task_scoped"), "kind": kind}))
    assert got["decision"] == "drop" and got["kind"] == "" and got["drop_reason"] == "task_scoped"


def test_a_keep_with_a_kind_outside_the_enum_is_refused():
    with pytest.raises(DistillError) as err:
        parse_verdict(json.dumps({**verdict(), "kind": "none"}))
    assert err.value.reason == "invalid_verdict:kind"
