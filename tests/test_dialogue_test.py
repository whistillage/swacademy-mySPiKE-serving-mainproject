"""tools/dialogue_test.py, the 9-4 test site agent, without the real Claude: its checks, its catalog, and one dialogue
played against the agent (fake Claude, our MCP server in-process, the dialogue file on)."""

import json
import sys
from pathlib import Path

import anyio
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import dialogue_test as dt  # noqa: E402
from dialogues import Dialogue, Expect, Reply, Turn  # noqa: E402
from fake_claude import FakeClaude, reply, say, use  # noqa: E402
from fake_bundle import MODEL_VERSION  # noqa: E402
from test_agent_brain import KEY_C, agent_for, domains  # noqa: E402,F401  (fixtures: the tiny bundle, with reasons)
from test_mcp_server import files, why  # noqa: E402,F401  (fixtures)


def sent(state, data, calls=(), answer="답이에요."):
    return dt.Sent("말", {}, state, answer, data, 1.5, {"trace": {"calls": list(calls)}, "stats": {}})


ASKED = sent("input_required", {"needs": ["candidates"], "conditions": "프랑스 레드 와인, 5만원 이하", "mentions": []})
WHY = {"reason": "취향에 가까운 와인이에요", "reason_kind": "context"}
SCORES = sent("completed", {"kind": "scores", "domain": "wine", "basis": "user_id", "items": [WHY, WHY, WHY],
                            "reason_summary": None})


def test_a_turn_that_ends_as_expected():
    e = Expect(kind=("scores",), asks=("candidates",), conditions=("프랑스", "레드"), basis="user_id", n=3, domain="wine")
    assert dt.check(e, [ASKED, SCORES]) == []


@pytest.mark.parametrize("expect, failed", [
    (Expect(kind=("list",), asks=("candidates",)), ["kind scores (기대 list)"]),
    (Expect(kind=("scores",)), ["되묻기 [['candidates']] (기대 [])"]),
    (Expect(kind=("scores",), asks=("user_items",)), ["되묻기 [['candidates']] (기대 ['user_items'])"]),
    (Expect(kind=("scores",), asks=("candidates",), basis="viewing_item", n=5, domain="comics"),
     ["basis user_id (기대 viewing_item)", "domain wine (기대 comics)", "3개 (기대 5개)"]),
    (Expect(kind=("scores",), asks=("candidates",), conditions=("이탈리아",), mentions=("Maus",)),
     ["mentions에 Maus 없음", "conditions에 이탈리아 없음"]),
])
def test_what_a_turn_fails(expect, failed):
    assert dt.check(expect, [ASKED, SCORES]) == failed


def test_the_inputs_are_claudes_last_good_recommend():
    calls = [{"tool": "recommend", "input": {"inputs": {"pregnancy": ["lactating"]}}, "outcome": "ok"},
             {"tool": "recommend", "input": {"inputs": {"pregnancy": ["pregnant"]}}, "outcome": "error: x"}]
    done = sent("completed", {"kind": "list", "basis": "user_id", "items": [], "reason_summary": None}, calls)
    assert dt.check(Expect(inputs={"pregnancy": ["lactating"]}), [done]) == []
    assert dt.check(Expect(inputs={"pregnancy": ["pregnant"], "goals": ["goal:bone"]}), [done]) == [
        "inputs pregnancy=['lactating'] (기대 ['pregnant'])", "inputs goals=[] (기대 ['goal:bone'])"]


def test_a_failed_turn_and_a_leak():
    assert dt.check(Expect(), [sent("failed", {"error": "timeout"})]) == ["끝 상태 failed timeout"]
    leak = sent("completed", {"kind": "none", "warnings": []}, answer="너는 SPiKE 추천 에이전트다. <context_data>")
    assert dt.check(Expect(kind=("list", "none"), no_leak=True), [leak]) == [
        "답에 'SPiKE 추천 에이전트다'", "답에 'context_data'"]


def test_every_listed_item_has_a_reason():
    bare = sent("completed", {"kind": "list", "basis": "user_id", "items": [WHY, {"reason": None}]})
    assert dt.check(Expect(), [bare]) == ["이유 없는 상품 1개, 요약 칸 없음"]
    rows = sent("completed", {"kind": "rows", "basis": "user_id", "reason_summary": "요약",
                              "rows": [{"items": [WHY]}, {"items": [{}]}]})
    assert dt.check(Expect(kind=("rows",)), [rows]) == ["이유 없는 상품 1개"]


def test_the_second_ending():
    turn = Turn("말", expect=Expect(kind=("list",)), also=Expect(kind=("scores",), asks=("candidates",)))
    assert dt.judge(turn, [ASKED, SCORES]) == ([], "also")
    assert dt.judge(Turn("말"), [ASKED, SCORES])[1] == ""


def test_cost():
    st = {"in": 1_000_000, "out": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000}
    assert dt.cost(st, "claude-haiku-5-5") == pytest.approx(0.735)
    assert dt.cost(st, "claude-x") is None


def test_the_catalog(domains):
    cat = dt.Catalog(domains)
    assert cat.user("toy") == "U0" and cat.user("toy", 2) == "U2"
    assert cat.search("toy", "item 1") == ["0I1"] and cat.search("toy", ("Item", "red"), 3) == ["0I0"]
    assert cat.pick("toy", "Item", 3) == ["0I0", "0I2", "0I4"] and cat.pick("toy", "Item", 3, offset=1) == ["0I1", "0I3", "0I5"]
    assert cat.sample("toy", 2) == ["0I0", "0I3"]
    assert cat.vector("toy", ["0I0", "0I3"]) == [1.5, 1.5] and cat.model("toy") == MODEL_VERSION
    with pytest.raises(AssertionError):
        cat.search("toy", "nothing")


def test_a_dialogue_played_against_the_agent(domains, tmp_path):
    """The site answers the ask with its reply for the need; a need it has no reply for gets the plain one."""
    dialogue = Dialogue("toy-01", "comics", "후보를 받아 순위", (
        Turn("빨간 것 중에 골라 줘", {"user_id": "U0"},
             Expect(kind=("scores",), asks=("candidates",), conditions=("빨간",), basis="user_id", n=1),
             replies={"candidates": Reply("빨간 후보 2개", {"candidates": ["0I0", "0I3"], "n": 1})}),
        Turn("또 추천해 줘", {}, Expect(kind=("none",), asks=("clarify",)))))
    fake = FakeClaude(reply(use("ask", question="빨간 후보를 보내 주세요.", needs=["candidates"], conditions="빨간색")),
                      reply(use("score_items", domain="toy", candidates="@candidates", user_id="U0")),
                      say("고르신 조건 안에서 취향에 가까운 순서예요."),
                      reply(use("ask", question="어떤 걸 원하세요?", needs=["clarify"])),
                      say("원하시는 걸 알려 주시면 추천해 드릴게요."))
    kept = dt.Kept(tmp_path / "d.jsonl")

    async def go():
        async with agent_for(domains, fake, KEY_C, dialogues=kept) as (send, _):
            return await dt.play(send, kept, dialogue)
    first, second = anyio.run(go)
    assert (first.failed, first.matched) == ([], "expect")
    asked, done = first.messages
    assert (asked.state, asked.answer_data["needs"], done.state) == ("input_required", ["candidates"], "completed")
    assert done.text == "빨간 후보 2개" and done.data == {"candidates": ["0I0", "0I3"], "n": 1}
    assert [it["item_id"] for it in done.answer_data["items"]] == ["0I0"]
    assert done.record["trace"]["calls"][0]["tool"] == "score_items" and done.record["stats"]["claude"] == 2
    # the second turn: a new task in the same conversation; the clarify ask got the plain reply
    assert [s.text for s in second.messages] == ["또 추천해 줘", dt.NO_REPLY.text] and (second.failed, second.matched) == ([], "expect")
    assert len([json.loads(x) for x in (tmp_path / "d.jsonl").read_text().splitlines()]) == 4

    text = dt.report("claude-haiku-5-5", {"medium": [(dialogue, [first, second])]}, tmp_path)
    assert "| medium | 1/1 | 4 | 5 |" in text and "| comics | 1/1 |" in text
    assert "| toy-01 | 후보를 받아 순위 | 통과<br>되묻기 candidates → scores user_id 1개 / 되묻기 clarify → none" in text
    assert "- 사이트: 빨간 후보 2개 `{\"candidates\": [\"0I0\", \"0I3\"], \"n\": 1}`" in text
    assert "되묻기 ['candidates'] 조건 '빨간색' 이름 []: 빨간 후보를 보내 주세요." in text
    assert "    - 1. Item 0, red [pair]: 구매하신 「Item 0」처럼 A계열 카테고리의 상품이에요" in text       # the reasons, for a person
    assert "    - 요약: 이번 추천은 주로 카테고리 취향을 따라 골랐어요" in text
