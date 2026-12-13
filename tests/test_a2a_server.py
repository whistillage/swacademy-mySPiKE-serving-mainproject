"""a2a_server.py and agent/ without an LLM (agent·A2A design chapter 3, 9-2): the card, the site keys, reading a
message, the task states and conversations. Through the official A2A client against the app in-process (httpx's ASGI
transport), plain JSON-RPC for the wire format, and a real subprocess for one test. The brain is a fake that gives
set answers."""

import asyncio
import json
import socket
import subprocess
import sys
import time
import uuid

import anyio
import httpx
import pytest

import agent  # noqa: F401  first: it turns the SDK's old tracing off before the SDK is imported
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_data_parts, get_text_parts, new_data_part, new_text_part
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState

import a2a_server
from agent import request as agent_request
from agent.brain import FAIL_TEXT, Answer, BrainError
from agent.conversation import Conversations
from agent.executor import DialogueFile
from agent.request import read_request
from fake_claude import clean_env, no_credentials
from serving.config import ROOT
from serving.keys import Keys, SiteKey, new_key, write_keys

KEY_C, KEY_I = new_key("comics"), new_key("interior")
KEYS = Keys([SiteKey("comics", KEY_C, ("comics",)), SiteKey("interior", KEY_I, ("interior_dining", "interior_room"))])
BASE = "http://127.0.0.1:9302"
DONE, ASK, FAILED, REJECTED = (TaskState.TASK_STATE_COMPLETED, TaskState.TASK_STATE_INPUT_REQUIRED,
                               TaskState.TASK_STATE_FAILED, TaskState.TASK_STATE_REJECTED)


class FakeBrain:
    """Answers set in advance, in turn; records what it was given."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []

    async def answer(self, site, conversation, request, task_id):
        self.seen.append({"site": site.site, "text": request.text, "data": dict(conversation.data),
                          "warnings": list(request.warnings), "turns": conversation.turns, "task": task_id})
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        if callable(a):
            return await a()
        return a


LIST = Answer("completed", "보고 계신 만화와 가까운 작품이에요.",
              {"kind": "list", "domain": "comics", "items": [{"rank": 1, "item_id": "s_x", "name": "X", "applied": []}],
               "warnings": ["mcp 알림"]}, {"claude_calls": 2})
QUESTION = Answer("input_required", "조건에 맞는 후보를 보내 주세요.",
                  {"needs": ["candidates"], "conditions": "3만원 이하", "mentions": []})


def message(*parts, task_id="", context_id="") -> Message:
    return Message(role=Role.ROLE_USER, message_id=str(uuid.uuid4()), parts=list(parts), task_id=task_id,
                   context_id=context_id)


def text(t: str) -> Part:
    return new_text_part(t)


def data(d) -> Part:
    return new_data_part(d)


def exchange(app, key, *messages):
    """Send the messages in turn (each may be a function of the previous task) and return the tasks."""
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE,
                                     headers={"Authorization": f"Bearer {key}"}) as http:
            client = await create_client(BASE, ClientConfig(httpx_client=http, streaming=False))
            tasks = []
            for m in messages:
                m = m(tasks[-1]) if callable(m) else m
                async for event in client.send_message(SendMessageRequest(message=m)):
                    tasks.append(event.task)
            return tasks
    return anyio.run(go)


def app_with(*answers, **kwargs):
    brain = FakeBrain(*answers)
    return a2a_server.build_app(KEYS, brain, **kwargs), brain


def status_parts(task):
    parts = task.status.message.parts
    return get_text_parts(parts), get_data_parts(parts)


# ---------------------------------------------------------------- the card and the keys (3.1, 3.5)

def test_the_card_is_open():
    app, _ = app_with()

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://host.docker.internal:9302") as h:
            return await h.get("/.well-known/agent-card.json")
    r = anyio.run(go)
    assert r.status_code == 200
    card = r.json()
    assert card["name"] == "SPiKE 추천 에이전트" and [s["id"] for s in card["skills"]] == ["recommend"]
    assert card["supportedInterfaces"] == [{"url": "http://host.docker.internal:9302/", "protocolBinding": "JSONRPC",
                                            "protocolVersion": "1.0"}]          # the address the caller used
    assert card["capabilities"] == {"streaming": False, "pushNotifications": False}
    assert card["securitySchemes"]["site_key"]["httpAuthSecurityScheme"]["scheme"] == "bearer"
    assert card["defaultInputModes"] == ["text/plain", "application/json"]


@pytest.mark.parametrize("headers", [{}, {"Authorization": f"Bearer {new_key('comics')}"}, {"Authorization": KEY_C},
                                     {"Authorization": "Bearer "}])
def test_no_key_no_task(headers):
    app, brain = app_with(LIST)
    body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage",
            "params": {"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "추천해 줘"}]}}}

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as h:
            return await h.post("/", json=body, headers={"A2A-Version": "1.0", **headers})
    r = anyio.run(go)
    assert r.status_code == 401 and r.json()["error"] == "invalid_token" and brain.seen == []


def test_the_wire_format():
    """What a site without the SDK sends and gets (JSON-RPC, A2A 1.0): the A2A-Version header is needed."""
    app, _ = app_with(LIST)
    body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
        "messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "비슷한 거"}, {"data": {"viewing_item": "s_a"}}]}}}

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE,
                                     headers={"Authorization": f"Bearer {KEY_C}"}) as h:
            return (await h.post("/", json=body, headers={"A2A-Version": "1.0"}),
                    await h.post("/", json=body))
    ok, old = anyio.run(go)
    task = ok.json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED" and task["contextId"] and task["id"]
    parts = task["artifacts"][0]["parts"]
    assert parts[0] == {"text": "보고 계신 만화와 가까운 작품이에요.", "mediaType": "text/plain"}
    assert parts[1]["data"]["items"][0] == {"rank": 1.0, "item_id": "s_x", "name": "X", "applied": []}
    assert parts[1]["mediaType"] == "application/json"
    assert "error" in old.json() and "0.3" in old.json()["error"]["message"]       # no version header = 0.3


# ---------------------------------------------------------------- reading the message (3.2, 3.3)

@pytest.mark.parametrize("parts, code, reason", [
    ([data({"viewing_item": "s_a"})], "no_text", "손님의 말이 없습니다"),
    ([text("   "), text("\n"), data({})], "no_text", "손님의 말이 없습니다"),
    ([text("추천"), data({"a": 1}), data({"b": 2})], "bad_data", "데이터 조각은 하나까지입니다 (2개)"),
    ([text("추천"), data(["s_a"])], "bad_data", "데이터 조각은 JSON 객체여야 합니다 (list)"),
    ([text("추천"), data({"user_items": [f"i{k}" for k in range(501)]})], "too_many", "user_items는 500개까지입니다 (501개)"),
    ([text("추천"), data({"candidates": ["c"] * 1001})], "too_many", "candidates는 1,000개까지입니다 (1,001개)"),
    ([text("추천"), data({"domain": "wine"})], "domain_not_allowed",
     "이 키로 쓸 수 없는 도메인입니다: 'wine'. 이 키의 도메인: comics"),
])
def test_refused(parts, code, reason):
    app, brain = app_with(LIST)
    [task] = exchange(app, KEY_C, message(*parts))
    assert task.status.state == REJECTED and brain.seen == []
    texts, datas = status_parts(task)
    assert datas == [{"error": code}] and texts[0].startswith(reason), texts


def test_what_the_brain_gets():
    app, brain = app_with(LIST)
    [task] = exchange(app, KEY_C, message(text("  이 만화랑 "), text("비슷한 거 "), Part(url="http://x/a.png"), data({
        "viewing_item": "s_a", "user_items": ["s_b", "s_c"], "user_item_weights": [5, 4], "n": 5, "tag": "romance",
        "candidates": "s_d", "inputs": {"mood": ["bright"]}, "user_id": 7})))
    assert task.status.state == DONE
    [seen] = brain.seen
    assert seen["text"] == "이 만화랑\n비슷한 거" and seen["site"] == "comics"
    assert seen["data"] == {"domain": "comics", "user_items": ["s_b", "s_c"], "user_item_weights": [5.0, 4.0],
                            "viewing_item": "s_a", "inputs": {"mood": ["bright"]}, "n": 5}   # n back to an int
    assert seen["warnings"] == [
        "파일 조각은 받지 않아 무시했습니다. 사진은 분석한 벡터를 query_vector로 보내 주세요",
        "모르는 칸이라 무시했습니다: tag",
        "형식이 틀린 칸이라 무시했습니다: user_id (문자열이어야 합니다)",
        "형식이 틀린 칸이라 무시했습니다: candidates (상품 ID(문자열)가 하나 이상 있는 목록이어야 합니다)"]
    # the request's warnings come first in the answer's, then the brain's
    [art] = task.artifacts
    assert art.name == "recommendation" and get_text_parts(art.parts) == [LIST.text]
    out = get_data_parts(art.parts)[0]
    assert out["warnings"] == [*seen["warnings"], "mcp 알림"] and out["kind"] == "list"


@pytest.mark.parametrize("field, value", [
    ("n", 0), ("n", 101), ("n", 2.5), ("n", "3"), ("n", True), ("user_items", []), ("user_items", ["a", ""]),
    ("query_vector", [1, "x"]), ("inputs", {"a": 3}), ("inputs", {}), ("domain", ""), ("vector_model", 3),
])
def test_a_field_of_the_wrong_form_is_left_out(field, value):
    r = read_request(message(text("추천"), data({field: value})), ("comics",))
    assert field not in r.data and len(r.warnings) == 1
    assert r.warnings[0].startswith(f"형식이 틀린 칸이라 무시했습니다: {field} (")


def test_numbers_must_be_finite():
    """NaN and infinity cannot come through A2A's JSON, but the check holds for data built in-process."""
    for v in (float("nan"), float("inf")):
        assert isinstance(agent_request.check_field("query_vector", [1.0, v]), agent_request.Bad)


def test_the_limits_are_the_mcp_servers():
    from serving.recommender import MAX_CANDIDATES, MAX_N
    from serving.request import MAX_USER_ITEMS
    assert (agent_request.MAX_USER_ITEMS, agent_request.MAX_CANDIDATES, agent_request.MAX_N) == (
        MAX_USER_ITEMS, MAX_CANDIDATES, MAX_N)


def test_interior_names_its_domain():
    """A key with two domains: the conversation has no domain until the site (or the words, 9-3) gives one."""
    app, brain = app_with(LIST, LIST)
    exchange(app, KEY_I, message(text("예쁜 거")), message(text("의자"), data({"domain": "interior_room"})))
    assert "domain" not in brain.seen[0]["data"] and brain.seen[1]["data"]["domain"] == "interior_room"


# ---------------------------------------------------------------- task states and conversations (3.4, 4.6)

def test_ask_back_then_answer_in_the_same_task():
    app, brain = app_with(QUESTION, LIST)
    first, second = exchange(
        app, KEY_C, message(text("3만원 이하로"), data({"user_id": "U1"})),
        lambda t: message(text("후보 240개"), data({"candidates": ["s_a", "s_b"]}), task_id=t.id, context_id=t.context_id))
    assert first.status.state == ASK and second.status.state == DONE and second.id == first.id
    assert status_parts(first) == (["조건에 맞는 후보를 보내 주세요."],
                                   [{"needs": ["candidates"], "conditions": "3만원 이하", "mentions": []}])
    assert brain.seen[1]["data"] == {"domain": "comics", "user_id": "U1", "candidates": ["s_a", "s_b"]}
    assert brain.seen[1]["turns"] == 2 and brain.seen[0]["task"] == brain.seen[1]["task"] == first.id


def test_a_new_task_in_the_same_conversation():
    """A new message with the contextId only: a new task. With a data part its context data starts afresh (9-9b: an
    earlier request's candidates or viewing item must not carry over); without one the earlier fields stay."""
    app, brain = app_with(LIST, LIST, LIST)
    first, second, third = exchange(
        app, KEY_C, message(text("추천"), data({"user_id": "U1", "n": 3, "candidates": ["s_a"], "viewing_item": "s_v"})),
        lambda t: message(text("더 많이"), data({"user_id": "U1", "n": 10}), context_id=t.context_id),
        lambda t: message(text("또"), context_id=t.context_id))
    assert second.context_id == first.context_id and second.id != first.id and third.id != second.id
    assert brain.seen[1]["data"] == {"domain": "comics", "user_id": "U1", "n": 10}
    assert brain.seen[2]["data"] == {"domain": "comics", "user_id": "U1", "n": 10}


def test_a_finished_task_cannot_go_on():
    app, brain = app_with(LIST, LIST)
    with pytest.raises(Exception, match="terminal state"):
        exchange(app, KEY_C, message(text("추천")),
                 lambda t: message(text("또"), task_id=t.id, context_id=t.context_id))


def test_sites_do_not_share_tasks_or_conversations():
    app, brain = app_with(QUESTION, LIST)
    [asked] = exchange(app, KEY_C, message(text("추천"), data({"user_id": "U1"})))
    with pytest.raises(Exception, match="not found"):                # another key cannot continue comics' task
        exchange(app, KEY_I, message(text("후보"), task_id=asked.id, context_id=asked.context_id))
    [other] = exchange(app, KEY_I, message(text("추천"), context_id=asked.context_id))   # same contextId, own talk
    assert other.status.state == DONE and "user_id" not in brain.seen[1]["data"]


@pytest.mark.parametrize("brain_does, code", [
    (BrainError("mcp_unavailable", "connection refused"), "mcp_unavailable"),
    (BrainError("llm_unavailable"), "llm_unavailable"),
    (RuntimeError("bug"), "internal"),
    (lambda: asyncio.sleep(5), "timeout"),
])
def test_our_side_fails(brain_does, code):
    app, _ = app_with(brain_does, timeout=0.2)
    [task] = exchange(app, KEY_C, message(text("추천"), data({"user_id": "U1"})))
    assert task.status.state == FAILED and status_parts(task) == ([FAIL_TEXT], [{"error": code}])
    assert not task.artifacts


def test_no_brain_yet():
    """9-2: the real server has no LLM: every request with words fails as llm_unavailable."""
    app = a2a_server.build_app(KEYS)
    [task] = exchange(app, KEY_C, message(text("추천")))
    assert task.status.state == FAILED and status_parts(task)[1] == [{"error": "llm_unavailable"}]


def test_the_log_has_no_values(caplog):
    caplog.set_level("INFO")
    app, _ = app_with(LIST)
    exchange(app, KEY_C, message(text("비밀 이야기"), data({"user_id": "U_SECRET", "user_items": ["s_hidden"]})))
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("요청 ")][0]
    assert "spk_comics_…" in line and "completed" in line and "user_id,user_items:1" in line
    assert "claude_calls=2" in line
    assert all(s not in caplog.text for s in ("U_SECRET", "s_hidden", "비밀", KEY_C))


def test_the_dialogue_file(tmp_path):
    """Tests only (9-4): every message in full, a rejected one too; the key never."""
    path = tmp_path / "dialogues.jsonl"
    traced = Answer("completed", "답이에요.", {"kind": "none", "warnings": []}, {"claude": 1},
                    {"calls": [{"tool": "recommend", "input": {"user_id": "U1"}, "outcome": "ok"}], "text": "답이에요."})
    app, _ = app_with(traced, dialogues=DialogueFile(path))
    exchange(app, KEY_C, message(text("비밀 이야기"), data({"user_id": "U_SECRET", "tag": "x"})),
             message(data({"user_id": "U1"})))
    first, second = [json.loads(line) for line in path.read_text().splitlines()]
    assert (first["site"], first["state"], first["error"], first["text"]) == ("comics", "completed", "-", "비밀 이야기")
    assert first["data"] == {"user_id": "U_SECRET"} and first["stats"] == {"claude": 1}
    assert first["answer"] == {"text": "답이에요.", "data": {"kind": "none", "warnings": ["모르는 칸이라 무시했습니다: tag"]}}
    assert first["trace"]["calls"][0]["input"] == {"user_id": "U1"} and first["ms"] >= 0
    assert (second["state"], second["error"], second["text"], second["data"]) == ("rejected", "no_text", None, None)
    assert KEY_C not in path.read_text()


def test_conversations_expire():
    now = [0.0]
    convs = Conversations(idle_seconds=60, clock=lambda: now[0])
    a = convs.get("comics", "c1", ("comics",))
    a.take({"user_id": "U1"})
    now[0] = 59
    assert convs.get("comics", "c1", ("comics",)) is a
    convs.get("wine", "c2", ("wine",))
    now[0] = 59 + 61
    assert convs.get("comics", "c1", ("comics",)) is not a and len(convs) == 1       # both idle ones dropped


# ---------------------------------------------------------------- starting

def test_start(tmp_path, caplog, monkeypatch):
    no_credentials(monkeypatch, tmp_path)
    assert a2a_server.start(["--keys", str(tmp_path / "none.json")]) == 4
    keys = tmp_path / "keys.json"
    write_keys(keys, {"keys": {"comics": {"key": KEY_C, "domains": ["comics"]}}})
    caplog.set_level("INFO")
    assert not isinstance(a2a_server.start(["--keys", str(keys), "--effort", "low"]), int)
    assert "키 comics (spk_comics_…): comics" in caplog.text and KEY_C not in caplog.text
    assert "Claude API 키가 없습니다" in caplog.text and "Claude claude-haiku-5-5 (effort low)" in caplog.text
    assert "대화 내용" not in caplog.text
    assert not isinstance(a2a_server.start(["--keys", str(keys), "--save-dialogues", str(tmp_path / "d.jsonl")]), int)
    assert f"시험용: 대화 내용(손님의 말, 참고 데이터, 도구 입력)을 모두 {tmp_path / 'd.jsonl'}에 남깁니다" in caplog.text


def test_the_agent_does_not_load_the_harness():
    """The agent uses only serving/keys.py of serving/ (no numpy, no bundles): it can be split off."""
    code = "import a2a_server, sys; print(sorted(m for m in sys.modules if m.startswith(('serving', 'numpy'))))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "['serving', 'serving.keys']"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_over_http(tmp_path):
    """The real thing: the server as a subprocess (without Claude credentials), the card and a message through the
    SDK client."""
    keys = tmp_path / "keys.json"
    write_keys(keys, {"keys": {"comics": {"key": KEY_C, "domains": ["comics"]}}})
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / "a2a_server.py"), "--port", str(port), "--keys", str(keys)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=clean_env(tmp_path))
    try:
        deadline = time.monotonic() + 60
        while True:
            assert proc.poll() is None, proc.stdout.read()
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "the server did not start"
                time.sleep(0.2)
        url = f"http://127.0.0.1:{port}"
        assert httpx.get(f"{url}/.well-known/agent-card.json").json()["supportedInterfaces"][0]["url"] == f"{url}/"

        async def go():
            async with httpx.AsyncClient(headers={"Authorization": f"Bearer {KEY_C}"}) as http:
                client = await create_client(url, ClientConfig(httpx_client=http, streaming=False))
                async for event in client.send_message(SendMessageRequest(message=message(text("추천")))):
                    return event.task
        task = anyio.run(go)
        assert task.status.state == FAILED and status_parts(task)[1] == [{"error": "llm_unavailable"}]
        assert httpx.post(f"{url}/", json={}, headers={"A2A-Version": "1.0"}).status_code == 401
    finally:
        proc.terminate()
        out = proc.communicate(timeout=30)[0]
    assert KEY_C not in out and "A2A로 받습니다" in out and "llm_unavailable" in out
