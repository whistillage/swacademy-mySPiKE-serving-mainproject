"""clients/spike_client.py, the sites' client, against the real servers: mcp_server.py over HTTP as a subprocess (the
tiny bundle of fake_bundle.py), and the A2A app served in-process with a scripted brain (no Claude). Plus a server
that answers garbage. The sites copy this file as it is (mySPiKE-demo/tools/sync_clients.sh)."""
import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import uvicorn

import a2a_server
from agent.brain import BrainError
from clients import spike_client as sc
from serving.config import ROOT
from serving.keys import write_keys
from test_a2a_server import KEY_C, KEYS, LIST, QUESTION, FakeBrain
from test_mcp_server import KEY_A, files, write_config  # noqa: F401  (files: the module's fixture)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(port: int, proc=None, seconds=60):
    deadline = time.monotonic() + seconds
    while True:
        assert proc is None or proc.poll() is None, proc.stdout.read()
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.2)


# ---------- MCP, the real server ----------
@pytest.fixture
def mcp(files, tmp_path):  # noqa: F811
    """Start (and restart) the real MCP server on one port; yields its URL and a restart function."""
    config = write_config(files, {"toy": {"bundle": str(files / "b")}})
    keys = tmp_path / "keys.json"
    write_keys(keys, {"keys": {"site_a": {"key": KEY_A, "domains": ["toy"]}}})
    port, procs = free_port(), []

    def start():
        p = subprocess.Popen([sys.executable, str(ROOT / "mcp_server.py"), "--config", str(config), "--transport",
                              "http", "--port", str(port), "--keys", str(keys)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append(p)
        wait_for(port, p)

    def stop():
        procs[-1].terminate()
        procs[-1].communicate(timeout=30)

    start()
    yield f"http://127.0.0.1:{port}/mcp", start, stop
    for p in procs:
        if p.poll() is None:
            p.terminate()
            p.communicate(timeout=30)


def test_mcp_tools_refusals_and_a_restart(mcp):
    url, start, stop = mcp
    client = sc.McpClient(url, KEY_A, timeout=10, client_name="test-site")
    assert [d["domain"] for d in client.call("list_domains", {})["domains"]] == ["toy"]
    out = client.call("recommend", {"domain": "toy", "user_id": "U0", "n": 2})
    assert len(out["items"]) == 2 and out["basis"] == "user_id"
    with pytest.raises(sc.SpikeToolError, match="학습 데이터에 없는 사용자"):
        client.call("recommend", {"domain": "toy", "user_id": "nobody"})
    old = client.session
    stop()
    with pytest.raises(sc.SpikeDown):                                  # the server is off
        client.call("list_domains", {})
    start()                                                            # back on: it forgot the session
    assert client.call("list_domains", {})["domains"] and client.session != old


def test_mcp_wrong_key_is_down_and_the_key_is_not_in_the_message(mcp):
    url, _, _ = mcp
    wrong = "spk_site_a_" + "0" * 32
    with pytest.raises(sc.SpikeDown) as e:
        sc.McpClient(url, wrong, timeout=10).call("list_domains", {})
    assert "401" in str(e.value) and wrong not in str(e.value)


# ---------- A2A, the real app with a scripted brain ----------
@pytest.fixture
def agent():
    """The A2A app in-process (uvicorn in a thread); yields (url, the brain)."""
    brain = FakeBrain(LIST, QUESTION, BrainError("llm_unavailable", "no key"))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(a2a_server.build_app(KEYS, brain), host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_for(port)
    yield f"http://127.0.0.1:{port}", brain
    server.should_exit = True
    thread.join(timeout=30)


def test_agent_answers_asks_and_fails(agent):
    url, brain = agent
    client = sc.AgentClient(url, KEY_C, timeout=10)
    done = client.send("나루토 같은 만화", {"user_items": ["s_naruto"], "n": 3})
    assert done.state == "completed" and done.text == LIST.text
    assert done.data["items"] == [{"rank": 1, "item_id": "s_x", "name": "X", "applied": []}]     # 1.0 → 1
    assert brain.seen[0]["data"] == {"user_items": ["s_naruto"], "n": 3, "domain": "comics"}
    asked = client.send("3만원 이하로", context_id=done.context_id)
    assert asked.state == "input_required" and asked.data["needs"] == ["candidates"]
    assert asked.context_id == done.context_id and asked.task_id
    failed = client.send("다시", context_id=done.context_id, task_id=asked.task_id)
    assert failed.state == "failed" and failed.data == {"error": "llm_unavailable"}


def test_agent_wrong_key_is_down(agent):
    url, _ = agent
    with pytest.raises(sc.SpikeDown, match="401"):
        sc.AgentClient(url, "spk_comics_" + "0" * 32, timeout=10).send("추천")


# ---------- nothing there, garbage answers ----------
def test_nothing_listening_is_down():
    url = f"http://127.0.0.1:{free_port()}"
    with pytest.raises(sc.SpikeDown):
        sc.McpClient(url + "/mcp", "k", timeout=2).call("list_domains", {})
    with pytest.raises(sc.SpikeDown):
        sc.AgentClient(url, "k", timeout=2).send("추천")


BODIES = {"html": b"<html>proxy error</html>", "list": b"[1, 2]", "no_result": b'{"jsonrpc": "2.0"}',
          "no_structured": b'{"result": {"isError": false}}', "no_task": b'{"result": {"task": {"status": {}}}}'}


@pytest.mark.parametrize("body", BODIES)
def test_garbage_answers_are_down(body):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("mcp-session-id", "s1")
            self.end_headers()
            self.wfile.write(BODIES[body])

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(sc.SpikeDown):
            sc.McpClient(url + "/mcp", "k", timeout=5).call("recommend", {})
        with pytest.raises(sc.SpikeDown):
            sc.AgentClient(url, "k", timeout=5).send("추천")
    finally:
        server.shutdown()


def test_whole_floats_become_ints():
    assert sc.ints({"n": 2.0, "x": [1.0, 1.5], "s": "a", "d": {"k": 3.0}}) == {"n": 2, "x": [1, 1.5], "s": "a",
                                                                                "d": {"k": 3}}
    assert json.loads(json.dumps(sc.ints([1.0]))) == [1]


def test_the_client_needs_only_the_standard_library():
    code = ("import sys; sys.path.insert(0, 'clients'); import spike_client; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('numpy', 'mcp', 'a2a', 'httpx', 'anthropic')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
