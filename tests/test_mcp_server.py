"""serving/config.py and mcp_server.py (design chapter 6) on the tiny bundle of fake_bundle.py, through an MCP
client: in-process for most tests, over a real stdio subprocess for one."""

import json
import logging
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters

import mcp_server
from fake_bundle import write_bundle
from serving.config import ROOT, ConfigError, DomainEntry, load_domains, read_config

SPEC = {"version": "7", "list_length": 3, "rules": [
    {"name": "X 앞으로", "relation": "by_brand", "compare_to": "fixed", "values": ["X"], "action": "front"}]}


def write_config(folder: Path, domains) -> Path:
    path = folder / "serve.json"
    path.write_text(json.dumps({"domains": domains}, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> Path:
    """A folder with a bundle b/ and a spec s.json."""
    folder = tmp_path_factory.mktemp("serve")
    write_bundle(folder / "b")
    (folder / "s.json").write_text(json.dumps(SPEC, ensure_ascii=False), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def domains(files) -> dict:
    loaded, failures = load_domains(read_config(
        write_config(files, {"toy": {"bundle": "b"}, "toy_spec": {"bundle": "b", "spec": "s.json"}}), root=files))
    assert not failures
    return loaded


def run(server, fn):
    """fn(client) with an in-process MCP client connected to `server`."""
    async def go():
        async with Client(server) as client:
            return await fn(client)
    return anyio.run(go)


def call(domains, tool, args):
    return run(mcp_server.build_server(domains), lambda c: c.call_tool(tool, args))


# ---------------------------------------------------------------- configs/serve.json

def test_read_config(files):
    entries = read_config(write_config(files, {"toy": {"bundle": "b"}, "toy_spec": {"bundle": "b", "spec": "s.json"}}),
                          root=files)
    assert entries == [DomainEntry("toy", files / "b", None), DomainEntry("toy_spec", files / "b", files / "s.json")]


def test_the_repository_config():
    """Paths start at the repository root, where mcp_server.py is."""
    assert ROOT == Path(mcp_server.__file__).resolve().parent
    [entry] = read_config()
    assert entry.name == "interior_dining" and entry.spec is None
    assert entry.bundle == ROOT / "../mySPiKE/data/interior_dining_v4b/train/20261206-074617_spike/export"


BAD = [
    ("{", "설정 파일이 올바른 JSON이 아닙니다"),
    ([], '설정은 {"domains": {...}} 꼴의 객체여야 합니다'),
    ({"domains": {"toy": {"bundle": "b"}}, "port": 1}, '설정은 {"domains": {...}} 꼴'),
    ({"domains": {}}, "domains: 도메인이 하나 이상 있는 객체여야 합니다"),
    ({"domains": {"Toy": {"bundle": "b"}}}, "'Toy': 도메인 이름은 영어 소문자로 시작하고"),
    ({"domains": {"toy": "b"}}, "toy: 객체여야 합니다"),
    ({"domains": {"toy": {"bundle": "b", "rules": []}}}, "toy.rules: 모르는 키입니다 (bundle, spec 중 하나)"),
    ({"domains": {"toy": {}}}, "toy.bundle: 서빙 묶음 폴더의 경로(문자열)가 있어야 합니다"),
    ({"domains": {"toy": {"bundle": "b", "spec": ""}}}, "toy.spec: 명세 파일의 경로(문자열)여야 합니다"),
]


@pytest.mark.parametrize("data, message", BAD)
def test_a_bad_config(tmp_path, data, message):
    path = tmp_path / "serve.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        read_config(path, root=tmp_path)
    assert message in str(e.value)


def test_no_config_file(tmp_path):
    with pytest.raises(ConfigError, match="설정 파일을 읽을 수 없습니다"):
        read_config(tmp_path / "none.json")


def test_a_domain_that_fails_is_left_out(files):
    bad_spec = files / "bad.json"
    bad_spec.write_text(json.dumps({**SPEC, "list_length": 0}), encoding="utf-8")
    loaded, failures = load_domains(read_config(write_config(files, {
        "good": {"bundle": "b"}, "no_bundle": {"bundle": "missing"}, "bad_spec": {"bundle": "b", "spec": "bad.json"}}),
        root=files))
    assert list(loaded) == ["good"]
    assert [f.name for f in failures] == ["no_bundle", "bad_spec"]
    assert failures[0].reason.startswith("묶음 오류: ")
    assert failures[1].reason == f"명세 오류 ({bad_spec}): list_length: 1 ~ 100의 정수여야 합니다 (0)"


# ---------------------------------------------------------------- the tools

def test_the_tools(domains):
    async def look(c):
        return (await c.list_tools()).tools, (await c.list_resources()).resources, (await c.list_prompts()).prompts
    tools, resources, prompts = run(mcp_server.build_server(domains), look)
    assert sorted(t.name for t in tools) == ["list_domains", "recommend"] and resources == [] and prompts == []
    rec = next(t for t in tools if t.name == "recommend")
    assert rec.input_schema["required"] == ["domain", "user_id"]
    assert rec.input_schema["properties"]["n"]["anyOf"][0] == {"maximum": 100, "minimum": 1, "type": "integer"}
    assert list(rec.output_schema["properties"]) == ["domain", "dataset", "model_version", "spec_version", "user_id",
                                                     "items"]
    assert "확률이나 평점이 아니다" in rec.description
    assert all(t.annotations.read_only_hint and t.output_schema for t in tools)
    assert all("\n " not in t.description and t.description == t.description.strip() for t in tools)   # no indentation


def test_recommend(domains):
    r = call(domains, "recommend", {"domain": "toy", "user_id": "U0", "n": 5})
    assert not r.is_error
    harness = domains["toy"].recommend("U0", 5)              # basis, viewing_item, warnings: in the tool at 8-7-5
    assert r.structured_content == {"domain": "toy", **{k: harness[k] for k in mcp_server.Recommendation.model_fields
                                                        if k != "domain"}}
    assert json.loads(r.content[0].text) == r.structured_content           # the same, as text
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I1", "0I2", "0I4", "0I5", "0I3"]
    assert r.structured_content["spec_version"] == "none"


def test_recommend_with_a_spec(domains):
    r = call(domains, "recommend", {"domain": "toy_spec", "user_id": "U0"})          # n: the spec's list_length 3
    items = r.structured_content["items"]
    assert [it["item_id"] for it in items] == ["0I4", "0I1", "0I2"] and items[0]["applied"] == ["X 앞으로"]
    assert r.structured_content["spec_version"].startswith("7 (sha256 ")


def test_n_given_as_text(domains):
    """Some clients send numbers as strings."""
    assert len(call(domains, "recommend", {"domain": "toy", "user_id": "U0", "n": "2"}).structured_content["items"]) == 2


@pytest.mark.parametrize("args, message", [
    ({"domain": "room", "user_id": "U0"}, "모르는 도메인입니다: 'room'. 올라와 있는 도메인: toy, toy_spec"),
    ({"domain": "toy", "user_id": "U9"}, "학습 데이터에 없는 사용자입니다: U9"),
    ({"domain": "toy", "user_id": "U0", "n": 0}, "greater than or equal to 1"),
    ({"domain": "toy", "user_id": "U0", "n": 101}, "less than or equal to 100"),
    ({"domain": "toy"}, "user_id"),
])
def test_recommend_errors(domains, args, message):
    r = call(domains, "recommend", args)
    assert r.is_error and r.structured_content is None
    assert message in r.content[0].text, r.content[0].text


def test_list_domains(domains):
    r = call(domains, "list_domains", {})
    toy = {"domain": "toy", "dataset": "toy_v1", "model_version": "20261206-000000_spike", "spec_version": "none",
           "users": 4, "items": 6, "list_length": 10}
    assert r.structured_content == {"domains": [toy, {**toy, "domain": "toy_spec", "list_length": 3,
                                                      "spec_version": domains["toy_spec"].spec.label}]}


# ---------------------------------------------------------------- starting

def test_start(files, caplog):
    caplog.set_level(logging.INFO)
    assert mcp_server.start(["--config", str(files / "none.json")]) == 2
    only_bad = write_config(files, {"no_bundle": {"bundle": str(files / "missing")}})
    assert mcp_server.start(["--config", str(only_bad)]) == 3
    assert "도메인 no_bundle를 올리지 못했습니다: 묶음 오류" in caplog.text and "올린 도메인이 없어" in caplog.text
    good = write_config(files, {"toy": {"bundle": str(files / "b")}, "no_bundle": {"bundle": str(files / "missing")}})
    assert isinstance(mcp_server.start(["--config", str(good)]), mcp_server.MCPServer)


def test_over_stdio(files):
    """The real thing: the server as a subprocess, MCP messages on its stdin/stdout (nothing else may be printed)."""
    config = write_config(files, {"toy": {"bundle": str(files / "b")}})
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py"), "--config", str(config)])

    async def go():
        async with Client(params) as c:
            return await c.call_tool("recommend", {"domain": "toy", "user_id": "U3", "n": 2})
    r = anyio.run(go)
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I0", "0I2"]
