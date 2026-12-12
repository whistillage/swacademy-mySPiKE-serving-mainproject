"""serving/config.py and mcp_server.py (MCP server design) on the tiny bundle of fake_bundle.py, through an MCP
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
from fake_bundle import MODEL_VERSION, write_bundle
from serving.config import ROOT, ConfigError, DomainEntry, load_domains, read_config
from test_attributes import ATTRIBUTES

SPEC = {"version": "7", "list_length": 3, "rules": [
    {"name": "X 앞으로", "relation": "by_brand", "compare_to": "fixed", "values": ["X"], "action": "front"}]}
# the full domain: an attribute file, a row order file, rows and two inputs
FULL_SPEC = {"version": "f", "list_length": 3, "rows": {"relation": "in_category", "size": 2}, "rules": [
    {"name": "요청 카테고리만", "relation": "in_category", "compare_to": "request", "action": "keep", "input": "category"},
    {"name": "요청 색 앞으로", "relation": "has_color", "compare_to": "request", "action": "front", "input": "tone",
     "map": {"warm": ["Cherry", "Walnut"], "plain": []}}]}
ROW_ORDER = "base,target,order\ncategory:A,category:B,1\ncategory:A,category:A,2\n"
FULL = {"bundle": "b", "spec": "full.json", "attributes": "a.csv", "row_order": "rows.csv", "photo_spread": 2}
PHOTO = {"query_vector": [0, 3], "vector_model": MODEL_VERSION}


def write_config(folder: Path, domains) -> Path:
    path = folder / "serve.json"
    path.write_text(json.dumps({"domains": domains}, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> Path:
    """A folder with a bundle b/, the specs s.json and full.json, an attribute file a.csv and a row order file."""
    folder = tmp_path_factory.mktemp("serve")
    write_bundle(folder / "b")
    (folder / "s.json").write_text(json.dumps(SPEC, ensure_ascii=False), encoding="utf-8")
    (folder / "full.json").write_text(json.dumps(FULL_SPEC, ensure_ascii=False), encoding="utf-8")
    (folder / "a.csv").write_text(ATTRIBUTES, encoding="utf-8", newline="\n")
    (folder / "rows.csv").write_text(ROW_ORDER, encoding="utf-8", newline="\n")
    return folder


@pytest.fixture(scope="module")
def domains(files) -> dict:
    loaded, failures = load_domains(read_config(write_config(files, {
        "toy": {"bundle": "b"}, "toy_spec": {"bundle": "b", "spec": "s.json"}, "full": FULL}), root=files))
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
    entries = read_config(write_config(files, {"toy": {"bundle": "b"}, "toy_spec": {"bundle": "b", "spec": "s.json"},
                                               "full": FULL}), root=files)
    assert entries == [DomainEntry("toy", files / "b", None), DomainEntry("toy_spec", files / "b", files / "s.json"),
                       DomainEntry("full", files / "b", files / "full.json", files / "a.csv", files / "rows.csv", 2.0)]
    assert entries[0].attributes is None and entries[0].row_order is None and entries[0].photo_spread is None
    assert isinstance(entries[2].photo_spread, float)


def test_the_config_keys_reach_the_harness(domains, files):
    full = domains["full"]
    assert full.attribute_file.path == files / "a.csv" and full.row_order.path == files / "rows.csv"
    assert full.spreads["photo"] == 2.0 and full.photo_spread_given and full.spec.rows.relation == "in_category"


def test_the_repository_config():
    """Paths start at the repository root, where mcp_server.py is; the five domains, each with its spec and
    attribute file (in this repository), the interior ones with their row order file."""
    assert ROOT == Path(mcp_server.__file__).resolve().parent
    entries = {e.name: e for e in read_config()}
    assert sorted(entries) == ["comics", "interior_dining", "interior_room", "supplement", "wine"]
    for name, e in entries.items():
        assert e.spec == ROOT / "specs" / f"{name}.json" and e.spec.is_file()
        assert e.attributes == ROOT / "attributes" / f"{name}.csv" and e.attributes.is_file()
        assert (e.row_order is not None) == name.startswith("interior")
    assert entries["interior_dining"].bundle == ROOT / "../mySPiKE/data/interior_dining_v3/train/20261202-161604_spike/export"
    assert entries["interior_room"].photo_spread == 0.736
    assert all(e.photo_spread is None for name, e in entries.items() if name != "interior_room")


def test_the_repository_specs_load():
    """Every domain of configs/serve.json loads (bundle, attribute file, row order file, spec), where the bundles
    are (they are not in this repository)."""
    entries = read_config()
    if not all(e.bundle.is_dir() for e in entries):
        pytest.skip("the serving bundles are not on this machine")
    loaded, failures = load_domains(entries)
    assert failures == [] and sorted(loaded) == sorted(e.name for e in entries)


BAD = [
    ("{", "설정 파일이 올바른 JSON이 아닙니다"),
    ([], '설정은 {"domains": {...}} 꼴의 객체여야 합니다'),
    ({"domains": {"toy": {"bundle": "b"}}, "port": 1}, '설정은 {"domains": {...}} 꼴'),
    ({"domains": {}}, "domains: 도메인이 하나 이상 있는 객체여야 합니다"),
    ({"domains": {"Toy": {"bundle": "b"}}}, "'Toy': 도메인 이름은 영어 소문자로 시작하고"),
    ({"domains": {"toy": "b"}}, "toy: 객체여야 합니다"),
    ({"domains": {"toy": {"bundle": "b", "rules": []}}},
     "toy.rules: 모르는 키입니다 (bundle, spec, attributes, row_order, photo_spread 중 하나)"),
    ({"domains": {"toy": {}}}, "toy.bundle: 서빙 묶음 폴더의 경로(문자열)가 있어야 합니다"),
    ({"domains": {"toy": {"bundle": "b", "spec": ""}}}, "toy.spec: 명세 파일의 경로(문자열)여야 합니다. 없으면 키를 빼 주세요"),
    ({"domains": {"toy": {"bundle": "b", "attributes": 3}}}, "toy.attributes: 규칙 전용 속성 파일의 경로(문자열)여야"),
    ({"domains": {"toy": {"bundle": "b", "row_order": None}}}, "toy.row_order: 줄 순서 파일의 경로(문자열)여야"),
    ({"domains": {"toy": {"bundle": "b", "photo_spread": 0}}}, "toy.photo_spread: 0보다 큰 수여야 합니다 (0)"),
    ({"domains": {"toy": {"bundle": "b", "photo_spread": "1"}}}, "toy.photo_spread: 0보다 큰 수여야 합니다 ('1')"),
    ({"domains": {"toy": {"bundle": "b", "photo_spread": True}}}, "toy.photo_spread: 0보다 큰 수여야 합니다 (True)"),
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


def test_a_bad_attribute_or_row_order_file_leaves_the_domain_out(files):
    (files / "bad.csv").write_text("head,tail\n", encoding="utf-8")
    loaded, failures = load_domains(read_config(write_config(files, {
        "good": {"bundle": "b"}, "bad_attributes": {"bundle": "b", "attributes": "bad.csv"},
        "no_row_order": {"bundle": "b", "row_order": "missing.csv"}}), root=files))
    assert list(loaded) == ["good"] and [f.name for f in failures] == ["bad_attributes", "no_row_order"]
    assert all(f.reason.startswith("속성 파일 오류: ") for f in failures)
    assert "줄 순서 파일을 읽을 수 없습니다" in failures[1].reason and "missing.csv" in failures[1].reason


# ---------------------------------------------------------------- the tools

def test_the_tools(domains):
    async def look(c):
        return (await c.list_tools()).tools, (await c.list_resources()).resources, (await c.list_prompts()).prompts
    tools, resources, prompts = run(mcp_server.build_server(domains), look)
    tools = {t.name: t for t in tools}
    assert sorted(tools) == ["list_domains", "recommend", "score_items"] and resources == [] and prompts == []
    rec, score = tools["recommend"], tools["score_items"]
    basis = ["user_id", "user_items", "user_item_weights", "query_vector", "vector_model", "viewing_item"]
    assert rec.input_schema["required"] == ["domain"]
    assert list(rec.input_schema["properties"]) == ["domain", *basis, "inputs", "n", "layout"]
    assert rec.input_schema["properties"]["n"]["anyOf"][0] == {"maximum": 100, "minimum": 1, "type": "integer"}
    assert rec.input_schema["properties"]["layout"]["enum"] == ["list", "rows"]
    assert list(rec.output_schema["properties"]) == ["domain", "dataset", "model_version", "spec_version",
                                                     "attributes_version", "user_id", "basis", "viewing_item", "items",
                                                     "rows", "warnings"]
    assert "확률이나 평점이 아니다" in rec.description
    assert score.input_schema["required"] == ["domain", "candidates"]
    assert list(score.input_schema["properties"]) == ["domain", "candidates", *basis]
    assert list(score.output_schema["properties"]) == ["domain", "dataset", "model_version", "basis", "items",
                                                       "warnings"]
    assert all(t.annotations.read_only_hint and t.output_schema for t in tools.values())
    assert all("\n " not in t.description and t.description == t.description.strip() for t in tools.values())


def harness_answer(domains, domain, *args, **kwargs) -> dict:
    """What the tool should give: the harness's answer, the domain added, no attribute file as "none"."""
    out = {"domain": domain, **domains[domain].recommend(*args, **kwargs)}
    out["attributes_version"] = out["attributes_version"] or "none"
    return out


def test_recommend(domains):
    r = call(domains, "recommend", {"domain": "toy", "user_id": "U0", "n": 5})
    assert not r.is_error
    assert r.structured_content == harness_answer(domains, "toy", "U0", 5)
    assert json.loads(r.content[0].text) == r.structured_content           # the same, as text
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I1", "0I2", "0I4", "0I5", "0I3"]
    assert "rows" not in r.structured_content                              # a list has no rows
    assert r.structured_content["spec_version"] == r.structured_content["attributes_version"] == "none"
    assert (r.structured_content["basis"], r.structured_content["viewing_item"]) == ("user_id", None)
    assert r.structured_content["warnings"] == []


def test_recommend_from_user_items_and_a_viewing_item(domains):
    r = call(domains, "recommend", {"domain": "toy", "user_items": ["0I0", "9X9"], "user_item_weights": [2, 1],
                                    "n": 3})
    assert r.structured_content == harness_answer(domains, "toy", None, 3, user_items=["0I0", "9X9"],
                                                  user_item_weights=[2, 1])
    assert r.structured_content["basis"] == "user_items" and r.structured_content["user_id"] is None
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I1", "0I2", "0I4"]
    assert "9X9" in r.structured_content["warnings"][0]
    r = call(domains, "recommend", {"domain": "toy", "viewing_item": "0I3", "n": 2})
    assert (r.structured_content["basis"], r.structured_content["viewing_item"]) == ("viewing_item", "0I3")
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I4", "0I1"]


def test_recommend_with_inputs(domains):
    r = call(domains, "recommend", {"domain": "full", "user_id": "U0", "inputs": {"tone": ["warm"], "room": "A"}})
    assert r.structured_content == harness_answer(domains, "full", "U0", inputs={"tone": ["warm"], "room": "A"})
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I1", "0I3", "0I2"]
    assert r.structured_content["items"][0]["applied"] == ["요청 색 앞으로"]
    assert r.structured_content["attributes_version"] == domains["full"].attributes_version
    assert r.structured_content["warnings"] == ["이 도메인의 명세가 쓰지 않는 입력이라 무시했습니다: room"]


def test_recommend_in_rows(domains):
    """Rows in place of items; the row order file puts B first after an A item (test_rows.py)."""
    args = {"domain": "full", "user_id": "U1", "viewing_item": "0I0", "layout": "rows"}
    r = call(domains, "recommend", args)
    assert r.structured_content == harness_answer(domains, "full", "U1", viewing_item="0I0", layout="rows")
    assert "items" not in r.structured_content and json.loads(r.content[0].text) == r.structured_content
    assert [(row["value_id"], row["value"], [it["item_id"] for it in row["items"]])
            for row in r.structured_content["rows"]] == [("category:B", "B", ["0I2", "0I5"]),
                                                         ("category:A", "A", ["0I1", "0I5"])]
    r = call(domains, "recommend", {**args, "n": 1})                           # n per row
    assert [len(row["items"]) for row in r.structured_content["rows"]] == [1, 1]


def test_score_items(domains):
    r = call(domains, "score_items", {"domain": "toy", "user_id": "U0", "candidates": ["0I3", "9X9", "0I0"]})
    assert not r.is_error and json.loads(r.content[0].text) == r.structured_content
    assert r.structured_content == {
        "domain": "toy", "dataset": "toy_v1", "model_version": MODEL_VERSION, "basis": "user_id",
        "items": [{"item_id": "0I3", "score": 0.0, "score01": 0.0}, {"item_id": "9X9", "score": None, "score01": None},
                  {"item_id": "0I0", "score": 3.0, "score01": 1.0}],
        "warnings": ["묶음에 없는 후보라 점수가 없습니다 (1개): 9X9"]}
    r = call(domains, "score_items", {"domain": "full", "candidates": ["0I3", "0I0"], **PHOTO})   # no rules, no bought
    assert r.structured_content["basis"] == "query_vector"
    assert [it["score"] for it in r.structured_content["items"]] == [9.0, 0.0]


def test_recommend_with_a_spec(domains):
    r = call(domains, "recommend", {"domain": "toy_spec", "user_id": "U0"})          # n: the spec's list_length 3
    items = r.structured_content["items"]
    assert [it["item_id"] for it in items] == ["0I4", "0I1", "0I2"] and items[0]["applied"] == ["X 앞으로"]
    assert r.structured_content["spec_version"].startswith("7 (sha256 ")


def test_n_given_as_text(domains):
    """Some clients send numbers as strings."""
    assert len(call(domains, "recommend", {"domain": "toy", "user_id": "U0", "n": "2"}).structured_content["items"]) == 2


@pytest.mark.parametrize("tool, args, message", [
    ("recommend", {"domain": "room", "user_id": "U0"}, "모르는 도메인입니다: 'room'. 올라와 있는 도메인: toy, toy_spec, full"),
    ("recommend", {"domain": "toy", "user_id": "U9"}, "학습 데이터에 없는 사용자입니다: U9"),
    ("recommend", {"domain": "toy", "user_id": "U0", "n": 0}, "greater than or equal to 1"),
    ("recommend", {"domain": "toy", "user_id": "U0", "n": 101}, "less than or equal to 100"),
    ("recommend", {"domain": "toy"}, "기준이 없습니다: user_id, user_items, query_vector, viewing_item 중 하나는"),
    ("recommend", {"domain": "toy", "user_id": "U0", **PHOTO}, "user_id와 query_vector는 함께 줄 수 없습니다"),
    ("recommend", {"domain": "toy", "user_id": "U0", "layout": "rows"}, "이 도메인의 명세에는 줄 모드(rows)가 없습니다"),
    ("recommend", {"domain": "full", "user_id": "U0", "layout": "grid"}, "'list' or 'rows'"),
    ("recommend", {"domain": "full", "user_id": "U0", "inputs": {"tone": 3}}, "inputs"),
    ("score_items", {"domain": "room", "user_id": "U0", "candidates": ["0I0"]}, "모르는 도메인입니다: 'room'"),
    ("score_items", {"domain": "toy", "user_id": "U0", "candidates": []}, "candidates는 1 ~ 1,000개여야 합니다 (0개)"),
    ("score_items", {"domain": "toy", "user_id": "U0", "candidates": ["0I0"] * 1001},
     "candidates는 1 ~ 1,000개여야 합니다 (1,001개)"),
    ("score_items", {"domain": "toy", "user_id": "U0"}, "candidates"),
    ("score_items", {"domain": "toy", "candidates": ["0I0"]}, "기준이 없습니다"),
])
def test_tool_errors(domains, tool, args, message):
    r = call(domains, tool, args)
    assert r.is_error and r.structured_content is None
    assert message in r.content[0].text, r.content[0].text


def test_list_domains(domains):
    r = call(domains, "list_domains", {})
    toy = {"domain": "toy", "dataset": "toy_v1", "model_version": MODEL_VERSION, "spec_version": "none",
           "attributes_version": "none", "users": 4, "items": 6, "list_length": 10, "rows": None, "inputs": [],
           "dim": 2}
    full = {**toy, "domain": "full", "spec_version": domains["full"].spec.label, "list_length": 3,
            "attributes_version": domains["full"].attributes_version,
            "rows": {"relation": "in_category", "size": 2, "max_rows": None},
            "inputs": [{"name": "category", "rules": ["요청 카테고리만"], "values": ["A", "B"], "value_count": 2},
                       {"name": "tone", "rules": ["요청 색 앞으로"], "values": ["plain", "warm"], "value_count": 2}]}
    assert r.structured_content == {"domains": [toy, {**toy, "domain": "toy_spec", "list_length": 3,
                                                      "spec_version": domains["toy_spec"].spec.label}, full]}
    assert len(full["attributes_version"]) == 12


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
