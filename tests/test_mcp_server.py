"""serving/config.py and mcp_server.py (MCP server design) on the tiny bundle of fake_bundle.py, through an MCP
client: in-process for most tests, over a real stdio subprocess for one. HTTP with the site keys (5.3, 5.4): the app
in-process through httpx2's ASGI transport, and a real HTTP subprocess for one test."""

import json
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import anyio
import httpx2
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

import mcp_server
from fake_bundle import MODEL_VERSION, write_bundle
from serving.config import ROOT, ConfigError, DomainEntry, load_domains, read_config
from serving.keys import Keys, SiteKey, new_key, write_keys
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


def test_data_paths_start_at_the_data_root(tmp_path, monkeypatch):
    """10-4: bundle and extra_items start at the data root ($SPIKE_DATA_ROOT, else data_root, else the repository);
    the files in the repository (spec, attributes, row_order, reasons) start at the repository."""
    monkeypatch.delenv("SPIKE_DATA_ROOT", raising=False)
    path = tmp_path / "serve.json"

    def entry(config):
        path.write_text(json.dumps(config), encoding="utf-8")
        [e] = read_config(path, root=tmp_path)
        return e

    toy = {"toy": {"bundle": "b", "spec": "s.json", "reasons": "r.json", "extra_items": "x"}}
    e = entry({"data_root": "../data", "domains": toy})
    assert (e.bundle, e.extra_items) == (tmp_path / "../data/b", tmp_path / "../data/x")
    assert (e.spec, e.reasons) == (tmp_path / "s.json", tmp_path / "r.json")
    assert entry({"domains": toy}).bundle == tmp_path / "b"                    # no data_root: the repository
    monkeypatch.setenv("SPIKE_DATA_ROOT", "/data")
    e = entry({"data_root": "../data", "domains": toy})
    assert (e.bundle, e.extra_items, e.spec) == (Path("/data/b"), Path("/data/x"), tmp_path / "s.json")


def test_the_repository_config(monkeypatch):
    """Repository files start at the repository root, where mcp_server.py is, and the bundles at ../mySPiKE/data;
    the five domains, each with its spec and attribute file (in this repository), the interior ones with their row
    order file."""
    monkeypatch.delenv("SPIKE_DATA_ROOT", raising=False)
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
    run = ROOT / "../mySPiKE/data/interior_room_v4b_mu3/train/20261209-170656_spike-ar007"
    assert entries["interior_room"].extra_items == run / "extra_photo_text"           # 9-9: the photo-text items
    assert all(e.extra_items is None for name, e in entries.items() if name != "interior_room")
    assert all(e.reasons == ROOT / "reasons" / f"{name}.json" and e.reasons.is_file()       # B-4: the score reasons
               for name, e in entries.items())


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
    ({"data_root": "d"}, '설정은 {"domains": {...}} 꼴'),
    ({"data_root": 3, "domains": {"toy": {"bundle": "b"}}}, "data_root: 묶음이 있는 폴더의 경로(문자열)여야"),
    ({"data_root": " ", "domains": {"toy": {"bundle": "b"}}}, "data_root: 묶음이 있는 폴더의 경로(문자열)여야"),
    ({"domains": {}}, "domains: 도메인이 하나 이상 있는 객체여야 합니다"),
    ({"domains": {"Toy": {"bundle": "b"}}}, "'Toy': 도메인 이름은 영어 소문자로 시작하고"),
    ({"domains": {"toy": "b"}}, "toy: 객체여야 합니다"),
    ({"domains": {"toy": {"bundle": "b", "rules": []}}},
     "toy.rules: 모르는 키입니다 (bundle, spec, attributes, row_order, photo_spread, extra_items, reasons 중 하나)"),
    ({"domains": {"toy": {"bundle": "b", "extra_items": 1}}}, "toy.extra_items: 추가 상품 폴더의 경로(문자열)여야"),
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
    assert sorted(tools) == ["list_domains", "recommend", "score_items", "similar_users"]
    assert resources == [] and prompts == []
    rec, score = tools["recommend"], tools["score_items"]
    basis = ["user_id", "user_items", "user_item_weights", "query_vector", "vector_model", "viewing_item"]
    assert rec.input_schema["required"] == ["domain"]
    assert list(rec.input_schema["properties"]) == ["domain", *basis, "inputs", "n", "layout", "purpose", "explain"]
    assert rec.input_schema["properties"]["explain"]["anyOf"][0] == {"enum": ["card", "detail"], "type": "string"}
    assert rec.input_schema["properties"]["purpose"]["enum"] == ["recommend", "similar", "raw"]
    assert rec.input_schema["properties"]["n"]["anyOf"][0] == {"maximum": 300, "minimum": 1, "type": "integer"}
    assert rec.input_schema["properties"]["layout"]["enum"] == ["list", "rows"]
    assert list(rec.output_schema["properties"]) == ["domain", "dataset", "model_version", "spec_version",
                                                     "attributes_version", "user_id", "basis", "viewing_item", "items",
                                                     "rows", "reason_summary", "warnings"]
    assert list(rec.output_schema["$defs"]["Item"]["properties"])[-4:] == ["reason", "reason_kind", "reason_rule",
                                                                           "detail"]
    assert "explain" not in rec.description and "explain" not in score.description   # the field says it, only
    assert "확률이나 평점이 아니다" in rec.description
    assert score.input_schema["required"] == ["domain", "candidates"]
    assert list(score.input_schema["properties"]) == ["domain", "candidates", *basis, "purpose", "explain"]
    assert score.input_schema["properties"]["purpose"]["enum"] == ["recommend", "similar"]
    users = tools["similar_users"]
    assert users.input_schema["required"] == ["domain", "user_id"]
    assert users.input_schema["properties"]["n"] == {"default": 30, "description": "사용자 수, 1 ~ 100",
                                                     "maximum": 100, "minimum": 1, "title": "N", "type": "integer"}
    assert list(users.output_schema["properties"]) == ["domain", "dataset", "model_version", "user_id", "users"]
    assert list(score.output_schema["properties"]) == ["domain", "dataset", "model_version", "basis", "items",
                                                       "reason_summary", "warnings"]
    assert list(score.output_schema["$defs"]["Score"]["properties"]) == ["item_id", "name", "score", "score01",
                                                                         "reason", "reason_kind", "reason_rule",
                                                                         "detail"]
    assert tools["list_domains"].input_schema["properties"] == {}            # the request (ctx) is not an input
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
        "items": [{"item_id": "0I3", "name": "Item 3", "score": 0.0, "score01": 0.0},
                  {"item_id": "9X9", "name": None, "score": None, "score01": None},
                  {"item_id": "0I0", "name": "Item 0, red", "score": 3.0, "score01": 1.0}],
        "warnings": ["묶음에 없는 후보라 점수가 없습니다 (1개): 9X9"]}
    r = call(domains, "score_items", {"domain": "full", "candidates": ["0I3", "0I0"], **PHOTO})   # no rules, no bought
    assert r.structured_content["basis"] == "query_vector"
    assert [it["score"] for it in r.structured_content["items"]] == [9.0, 0.0]


def test_the_interior_site_calls(files):
    """9-9 (test_extra.py has the details): extra items, score_items similar, recommend raw, similar_users."""
    from fake_bundle import write_extra
    if not (files / "x").exists():
        write_extra(files / "x")
    loaded, failures = load_domains(read_config(write_config(files, {
        "room": {"bundle": "b", "spec": "s.json", "extra_items": "x"}}), root=files))
    assert not failures
    r = call(loaded, "score_items", {"domain": "room", "candidates": ["0X0", "0I4"], "viewing_item": "0I0",
                                     "purpose": "similar"})
    assert r.structured_content["basis"] == "similar"
    assert [it["score"] for it in r.structured_content["items"]] == [0.707107, 0.447214]
    r = call(loaded, "recommend", {"domain": "room", "user_id": "U0", "purpose": "raw", "n": 150})
    assert [it["item_id"] for it in r.structured_content["items"]] == ["0I1", "0I2", "0X0", "0I4", "0I5", "0I3",
                                                                       "0X1"]
    assert r.structured_content["spec_version"] == "none"
    r = call(loaded, "similar_users", {"domain": "room", "user_id": "U0", "n": 2})
    assert r.structured_content == {"domain": "room", "dataset": "toy_v1", "model_version": MODEL_VERSION,
                                    "user_id": "U0", "users": [{"user_id": "U3", "cosine": 0.894427},
                                                               {"user_id": "U2", "cosine": 0.707107}]}
    assert call(loaded, "list_domains", {}).structured_content["domains"][0]["extra_items"] == 2
    bad = load_domains(read_config(write_config(files, {"room": {"bundle": "b", "extra_items": "none"}}),
                       root=files))[1]
    assert bad[0].reason.startswith("묶음 오류: 추가 상품 폴더가 아니거나 manifest.json이 없습니다")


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
    ("recommend", {"domain": "toy", "user_id": "U0", "n": 101}, "n은 1 ~ 100 사이의 정수여야 합니다: 101"),
    ("recommend", {"domain": "toy", "user_id": "U0", "n": 301, "purpose": "raw"}, "less than or equal to 300"),
    ("recommend", {"domain": "toy", "user_id": "U0", "purpose": "top"}, "'recommend', 'similar' or 'raw'"),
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
    ("score_items", {"domain": "toy", "candidates": ["0I0"], "user_id": "U0", "purpose": "similar"},
     "purpose similar에는 user_items나 viewing_item만 줍니다"),
    ("similar_users", {"domain": "toy", "user_id": "U9"}, "학습 데이터에 없는 사용자입니다: U9"),
    ("similar_users", {"domain": "toy", "user_id": "U0", "n": 101}, "less than or equal to 100"),
    ("similar_users", {"domain": "room", "user_id": "U0"}, "모르는 도메인입니다: 'room'"),
])
def test_tool_errors(domains, tool, args, message):
    r = call(domains, tool, args)
    assert r.is_error and r.structured_content is None
    assert message in r.content[0].text, r.content[0].text


def test_list_domains(domains):
    r = call(domains, "list_domains", {})
    toy = {"domain": "toy", "dataset": "toy_v1", "model_version": MODEL_VERSION, "spec_version": "none",
           "attributes_version": "none", "users": 4, "items": 6, "extra_items": 0, "list_length": 10, "rows": None,
           "inputs": [],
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


# ---------------------------------------------------------------- HTTP and the site keys (5.3, 5.4)

KEY_A, KEY_B = new_key("site_a"), new_key("site_b")
# site_a may use toy and full; site_b toy_spec and a domain that is not loaded
KEYS = Keys([SiteKey("site_a", KEY_A, ("toy", "full")), SiteKey("site_b", KEY_B, ("toy_spec", "gone"))])
LOCAL = "127.0.0.1:9301"


def http_app(domains, allow_hosts=()):
    """The HTTP app as mcp_server.main runs it, for the in-process tests."""
    server = mcp_server.build_server(domains, KEYS)
    app = server.streamable_http_app(json_response=True, transport_security=mcp_server.transport_security(allow_hosts))
    return app


def over_http(domains, key, fn):
    """fn(client) with an MCP client calling the HTTP app in-process with `key`."""
    app = http_app(domains)

    async def go():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url=f"http://{LOCAL}",
                headers={"Authorization": f"Bearer {key}"}) as http:
            async with Client(streamable_http_client(f"http://{LOCAL}/mcp", http_client=http)) as client:
                return await fn(client)
    return anyio.run(go)


INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}


def raw_post(domains, headers: dict, allow_hosts=()) -> httpx2.Response:
    """One plain HTTP POST of an MCP request (initialize, which opens a session) to the in-process app."""
    app = http_app(domains, allow_hosts)

    async def go():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url=f"http://{LOCAL}") as http:
            return await http.post("/mcp", json=INITIALIZE,
                                   headers={"Accept": "application/json, text/event-stream", **headers})
    return anyio.run(go)


@pytest.mark.parametrize("headers", [
    {},                                                                    # no key
    {"Authorization": f"Bearer {new_key('site_a')}"},                    # a key of the right form, not in the file
    {"Authorization": "Bearer spk_site_a_short"},
    {"Authorization": KEY_A},                                             # without "Bearer "
    {"Authorization": f"Basic {KEY_A}"},
])
def test_http_needs_a_key(domains, headers):
    r = raw_post(domains, headers)
    assert r.status_code == 401 and r.json()["error"] == "invalid_token"
    assert r.headers["www-authenticate"].startswith("Bearer ")


def test_http_with_a_key(domains):
    r = raw_post(domains, {"Authorization": f"Bearer {KEY_A}"})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["serverInfo"]["name"] == "mySPiKE-serving" and r.headers["mcp-session-id"]


def test_http_a_session_is_its_keys(domains):
    """A session opened with one key cannot be used with another (the SDK answers as if it did not exist)."""
    app = http_app(domains)
    accept = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
    call_toy = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "recommend", "arguments": {"domain": "toy", "user_id": "U0", "n": 1}}}

    async def go():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url=f"http://{LOCAL}") as http:
            opened = await http.post("/mcp", json=INITIALIZE, headers={**accept, "Authorization": f"Bearer {KEY_A}"})
            session = {**accept, "mcp-session-id": opened.headers["mcp-session-id"]}
            await http.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                            headers={**session, "Authorization": f"Bearer {KEY_A}"})
            mine = await http.post("/mcp", json=call_toy, headers={**session, "Authorization": f"Bearer {KEY_A}"})
            other = await http.post("/mcp", json=call_toy, headers={**session, "Authorization": f"Bearer {KEY_B}"})
            return mine, other
    mine, other = anyio.run(go)
    assert mine.status_code == 200 and not mine.json()["result"]["isError"]
    assert other.status_code == 404 and "Session not found" in other.text


def test_http_checks_the_host(domains):
    """Only the local names, and the names given with --allow-host, may be in the Host header (DNS rebinding)."""
    key = {"Authorization": f"Bearer {KEY_A}"}
    assert raw_post(domains, {**key, "Host": "evil.example:9301"}).status_code == 421
    assert raw_post(domains, {**key, "Host": "host.docker.internal:9301"}).status_code == 421
    assert raw_post(domains, {**key, "Host": "host.docker.internal:9301"},
                    ["host.docker.internal"]).status_code == 200
    assert raw_post(domains, {**key, "Host": "localhost:9301"}).status_code == 200
    assert raw_post(domains, {**key, "Origin": "http://evil.example"}).status_code == 403


def test_http_answers_as_in_process(domains):
    async def calls(c):
        return [await c.call_tool("recommend", {"domain": "toy", "user_id": "U0", "n": 5}),
                await c.call_tool("recommend", {"domain": "full", "user_id": "U1", "viewing_item": "0I0",
                                                "layout": "rows"}),
                await c.call_tool("score_items", {"domain": "toy", "user_id": "U0", "candidates": ["0I3", "9X9"]})]
    over = over_http(domains, KEY_A, calls)
    assert [r.structured_content for r in over] == [
        call(domains, "recommend", {"domain": "toy", "user_id": "U0", "n": 5}).structured_content,
        call(domains, "recommend", {"domain": "full", "user_id": "U1", "viewing_item": "0I0",
                                    "layout": "rows"}).structured_content,
        call(domains, "score_items", {"domain": "toy", "user_id": "U0", "candidates": ["0I3", "9X9"]}).structured_content]
    assert [it["name"] for it in over[2].structured_content["items"]] == ["Item 3", None]


@pytest.mark.parametrize("key, args, message", [
    (KEY_A, {"domain": "toy_spec", "user_id": "U0"}, "이 키로 쓸 수 없는 도메인입니다: 'toy_spec'. 이 키의 도메인: toy, full"),
    (KEY_A, {"domain": "room", "user_id": "U0"}, "이 키로 쓸 수 없는 도메인입니다: 'room'. 이 키의 도메인: toy, full"),
    (KEY_B, {"domain": "toy", "user_id": "U0"}, "이 키로 쓸 수 없는 도메인입니다: 'toy'. 이 키의 도메인: toy_spec, gone"),
    (KEY_B, {"domain": "gone", "user_id": "U0"}, "모르는 도메인입니다: 'gone'. 올라와 있는 도메인: toy_spec"),
])
def test_http_only_the_keys_domains(domains, key, args, message):
    """Another domain is refused before the loaded check, so a key learns nothing of the other sites' domains."""
    async def calls(c):
        return [await c.call_tool("recommend", args),
                await c.call_tool("score_items", {**args, "candidates": ["0I0"]})]
    for r in over_http(domains, key, calls):
        assert r.is_error and r.content[0].text.endswith(message), r.content[0].text


def test_http_list_domains(domains):
    async def names(c):
        return [d["domain"] for d in (await c.call_tool("list_domains", {})).structured_content["domains"]]
    assert over_http(domains, KEY_A, names) == ["toy", "full"]
    assert over_http(domains, KEY_B, names) == ["toy_spec"]


def test_keys_without_http_give_no_domain(domains):
    """A server built with keys but called with no HTTP request (no key) may use nothing."""
    server = mcp_server.build_server(domains, KEYS)
    r = run(server, lambda c: c.call_tool("recommend", {"domain": "toy", "user_id": "U0"}))
    assert r.is_error and "이 키로 쓸 수 없는 도메인입니다: 'toy'. 이 키의 도메인: 없음" in r.content[0].text
    r = run(server, lambda c: c.call_tool("list_domains", {}))
    assert r.structured_content == {"domains": []}


def test_start_http(files, caplog, tmp_path):
    caplog.set_level(logging.INFO)
    good = write_config(files, {"toy": {"bundle": str(files / "b")}})
    http = ["--config", str(good), "--transport", "http"]
    assert mcp_server.start([*http, "--keys", str(tmp_path / "none.json")]) == 4
    assert "키 파일을 읽을 수 없습니다" in caplog.text
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"keys": {"site_a": {"key": KEY_B, "domains": ["toy"]}}}), encoding="utf-8")
    assert mcp_server.start([*http, "--keys", str(bad)]) == 4
    assert "site_a.key: 다른 사이트의 키입니다 (spk_site_b_…)" in caplog.text and KEY_B not in caplog.text
    assert mcp_server.start(["--config", str(files / "none.json"), "--transport", "http",
                             "--keys", str(bad)]) == 2                       # the settings file is read first
    keys = tmp_path / "keys.json"
    write_keys(keys, {"keys": {"site_a": {"key": KEY_A, "domains": ["toy", "gone"]}}})
    caplog.clear()
    assert isinstance(mcp_server.start([*http, "--keys", str(keys)]), mcp_server.MCPServer)
    assert "키 site_a (spk_site_a_…): toy, gone" in caplog.text
    assert "키 site_a의 도메인 중 올라오지 않은 것: gone" in caplog.text and KEY_A not in caplog.text
    assert isinstance(mcp_server.start(["--config", str(good), "--keys", str(bad)]), mcp_server.MCPServer)  # stdio


@pytest.mark.parametrize("name", ["host.docker.internal:9301", "http://x", "", " x", "a b", "*"])
def test_allow_host_is_a_name(name, capsys):
    with pytest.raises(SystemExit):
        mcp_server.parse_args(["--allow-host", name])
    assert "포트나 http:// 없이 이름만 적어 주세요" in capsys.readouterr().err


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_over_http(files, tmp_path):
    """The real thing: the server as a subprocess on a free port, called with the SDK's HTTP client."""
    config = write_config(files, {"toy": {"bundle": str(files / "b")}})
    keys = tmp_path / "keys.json"
    write_keys(keys, {"keys": {"site_a": {"key": KEY_A, "domains": ["toy"]}}})
    assert (keys.stat().st_mode & 0o777) == 0o600 or os.name == "nt"
    port = free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / "mcp_server.py"), "--config", str(config), "--transport",
                             "http", "--port", str(port), "--keys", str(keys)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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

        async def go(key):
            async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {key}"}) as http:
                async with Client(streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=http)) as c:
                    return await c.call_tool("recommend", {"domain": "toy", "user_id": "U3", "n": 2})
        r = anyio.run(go, KEY_A)
        assert [it["item_id"] for it in r.structured_content["items"]] == ["0I0", "0I2"]
        assert httpx2.post(f"http://127.0.0.1:{port}/mcp", json=INITIALIZE,
                           headers={"Authorization": f"Bearer {KEY_B}"}).status_code == 401
    finally:
        proc.terminate()
        out = proc.communicate(timeout=30)[0]
    assert KEY_A not in out and KEY_B not in out                             # no key in any log line
    assert f"HTTP로 받습니다: http://127.0.0.1:{port}/mcp" in out


# ---------------------------------------------------------------- score reasons (stage B-4)

@pytest.fixture(scope="module")
def why(files) -> dict:
    """Domains on a bundle with explain/ and phrases/ (test_reasons.py) and the reasons template: "why" with no spec,
    "why_full" with the full spec (rows), "why_room" with the extra items."""
    from fake_bundle import write_extra
    from test_reasons import TEMPLATE, write_explain, write_phrases
    run = files / "r"
    if not run.exists():
        write_bundle(run / "export")
        write_explain(run)
        write_phrases(run)
        (run / "t.json").write_text(json.dumps(TEMPLATE, ensure_ascii=False), encoding="utf-8")
    if not (files / "x").exists():
        write_extra(files / "x")
    loaded, failures = load_domains(read_config(write_config(files, {
        "why": {"bundle": "r/export", "reasons": "r/t.json"},
        "why_full": {**FULL, "bundle": "r/export", "reasons": "r/t.json"},
        "why_room": {"bundle": "r/export", "extra_items": "x", "reasons": "r/t.json"},
        "toy": {"bundle": "b"}}), root=files))
    assert not failures and all(loaded[d].reasons is not None for d in ("why", "why_full", "why_room"))
    return loaded


def test_recommend_with_reasons(why):
    plain = call(why, "recommend", {"domain": "why", "user_id": "U0", "n": 3}).structured_content
    assert "reason_summary" not in plain and all(set(it) == {"rank", "item_id", "name", "score", "model_score",
                                                             "applied"} for it in plain["items"])
    r = call(why, "recommend", {"domain": "why", "user_id": "U0", "n": 3, "explain": "card"})
    assert not r.is_error and json.loads(r.content[0].text) == r.structured_content
    out = r.structured_content
    assert out["items"] == [{**it, **card} for it, card in zip(plain["items"], [
        {"reason": "구매하신 「Item 0」처럼 A계열 카테고리의 상품이에요. 상품 정보에 따르면 A계열 상품이에요",
         "reason_kind": "pair", "reason_rule": None},
        {"reason": "구매하신 「Item 0」처럼 흰색 색상의 상품이에요", "reason_kind": "pair", "reason_rule": None},
        {"reason": "구매하신 「Item 0」에 가까운 상품이에요", "reason_kind": "one", "reason_rule": None}])]
    assert out["reason_summary"] == "이번 추천은 주로 카테고리와 색상 취향을 따라 골랐어요" and out["warnings"] == []
    detail = call(why, "recommend", {"domain": "why", "user_id": "U0", "n": 1, "explain": "detail"}).structured_content
    assert detail["items"][0]["detail"]["shares"]["user_own"] == -2.0
    assert detail["items"][0]["detail"]["quote"]["en"] == "In A."


def test_reasons_in_rows(why):
    r = call(why, "recommend", {"domain": "why_full", "user_id": "U1", "viewing_item": "0I0", "layout": "rows",
                                "explain": "card"}).structured_content
    assert all(it["reason_kind"] in ("pair", "one", "two", "context") and it["reason"]
               for row in r["rows"] for it in row["items"])
    assert "reason_summary" in r and "items" not in r


def test_score_items_with_reasons(why):
    r = call(why, "score_items", {"domain": "why", "user_id": "U0", "candidates": ["0I4", "9X9", "0I1"],
                                  "explain": "card"}).structured_content
    assert [(it["item_id"], it["reason_kind"]) for it in r["items"]] == [("0I4", "one"), ("9X9", None), ("0I1", "pair")]
    assert r["items"][1] == {"item_id": "9X9", "name": None, "score": None, "score01": None, "reason": None,
                             "reason_kind": None, "reason_rule": None}
    assert r["reason_summary"] == "이번 추천은 주로 카테고리 취향을 따라 골랐어요"
    plain = call(why, "score_items", {"domain": "why", "user_id": "U0", "candidates": ["0I4"]}).structured_content
    assert set(plain) == {"domain", "dataset", "model_version", "basis", "items", "warnings"}
    assert set(plain["items"][0]) == {"item_id", "name", "score", "score01"}


def test_the_extra_items_are_not_split(why):
    """An extra item scored, or in the given items: only the request's context, and the detail says why."""
    r = call(why, "score_items", {"domain": "why_room", "user_items": ["0I0"], "candidates": ["0X0", "0I1"],
                                  "explain": "detail"}).structured_content
    assert [it["reason_kind"] for it in r["items"]] == ["context", "pair"]
    assert r["items"][0]["detail"] == {"split": False, "note": "사진 글로 만든 상품이라 점수를 나눌 수 없습니다"}
    r = call(why, "score_items", {"domain": "why_room", "user_items": ["0X0", "0I0"], "candidates": ["0I1"],
                                  "explain": "detail"}).structured_content
    assert r["items"][0]["reason_kind"] == "context"
    assert r["items"][0]["detail"]["note"] == "묶음에 없는 상품이 기준이라 점수를 나눌 수 없습니다"


def test_a_domain_without_reasons(why):
    r = call(why, "recommend", {"domain": "toy", "user_id": "U0", "n": 2, "explain": "detail"}).structured_content
    assert all((it["reason"], it["reason_kind"], it["reason_rule"], it["detail"]) == (None,) * 4 for it in r["items"])
    assert r["reason_summary"] is None
    assert r["warnings"] == ["이 도메인은 추천 이유를 만들 자료가 없어 이유를 넣지 않았습니다"]


@pytest.mark.parametrize("tool, args, message", [
    ("recommend", {"user_id": "U0", "purpose": "raw", "explain": "card"}, "purpose recommend에서만"),
    ("score_items", {"viewing_item": "0I0", "candidates": ["0I1"], "purpose": "similar", "explain": "card"},
     "purpose recommend에서만"),
    ("recommend", {"user_id": "U0", "explain": "all"}, "explain"),
])
def test_explain_errors(why, tool, args, message):
    r = call(why, tool, {"domain": "why", **args})
    assert r.is_error and message in r.content[0].text


def test_reasons_that_do_not_load_leave_the_domain_in(files, caplog, tmp_path):
    """No explain/ or phrases/ next to the bundle, or a template with mistakes: the domain loads without reasons and
    the start log says why."""
    (tmp_path / "bad.json").write_text('{"kind": ""}', encoding="utf-8")
    loaded, failures = load_domains(read_config(write_config(files, {
        "toy": {"bundle": "b", "reasons": "r/t.json"}, "bad": {"bundle": "r/export", "reasons": str(tmp_path / "bad.json")}}),
        root=files))
    assert not failures and loaded["toy"].reasons is None and loaded["bad"].reasons is None
    assert loaded["toy"].reasons_problem == "번들 옆에 explain/ 또는 phrases/ 폴더가 없습니다"
    assert loaded["bad"].reasons_problem.startswith("이유 틀 파일")
    caplog.set_level(logging.INFO)
    config = write_config(files, {"toy": {"bundle": str(files / "b"), "reasons": str(files / "r" / "t.json")}})
    assert isinstance(mcp_server.start(["--config", str(config)]), mcp_server.MCPServer)
    assert "추천 이유 없음" in caplog.text and "도메인 toy는 추천 이유 없이 올렸습니다" in caplog.text
