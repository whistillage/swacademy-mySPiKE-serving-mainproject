"""serving/spec.py, check_spec.py and recommend.py --spec: spec checks (harness design 6.4) on the tiny bundle of
fake_bundle.py."""

import hashlib
import json

import pytest

import check_spec
import recommend
from fake_bundle import write_bundle
from serving.bundle import load_bundle
from serving.rules import DEFAULT_LEVELS, Attributes
from serving.spec import SpecError, check_spec as check, load_spec

GOOD = {"version": "1", "source": "test", "list_length": 5, "exclude_purchased": True, "rules": [
    {"name": "산 카테고리 빼기", "relation": "in_category", "compare_to": "purchased", "action": "exclude"},
    {"name": "카테고리당 1개", "relation": "in_category", "compare_to": "list", "action": "limit", "max": 1},
    {"name": "X 앞으로", "relation": "by_brand", "compare_to": "fixed", "values": ["X"], "action": "front"},
    {"name": "Modern 올리기", "relation": "has_style", "compare_to": "fixed", "values": ["style:Modern"],
     "action": "boost", "level": "weak", "if_missing": "skip"}]}
DROP = object()


@pytest.fixture(scope="module")
def attrs(tmp_path_factory) -> Attributes:
    return Attributes(load_bundle(write_bundle(tmp_path_factory.mktemp("bundle") / "b")))


def r0(**changes) -> dict:
    """The first good rule with changes (DROP removes a key)."""
    out = {**GOOD["rules"][0], **changes}
    return {k: v for k, v in out.items() if v is not DROP}


LINK = {"relation": "pairs_with", "from": "viewing", "mode": "pair"}


def linked(**changes) -> dict:
    return r0(compare_to="linked", **{"link": LINK, **changes})


def fixed(**changes) -> dict:
    return r0(compare_to="fixed", values=["A"], **changes)


def limit(**changes) -> dict:
    return r0(compare_to="list", action="limit", max=1, **changes)


def spec(*rules, **changes) -> dict:
    out = {**GOOD, "rules": list(rules) if rules else GOOD["rules"], **changes}
    return {k: v for k, v in out.items() if v is not DROP}


def test_a_good_spec(attrs):
    s = check(GOOD, attrs)
    assert (s.version, s.source, s.list_length, s.exclude_purchased, s.label) == ("1", "test", 5, True, "1")
    assert [(r.name, r.action, r.if_missing) for r in s.rules] == [
        ("산 카테고리 빼기", "exclude", "skip"), ("카테고리당 1개", "limit", "skip"), ("X 앞으로", "front", "skip"),
        ("Modern 올리기", "boost", "skip")]
    assert s.rules[1].max == 1 and s.rules[3].level == "weak"
    assert s.rules[2].values == (attrs.aux_index["brand:X"],)         # by name
    assert s.rules[3].values == (attrs.aux_index["style:Modern"],)    # by aux_id, though two values are named Modern


def test_defaults(attrs):
    s = check({"version": "2", "list_length": 10, "rules": []}, attrs)
    assert (s.source, s.exclude_purchased, s.rules, s.levels) == ("", True, (), DEFAULT_LEVELS)
    assert s.levels_text() == ("정도 (기본값): tiebreak 0.01배 / weak 0.1배 / medium 0.25배 / strong 0.5배 / "
                               "very_strong 1.2배")


def test_levels(attrs):
    """A level left out keeps its default."""
    s = check(spec(levels={"weak": 0.2, "very_strong": 2}), attrs)
    assert s.levels == {"tiebreak": 0.01, "weak": 0.2, "medium": 0.25, "strong": 0.5, "very_strong": 2.0}
    assert s.levels_text(spread=1.5) == ("정도 (명세의 levels): tiebreak 0.01배 +0.015 / weak 0.2배 +0.300 / "
                                         "medium 0.25배 +0.375 / strong 0.5배 +0.750 / very_strong 2배 +3.000")


def test_rule_options(attrs):
    """link (⑤), scale, except, fill and except_ratio (6.2)."""
    s = check(spec(
        {"name": "짝", "relation": "in_category", "compare_to": "linked", "action": "boost", "level": "medium",
         "scale": "share_larger", "link": {"relation": "pairs_with", "from": "viewing", "mode": "pair",
                                           "direction": "forward"}},
        {"name": "계열", "relation": "has_color", "compare_to": "linked", "action": "keep", "values": ["Cherry"],
         "link": {"relation": "shade_of", "from": "fixed", "mode": "family"}},
        {"name": "A 빼기", "relation": "in_category", "compare_to": "fixed", "action": "exclude", "values": ["A"],
         "except": ["purchased"]},
        {"name": "색당 1개", "relation": "has_color", "compare_to": "list", "action": "limit", "max": 1, "fill": 2,
         "except_ratio": 0.9}), attrs)
    pair, family, out, limit = s.rules
    assert (pair.link.relation, pair.link.source, pair.link.mode, pair.link.direction, pair.scale) == \
        ("pairs_with", "viewing", "pair", "forward", "share_larger")
    assert (family.link.mode, family.link.direction, family.values) == ("family", "both", (attrs.aux_index["color:Cherry"],))
    assert (out.excepts, out.link, out.scale) == (("purchased",), None, None)
    assert (limit.fill, limit.except_ratio, limit.excepts) == (2, 0.9, ())
    assert [r.summary() for r in s.rules] == [
        "in_category, linked, boost; link pairs_with from viewing pair forward, scale share_larger",
        "has_color, linked, keep; link shade_of from fixed family", "in_category, fixed, exclude; except purchased",
        "has_color, list, limit; fill 2, except_ratio 0.9"]
    assert s.inputs == []


def test_request_options(attrs):
    """input and map (⑥, ⑤ from request, except request), query_scale and skip_items (6.2, 8-7-3)."""
    s = check(spec(
        {"name": "요청 색", "relation": "has_color", "compare_to": "request", "action": "boost", "level": "weak",
         "input": "tone", "map": {"warm": ["Cherry", "color:Walnut"], "plain": []}, "query_scale": 2,
         "skip_items": {"relation": "in_category", "values": ["B"]}},
        {"name": "요청 짝", "relation": "in_category", "compare_to": "linked", "action": "front", "input": "room",
         "link": {"relation": "pairs_with", "from": "request", "mode": "pair"}},
        {"name": "A 빼기", "relation": "in_category", "compare_to": "fixed", "action": "exclude", "values": ["A"],
         "except": ["purchased", "request"], "input": "room"}), attrs)
    color, pair, out = s.rules
    assert color.input == "tone" and color.query_scale == 2.0
    assert color.mapping == {"warm": tuple(sorted([attrs.aux_index["color:Cherry"], attrs.aux_index["color:Walnut"]])),
                             "plain": ()}
    assert color.skip == ("in_category", (attrs.aux_index["category:B"],))
    assert (pair.input, pair.mapping, pair.link.source) == ("room", None, "request")
    assert (out.excepts, out.input) == (("purchased", "request"), "room")
    assert s.inputs == ["tone", "room"]
    assert [r.summary() for r in s.rules] == [
        "has_color, request, boost; input tone (map 2), query_scale 2, skip_items in_category 1",
        "in_category, linked, front; link pairs_with from request pair, input room",
        "in_category, fixed, exclude; except purchased, request, input room"]


BAD = [
    # the top level
    ([1], "명세는 JSON 객체여야 합니다"),
    (spec(extra=1), "extra: 모르는 키입니다"),
    (spec(version=DROP), "version: 빠진 키입니다"),
    (spec(version=" "), "version: 비어 있지 않은 문자열"),
    (spec(source=3), "source: 문자열이어야"),
    (spec(list_length=0), "list_length: 1 ~ 100의 정수여야 합니다 (0)"),
    (spec(list_length=101), "list_length: 1 ~ 100의 정수"),
    (spec(list_length=True), "list_length: 1 ~ 100의 정수"),
    (spec(exclude_purchased="yes"), "exclude_purchased: true 또는 false"),
    (spec(rules={}), "rules: 배열이어야"),
    # the levels
    (spec(levels=[0.1, 0.5, 1.2]), "levels: 객체여야 합니다"),
    (spec(levels={"huge": 3}), "levels.huge: 모르는 정도입니다 (tiebreak, weak, medium, strong, very_strong 중 하나)"),
    (spec(levels={"weak": 0}), "levels.weak: 0보다 큰 수여야 합니다 (0)"),
    (spec(levels={"weak": -0.1}), "levels.weak: 0보다 큰 수"),
    (spec(levels={"strong": "big"}), "levels.strong: 0보다 큰 수"),
    (spec(levels={"strong": True}), "levels.strong: 0보다 큰 수"),
    (spec(levels={"strong": float("inf")}), "levels.strong: 0보다 큰 수"),
    (spec(levels={"weak": 0.5}), "levels: tiebreak < weak < medium < strong < very_strong이어야 합니다 "
                                 "(기본값을 더해 0.01 / 0.5 / 0.25 / 0.5 / 1.2)"),
    (spec(levels={"very_strong": 0.4}), "levels: tiebreak < weak < medium < strong < very_strong"),
    (spec(levels={"tiebreak": 0.1}), "levels: tiebreak < weak"),                                    # = weak
    # a rule
    (spec("x"), "규칙 1: JSON 객체여야 합니다"),
    (spec(r0(color="red")), "규칙 1 (산 카테고리 빼기) color: 모르는 키입니다"),
    (spec(r0(action=DROP)), "규칙 1 (산 카테고리 빼기) action: 빠진 키입니다"),
    (spec(r0(name="")), "규칙 1 name: 비어 있지 않은 문자열"),
    (spec(r0(), r0()), "규칙 2 (산 카테고리 빼기) name: 같은 이름의 규칙이 앞에 있습니다"),
    (spec(r0(relation="color")), "relation: 이 도메인의 상품 속성 관계가 아닙니다 ('color'). "
                                 "쓸 수 있는 것: in_category, by_brand, has_style, has_color"),
    (spec(r0(relation="pairs_with")), "relation: 이 도메인의 상품 속성 관계가 아닙니다 ('pairs_with')"),   # aux -> aux
    (spec(r0(compare_to="similar")), "compare_to: purchased, list, viewing, fixed, linked, request 중 하나"),
    # link (⑤)
    (spec(r0(compare_to="linked")), "link: 빠진 키입니다 (compare_to linked, action exclude에 필요)"),
    (spec(r0(link=LINK)), "link: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(linked(link="pairs_with")), "link: 객체여야 합니다"),
    (spec(linked(link={**LINK, "to": "B"})), "link.to: 모르는 키입니다 (relation, from, mode, direction 중 하나)"),
    (spec(linked(link={"relation": "pairs_with", "from": "viewing"})), "link.mode: 빠진 키입니다"),
    (spec(linked(link={**LINK, "relation": "in_category"})),
     "link.relation: 이 도메인의 값→값 관계가 아닙니다 ('in_category'). 쓸 수 있는 것: pairs_with, shade_of"),
    (spec(linked(link={**LINK, "from": "list"})), "link.from: purchased, viewing, fixed, request 중 하나여야 합니다 ('list')"),
    (spec(linked(link={**LINK, "from": "request"})),
     "input: 빠진 키입니다 (compare_to linked, link.from request에 필요)"),
    (spec(linked(link={**LINK, "mode": "chain"})), "link.mode: pair, family 중 하나여야 합니다 ('chain')"),
    (spec(linked(link={**LINK, "direction": "back"})), "link.direction: both, forward 중 하나여야 합니다 ('back')"),
    (spec(linked(link={**LINK, "mode": "family", "direction": "both"})),
     "link.direction: 갈래(family)에는 쓰지 않습니다. 짝(pair)에만 씁니다"),
    (spec(linked(link={**LINK, "from": "fixed"})), "values: 빠진 키입니다 (compare_to linked, link.from fixed에 필요)"),
    (spec(linked(values=["A"])), "values: 이 규칙(compare_to linked, action exclude)에는 쓰지 않는 키입니다"),
    (spec(linked(link={**LINK, "from": "fixed"}, values=["Z"])),
     "values: 'Z'는 in_category, pairs_with의 값(aux_id나 정확한 이름)에 없습니다"),
    # scale, except, fill, except_ratio
    (spec(r0(scale="share")), "scale: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(action="boost", level="weak", scale="half")), "scale: share, share_larger 중 하나여야 합니다 ('half')"),
    (spec(r0(**{"except": ["purchased"]})), "except: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키"),
    (spec(fixed(**{"except": "purchased"})), "except: purchased, request 중에서 고른 목록이어야 합니다 ('purchased')"),
    (spec(fixed(**{"except": []})), "except: purchased, request 중에서 고른 목록"),
    (spec(fixed(**{"except": ["viewing"]})), "except: purchased, request 중에서 고른 목록"),
    (spec(fixed(**{"except": ["purchased", "purchased"]})), "except: purchased, request 중에서 고른 목록"),
    (spec(fixed(**{"except": ["request"]})), "input: 빠진 키입니다 (compare_to fixed, except request에 필요)"),
    (spec(r0(fill=1)), "fill: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(limit(fill=0)), "fill: 1 이상의 정수여야 합니다 (0)"),
    (spec(limit(fill=True)), "fill: 1 이상의 정수"),
    (spec(r0(except_ratio=0.5)), "except_ratio: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키"),
    (spec(limit(except_ratio=1)), "except_ratio: 0보다 크고 1보다 작은 수여야 합니다 (1)"),
    (spec(limit(except_ratio=0)), "except_ratio: 0보다 크고 1보다 작은 수"),
    (spec(limit(except_ratio=True)), "except_ratio: 0보다 크고 1보다 작은 수"),
    (spec(limit(except_ratio="0.9")), "except_ratio: 0보다 크고 1보다 작은 수"),
    # input, map (⑥), query_scale, skip_items
    (spec(r0(compare_to="request")), "input: 빠진 키입니다 (compare_to request, action exclude에 필요)"),
    (spec(r0(input="room")), "input: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(compare_to="request", input="Room")), "input: 영어 소문자로 시작하고 영어 소문자, 숫자, _만 쓴 이름"),
    (spec(r0(compare_to="request", input=3)), "input: 영어 소문자로 시작하고"),
    (spec(r0(map={"x": ["A"]})), "map: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(compare_to="request", input="room", map=[])), "map: 입력값 → 값 목록의 객체여야 합니다"),
    (spec(r0(compare_to="request", input="room", map={})), "map: 입력값 → 값 목록의 객체"),
    (spec(r0(compare_to="request", input="room", map={"x": "A"})), "map: 입력값 → 값 목록의 객체"),
    (spec(r0(compare_to="request", input="room", map={"x": ["Z"]})), "map: 'Z'는 in_category의 값"),
    (spec(linked(link={**LINK, "from": "request"}, input="room", map={"x": ["Z"]})),
     "map: 'Z'는 in_category, pairs_with의 값"),
    (spec(r0(query_scale=2)), "query_scale: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(action="boost", level="weak", query_scale=0)), "query_scale: 0보다 큰 수여야 합니다 (0)"),
    (spec(r0(action="boost", level="weak", query_scale=True)), "query_scale: 0보다 큰 수"),
    (spec(r0(action="boost", level="weak", query_scale=float("nan"))), "query_scale: 0보다 큰 수"),
    (spec(r0(skip_items={"relation": "has_color", "values": ["White"]})),
     "skip_items: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(action="boost", level="weak", skip_items=["White"])), 'skip_items: {"relation": 상품 속성 관계'),
    (spec(r0(action="boost", level="weak", skip_items={"relation": "has_color", "values": []})),
     'skip_items: {"relation": 상품 속성 관계'),
    (spec(r0(action="boost", level="weak", skip_items={"relation": "has_color", "values": ["White"], "x": 1})),
     'skip_items: {"relation": 상품 속성 관계'),
    (spec(r0(action="boost", level="weak", skip_items={"relation": "color", "values": ["White"]})),
     "skip_items: relation이 이 도메인의 상품 속성 관계가 아닙니다 ('color')"),
    (spec(r0(action="boost", level="weak", skip_items={"relation": "has_color", "values": ["Z"]})),
     "skip_items: 'Z'는 has_color의 값"),
    # the rest of a rule
    (spec(r0(action="hide")), "action: exclude, keep, front, boost, penalize, limit 중 하나"),
    (spec(r0(compare_to="list")), "compare_to: list(목록 안의 다른 상품)는 개수 제한(action limit)과만"),
    (spec(r0(action="limit", max=2)), "compare_to: list(목록 안의 다른 상품)는 개수 제한"),
    (spec(r0(action="boost")), "level: 빠진 키입니다 (compare_to purchased, action boost에 필요)"),
    (spec(r0(action="penalize", level="huge")), "level: tiebreak, weak, medium, strong, very_strong 중 하나"),
    (spec(r0(level="weak")), "level: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(compare_to="list", action="limit")), "max: 빠진 키입니다"),
    (spec(r0(compare_to="list", action="limit", max=0)), "max: 1 이상의 정수여야 합니다 (0)"),
    (spec(r0(compare_to="fixed")), "values: 빠진 키입니다"),
    (spec(r0(values=["A"])), "values: 이 규칙(compare_to purchased, action exclude)에는 쓰지 않는 키입니다"),
    (spec(r0(compare_to="fixed", values=[])), "values: 비어 있지 않은 문자열 목록"),
    (spec(r0(compare_to="fixed", values=["category:C"])), "values: 'category:C'는 in_category의 값"),   # no item has C
    (spec(r0(compare_to="fixed", values=["Z"])), "values: 'Z'는 in_category의 값"),
    (spec(r0(relation="has_style", compare_to="fixed", values=["Modern"])),
     "values: 이름이 'Modern'인 값이 여럿입니다: style:Modern, style:Modern_2. aux_id로 적어 주세요"),
    (spec(r0(if_missing="drop")), "if_missing: skip, exclude 중 하나"),
]


@pytest.mark.parametrize("data, message", BAD)
def test_a_mistake(attrs, data, message):
    with pytest.raises(SpecError) as e:
        check(data, attrs)
    assert any(message in p for p in e.value.problems), e.value.problems


def test_every_mistake_is_listed(attrs):
    with pytest.raises(SpecError) as e:
        check(spec(r0(action="hide"), r0(name="둘째", relation="color"), list_length=0), attrs)
    assert len(e.value.problems) == 3
    assert [p.split(":")[0] for p in e.value.problems] == ["list_length", "규칙 1 (산 카테고리 빼기) action",
                                                           "규칙 2 (둘째) relation"]


def test_load_spec(attrs, tmp_path):
    file = tmp_path / "s.json"
    file.write_text(json.dumps(GOOD, ensure_ascii=False), encoding="utf-8")
    s = load_spec(file, attrs)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert (s.sha256, s.label) == (digest, f"1 (sha256 {digest[:12]})")
    file.write_text("{", encoding="utf-8")
    with pytest.raises(SpecError, match="올바른 JSON이 아닙니다"):
        load_spec(file, attrs)
    with pytest.raises(SpecError, match="명세 파일을 읽을 수 없습니다"):
        load_spec(tmp_path / "none.json", attrs)


# ---------------------------------------------------------------- check_spec.py, recommend.py --spec

def files(tmp_path, data) -> tuple:
    folder = write_bundle(tmp_path / "b")
    (tmp_path / "s.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return str(folder), str(tmp_path / "s.json")


def test_check_spec_cli(tmp_path, capsys):
    folder, file = files(tmp_path, GOOD)
    assert check_spec.main([file, "--bundle", folder]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"통과: {file} 버전 1 (sha256 ") and "규칙 4개" in out and "3. X 앞으로 (by_brand, fixed, front)" in out
    assert "\n정도 (기본값): tiebreak 0.01배 / weak 0.1배 / medium 0.25배 / strong 0.5배 / very_strong 1.2배\n" in out


def test_check_spec_cli_errors(tmp_path, capsys):
    folder, file = files(tmp_path, spec(r0(action="hide"), list_length=0))
    assert check_spec.main([file, "--bundle", folder]) == 2
    out = capsys.readouterr().out
    assert "명세 오류 2개" in out and "  list_length: 1 ~ 100" in out and "  규칙 1 (산 카테고리 빼기) action" in out
    assert check_spec.main([file, "--bundle", str(tmp_path)]) == 3                  # not a bundle


def test_recommend_cli_with_a_spec(tmp_path, capsys):
    folder, file = files(tmp_path, GOOD)
    assert recommend.main([folder, "--spec", file]) == 0
    out = capsys.readouterr().out
    assert "명세: 1 (sha256 " in out and "규칙 4개" in out and "1. 산 카테고리 빼기 (in_category, purchased, exclude)" in out
    assert "\n정도 (기본값): tiebreak 0.01배 +0.016 / weak 0.1배 +0.156 /" in out and "(학습된 사용자 기준)" in out
    assert recommend.main([folder, "U0", "--spec", file, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    # A items go (0, 1, 5); X first (4); one per category: 2 (B) in, 3 (B) over; 4 has no category. 2 of list_length 5
    assert [it["item_id"] for it in result["items"]] == ["0I4", "0I2"] and result["spec_version"].startswith("1 (sha256 ")
    (tmp_path / "s.json").write_text(json.dumps(spec(list_length=0)), encoding="utf-8")
    assert recommend.main([folder, "U0", "--spec", file]) == 2
    assert "명세 오류" in capsys.readouterr().out
