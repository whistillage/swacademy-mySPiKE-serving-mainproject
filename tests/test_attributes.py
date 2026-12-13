"""The rule-only attribute file (serving/attributes.py, harness design 5.2), the request's inputs (⑥, 4.4) and what
list_domains shows of them, a viewing
item outside the bundle (3.2), query_scale and skip_items (4.2) and the photo spread (3.4), on the tiny bundle of
fake_bundle.py.

U0 bought item 0; its scores for items 0-5 are 3, 2, 2, 0, 1, 0.5 and its list with no rules is 1 2 4 5 3.
Categories: A = 0, 1, 5; B = 2, 3, 5; item 4 has none; A pairs with B. Colors: 0 Cherry + White, 1 Walnut, 2 White,
3 Cherry + Walnut, 5 Brown.

The attribute file of these tests (ATTRIBUTES):
    shop_category   0, 1 Chairs; 2, 3 Tables; 5 Lamps; outside the bundle: 9X1 Chairs, 9X2 Rugs (no bundle item)
    warm_colors     goal:cozy (a new value) -> color:Cherry, color:Walnut
"""

import hashlib
import json

import numpy as np
import pytest

import check_spec
import recommend
from fake_bundle import FOLDIN_SPREAD, ITEMS, MODEL_VERSION, SPREAD, write_bundle
from serving.attributes import AttributesError, load_attributes
from serving.bundle import load_bundle
from serving.recommender import Recommender, RequestError
from serving.rules import DEFAULT_LEVELS, Attributes
from serving.spec import SpecError, check_spec as check

HEADER = "head_type,head,relation,tail_type,tail\n"
ATTRIBUTES = HEADER + """item,0I0,shop_category,aux,Chairs
item,0I1,shop_category,aux,Chairs
item,0I2,shop_category,aux,Tables
item,0I3,shop_category,aux,Tables
item,0I5,shop_category,aux,Lamps
item,9X1,shop_category,aux,Chairs
item,9X2,shop_category,aux,Rugs
aux,goal:cozy,warm_colors,aux,color:Cherry
aux,goal:cozy,warm_colors,aux,color:Walnut
"""
WEAK_U0 = DEFAULT_LEVELS["weak"] * SPREAD


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_bundle(tmp_path_factory.mktemp("bundle") / "b")


@pytest.fixture(scope="module")
def file(tmp_path_factory):
    path = tmp_path_factory.mktemp("attributes") / "toy.csv"
    path.write_text(ATTRIBUTES, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def rec(folder, file) -> Recommender:
    return Recommender.open(folder, attributes_file=file)


def rule(name, relation, compare_to, action, **more) -> dict:
    return {"name": name, "relation": relation, "compare_to": compare_to, "action": action, **more}


def ask(rec, *rules, user="U0", n=10, **request) -> dict:
    rec.spec = check({"version": "t", "list_length": 10, "rules": list(rules)}, rec.attributes)
    return rec.recommend(user, n, **request)


def rows(result) -> list:
    return [int(it["item_id"][2:]) for it in result["items"]]          # "0I4" -> 4


# ---------------------------------------------------------------- the file (5.2)

def test_load_attributes(folder, file):
    f = load_attributes(file, load_bundle(folder))
    assert f.sha256 == hashlib.sha256(file.read_bytes()).hexdigest() and f.label == f.sha256[:12]
    assert f.kinds == {"shop_category": ("item", "aux"), "warm_colors": ("aux", "aux")}
    assert len(f.rows["shop_category"]) == 7 and f.rows["warm_colors"][0] == ("goal:cozy", "color:Cherry")
    assert f.outside == {"shop_category": {"9X1", "9X2"}}


def test_the_files_relations_join_the_bundles(rec):
    attrs = rec.attributes
    assert list(attrs.relations) == ["in_category", "by_brand", "has_style", "has_color", "shop_category"]
    assert list(attrs.links) == ["pairs_with", "shade_of", "warm_colors"]
    chairs = attrs.aux_index["Chairs"]                                  # a new value, named by its text
    assert attrs.aux_ids[chairs] == "Chairs" and attrs.names[chairs] == "Chairs" and chairs >= 10
    assert attrs.relations["shop_category"].matches(attrs.mask([chairs])).tolist() == [True, True] + [False] * 4
    assert attrs.outside == {"9X1": {"shop_category": {chairs}}, "9X2": {"shop_category": {attrs.aux_index["Rugs"]}}}
    assert attrs.linked("warm_colors", attrs.mask([attrs.aux_index["goal:cozy"]]), "forward").nonzero()[0].tolist() \
        == [attrs.aux_index["color:Cherry"], attrs.aux_index["color:Walnut"]]


@pytest.mark.parametrize("text, message", [
    ("relation,head\n", "속성 파일의 머리글이 head_type,head,relation,tail_type,tail가 아닙니다"),
    ("", "속성 파일의 머리글이"),
    (HEADER + "item,0I0,shop_category,aux\n", "속성 파일 bad.csv: 2번째 줄: 칸 수가 5개가 아닙니다"),
    (HEADER + "item,0I0,shop_category,aux, \n", "2번째 줄: 빈 칸이 있습니다"),
    (HEADER + "aux,A,shop_category,item,0I0\n", "2번째 줄: 종류가 item→aux나 aux→aux가 아닙니다 (aux→item)"),
    (HEADER + "item,0I0,in_category,aux,Chairs\n",
     "2번째 줄: 관계 in_category는 묶음에 이미 있습니다. 규칙 전용 관계는 다른 이름이어야 합니다"),
    (HEADER + "item,0I0,extra,aux,Chairs\naux,category:A,extra,aux,category:B\n",
     "3번째 줄: 관계 extra의 줄이 모두 같은 종류가 아닙니다 (item→aux와 aux→aux)"),
    (HEADER + "aux,goal:cozy,warm,aux,Cherry\n",
     "2번째 줄: 값→값 관계의 꼬리 Cherry가 묶음의 값 ID(auxs.csv)도, 이 파일의 상품 관계에 나오는 값도 아닙니다"),
    (HEADER + "item,0I0,extra,aux,Chairs\nitem,0I0,extra,aux,Chairs\n", "3번째 줄: 같은 줄이 앞에 있습니다"),
    (HEADER + "item,0I0,extra,aux\n" * 25, "그 밖에 5개"),
])
def test_attribute_file_mistakes(folder, tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(AttributesError) as e:
        load_attributes(path, load_bundle(folder))
    assert any(message in p for p in e.value.problems), e.value.problems


def test_a_link_may_end_at_a_new_value_items_have(folder, tmp_path):
    """9-8 (supplement ing:vitamin_d): a value -> value tail may be a new value of the file's items, in any order."""
    path = tmp_path / "attrs.csv"
    path.write_text(HEADER + "aux,goal:bone,goal_ing,aux,ing:vitamin_d\naux,ing:vitamin_d,pairs,aux,category:A\n"
                    "item,0I2,main_ing,aux,ing:vitamin_d\n", encoding="utf-8", newline="\n")
    bundle = load_bundle(folder)
    attrs = Attributes(bundle, load_attributes(path, bundle))
    d = attrs.aux_index["ing:vitamin_d"]
    assert attrs.linked("goal_ing", attrs.mask([attrs.aux_index["goal:bone"]]), "forward").nonzero()[0].tolist() == [d]
    assert attrs.relations["main_ing"].matches(attrs.mask([d])).nonzero()[0].tolist() == [2]
    assert attrs.linked("pairs", attrs.mask([d])).nonzero()[0].tolist() == [attrs.aux_index["category:A"]]


def test_attribute_file_unreadable(folder, tmp_path):
    bundle = load_bundle(folder)
    with pytest.raises(AttributesError, match="속성 파일을 읽을 수 없습니다"):
        load_attributes(tmp_path / "none.csv", bundle)
    (tmp_path / "latin.csv").write_bytes(HEADER.encode() + "item,0I0,extra,aux,Caf\xe9\n".encode("latin-1"))
    with pytest.raises(AttributesError, match="속성 파일이 UTF-8이 아닙니다"):
        load_attributes(tmp_path / "latin.csv", bundle)


def test_a_spec_may_use_the_files_relations_only_with_the_file(folder, rec):
    data = {"version": "t", "list_length": 5, "rules": [rule("같은 매장 카테고리", "shop_category", "viewing", "front")]}
    assert check(data, rec.attributes).rules[0].relation == "shop_category"
    with pytest.raises(SpecError, match="relation: 이 도메인의 상품 속성 관계가 아닙니다 \\('shop_category'\\)"):
        check(data, Recommender.open(folder).attributes)


# ---------------------------------------------------------------- ⑥ the request's values (4.4)

CATEGORY = rule("요청 카테고리만", "in_category", "request", "keep", input="category")


def test_request_values(rec):
    r = ask(rec, CATEGORY, inputs={"category": ["B"]})
    assert rows(r) == [2, 4, 5, 3] and r["warnings"] == []             # B items stay, and item 4 (no category)
    assert rows(ask(rec, CATEGORY, inputs={"category": "category:B"})) == [2, 4, 5, 3]   # one value, by aux_id


def test_unknown_request_values_are_left_out_with_a_warning(rec):
    r = ask(rec, CATEGORY, inputs={"category": ["B", "Z"]})
    assert rows(r) == [2, 4, 5, 3]
    assert r["warnings"] == ["inputs.category의 값 'Z'는 in_category의 값에 없어 무시했습니다"]
    r = ask(rec, CATEGORY, inputs={"category": ["Z"]})                  # no value left: the rule is left out
    assert rows(r) == [1, 2, 4, 5, 3] and len(r["warnings"]) == 1


def test_a_rule_without_its_input_is_left_out(rec):
    r = ask(rec, CATEGORY)
    assert rows(r) == [1, 2, 4, 5, 3] and r["warnings"] == []
    r = ask(rec, CATEGORY, inputs={"room": ["A"]})
    assert rows(r) == [1, 2, 4, 5, 3] and r["warnings"] == ["이 도메인의 명세가 쓰지 않는 입력이라 무시했습니다: room"]


TONE = rule("요청 색 앞으로", "has_color", "request", "front", input="tone",
            map={"warm": ["Cherry", "Walnut"], "plain": []})


def test_map(rec):
    r = ask(rec, TONE, inputs={"tone": ["warm"]})
    assert rows(r) == [1, 3, 2, 4, 5] and [it["applied"] for it in r["items"]][:3] == [["요청 색 앞으로"]] * 2 + [[]]
    r = ask(rec, TONE, inputs={"tone": ["plain"]})                     # maps to no value: left out, no warning
    assert rows(r) == [1, 2, 4, 5, 3] and r["warnings"] == []
    r = ask(rec, TONE, inputs={"tone": ["cold", "warm"]})
    assert rows(r) == [1, 3, 2, 4, 5]
    assert r["warnings"] == ["inputs.tone의 값 'cold'는 명세의 map에 없어 무시했습니다 (받는 값: warm, plain)"]


def test_linked_from_the_request(rec):
    """⑤ from ⑥: the categories that pair with the asked one; a new value of the file as the base (goal:cozy)."""
    pairs = rule("요청의 짝 앞으로", "in_category", "linked", "front", input="room",
                 link={"relation": "pairs_with", "from": "request", "mode": "pair"})
    assert rows(ask(rec, pairs, inputs={"room": ["A"]})) == [2, 5, 3, 1, 4]
    cozy = rule("목표의 색 앞으로", "has_color", "linked", "front", input="goal",
                link={"relation": "warm_colors", "from": "request", "mode": "pair", "direction": "forward"})
    assert rows(ask(rec, cozy, inputs={"goal": ["goal:cozy"]})) == [1, 3, 2, 4, 5]
    r = ask(rec, cozy, inputs={"goal": ["goal:sleep"]})
    assert r["warnings"] == ["inputs.goal의 값 'goal:sleep'는 has_color, warm_colors의 값에 없어 무시했습니다"]


def test_except_request(rec):
    out = rule("A, B 빼기", "in_category", "fixed", "exclude", values=["A", "B"], input="keep_category",
               **{"except": ["request"]})
    assert rows(ask(rec, out, inputs={"keep_category": ["B"]})) == [2, 4, 3]   # only A goes
    assert rows(ask(rec, out)) == [4]                                   # no input: nothing taken out of the values


def test_input_info(rec, monkeypatch):
    """What list_domains shows of the inputs (MCP server design 3.5): the map's keys, the relation's values, or with
    ⑤ from the request the link's base values (forward: its heads only); one name used by two rules is listed once."""
    rec.spec = check({"version": "t", "list_length": 10, "rules": [
        CATEGORY, TONE, rule("요청 카테고리 올리기", "in_category", "request", "boost", input="category", level="weak"),
        rule("요청의 짝 앞으로", "in_category", "linked", "front", input="room",
             link={"relation": "pairs_with", "from": "request", "mode": "pair"}),
        rule("목표의 색 앞으로", "has_color", "linked", "front", input="goal",
             link={"relation": "warm_colors", "from": "request", "mode": "pair", "direction": "forward"}),
        rule("A 빼기", "in_category", "fixed", "exclude", values=["A"])]}, rec.attributes)
    assert rec.input_info() == [
        {"name": "category", "rules": ["요청 카테고리만", "요청 카테고리 올리기"], "value_count": 2, "values": ["A", "B"]},
        {"name": "tone", "rules": ["요청 색 앞으로"], "value_count": 2, "values": ["plain", "warm"]},
        {"name": "room", "rules": ["요청의 짝 앞으로"], "value_count": 2, "values": ["A", "B"]},
        {"name": "goal", "rules": ["목표의 색 앞으로"], "value_count": 1, "values": ["goal:cozy"]}]
    monkeypatch.setattr("serving.recommender.MAX_INPUT_VALUES_SHOWN", 1)    # too many to list: the count only
    assert [i["values"] for i in rec.input_info()] == [None, None, None, ["goal:cozy"]]
    rec.spec = check({"version": "t", "list_length": 10, "rules": []}, rec.attributes)
    assert rec.input_info() == []


# ---------------------------------------------------------------- a viewing item outside the bundle (3.2)

SAME_SHOP = rule("같은 매장 카테고리 빼기", "shop_category", "viewing", "exclude")
SAME_CATEGORY = rule("같은 카테고리 빼기", "in_category", "viewing", "exclude")


def test_a_viewing_item_outside_the_bundle_stands_in_as_its_categorys_mean(rec):
    basis = rec.basis(viewing_item="9X1")
    assert basis.stand_in and basis.spread_kind == "foldin" and basis.viewing is None
    assert np.allclose(basis.vector, ITEMS[[0, 1]].mean(axis=0))      # Chairs: items 0, 1 -> (2.5, .5)
    r = ask(rec, user=None, viewing_item="9X1")
    assert rows(r) == [0, 1, 2, 4, 3, 5] and r["basis"] == "viewing_item" and r["viewing_item"] == "9X1"
    assert r["warnings"] == ["묶음에 없는 상품이라, shop_category의 값이 같은 묶음 상품 2개의 평균으로 대신했습니다 "
                             "(viewing_item): 9X1"]


def test_viewing_rules_use_the_files_values_of_an_item_outside_the_bundle(rec):
    assert rows(ask(rec, SAME_SHOP, SAME_CATEGORY, user=None, viewing_item="9X1")) == [2, 4, 3, 5]   # in_category: none
    r = ask(rec, SAME_SHOP, user="U0", viewing_item="9X1")              # the user's basis; no stand-in
    assert rows(r) == [2, 4, 5, 3] and r["basis"] == "user_id" and r["warnings"] == []


def test_degrees_for_a_stand_in_use_a_mean_vectors_spread(rec):
    boost = rule("B 올리기", "in_category", "fixed", "boost", values=["B"], level="weak")
    item2 = next(it for it in ask(rec, boost, user=None, viewing_item="9X1")["items"] if it["item_id"] == "0I2")
    assert item2["score"] == pytest.approx(item2["model_score"] + DEFAULT_LEVELS["weak"] * FOLDIN_SPREAD)


@pytest.mark.parametrize("item, message", [
    ("9X2", "묶음에 없는 상품이고, shop_category의 값이 같은 묶음 상품도 없어 기준을 만들 수 없습니다 \\(viewing_item\\): 9X2"),
    ("9X3", "묶음에도 규칙 전용 속성 파일에도 없는 상품입니다 \\(viewing_item\\): 9X3"),
])
def test_viewing_items_that_cannot_stand_in(rec, item, message):
    with pytest.raises(RequestError, match=message):
        rec.recommend(viewing_item=item)


# ---------------------------------------------------------------- query_scale, skip_items (4.2), the photo spread (3.4)

def boost_b(**more) -> dict:
    return rule("B 올리기", "in_category", "fixed", "boost", values=["B"], level="weak", **more)


def gain(result, item) -> float:
    it = next(it for it in result["items"] if it["item_id"] == item)
    return it["score"] - it["model_score"]


@pytest.mark.parametrize("photo_spread, spread", [(None, FOLDIN_SPREAD), (0.8, 0.8)])
def test_query_scale_and_the_photo_spread(folder, photo_spread, spread):
    rec = Recommender.open(folder, photo_spread=photo_spread)
    assert rec.spreads["photo"] == spread
    photo = {"query_vector": [0, 3], "vector_model": MODEL_VERSION}
    assert gain(ask(rec, boost_b(query_scale=2), user=None, **photo), "0I2") == pytest.approx(0.1 * spread * 2)
    assert gain(ask(rec, boost_b(), user=None, **photo), "0I2") == pytest.approx(0.1 * spread)
    assert gain(ask(rec, boost_b(query_scale=2)), "0I2") == pytest.approx(WEAK_U0)    # not a photo: x 1


def test_skip_items(rec):
    r = ask(rec, boost_b(skip_items={"relation": "has_color", "values": ["White"]}))
    assert gain(r, "0I2") == 0 and gain(r, "0I3") == pytest.approx(WEAK_U0)          # item 2 is White
    assert [it["applied"] for it in r["items"] if it["item_id"] in ("0I2", "0I3")] == [[], ["B 올리기"]]


def test_the_response_names_the_attribute_file(rec, file):
    assert ask(rec)["attributes_version"] == hashlib.sha256(file.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- recommend.py, check_spec.py

def test_cli_attributes_and_inputs(folder, file, tmp_path, capsys):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"version": "1", "list_length": 5, "rules": [SAME_SHOP, CATEGORY]},
                               ensure_ascii=False), encoding="utf-8")
    assert recommend.main([str(folder), "--spec", str(spec), "--attributes", str(file)]) == 0
    out = capsys.readouterr().out
    assert (f"규칙 전용 속성 파일: toy.csv (sha256 {hashlib.sha256(file.read_bytes()).hexdigest()[:12]}), 관계 "
            "shop_category item→aux 7줄 (묶음 밖 상품 2개), warm_colors aux→aux 2줄") in out
    assert "규칙 2개, 입력 category\n" in out
    assert recommend.main([str(folder), "--spec", str(spec), "--attributes", str(file), "--viewing", "9X1",
                           "--input", "category=B,Z"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert ", 속성 파일 " in lines[0] and lines[0].endswith("보고 있는 상품 9X1 (묶음에 없어 같은 값 상품들의 평균) "
                                                         "(산 상품 0개는 뺌)")
    assert [line.split()[1] for line in lines[2:5]] == ["0I2", "0I4", "0I3"]
    assert lines[-1] == "알림: inputs.category의 값 'Z'는 in_category의 값에 없어 무시했습니다"
    assert check_spec.main([str(spec), "--bundle", str(folder), "--attributes", str(file)]) == 0
    assert ", 속성 파일 toy.csv (sha256 " in capsys.readouterr().out
    assert check_spec.main([str(spec), "--bundle", str(folder)]) == 2   # shop_category is the file's


def test_cli_attribute_file_mistakes(folder, tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text(HEADER + "item,0I0,in_category,aux,Chairs\n", encoding="utf-8")
    assert recommend.main([str(folder), "--attributes", str(bad)]) == 2
    assert "속성 파일 오류" in capsys.readouterr().out
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"version": "1", "list_length": 5, "rules": []}), encoding="utf-8")
    assert check_spec.main([str(spec), "--bundle", str(folder), "--attributes", str(bad)]) == 2
    assert "속성 파일 오류 1개" in capsys.readouterr().out
