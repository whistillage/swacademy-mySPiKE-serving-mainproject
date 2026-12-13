"""Request inputs and bases (serving/request.py, harness design 3.1 - 3.4), the viewing item's rules (③, 4.5) and
recommend.py's request options, on the tiny bundle of fake_bundle.py.

Item vectors: 0 (3, 0), 1 (2, 1), 2 (2, 1), 3 (0, 3), 4 (1, 2), 5 (.5, .5). Categories: A = 0, 1, 5; B = 2, 3, 5;
item 4 has none.
"""

import json

import numpy as np
import pytest

import recommend
from fake_bundle import FOLDIN_SPREAD, MODEL_VERSION, ONE_ITEM_SPREAD, SPREAD, write_bundle
from serving.recommender import Recommender, RequestError
from serving.request import MAX_USER_ITEMS
from serving.rules import DEFAULT_LEVELS
from serving.spec import check_spec


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_bundle(tmp_path_factory.mktemp("bundle") / "b")


@pytest.fixture
def rec(folder) -> Recommender:
    return Recommender.open(folder)


def rows(result) -> list:
    return [int(it["item_id"][2:]) for it in result["items"]]          # "0I4" -> 4


def with_rules(rec, *rules) -> Recommender:
    rec.spec = check_spec({"version": "t", "list_length": 10, "rules": list(rules)}, rec.attributes)
    return rec


def rule(name, relation, compare_to, action, **more) -> dict:
    return {"name": name, "relation": relation, "compare_to": compare_to, "action": action, **more}


# ---------------------------------------------------------------- bases (3.2)

def test_user_items_alone_score_against_their_mean(rec):
    r = rec.recommend(user_items=["0I3"])                     # mean (0, 3): 0, 3, 3, 9, 6, 1.5
    assert (r["basis"], r["user_id"], rows(r)) == ("user_items", None, [4, 1, 2, 5, 0])   # item 3 counts as bought
    assert r["items"][0]["model_score"] == 6.0


def test_weights_make_a_weighted_mean(rec):
    assert rows(rec.recommend(user_items=["0I0", "0I3"])) == [1, 2, 4, 5]            # (1.5, 1.5): ties but 5
    weighted = rec.recommend(user_items=["0I0", "0I3"], user_item_weights=[1, 3])      # (.75, 2.25)
    assert rows(weighted) == [4, 1, 2, 5] and weighted["items"][0]["model_score"] == 5.25


def test_an_item_given_twice_counts_twice(rec):
    assert np.allclose(rec.basis(user_items=["0I0", "0I3", "0I3"]).vector, [1, 2])


def test_user_id_with_user_items_adds_them_to_the_bought_items(rec):
    r = rec.recommend("U0", user_items=["0I1"])               # U0's vector; bought 0 and 1
    assert (r["basis"], rows(r)) == ("user_id", [2, 4, 5, 3])
    assert rec.basis(user_id="U0", user_items=["0I1"]).purchased.tolist() == [0, 1]


def test_query_vector(rec):
    r = rec.recommend(query_vector=[0, 1], vector_model=MODEL_VERSION)                 # 0, 1, 1, 3, 2, .5
    assert (r["basis"], rows(r)) == ("query_vector", [3, 4, 1, 2, 5, 0])
    with_cart = rec.recommend(query_vector=[0, 1], vector_model=MODEL_VERSION, user_items=["0I3"])
    assert (with_cart["basis"], rows(with_cart)) == ("query_vector", [4, 1, 2, 5, 0])   # the cart is ①


def test_viewing_item_alone_scores_against_its_vector_and_is_left_out(rec):
    r = rec.recommend(viewing_item="0I1")                     # (2, 1): 6, 5, 5, 3, 4, 1.5
    assert (r["basis"], r["viewing_item"], rows(r)) == ("viewing_item", "0I1", [0, 2, 4, 3, 5])


def test_the_viewing_item_is_left_out_with_any_basis(rec):
    assert rows(rec.recommend("U0", viewing_item="0I2")) == [1, 4, 5, 3]                 # U0: 1 2 4 5 3
    assert rows(rec.recommend(user_items=["0I3"], viewing_item="0I4")) == [1, 2, 5, 0]


def test_the_viewing_item_is_left_out_even_when_bought_items_stay(rec):
    rec.spec = check_spec({"version": "t", "list_length": 10, "exclude_purchased": False, "rules": []},
                          rec.attributes)
    assert rows(rec.recommend("U0", viewing_item="0I1")) == [0, 2, 4, 5, 3]


def test_user_items_not_in_the_bundle_are_left_out_with_a_warning(rec):
    r = rec.recommend(user_items=["0I3", "nope", "gone"], user_item_weights=[1, 5, 5])
    assert rows(r) == [4, 1, 2, 5, 0]
    assert r["warnings"] == ["묶음에 없는 상품이라 user_items에서 뺐습니다 (2개): nope, gone"]
    assert rows(rec.recommend(user_items=["nope"], viewing_item="0I1")) == [0, 2, 4, 3, 5]   # as if not given


def test_a_long_warning_names_ten(rec):
    missing = [f"x{k}" for k in range(12)]
    assert rec.recommend("U0", user_items=missing)["warnings"] == [
        "묶음에 없는 상품이라 user_items에서 뺐습니다 (12개): " + ", ".join(missing[:10]) + " 외 2개"]


@pytest.mark.parametrize("request_, message", [
    ({}, "기준이 없습니다: user_id, user_items, query_vector, viewing_item 중 하나는 있어야 합니다"),
    ({"user_items": []}, "기준이 없습니다: user_id"),
    ({"user_items": ["nope"]}, "기준이 없습니다: user_items의 상품이 모두 묶음에 없습니다"),
    ({"user_id": "U9"}, "학습 데이터에 없는 사용자입니다: U9. 새 사용자는 user_items로"),
    ({"user_id": ""}, "user_id는 비어 있지 않은 문자열"),
    ({"user_id": "U0", "query_vector": [0, 1], "vector_model": MODEL_VERSION}, "user_id와 query_vector는 함께"),
    ({"query_vector": [0, 1]}, "vector_model이 없습니다"),
    ({"query_vector": [0, 1], "vector_model": "other"}, r"query_vector를 만든 모델\(other\)이"),
    ({"query_vector": [0, 1, 2], "vector_model": MODEL_VERSION}, r"query_vector의 길이\(3\)가 이 도메인의 차원\(2\)"),
    ({"query_vector": [0, float("nan")], "vector_model": MODEL_VERSION}, "유한하지 않은 값"),
    ({"query_vector": [0, "1"], "vector_model": MODEL_VERSION}, "query_vector는 수의 목록"),
    ({"query_vector": [0, True], "vector_model": MODEL_VERSION}, "query_vector는 수의 목록"),
    ({"user_id": "U0", "vector_model": MODEL_VERSION}, "vector_model은 query_vector와 함께"),
    ({"user_id": "U0", "user_item_weights": [1]}, "user_item_weights는 user_items와 함께"),
    ({"user_items": ["0I1", "0I2"], "user_item_weights": [1]}, r"user_item_weights의 개수\(1\)가 user_items\(2\)"),
    ({"user_items": ["0I1"], "user_item_weights": [0]}, "0보다 큰 유한한 수"),
    ({"user_items": ["0I1"], "user_item_weights": [float("inf")]}, "0보다 큰 유한한 수"),
    ({"user_items": ["0I1"], "user_item_weights": ["2"]}, "user_item_weights는 수의 목록"),
    ({"user_items": "0I1"}, "user_items는 상품 ID"),
    ({"user_items": ["0I1", 3]}, "user_items는 상품 ID"),
    ({"user_items": ["0I1"] * (MAX_USER_ITEMS + 1)}, f"user_items가 너무 많습니다 \\(501개\\). {MAX_USER_ITEMS}개까지"),
    ({"viewing_item": "nope"}, r"묶음에도 규칙 전용 속성 파일에도 없는 상품입니다 \(viewing_item\): nope"),
    ({"user_id": "U0", "inputs": ["pregnant"]}, "inputs는 이름 → 값 목록의 객체"),
    ({"user_id": "U0", "inputs": {"Pregnancy": ["pregnant"]}}, "inputs의 이름은 영어 소문자로 시작하고"),
    ({"user_id": "U0", "inputs": {"pregnancy": [""]}}, "inputs.pregnancy는 비어 있지 않은 문자열의 목록"),
    ({"user_id": "U0", "inputs": {"pregnancy": [1]}}, "inputs.pregnancy는 비어 있지 않은 문자열의 목록"),
    ({"user_id": "U0", "inputs": {"pregnancy": ["x"] * 101}}, r"inputs.pregnancy의 값이 너무 많습니다 \(101개\)"),
    ({"user_id": "U0", "viewing_item": ""}, "viewing_item은 비어 있지 않은"),
])
def test_bad_requests(rec, request_, message):
    with pytest.raises(RequestError, match=message):
        rec.recommend(**request_)


# ---------------------------------------------------------------- the spread of each basis (3.4)

@pytest.mark.parametrize("request_, spread", [
    ({"user_id": "U1"}, SPREAD),
    ({"user_items": ["0I3"]}, FOLDIN_SPREAD),
    ({"query_vector": [0, 3], "vector_model": MODEL_VERSION}, FOLDIN_SPREAD),
    ({"viewing_item": "0I3"}, ONE_ITEM_SPREAD),
])
def test_rule_degrees_use_the_spread_of_the_basis(rec, request_, spread):
    """The B items 2, 3 (and 5) gain weak x the basis's spread; item 2 scores 1 for U1 and 3 for (0, 3)."""
    with_rules(rec, rule("B 올리기", "in_category", "fixed", "boost", values=["B"], level="weak"))
    r = rec.recommend(**request_)
    item2 = next(it for it in r["items"] if it["item_id"] == "0I2")
    assert item2["score"] == pytest.approx(item2["model_score"] + DEFAULT_LEVELS["weak"] * spread)


# ---------------------------------------------------------------- ③ the viewing item's values (4.1, 4.5)

SAME_CATEGORY = ("in_category", "viewing")


def test_exclude_the_viewing_items_category(rec):
    with_rules(rec, rule("같은 카테고리 빼기", *SAME_CATEGORY, "exclude"))
    assert rows(rec.recommend(viewing_item="0I1")) == [2, 4, 3]          # A: 0 and 5 go; 4 has no category
    with_rules(rec, rule("같은 카테고리 빼기", *SAME_CATEGORY, "exclude", if_missing="exclude"))
    assert rows(rec.recommend(viewing_item="0I1")) == [2, 3]


def test_keep_the_viewing_items_category(rec):
    with_rules(rec, rule("같은 카테고리만", *SAME_CATEGORY, "keep"))
    r = rec.recommend("U0", viewing_item="0I2")                         # B: 3 and 5 stay, and 4 (no category)
    assert rows(r) == [4, 5, 3] and [it["applied"] for it in r["items"]] == [[], ["같은 카테고리만"], ["같은 카테고리만"]]


@pytest.mark.parametrize("request_, expected", [
    ({"user_id": "U0"}, [1, 2, 4, 5, 3]),                              # no viewing item
    ({"viewing_item": "0I4"}, [3, 1, 2, 0, 5]),                         # item 4 has no category
])
def test_viewing_rules_are_left_out_with_nothing_to_compare(rec, request_, expected):
    with_rules(rec, rule("같은 카테고리 빼기", *SAME_CATEGORY, "exclude", if_missing="exclude"),
               rule("같은 카테고리 앞으로", *SAME_CATEGORY, "front"))
    r = rec.recommend(**request_)
    assert rows(r) == expected and all(it["applied"] == [] for it in r["items"])


def test_purchased_rules_are_left_out_for_a_viewing_item_alone(rec):
    with_rules(rec, rule("산 카테고리 빼기", "in_category", "purchased", "exclude", if_missing="exclude"))
    assert rows(rec.recommend(viewing_item="0I1")) == [0, 2, 4, 3, 5]   # nothing bought: item 4 stays too


# ---------------------------------------------------------------- recommend.py

def test_cli_items_and_viewing(folder, capsys):
    assert recommend.main([str(folder), "--items", "0I0,0I3", "--weights", "1,3", "--viewing", "0I4", "-n", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("상품 목록의 가중 평균 (산 상품 2개는 뺌, 보고 있는 상품 0I4은 뺌)")
    assert [line.split()[1] for line in lines[2:]] == ["0I1", "0I2", "0I5"]


def test_cli_vector_and_warning(folder, capsys):
    assert recommend.main([str(folder), "--vector", "0,1", "--vector-model", MODEL_VERSION,
                           "--items", "nope", "-n", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "사진 벡터 (산 상품 0개는 뺌)" in lines[0]
    assert [line.split()[1] for line in lines[2:4]] == ["0I3", "0I4"]
    assert lines[4] == "알림: 묶음에 없는 상품이라 user_items에서 뺐습니다 (1개): nope"


def test_cli_json_request(folder, capsys):
    assert recommend.main([str(folder), "U3", "--viewing", "0I0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == Recommender.open(folder).recommend("U3", viewing_item="0I0")


def test_cli_request_errors(folder, capsys):
    assert recommend.main([str(folder), "--viewing", "nope"]) == 2
    assert recommend.main([str(folder), "--vector", "0,1"]) == 2
    out = capsys.readouterr().out
    assert "오류: 묶음에도 규칙 전용 속성 파일에도 없는 상품입니다 (viewing_item): nope" in out
    assert "오류: vector_model이 없습니다" in out


def test_cli_check_shows_every_spread(folder, capsys):
    assert recommend.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert ("점수 폭 (1위와 20위 차이의 중앙값): 학습된 사용자 1.562, 상품 목록 평균 4.500, 상품 하나 4.500, "
            "사진 벡터 4.500, 비슷한 상품 (코사인) 0.553. 사진 벡터는 상품 목록 평균의 폭") in out
    assert "규칙 전용 속성 파일: 없음" in out
    assert recommend.main([str(folder), "--photo-spread", "0.7"]) == 0
    assert "사진 벡터 0.700, 비슷한 상품 (코사인) 0.553. 사진 벡터는 서버 설정값" in capsys.readouterr().out
