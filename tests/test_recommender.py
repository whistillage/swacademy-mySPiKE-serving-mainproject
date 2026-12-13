"""serving/recommender.py and recommend.py on the tiny bundle of fake_bundle.py."""

import json

import numpy as np
import pytest

import recommend
from fake_bundle import FOLDIN_SPREAD, ITEM_IDS, ITEMS, ONE_ITEM_SPREAD, RANKINGS, SPREAD, USERS, write_bundle
from serving.recommender import Recommender, RequestError
from serving.request import trained_basis
from serving.spec import EMPTY


@pytest.fixture
def rec(tmp_path) -> Recommender:
    return Recommender.open(write_bundle(tmp_path / "b"))


def test_scores_are_float64_dots_of_the_float32_vectors(rec):
    for u in range(len(USERS)):
        assert np.array_equal(rec.scores(u), ITEMS.astype(np.float64) @ USERS[u].astype(np.float64))


def test_ranking_leaves_bought_items_out_and_breaks_ties_by_row(rec):
    assert [[i for i, *_ in rec.rank(trained_basis(rec.bundle, u), EMPTY, 10)] for u in range(len(USERS))] == RANKINGS


def test_score_spread(rec):
    assert rec.spread == SPREAD
    assert rec.spreads == {"trained": SPREAD, "foldin": FOLDIN_SPREAD, "one_item": ONE_ITEM_SPREAD,
                           "similar": pytest.approx(1 - 5 ** -0.5),     # U3's item 1: 1 (item 2) - 1/√5 (item 3)
                           "photo": FOLDIN_SPREAD}                     # no photo_spread: a mean vector's


# ---------------------------------------------------------------- purpose similar (9-8)

def test_similar_items_by_cosine(rec):
    """Unit vectors: item 0 (1, 0); 1 and 2 (2, 1)/√5; 3 (0, 1); 4 (1, 2)/√5; 5 (1, 1)/√2."""
    out = rec.recommend(user_items=["0I0"], n=3, purpose="similar")
    assert out["basis"] == "similar" and out["user_id"] is None
    assert [(x["item_id"], round(x["score"], 4)) for x in out["items"]] == [("0I1", 0.8944), ("0I2", 0.8944),
                                                                             ("0I5", 0.7071)]
    assert [x["item_id"] for x in rec.recommend(viewing_item="0I3", n=2, purpose="similar")["items"]] == ["0I4", "0I5"]
    both = rec.recommend(user_items=["0I0", "0I3", "9X9"], n=10, purpose="similar")   # the mean of (1, 0) and (0, 1)
    assert [x["item_id"] for x in both["items"]] == ["0I5", "0I1", "0I2", "0I4"]       # the given ones left out
    assert "9X9" in both["warnings"][0]


def test_similar_counts_nothing_as_bought(rec):
    basis = rec.basis("similar", user_items=["0I0", "0I1"])
    assert basis.purchased.size == 0 and basis.viewing is None and basis.dropped.tolist() == [0, 1]
    assert basis.spread_kind == "similar" and basis.cosine
    assert rec.basis(user_items=["0I0", "0I1"]).purchased.tolist() == [0, 1]           # recommend: bought


@pytest.mark.parametrize("request_, message", [
    ({"user_items": ["0I0"], "viewing_item": "0I1"}, "user_items나 viewing_item 중 하나만"),
    ({}, "user_items나 viewing_item 중 하나만"),
    ({"user_id": "U0", "user_items": ["0I0"]}, "user_items나 viewing_item만 줍니다 (뺄 것: user_id)"),
    ({"user_items": ["0I0"], "user_item_weights": [1.0]}, "뺄 것: user_item_weights"),
    ({"viewing_item": "9X9"}, "묶음에 없는 상품입니다 (viewing_item): 9X9"),
    ({"user_items": ["9X9"]}, "기준이 없습니다"),
])
def test_similar_mistakes(rec, request_, message):
    with pytest.raises(RequestError, match=message.replace("(", r"\(").replace(")", r"\)")):
        rec.recommend(purpose="similar", **request_)


def test_an_unknown_purpose(rec):
    with pytest.raises(RequestError, match="purpose는 recommend, similar, raw 중 하나여야 합니다"):
        rec.recommend("U0", purpose="alike")


def test_recommend(rec):
    assert rec.recommend("U0", 3) == {
        "dataset": "toy_v1", "model_version": "20261206-000000_spike", "spec_version": "none",
        "attributes_version": None, "user_id": "U0",
        "basis": "user_id", "viewing_item": None,
        "items": [{"rank": 1, "item_id": "0I1", "name": "Item 1", "score": 2.0, "model_score": 2.0, "applied": []},
                  {"rank": 2, "item_id": "0I2", "name": "Item 2", "score": 2.0, "model_score": 2.0, "applied": []},
                  {"rank": 3, "item_id": "0I4", "name": "Item 4", "score": 1.0, "model_score": 1.0, "applied": []}],
        "warnings": []}


def test_fewer_items_left_than_n(rec):
    assert [it["item_id"] for it in rec.recommend("U1", 100)["items"]] == [ITEM_IDS[i] for i in RANKINGS[1]]


@pytest.mark.parametrize("user, n, message", [
    ("nobody", 10, "학습 데이터에 없는 사용자입니다: nobody"),
    ("U0", 0, "n은 1 ~ 100"), ("U0", 101, "n은 1 ~ 100"), ("U0", True, "n은 1 ~ 100"), ("U0", 2.0, "n은 1 ~ 100"),
])
def test_bad_request(rec, user, n, message):
    with pytest.raises(RequestError, match=message):
        rec.recommend(user, n)


# ---------------------------------------------------------------- recommend.py

def test_cli_check(tmp_path, capsys):
    assert recommend.main([str(write_bundle(tmp_path / "b"))]) == 0
    out = capsys.readouterr().out
    assert "데이터 toy_v1, 모델 20261206-000000_spike (사용자 4명, 상품 6개, 2차원)" in out
    assert "확인 통과" in out and "자체 점검 (사용자 2명, sample_scores.csv 4행)" in out


def test_cli_user(tmp_path, capsys):
    assert recommend.main([str(write_bundle(tmp_path / "b")), "U3", "-n", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "사용자 U3 (산 상품 1개는 뺌)" in lines[0]
    assert [line.split()[:3] for line in lines[2:]] == [["1", "0I0", "1.500000"], ["2", "0I2", "1.250000"]]
    assert lines[2].endswith("Item 0, red")


def test_cli_json(tmp_path, capsys):
    folder = write_bundle(tmp_path / "b")
    assert recommend.main([str(folder), "U2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == Recommender.open(folder).recommend("U2", 10)


def test_cli_errors(tmp_path, capsys):
    folder = write_bundle(tmp_path / "b")
    assert recommend.main([str(folder), "nobody"]) == 2
    assert recommend.main([str(folder), "U0", "-n", "0"]) == 2
    assert recommend.main([str(tmp_path)]) == 3                          # not a bundle
    out = capsys.readouterr().out
    assert "오류: 학습 데이터에 없는 사용자입니다" in out and "묶음 오류: 서빙 묶음 폴더가 아니거나" in out
