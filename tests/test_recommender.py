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
                           "photo": FOLDIN_SPREAD}                     # no photo_spread: a mean vector's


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
