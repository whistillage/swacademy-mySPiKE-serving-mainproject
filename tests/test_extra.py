"""The interior site's needs (9-9) on the tiny bundle of fake_bundle.py: score-only extra items (serving/extra.py,
tools/make_extra_items.py), score_items purpose similar, recommend purpose raw, similar_users.

The extra items: 0X0 (2, 2) and 0X1 (0, 4), after the bundle's six items (rows 6 and 7 of what score_items sees).
"""

import csv
import json

import numpy as np
import pytest

from fake_bundle import EXTRA, ITEM_IDS, ITEMS, MODEL_VERSION, replace, write_bundle, write_extra
from serving.bundle import BundleError
from serving.extra import load_extra
from serving.recommender import Recommender, RequestError
from tools import make_extra_items

SQ = 2 ** -0.5


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("extra")
    write_bundle(f / "b")
    write_extra(f / "x")
    return f


@pytest.fixture(scope="module")
def rec(folder):
    return Recommender.open(folder / "b", extra_folder=folder / "x")


@pytest.fixture(scope="module")
def plain(folder):
    return Recommender.open(folder / "b")


def scores(out) -> list:
    return [(it["item_id"], it["score"]) for it in out["items"]]


# ---------------------------------------------------------------- the extra items folder

def test_load_extra(rec):
    x = rec.extra
    assert x.item_ids == ["0X0", "0X1"] and x.item_names == ["Extra 0", "Extra 1"] and x.method == "test"
    assert np.array_equal(x.vectors, EXTRA.astype(np.float64))
    assert rec.scoring.item_ids == ITEM_IDS + ["0X0", "0X1"] and rec.scoring.item_rows["0X1"] == 7
    assert rec.bundle.item_ids == ITEM_IDS and len(rec.unit_items) == 6        # recommend stays on the bundle
    assert rec.scoring.purchases is rec.bundle.purchases


@pytest.mark.parametrize("changes, message", [
    ({"baseModelVersion": "other"}, f"추가 상품의 모델(other)이 묶음의 모델({MODEL_VERSION})과 다릅니다"),
    ({"dim": 3}, "추가 상품의 차원(3)이 묶음의 차원(2)과 다릅니다"),
    ({"kind": "bundle"}, "kind·formatVersion이 extra_items·1가 아닙니다"),
    ({"rows": 3}, "item_emb.f32의 크기"),
    ({"rows": 0}, "rows가 양의 정수가 아닙니다"),
    ({"sha256": {}}, "item_emb.f32의 sha256이 manifest.json과 다릅니다"),
])
def test_a_bad_extra_folder(tmp_path, plain, changes, message):
    with pytest.raises(BundleError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_extra(write_extra(tmp_path / "x", **changes), plain.bundle)


def test_an_extra_item_the_bundle_holds(tmp_path, plain):
    with pytest.raises(BundleError, match=r"추가 상품 중 묶음에 이미 있는 상품이 있습니다 \(1개\): 0I3"):
        load_extra(write_extra(tmp_path / "x", ids=["0X0", "0I3"]), plain.bundle)


def test_a_changed_extra_file(tmp_path, plain):
    x = write_extra(tmp_path / "x")
    replace(x, "items.csv", "Extra 1", "Extra one", keep_hash=True)
    with pytest.raises(BundleError, match="items.csv의 sha256이 manifest.json과 다릅니다"):
        load_extra(x, plain.bundle)
    with pytest.raises(BundleError, match="추가 상품 폴더가 아니거나 manifest.json이 없습니다"):
        load_extra(tmp_path / "none", plain.bundle)


# ---------------------------------------------------------------- score_items

def test_score_items_covers_the_extra_items(rec, plain):
    out = rec.score_items(["0X1", "0I0", "0X0", "nope"], user_id="U0")                 # U0 = (1, 0)
    assert [(it["item_id"], it["name"], it["score"], it["score01"]) for it in out["items"]] == [
        ("0X1", "Extra 1", 0.0, 0.0), ("0I0", "Item 0, red", 3.0, 1.0), ("0X0", "Extra 0", 2.0, 0.666667),
        ("nope", None, None, None)]
    assert out["warnings"] == ["묶음에 없는 후보라 점수가 없습니다 (1개): nope"]
    assert plain.score_items(["0X0"], user_id="U0")["items"][0]["score"] is None       # no extra folder


def test_extra_items_count_in_user_items(rec):
    """The site's member taste: the mean of the saved items, extra ones too: (2, 2) and (3, 0) -> (2.5, 1)."""
    out = rec.score_items(["0I3", "0X1", "0I0"], user_items=["0X0", "0I0"])
    assert scores(out) == [("0I3", 3.0), ("0X1", 4.0), ("0I0", 7.5)] and out["basis"] == "user_items"


def test_score_items_purpose_similar(rec):
    """The site's dining "어울림": cosines to the viewing item, which may be an extra item too."""
    out = rec.score_items(["0X0", "0X1", "0I4", "0I0"], viewing_item="0I0", purpose="similar")
    assert scores(out) == [("0X0", round(SQ, 6)), ("0X1", 0.0), ("0I4", round(5 ** -0.5, 6)), ("0I0", 1.0)]
    assert out["basis"] == "similar"
    assert scores(rec.score_items(["0I3", "0I0"], viewing_item="0X1", purpose="similar")) == [("0I3", 1.0),
                                                                                              ("0I0", 0.0)]
    # several items: the unit vector . the mean of theirs, (.5, .5) (as recommend's purpose similar; one item: cosine)
    out = rec.score_items(["0I4"], user_items=["0I0", "0I3"], purpose="similar")
    assert scores(out) == [("0I4", round(1.5 / 5 ** 0.5, 6))]


@pytest.mark.parametrize("request_, message", [
    ({"user_id": "U0", "purpose": "raw"}, "score_items의 purpose는 recommend, similar 중 하나여야 합니다: 'raw'"),
    ({"user_id": "U0", "purpose": "similar"}, "purpose similar에는 user_items나 viewing_item만 줍니다 (뺄 것: user_id)"),
    ({"viewing_item": "nope", "purpose": "similar"}, "묶음에 없는 상품입니다 (viewing_item): nope"),
])
def test_score_items_purpose_mistakes(rec, request_, message):
    with pytest.raises(RequestError) as e:
        rec.score_items(["0I0"], **request_)
    assert str(e.value) == message


# ---------------------------------------------------------------- recommend purpose raw

def test_raw_is_the_model_order(rec):
    """U0 (1, 0) bought 0I0: 2, 2, 2 (rows 1, 2, 6), 1, 0.5, 0, 0 (rows 3, 7)."""
    out = rec.recommend("U0", 10, purpose="raw")
    assert [it["item_id"] for it in out["items"]] == ["0I1", "0I2", "0X0", "0I4", "0I5", "0I3", "0X1"]
    assert all(it["score"] == it["model_score"] and it["applied"] == [] for it in out["items"])
    assert out["spec_version"] == "none" and out["basis"] == "user_id" and out["warnings"] == []
    assert out["items"][2] == {"rank": 3, "item_id": "0X0", "name": "Extra 0", "score": 2.0, "model_score": 2.0,
                               "applied": []}
    u1 = rec.recommend("U1", 3, purpose="raw", viewing_item="0X1")      # U1 (0, 1) bought 0I3, 0I4; 0X1 on screen
    assert [it["item_id"] for it in u1["items"]] == ["0X0", "0I1", "0I2"]


def test_raw_skips_the_rules(folder):
    spec = folder / "front.json"
    spec.write_text(json.dumps({"version": "1", "list_length": 2, "rules": [
        {"name": "X 앞으로", "relation": "by_brand", "compare_to": "fixed", "values": ["X"], "action": "front"}]}),
        encoding="utf-8")
    r = Recommender.open(folder / "b", spec)
    assert [it["item_id"] for it in r.recommend("U0")["items"]] == ["0I4", "0I1"]
    raw = r.recommend("U0", purpose="raw", inputs={"tone": ["warm"]})            # n: the spec's list_length
    assert [it["item_id"] for it in raw["items"]] == ["0I1", "0I2"] and raw["spec_version"] == "none"
    assert raw["warnings"] == ["purpose raw는 규칙을 쓰지 않아 무시했습니다: tone"]


def test_raw_takes_up_to_300(rec, plain):
    assert len(plain.recommend("U2", 300, purpose="raw")["items"]) == 6
    with pytest.raises(RequestError, match=r"n은 1 ~ 300 사이의 정수여야 합니다 \(purpose raw\): 301"):
        rec.recommend("U0", 301, purpose="raw")
    with pytest.raises(RequestError, match="n은 1 ~ 100 사이의 정수여야 합니다: 101"):
        rec.recommend("U0", 101)
    with pytest.raises(RequestError, match="purpose raw는 규칙이 없어 줄을 나누지 않습니다"):
        rec.recommend("U0", purpose="raw", layout="rows")


def test_recommend_keeps_to_the_bundle(rec):
    assert "0X0" not in [it["item_id"] for it in rec.recommend("U0", 10)["items"]]
    with pytest.raises(RequestError, match="user_items의 상품이 모두 묶음에 없습니다"):
        rec.recommend(user_items=["0X0"])
    with pytest.raises(RequestError, match=r"묶음에 없는 상품입니다 \(viewing_item\): 0X0"):
        rec.recommend(viewing_item="0X0", purpose="similar")


# ---------------------------------------------------------------- similar_users

def test_similar_users(rec):
    """U0 (1, 0): U3 (.5, .25) 2/√5, U2 (1, 1) 1/√2, U1 (0, 1) 0."""
    out = rec.similar_users("U0")
    assert out == {"dataset": "toy_v1", "model_version": MODEL_VERSION, "user_id": "U0",
                   "users": [{"user_id": "U3", "cosine": round(2 / 5 ** 0.5, 6)},
                             {"user_id": "U2", "cosine": round(SQ, 6)}, {"user_id": "U1", "cosine": 0.0}]}
    assert [u["user_id"] for u in rec.similar_users("U1", 2)["users"]] == ["U2", "U3"]


@pytest.mark.parametrize("user, n, message", [
    ("U9", None, "학습 데이터에 없는 사용자입니다: U9"), ("", None, "user_id는 비어 있지 않은 문자열이어야 합니다"),
    ("U0", 0, "n은 1 ~ 100 사이의 정수여야 합니다: 0"), ("U0", 101, "n은 1 ~ 100 사이의 정수여야 합니다: 101"),
    ("U0", True, "n은 1 ~ 100 사이의 정수여야 합니다: True"),
])
def test_similar_users_mistakes(rec, user, n, message):
    with pytest.raises(RequestError) as e:
        rec.similar_users(user, n)
    assert str(e.value) == message


# ---------------------------------------------------------------- tools/make_extra_items.py

def write_source(folder, vectors=None, ids=None):
    """A site model file: the bundle's items then the extra ones, as the interior site's room file is."""
    folder.mkdir()
    ids = ids or ITEM_IDS + ["0X0", "0X1"]
    vectors = np.vstack([ITEMS, EXTRA]) if vectors is None else vectors
    np.asarray(vectors, dtype="<f4").tofile(folder / "item_emb.f32")
    (folder / "item_ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({
        "modelVersion": MODEL_VERSION + "+photo", "dim": 2, "score": "dot", "normalized": False,
        "items": {"vectors": "item_emb.f32", "ids": "item_ids.txt", "rows": len(ids)},
        "projected": {"note": "사진 글 투영"}}), encoding="utf-8")
    return folder


def write_names(file, skip=()):
    with open(file, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "name", "title"])
        w.writerows([i, f"N {i}", "t"] for i in ITEM_IDS + ["0X0", "0X1"] if i not in skip)
    return file


def make(folder, tmp_path, source, names):
    return make_extra_items.main(["--bundle", str(folder / "b"), "--source", str(source), "--names", str(names),
                                  "-o", str(tmp_path / "out"), "--method", "사진 글 투영"])


def test_make_extra_items(folder, tmp_path, plain):
    assert make(folder, tmp_path, write_source(tmp_path / "src"), write_names(tmp_path / "n.csv")) == 0
    x = load_extra(tmp_path / "out", plain.bundle)
    assert x.item_ids == ["0X0", "0X1"] and x.item_names == ["N 0X0", "N 0X1"]
    assert np.array_equal(x.vectors, EXTRA.astype(np.float64))
    m = x.manifest
    assert (m["baseModelVersion"], m["rows"], m["method"]) == (MODEL_VERSION, 2, "사진 글 투영")
    assert m["source"]["manifest"]["projected"] == {"note": "사진 글 투영"}
    assert m["source"]["bundleRowsChecked"] == 6 and m["source"]["maxDiff"] == 0.0


@pytest.mark.parametrize("case, message", [
    ("changed", "원본의 묶음 상품 벡터가 묶음과 다릅니다"),
    ("unnamed", "이름 파일에 없는 추가 상품 (1개): 0X1"),
    ("no_bundle_items", "원본에 묶음 상품이 0개뿐입니다"),
    ("no_extra", "원본에 묶음 밖의 상품이 없습니다"),
    ("exists", "이미 있는 폴더입니다"),
])
def test_make_extra_items_refuses(folder, tmp_path, capsys, case, message):
    vectors, ids, skip = None, None, ()
    if case == "changed":
        vectors = np.vstack([ITEMS, EXTRA]) + np.array([[0, 0]] * 5 + [[0, 0.01]] + [[0, 0]] * 2)
    elif case == "unnamed":
        skip = ("0X1",)
    elif case == "no_bundle_items":
        vectors, ids = EXTRA, ["0X0", "0X1"]
    elif case == "no_extra":
        vectors, ids = ITEMS, ITEM_IDS
    elif case == "exists":
        (tmp_path / "out").mkdir()
    assert make(folder, tmp_path, write_source(tmp_path / "src", vectors, ids),
                write_names(tmp_path / "n.csv", skip)) == 2
    assert message in capsys.readouterr().err
    assert case == "exists" or not (tmp_path / "out").exists()
