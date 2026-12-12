"""The rows layout (harness design 4.8), the row order file and score_items (3.6), on the tiny bundle of
fake_bundle.py.

Scores of items 0-5: U0 3, 2, 2, 0, 1, .5 (bought 0); U1 0, 1, 1, 3, 2, .5 (bought 3, 4); U2 3, 3, 3, 3, 3, 1
(bought nothing); photo (0, 3) 0, 3, 3, 9, 6, 1.5. Categories: A = 0, 1, 5; B = 2, 3, 5; item 4 has none.
Colors: 0 Cherry + White, 1 Walnut, 2 White, 3 Cherry + Walnut, 5 Brown.
"""

import json

import pytest

import check_spec
import recommend
from fake_bundle import MODEL_VERSION, write_bundle
from serving.attributes import AttributesError, load_row_order
from serving.recommender import Recommender, RequestError
from serving.spec import SpecError, check_spec as check
from test_attributes import ATTRIBUTES

ROWS = {"relation": "in_category", "size": 2}
PHOTO = {"query_vector": [0, 3], "vector_model": MODEL_VERSION}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_bundle(tmp_path_factory.mktemp("bundle") / "b")


@pytest.fixture
def rec(folder) -> Recommender:
    return Recommender.open(folder)


def order_file(tmp_path, *rows, name="rows.csv") -> str:
    path = tmp_path / name
    path.write_text("base,target,order\n" + "".join(",".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def with_spec(rec, *rules, rows=ROWS) -> Recommender:
    data = {"version": "t", "list_length": 10, "rules": list(rules)}
    if rows is not None:
        data["rows"] = rows
    rec.spec = check(data, rec.attributes)
    return rec


def rows_of(result) -> list:
    """[(value_id, [item rows])] of a rows response."""
    return [(row["value_id"], [int(it["item_id"][2:]) for it in row["items"]]) for row in result["rows"]]


def limit(name, relation, most) -> dict:
    return {"name": name, "relation": relation, "compare_to": "list", "action": "limit", "max": most}


# ---------------------------------------------------------------- the rows (4.8)

def test_one_row_per_value(rec):
    r = with_spec(rec).recommend("U0", layout="rows")                  # list 1 2 4 5 3; item 4 has no category
    assert rows_of(r) == [("category:A", [1, 5]), ("category:B", [2, 5])]   # item 5 in both; size 2
    assert [row["value"] for row in r["rows"]] == ["A", "B"] and "items" not in r
    assert [it["rank"] for it in r["rows"][1]["items"]] == [1, 2]
    assert rows_of(rec.recommend("U0", 1, layout="rows")) == [("category:A", [1]), ("category:B", [2])]   # n per row


def test_rows_go_by_their_first_items_score(rec):
    """Photo (0, 3): B's first item 3 scores 9, A's first item 1 scores 3."""
    assert rows_of(with_spec(rec).recommend(**PHOTO, layout="rows")) == [("category:B", [3, 2]), ("category:A", [1, 5])]


def test_the_row_order_file(folder, tmp_path):
    rec = Recommender.open(folder, row_order_file=order_file(
        tmp_path, ("category:A", "category:C", 0), ("category:A", "category:B", 1), ("category:A", "category:A", 2)))
    with_spec(rec)
    # U1 viewing item 0 (A): items 1, 2, 5 left; tied first scores would put A first
    assert rows_of(rec.recommend("U1", viewing_item="0I0", layout="rows")) == [("category:B", [2, 5]), ("category:A", [1, 5])]
    assert rows_of(rec.recommend("U1", layout="rows"))[0][0] == "category:A"            # no viewing item: by score
    assert rows_of(rec.recommend("U1", viewing_item="0I2", layout="rows"))[0][0] == "category:A"   # B has no order


def test_limits_count_per_row_and_the_row_relations_limit_is_not_used(rec):
    with_spec(rec, limit("카테고리당 1개", "in_category", 1), limit("색당 1개", "has_color", 1), rows={**ROWS, "size": 3})
    assert [int(it["item_id"][2:]) for it in rec.recommend("U2", 6)["items"]] == [0, 4]    # a list: both limits
    assert rows_of(rec.recommend("U2", layout="rows")) == [("category:A", [0, 1, 5]), ("category:B", [2, 3, 5])]


def test_max_rows_and_applied_rules(rec):
    boost = {"name": "B 올리기", "relation": "in_category", "compare_to": "fixed", "values": ["B"], "action": "boost",
             "level": "weak"}
    r = with_spec(rec, boost, rows={**ROWS, "max_rows": 1}).recommend("U0", layout="rows")
    assert rows_of(r) == [("category:B", [2, 5])]                     # B items gain: B's row is first now
    assert [it["applied"] for it in r["rows"][0]["items"]] == [["B 올리기"]] * 2


def test_a_viewing_item_outside_the_bundle_orders_the_rows_by_its_file_value(folder, tmp_path):
    attributes = tmp_path / "toy.csv"
    attributes.write_text(ATTRIBUTES, encoding="utf-8")
    rec = Recommender.open(folder, attributes_file=attributes,
                           row_order_file=order_file(tmp_path, ("Chairs", "Lamps", 0), ("Chairs", "Tables", 1)))
    with_spec(rec, rows={"relation": "shop_category", "size": 2})
    r = rec.recommend(viewing_item="9X1", layout="rows")              # the Chairs mean: items 0, 1 score highest
    assert rows_of(r) == [("Lamps", [5]), ("Tables", [2, 3]), ("Chairs", [0, 1])]
    rec.row_order = None
    assert [v for v, _ in rows_of(rec.recommend(viewing_item="9X1", layout="rows"))] == ["Chairs", "Tables", "Lamps"]


@pytest.mark.parametrize("rows, layout, message", [
    (None, "rows", "이 도메인의 명세에는 줄 모드\\(rows\\)가 없습니다"),
    (ROWS, "grid", "layout은 list, rows 중 하나여야 합니다: 'grid'"),
])
def test_layout_mistakes(rec, rows, layout, message):
    with pytest.raises(RequestError, match=message):
        with_spec(rec, rows=rows).recommend("U0", layout=layout)


# ---------------------------------------------------------------- the spec's rows and the row order file

def test_spec_rows(rec):
    s = with_spec(rec, rows={"relation": "in_category", "size": 6, "max_rows": 4}).spec
    assert (s.rows.relation, s.rows.size, s.rows.max_rows) == ("in_category", 6, 4)
    assert s.rows.text() == "줄 모드: in_category의 값마다 한 줄, 줄마다 6개, 최대 4줄"
    assert with_spec(rec, rows=None).spec.rows is None


@pytest.mark.parametrize("rows, message", [
    (["in_category", 6], 'rows: 객체여야 합니다'),
    ({"relation": "in_category", "size": 6, "order": "file"}, "rows.order: 모르는 키입니다 (relation, size, max_rows 중 하나)"),
    ({"relation": "in_category"}, "rows.size: 빠진 키입니다"),
    ({"relation": "pairs_with", "size": 6}, "rows.relation: 이 도메인의 상품 속성 관계가 아닙니다 ('pairs_with')"),
    ({"relation": "in_category", "size": 0}, "rows.size: 1 ~ 100의 정수여야 합니다 (0)"),
    ({"relation": "in_category", "size": 101}, "rows.size: 1 ~ 100의 정수"),
    ({"relation": "in_category", "size": True}, "rows.size: 1 ~ 100의 정수"),
    ({"relation": "in_category", "size": 6, "max_rows": 0}, "rows.max_rows: 1 이상의 정수여야 합니다 (0)"),
])
def test_spec_rows_mistakes(rec, rows, message):
    with pytest.raises(SpecError) as e:
        with_spec(rec, rows=rows)
    assert any(message in p for p in e.value.problems), e.value.problems


def test_load_row_order(rec, tmp_path):
    order = load_row_order(order_file(tmp_path, ("category:A", "category:B", 5), ("category:A", "brand:X", 0),
                                      ("category:B", "category:A", 0)), rec.attributes.aux_index)
    index = rec.attributes.aux_index
    assert order.targets == {index["category:A"]: [index["brand:X"], index["category:B"]],
                             index["category:B"]: [index["category:A"]]}
    assert len(order.label) == 12


@pytest.mark.parametrize("text, message", [
    ("base,target\n", "줄 순서 파일의 머리글이 base,target,order가 아닙니다"),
    ("base,target,order\ncategory:A,category:B\n", "줄 순서 파일 bad.csv: 2번째 줄: 칸 수가 3개가 아닙니다"),
    ("base,target,order\ncategory:A,Chairs,0\n", "2번째 줄: 묶음과 속성 파일에 없는 값 ID: Chairs"),
    ("base,target,order\ncategory:A,category:B,first\n", "2번째 줄: 순서가 0 이상의 정수가 아닙니다 ('first')"),
    ("base,target,order\ncategory:A,category:B,0\ncategory:A,category:B,1\n", "3번째 줄: 같은 기준 값과 대상 값이 앞에"),
])
def test_row_order_mistakes(rec, tmp_path, text, message):
    (tmp_path / "bad.csv").write_text(text, encoding="utf-8")
    with pytest.raises(AttributesError) as e:
        load_row_order(tmp_path / "bad.csv", rec.attributes.aux_index)
    assert any(message in p for p in e.value.problems), e.value.problems


# ---------------------------------------------------------------- score_items (3.6)

def test_score_items(rec):
    with_spec(rec, {"name": "A 빼기", "relation": "in_category", "compare_to": "fixed", "values": ["A"],
                    "action": "exclude"})                               # rules are not used
    r = rec.score_items(["0I3", "0I1", "nope", "0I0", "0I3"], user_id="U0")
    assert r["basis"] == "user_id" and r["dataset"] == "toy_v1"
    assert r["items"] == [{"item_id": "0I3", "name": "Item 3", "score": 0.0, "score01": 0.0},
                          {"item_id": "0I1", "name": "Item 1", "score": 2.0, "score01": 0.666667},
                          {"item_id": "nope", "name": None, "score": None, "score01": None},
                          {"item_id": "0I0", "name": "Item 0, red", "score": 3.0, "score01": 1.0},   # bought, scored
                          {"item_id": "0I3", "name": "Item 3", "score": 0.0, "score01": 0.0}]
    assert r["warnings"] == ["묶음에 없는 후보라 점수가 없습니다 (1개): nope"]


@pytest.mark.parametrize("candidates, request_, expected", [
    (["0I1", "0I2"], {"user_id": "U0"}, [0.5, 0.5]),                   # equal scores
    (["0I4"], {"viewing_item": "0I0"}, [0.5]),                          # one candidate
    (["0I0", "0I3"], PHOTO, [0.0, 1.0]),
    (["x", "y"], {"user_id": "U0"}, [None, None]),
])
def test_score01(rec, candidates, request_, expected):
    assert [it["score01"] for it in rec.score_items(candidates, **request_)["items"]] == expected


@pytest.mark.parametrize("candidates, request_, message", [
    ([], {"user_id": "U0"}, "candidates는 1 ~ 1,000개여야 합니다 \\(0개\\)"),
    (["0I1"] * 1001, {"user_id": "U0"}, "candidates는 1 ~ 1,000개"),
    ("0I1", {"user_id": "U0"}, "candidates는 상품 ID\\(문자열\\)의 목록"),
    (["0I1", ""], {"user_id": "U0"}, "candidates는 상품 ID"),
    (["0I1"], {}, "기준이 없습니다"),
])
def test_score_items_mistakes(rec, candidates, request_, message):
    with pytest.raises(RequestError, match=message):
        rec.score_items(candidates, **request_)


# ---------------------------------------------------------------- recommend.py, check_spec.py

def test_cli_rows(folder, tmp_path, capsys):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"version": "1", "list_length": 5, "rows": ROWS, "rules": []}), encoding="utf-8")
    order = order_file(tmp_path, ("category:A", "category:B", 0))
    assert recommend.main([str(folder), "--spec", str(spec), "--row-order", order]) == 0
    assert "줄 모드: in_category의 값마다 한 줄, 줄마다 2개. 줄 순서 파일 rows.csv (sha256 " in capsys.readouterr().out
    assert recommend.main([str(folder), "U1", "--viewing", "0I0", "--spec", str(spec), "--row-order", order, "--rows"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == "== 줄 1: B (category:B, 2개)" and lines[3].split()[1] == "0I2" and lines[5].startswith("== 줄 2: A")
    assert recommend.main([str(folder), "U1", "--spec", str(spec), "--rows", "--json"]) == 0
    assert [row["value_id"] for row in json.loads(capsys.readouterr().out)["rows"]] == ["category:A", "category:B"]
    assert recommend.main([str(folder), "U1", "--rows"]) == 2                           # no spec: no rows layout
    assert "줄 모드(rows)가 없습니다" in capsys.readouterr().out
    assert check_spec.main([str(spec), "--bundle", str(folder)]) == 0
    assert "\n줄 모드: in_category의 값마다 한 줄, 줄마다 2개\n" in capsys.readouterr().out
    bad = order_file(tmp_path, ("category:A", "Chairs", 0), name="bad.csv")
    assert recommend.main([str(folder), "--row-order", bad]) == 2
    assert "속성 파일 오류:\n  줄 순서 파일 bad.csv: 2번째 줄" in capsys.readouterr().out


def test_cli_candidates(folder, capsys):
    assert recommend.main([str(folder), "U0", "--candidates", "0I3,0I1,nope"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("기준 user_id, 규칙 없음")
    assert lines[1].split() == ["상품", "ID", "점수", "0~1", "이름"]
    assert lines[2].split() == ["0I3", "0.000000", "0.000000", "Item", "3"]
    assert lines[3].split() == ["0I1", "2.000000", "1.000000", "Item", "1"]
    assert lines[4].split() == ["nope", "없음", "없음"] and lines[5].startswith("알림: 묶음에 없는 후보")
    assert recommend.main([str(folder), "--viewing", "0I0", "--candidates", "0I1", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == [{"item_id": "0I1", "name": "Item 1", "score": 6.0,
                                                             "score01": 0.5}]
