"""The rules (design 4.2) on the tiny bundle of fake_bundle.py (see its table of scores and attributes).

User U0 bought item 0 (category A). Its scores for items 0-5 are 3, 2, 2, 0, 1, 0.5; with no rules its list is
1 2 4 5 3. Items with category A: 0, 1, 5; with B: 2, 3, 5; no category: 4; brand X: 4.
"""

import pytest

from fake_bundle import SPREAD, write_bundle
from serving.recommender import Recommender
from serving.rules import DEFAULT_LEVELS
from serving.spec import check_spec


@pytest.fixture(scope="module")
def rec(tmp_path_factory) -> Recommender:
    return Recommender.open(write_bundle(tmp_path_factory.mktemp("bundle") / "b"))


def rule(name, relation, compare_to, action, **more) -> dict:
    return {"name": name, "relation": relation, "compare_to": compare_to, "action": action, **more}


def run(rec, *rules, user="U0", n=10, **top) -> list:
    rec.spec = check_spec({"version": "t", "list_length": 10, "rules": list(rules), **top}, rec.attributes)
    return rec.recommend(user, n)["items"]


def rows(items) -> list:
    return [int(it["item_id"][2:]) for it in items]                    # "0I4" -> 4


BOUGHT_A = ("in_category", "purchased")                                # U0's bought item 0 is in category A


@pytest.mark.parametrize("action, missing, expected", [
    ("exclude", "skip", [2, 4, 3]),          # A items go; item 4 (no category) stays
    ("exclude", "exclude", [2, 3]),          # and item 4 goes too: fewer than n left
    ("keep", "skip", [1, 4, 5]),             # only A items stay, and item 4
    ("keep", "exclude", [1, 5]),
])
def test_exclude_and_keep(rec, action, missing, expected):
    assert rows(run(rec, rule("r", *BOUGHT_A, action, if_missing=missing))) == expected


def test_keep_names_the_rule_on_the_items_it_kept(rec):
    items = run(rec, rule("A만", *BOUGHT_A, "keep"))
    assert [it["applied"] for it in items] == [["A만"], [], ["A만"]]        # items 1, 4 (no category), 5


@pytest.mark.parametrize("values", [["category:B"], ["B"]])          # an aux_id or the exact name
def test_front(rec, values):
    items = run(rec, rule("B 앞으로", "in_category", "fixed", "front", values=values))
    assert rows(items) == [2, 5, 3, 1, 4]                              # item 5 has A and B: it matches
    assert [it["applied"] for it in items] == [["B 앞으로"]] * 3 + [[], []]


def test_front_with_two_values(rec):
    assert rows(run(rec, rule("A, B 앞으로", "in_category", "fixed", "front", values=["A", "B"]))) == [1, 2, 5, 3, 4]


def test_the_upper_front_rule_goes_first(rec):
    x, b = rule("X", "by_brand", "fixed", "front", values=["X"]), rule("B", "in_category", "fixed", "front", values=["B"])
    assert rows(run(rec, x, b)) == [4, 2, 5, 3, 1]
    assert rows(run(rec, b, x)) == [2, 5, 3, 4, 1]


def test_boost(rec):
    strong = run(rec, rule("X 올리기", "by_brand", "fixed", "boost", values=["X"], level="very_strong"))
    assert rows(strong) == [4, 1, 2, 5, 3]
    assert strong[0] == {"rank": 1, "item_id": "0I4", "name": "Item 4",
                         "score": 1 + DEFAULT_LEVELS["very_strong"] * SPREAD, "model_score": 1.0, "applied": ["X 올리기"]}
    weak = run(rec, rule("X 올리기", "by_brand", "fixed", "boost", values=["X"], level="weak"))
    assert rows(weak) == [1, 2, 4, 5, 3] and weak[2]["score"] == 1 + DEFAULT_LEVELS["weak"] * SPREAD   # not past a 2


def test_a_spec_can_change_the_levels(rec):
    weak = run(rec, rule("X 올리기", "by_brand", "fixed", "boost", values=["X"], level="weak"),
               levels={"weak": 0.7, "strong": 0.9})
    assert rows(weak) == [4, 1, 2, 5, 3] and weak[0]["score"] == 1 + 0.7 * SPREAD                 # now past the 2s
    assert rec.spec.levels == {"weak": 0.7, "strong": 0.9, "very_strong": DEFAULT_LEVELS["very_strong"]}


def test_boosts_add_up(rec):
    items = run(rec, rule("약하게", "by_brand", "fixed", "boost", values=["X"], level="weak"),
                rule("강하게", "by_brand", "fixed", "boost", values=["X"], level="strong"))
    assert items[2]["score"] == pytest.approx(1 + (DEFAULT_LEVELS["weak"] + DEFAULT_LEVELS["strong"]) * SPREAD)
    assert items[2]["applied"] == ["약하게", "강하게"]


def test_penalize(rec):
    items = run(rec, rule("A 내리기", *BOUGHT_A, "penalize", level="strong"))
    assert rows(items) == [2, 1, 4, 3, 5]
    down = DEFAULT_LEVELS["strong"] * SPREAD
    assert (items[1]["score"], items[4]["score"]) == (2 - down, 0.5 - down)


@pytest.mark.parametrize("most, missing, expected", [
    (1, "skip", [1, 2, 4]),        # 1 (A), 2 (B), 4 (no category, not counted); 5 (A, B) and 3 (B) are over
    (2, "skip", [1, 2, 4, 5]),     # then 3 (B) is over: B has 2 and 5
    (1, "exclude", [1, 2]),
])
def test_limit(rec, most, missing, expected):
    assert rows(run(rec, rule("카테고리당", "in_category", "list", "limit", max=most, if_missing=missing))) == expected


def test_limit_applies_last_wherever_it_is_written(rec):
    front = rule("B 앞으로", "in_category", "fixed", "front", values=["B"])
    limit = rule("카테고리당 1개", "in_category", "list", "limit", max=1)
    assert rows(run(rec, front, limit)) == rows(run(rec, limit, front)) == [2, 1, 4]   # front: 2 5 3 1 4


def test_the_order_of_drop_and_score_rules_does_not_matter(rec):
    rules = [rule("A 빼기", *BOUGHT_A, "exclude"), rule("X 올리기", "by_brand", "fixed", "boost", values=["X"], level="very_strong"),
             rule("B 내리기", "in_category", "fixed", "penalize", values=["B"], level="weak")]
    assert run(rec, *rules) == run(rec, *reversed(rules))


@pytest.mark.parametrize("missing", ["skip", "exclude"])
def test_keep_is_left_out_when_the_purchases_have_no_value(rec, missing):
    """Nothing to keep by: the keep rule acts as if it were not written, its if_missing too."""
    keep = rule("r", *BOUGHT_A, "keep", if_missing=missing)
    assert rows(run(rec, keep, user="U2")) == [0, 1, 2, 3, 4, 5]                 # U2 bought nothing
    brand = run(rec, rule("산 브랜드만", "by_brand", "purchased", "keep", if_missing=missing))
    assert rows(brand) == [1, 2, 4, 5, 3] and all(it["applied"] == [] for it in brand)   # U0's item 0 has no brand


def test_other_rules_when_the_purchases_have_no_value(rec):
    """U0's item 0 has no brand: no item matches; if_missing exclude still drops the items with no brand."""
    assert rows(run(rec, rule("r", "by_brand", "purchased", "exclude"))) == [1, 2, 4, 5, 3]
    assert rows(run(rec, rule("r", "by_brand", "purchased", "exclude", if_missing="exclude"))) == [4]
    assert rows(run(rec, rule("r", "by_brand", "purchased", "front"))) == [1, 2, 4, 5, 3]


@pytest.mark.parametrize("action", ["exclude", "keep", "front", "penalize"])
def test_purchased_rules_are_left_out_when_nothing_was_bought(rec, action):
    """U2 bought nothing: the rule is left out, its if_missing too (harness design 4.5)."""
    more = {"level": "strong"} if action == "penalize" else {}
    items = run(rec, rule("r", *BOUGHT_A, action, if_missing="exclude", **more), user="U2")
    assert rows(items) == [0, 1, 2, 3, 4, 5] and all(it["applied"] == [] for it in items)


def test_purchased_items_stay_when_the_spec_says_so(rec):
    assert rows(run(rec, exclude_purchased=False)) == [0, 1, 2, 4, 5, 3]


def test_n_defaults_to_the_list_length(rec):
    assert rows(run(rec, n=None, list_length=2)) == [1, 2]
