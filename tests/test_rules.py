"""The rules (harness design chapter 4) on the tiny bundle of fake_bundle.py (see its table of scores and attributes).

User U0 bought item 0 (category A). Its scores for items 0-5 are 3, 2, 2, 0, 1, 0.5; with no rules its list is
1 2 4 5 3. Items with category A: 0, 1, 5; with B: 2, 3, 5; no category: 4; brand X: 4.

Linked values (⑤, 4.3), scale, except and the fill of the limits (8-7-2) come after the first rules. Category A pairs
with B. Colors: 0 Cherry + White, 1 Walnut, 2 White, 3 Cherry + Walnut, 4 none, 5 Brown; Cherry and Walnut are
shades of Brown, so in families item 0 is Brown + White, 1 Brown, 2 White, 3 Brown, 5 Brown.
"""

import pytest

from fake_bundle import MODEL_VERSION, ONE_ITEM_SPREAD, SPREAD, write_bundle
from serving.recommender import Recommender
from serving.rules import DEFAULT_LEVELS
from serving.spec import check_spec


@pytest.fixture(scope="module")
def rec(tmp_path_factory) -> Recommender:
    return Recommender.open(write_bundle(tmp_path_factory.mktemp("bundle") / "b"))


def rule(name, relation, compare_to, action, **more) -> dict:
    return {"name": name, "relation": relation, "compare_to": compare_to, "action": action, **more}


def run(rec, *rules, user="U0", n=10, ask=None, **top) -> list:
    """The items for `user` (or for the request `ask`, e.g. {"viewing_item": "0I1"} with user=None)."""
    rec.spec = check_spec({"version": "t", "list_length": 10, "rules": list(rules), **top}, rec.attributes)
    return rec.recommend(user, n, **(ask or {}))["items"]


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
               levels={"weak": 0.7, "medium": 0.8, "strong": 0.9})
    assert rows(weak) == [4, 1, 2, 5, 3] and weak[0]["score"] == 1 + 0.7 * SPREAD                 # now past the 2s
    assert rec.spec.levels == {"tiebreak": DEFAULT_LEVELS["tiebreak"], "weak": 0.7, "medium": 0.8, "strong": 0.9,
                               "very_strong": DEFAULT_LEVELS["very_strong"]}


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


def test_tiebreak_only_breaks_ties(rec):
    """Items 1 and 2 both score 2 for U0: a tiebreak for B puts 2 first and moves nothing else."""
    assert rows(run(rec, rule("B 먼저", "in_category", "fixed", "boost", values=["B"], level="tiebreak"))) == [2, 1, 4, 5, 3]


# ---------------------------------------------------------------- ⑤ linked values (4.3)

def link(relation="pairs_with", source="viewing", mode="pair", **more) -> dict:
    return {"relation": relation, "from": source, "mode": mode, **more}


@pytest.mark.parametrize("viewing, direction, expected", [
    ("0I1", "forward", [2, 4, 3, 5]),        # A -> B: B items stay (5 has A and B), and 4 (no category)
    ("0I1", "both", [2, 4, 3, 5]),
    ("0I2", "both", [0, 1, 4, 5]),           # B <- A: A items stay
    ("0I2", "forward", [0, 1, 4, 3, 5]),     # B pairs with nothing forward: nothing to keep by, the rule is left out
])
def test_pairs(rec, viewing, direction, expected):
    """Viewing item 1 or 2 (vector 2, 1): scores 0 6, 1 5, 2 5, 3 3, 4 4, 5 1.5; the viewing item is not ranked."""
    keep = rule("짝만", "in_category", "linked", "keep", link=link(direction=direction))
    assert rows(run(rec, keep, user=None, ask={"viewing_item": viewing})) == expected


def test_pairs_of_the_purchases(rec):
    """U0 bought an A item: its pairs are the B items. U2 bought nothing: the rule is left out (4.5)."""
    out = rule("산 것의 짝 빼기", "in_category", "linked", "exclude", link=link(source="purchased"))
    assert rows(run(rec, out)) == [1, 4]
    assert rows(run(rec, out, user="U2")) == [0, 1, 2, 3, 4, 5]


def test_pairs_of_fixed_values(rec):
    front = rule("A의 짝 앞으로", "in_category", "linked", "front", values=["A"], link=link(source="fixed"))
    items = run(rec, front)
    assert rows(items) == [2, 5, 3, 1, 4]                              # as "B 앞으로" in test_front
    assert [it["applied"] for it in items] == [["A의 짝 앞으로"]] * 3 + [[], []]


def test_a_viewing_item_with_no_value_leaves_the_rule_out(rec):
    """Item 4 has no category: no pairs, and the rule's if_missing is left out too. Scores: 0 3, 1 4, 2 4, 3 6, 5 1.5."""
    out = rule("짝 빼기", "in_category", "linked", "exclude", link=link(), if_missing="exclude")
    assert rows(run(rec, out, user=None, ask={"viewing_item": "0I4"})) == [3, 1, 2, 0, 5]


def test_families(rec):
    """Viewing item 3 (Cherry, Walnut) gives the family Brown, which items 0, 1 and 5 have (3 is the viewing item).
    Scores for item 3's vector (0, 3): 0 0, 1 3, 2 3, 4 6, 5 1.5; very_strong adds 1.2 x the one-item spread."""
    up = rule("같은 계열 올리기", "has_color", "linked", "boost", level="very_strong",
              link=link("shade_of", mode="family"))
    items = run(rec, up, user=None, ask={"viewing_item": "0I3"})
    assert rows(items) == [1, 5, 4, 0, 2]
    assert [it["applied"] for it in items] == [["같은 계열 올리기"]] * 2 + [[]] + [["같은 계열 올리기"]] + [[]]
    assert items[0]["score"] == pytest.approx(3 + 1.2 * ONE_ITEM_SPREAD)


def test_a_value_with_no_tail_is_its_own_family(rec):
    """Viewing item 5 (Brown): the family Brown, which Cherry and Walnut belong to. Every item scores 1.5."""
    up = rule("같은 계열 올리기", "has_color", "linked", "boost", level="very_strong",
              link=link("shade_of", mode="family"))
    assert rows(run(rec, up, user=None, ask={"viewing_item": "0I5"})) == [0, 1, 3, 2, 4]


# ---------------------------------------------------------------- scale, except

@pytest.mark.parametrize("scale, share", [
    (None, {0: 1, 2: 1, 3: 1}),
    ("share", {0: 1, 2: 1, 3: 0.5}),             # item 3 has Cherry and Walnut: one of its two values matches
    ("share_larger", {0: 1, 2: 0.5, 3: 0.5}),    # the target has two values: item 2 has one of them
])
def test_scale(rec, scale, share):
    """U2 scores items 0-4 at 3, item 5 at 1. Target White and Cherry: items 0 (Cherry, White), 2 (White), 3 (Cherry)."""
    up = rule("흰색, 체리 올리기", "has_color", "fixed", "boost", values=["White", "Cherry"], level="very_strong",
              **({"scale": scale} if scale else {}))
    scores = {int(it["item_id"][2:]): it["score"] for it in run(rec, up, user="U2")}
    step = DEFAULT_LEVELS["very_strong"] * SPREAD
    assert scores == pytest.approx({0: 3 + share[0] * step, 1: 3, 2: 3 + share[2] * step, 3: 3 + share[3] * step,
                                    4: 3, 5: 1})


@pytest.mark.parametrize("scale, expected, score_3", [
    ("share", [1, 2, 5, 3, 4], 5.4),             # items 1, 2, 3, 5 have one family each, in the target
    ("share_larger", [1, 2, 5, 4, 3], 2.7),      # the target has two families (Brown, White): half
])
def test_scale_counts_families(rec, scale, expected, score_3):
    """Viewing item 0 (Cherry, White): families Brown and White. Scores for (3, 0): 1 6, 2 6, 3 0, 4 3, 5 1.5."""
    up = rule("같은 계열 올리기", "has_color", "linked", "boost", level="very_strong", scale=scale,
              link=link("shade_of", mode="family"))
    items = run(rec, up, user=None, ask={"viewing_item": "0I0"})
    assert rows(items) == expected and items[expected.index(3)]["score"] == pytest.approx(score_3)


@pytest.mark.parametrize("user, expected", [
    ("U0", [1, 2, 4, 5, 3]),     # bought an A item: A is left out of the values, nothing goes
    ("U1", [2]),                 # bought B items (and 4, no category): the A items 0, 1, 5 go
    ("U2", [2, 3, 4]),           # bought nothing: the rule applies as written (4.3)
])
def test_except_purchased(rec, user, expected):
    out = rule("A 빼기 (산 사람은 두기)", "in_category", "fixed", "exclude", values=["A"], **{"except": ["purchased"]})
    assert rows(run(rec, out, user=user)) == expected


# ---------------------------------------------------------------- the fill of the limits (4.2)

@pytest.mark.parametrize("category, n, expected", [
    ({"fill": 2}, 10, [0, 4, 2, 1, 3, 5]),
    ({"fill": 2}, 3, [0, 4, 2]),
    ({}, 10, [0, 4, 2]),            # 1 and 5 break a limit without fill: gone; 3 breaks it after pass 1: gone
])
def test_fill(rec, category, n, expected):
    """U2's order is 0 1 2 3 4 5. One per category and one per color: 0 goes in; 1 (A again), 2 (White again),
    3 (Cherry again) and 5 (A again) are held; 4 has neither. Pass 1 lifts the color limit: 2 goes in (the first B),
    1, 3 and 5 still break the category limit. Pass 2 lifts the category limit."""
    limits = [rule("카테고리당 1개", "in_category", "list", "limit", max=1, **category),
              rule("색당 1개", "has_color", "list", "limit", max=1, fill=1)]
    assert rows(run(rec, *limits, user="U2", n=n)) == expected


@pytest.mark.parametrize("ratio, n, expected", [
    (None, 10, [0, 2, 4, 1, 5, 3]),   # 1 (A again) waits for the fill pass
    (0.9, 10, [0, 2, 1, 4, 5, 3]),    # before 4: 1 < 0.9 x 2 (item 1's score), so 1 goes in first, over the max
    (0.9, 4, [0, 2, 1, 4]),
    (0.4, 10, [0, 2, 4, 1, 5, 3]),    # 1 is not below 0.4 x 2
])
def test_except_ratio(rec, ratio, n, expected):
    """Query (1, 0): scores 0 3, 1 2, 2 2, 3 0, 4 1, 5 0.5, so the order is 0 1 2 4 5 3. One per category."""
    limit = rule("카테고리당 1개", "in_category", "list", "limit", max=1, fill=1,
                 **({"except_ratio": ratio} if ratio else {}))
    assert rows(run(rec, limit, user=None, n=n, ask={"query_vector": [1, 0], "vector_model": MODEL_VERSION})) == expected


def test_no_exception_for_a_score_not_above_zero(rec):
    """Query (-1, 0): scores 0 -3, 1 -2, 2 -2, 3 0, 4 -1, 5 -0.5. 3 goes in, 5 is held (B again). Before 4:
    -1 < 0.9 x -0.5, but the held item's score is not above 0, so no exception."""
    limit = rule("카테고리당 1개", "in_category", "list", "limit", max=1, fill=1, except_ratio=0.9)
    assert rows(run(rec, limit, user=None, n=3, ask={"query_vector": [-1, 0], "vector_model": MODEL_VERSION})) == [3, 4, 1]
