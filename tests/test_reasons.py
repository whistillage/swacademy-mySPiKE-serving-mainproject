"""serving/explain.py (the exact split of a score) and serving/reasons.py (picking and wording the card reasons) on the
toy bundle, with an explain/ folder whose parts rebuild its vectors exactly and a small phrases/ folder.

The parts: no text, the second hop's weights 0, every item -> aux edge weighted 0.5 on both heads in the first hop,
aux own vectors 0 except category:A (1, 0) and color:White (0, 1), relation vectors 1. Each item's own vector is its
bundle vector less its first hop, each user's own vector is the bundle vector less the record (m1 = m2 = 1). So
item 0 (category A, white) carries (0.5, 0.5) through its attributes, and U0 (bought item 0) gets for
    item 1 (category A)   score 2, the path through category A 0.5 x (1, 0) . (2, 1) = 1     -> share 0.5, a pair
    item 2 (white)        score 2, the path through white 0.5 x (0, 1) . (2, 1) = 0.5        -> 0.25, a pair
    item 4 (brand X)      score 1, nothing shared, item 0's whole part 3 (the user's own -2) -> one liked item
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from fake_bundle import AUXS, ITEMS, KG, PURCHASES, RELATIONS, USERS, write_bundle
from serving.bundle import load_bundle
from serving.explain import ExplainError, Explainer, file_hash, load_parts
from serving.reasons import ReasonsError, Reasons, josa, load_phrases, load_template
from serving.request import basis_of
from serving.rules import Attributes
from serving.spec import EMPTY, SpecError, check_spec

N_ITEMS, DIM, HEADS = len(ITEMS), 2, 2
AUX_IDS = [a for a, _, _ in AUXS]
OWN_AUX = {"category:A": (1, 0), "color:White": (0, 1)}
TEMPLATE = {"kind": "상품이에요", "verbs": {"user_id": "구매하신", "user_items": "담아 두신", "viewing_item": "보고 계신"},
            "relations": {"in_category": "{value} 카테고리의 ", "has_color": "{value} 색상의 ", "by_brand": "{value} 브랜드의 "},
            "name_cut": [", red"]}


def node(kind: str, ident: str) -> int:
    return int(ident[2:]) if kind == "item" else N_ITEMS + AUX_IDS.index(ident)


def write_explain(run: Path) -> None:
    relations = [r for r, *_ in RELATIONS]
    edges, coef = [], []
    for head_type, head, relation, tail_type, tail in KG:
        h, t, r = node(head_type, head), node(tail_type, tail), relations.index(relation) + 1
        forward = 0.5 if head_type == "item" and tail_type == "aux" else 0.0
        edges += [(h, t, r), (t, h, r + len(relations))]
        coef += [[[forward] * HEADS, [0.0] * HEADS], [[0.0] * HEADS, [0.0] * HEADS]]
    n_nodes = N_ITEMS + len(AUXS)
    own = np.zeros((n_nodes, DIM))
    for aux, v in OWN_AUX.items():
        own[node("aux", aux)] = v
    hop1 = np.zeros((n_nodes, DIM))
    for (h, t, _), c in zip(edges, coef):
        hop1[h] += c[0][0] * own[t]
    own[:N_ITEMS] = ITEMS - hop1[:N_ITEMS]
    user_own = USERS.astype(np.float64).copy()
    for u, p in enumerate(PURCHASES):                    # U = own + mean(E0[j]) + mean(E1[j]) = own + mean(ITEMS[j])
        user_own[u] = USERS[u] - (ITEMS[p].mean(0) if p else 0)
    folder = run / "explain"
    folder.mkdir()
    arrays = {"entity_own.f32": own, "entity_text.f32": np.zeros_like(own), "entity_hop1.f32": hop1,
              "relation_emb.f32": np.ones((2 * len(relations), DIM)), "user_own.f32": user_own,
              "user_norm.f32": np.ones((len(USERS), 2)), "edge_coef.f32": np.array(coef)}
    for name, a in arrays.items():
        np.ascontiguousarray(a, dtype="<f4").tofile(folder / name)
    np.array(edges, dtype="<i4").tofile(folder / "edges.i32")
    (folder / "train_items.txt").write_text("".join(" ".join(map(str, p)) + "\n" for p in PURCHASES), encoding="utf-8")
    bundle_m = json.loads((run / "export" / "manifest.json").read_text(encoding="utf-8"))
    m = {"formatVersion": 1, "modelVersion": bundle_m["modelVersion"], "dim": DIM, "heads": HEADS,
         "rows": {"users": len(USERS), "items": N_ITEMS, "aux": len(AUXS), "entities": n_nodes, "edges": len(edges),
                  "edgeTypes": 2 * len(relations)},
         "bundle": {"sha256": {k: bundle_m["sha256"][k] for k in ("user_emb.f32", "item_emb.f32")}},
         "sha256": {name: file_hash(folder / name) for name in [*arrays, "edges.i32", "train_items.txt"]}}
    (folder / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def write_phrases(run: Path) -> None:
    folder = run / "phrases"
    folder.mkdir()
    ko = {"category:A": "A계열", "category:B": "B계열", "color:White": "흰색", "brand:X": "X"}
    with open(folder / "aux_names_ko.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["aux_id", "name", "aux_type", "name_ko", "kept", "check"])
        w.writerows([a, n, t, ko.get(a, ""), 0, "ok" if a in ko else "missing"] for a, n, t in AUXS)
    with open(folder / "relations_ko.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["relation", "name_ko", "summary_ko", "check"])
        w.writerows([["in_category", "카테고리", "카테고리", "ok"], ["has_color", "색상", "색상", "ok"],
                     ["by_brand", "브랜드", "브랜드", "ok"]])
    lines = [{"item": 1, "item_id": "0I1", "sentences": [
                 {"en": "A review.", "ko": "후기에 따르면 A계열이라는 평이 있어요", "source": "reviews", "aux": ["category:A"]},
                 {"en": "In A.", "ko": "상품 정보에 따르면 A계열 상품이에요", "source": "listing", "aux": ["category:A"]}]},
             {"item": 2, "item_id": "0I2", "sentences": [
                 {"en": "Rejected.", "ko": None, "source": "listing", "aux": ["color:White"]}]}]
    (folder / "item_phrases.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                                               encoding="utf-8")
    m = {"modelVersion": json.loads((run / "export" / "manifest.json").read_text())["modelVersion"], "sample": None,
         "bundle": {"manifestSha256": file_hash(run / "export" / "manifest.json")[7:]},
         "sha256": {n: file_hash(folder / n)[7:] for n in ("aux_names_ko.csv", "relations_ko.csv", "item_phrases.jsonl")}}
    (folder / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


@pytest.fixture
def run(tmp_path) -> Path:
    write_bundle(tmp_path / "export")
    write_explain(tmp_path)
    write_phrases(tmp_path)
    (tmp_path / "wine.json").write_text(json.dumps(TEMPLATE, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def reasons(run: Path, spec=EMPTY) -> Reasons:
    return Reasons.open(load_bundle(run / "export"), run / "wine.json", spec)


def cards(r: Reasons, ids: list, **request) -> tuple:
    basis = basis_of(r.bundle, Attributes(r.bundle), **request)
    return r.cards(basis, [{"item_id": i, "applied": []} for i in ids])


# ---------------------------------------------------------------- explain.py

def test_split_is_exact(run):
    b = load_bundle(run / "export")
    x = Explainer(b, load_parts(b))
    for u in range(len(USERS)):
        for i in range(N_ITEMS):
            s = x.split_user(u, i)
            assert s.score == pytest.approx(float(b.users[u] @ b.items[i]))
            assert s.total() == pytest.approx(s.score, abs=1e-5) and s.item_total() == pytest.approx(s.score, abs=1e-5)
    s = x.split_items([0, 3, 3], [1.0, 2.0, 1.0], 4)                     # an ID given twice counts twice
    assert s.score == pytest.approx(float(np.average(b.items[[0, 3, 3]], axis=0, weights=[1, 2, 1]) @ b.items[4]))
    assert s.total() == pytest.approx(s.score, abs=1e-5)
    s = x.split_user(0, 1)                                               # module docstring of this file
    assert (s.score, s.paths[(0, node("aux", "category:A"), 1)]) == pytest.approx((2.0, 1.0))
    assert s.liked() == pytest.approx({0: 6.0}) and s.own == pytest.approx(-4.0)


def test_no_explain_folder(tmp_path):
    assert load_parts(load_bundle(write_bundle(tmp_path / "export"))) is None


def edit_manifest(folder: Path, **changes) -> None:
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    (folder / "manifest.json").write_text(json.dumps({**m, **changes}), encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    (lambda f: edit_manifest(f, modelVersion="other"), "modelVersion"),
    (lambda f: (f / "train_items.txt").write_text("0\n\n\n\n"), "train_items.txt이 없거나 manifest의 해시와 다릅니다"),
    (lambda f: edit_manifest(f, bundle={"sha256": {"item_emb.f32": "sha256:x"}}), "다른 번들에서 만든"),
])
def test_explain_folder_that_is_not_the_bundles(run, change, message):
    change(run / "explain")
    with pytest.raises(ExplainError, match=message):
        load_parts(load_bundle(run / "export"))


def test_parts_that_do_not_rebuild_the_vectors(run):
    folder = run / "explain"
    own = np.fromfile(folder / "user_own.f32", dtype="<f4")
    own[0] += 1.0
    own.tofile(folder / "user_own.f32")
    m = json.loads((folder / "manifest.json").read_text())
    m["sha256"]["user_own.f32"] = file_hash(folder / "user_own.f32")
    (folder / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ExplainError, match="다시 만든 벡터가 번들과 다릅니다"):
        load_parts(load_bundle(run / "export"))


# ---------------------------------------------------------------- reasons.py

def test_cards_of_a_trained_user(run):
    out, summary = cards(reasons(run), ["0I1", "0I2", "0I4"], user_id="U0")
    assert [c["reason_kind"] for c in out] == ["pair", "pair", "one"]
    assert out[0]["reason"] == "구매하신 「Item 0」처럼 A계열 카테고리의 상품이에요. 상품 정보에 따르면 A계열 상품이에요"  # listing first
    assert out[1]["reason"] == "구매하신 「Item 0」처럼 흰색 색상의 상품이에요"         # its only phrase failed a check
    assert out[2]["reason"] == "구매하신 「Item 0」에 가까운 상품이에요"
    assert summary == "이번 추천은 주로 카테고리와 색상 취향을 따라 골랐어요"
    assert all(c["reason_rule"] is None for c in out)


def test_cards_of_given_items_and_of_a_viewed_item(run):
    out, _ = cards(reasons(run), ["0I1"], user_items=["0I0", "0I0"])
    assert out[0]["reason"].startswith("담아 두신 「Item 0」처럼 A계열 카테고리의")
    out, summary = cards(reasons(run), ["0I4"], viewing_item="0I0")
    assert out[0] == {"reason": "보고 계신 「Item 0」에 가까운 상품이에요", "reason_kind": "one", "reason_rule": None}
    assert summary == "보고 계신 「Item 0」 중심으로 골랐어요"


def test_context_only(run):
    r = reasons(run)
    out, summary = cards(r, ["0I0"], user_id="U2")                       # U2 bought nothing: no liked item
    assert (out[0]["reason"], out[0]["reason_kind"], summary) == ("취향에 가까운 상품이에요", "context", None)
    out, _ = cards(r, ["0I0"], user_id="U2", inputs={"pregnancy": ["no"]})
    assert out[0]["reason"] == "고르신 조건 안에서 취향에 가까운 상품이에요"
    out, _ = cards(r, ["0I1", "0X9"], user_id="U0")                       # an item outside the bundle: not split
    assert out[1]["reason_kind"] == "context"


def test_thresholds(run, monkeypatch):
    import serving.reasons as rs
    monkeypatch.setattr(rs, "PAIR_SHARE", 0.6)                            # the pair (0.5) is below: the liked item
    out, _ = cards(reasons(run), ["0I1"], user_id="U0")
    assert out[0]["reason_kind"] == "one"
    monkeypatch.setattr(rs, "ONE_SHARE", 5.0)                             # item 0's share is 2
    monkeypatch.setattr(rs, "TWO_SHARE", 5.0)
    out, _ = cards(reasons(run), ["0I1"], user_id="U0")
    assert out[0]["reason_kind"] == "context"


def test_values_a_customer_cannot_read_are_not_reasons(run):
    t = {**TEMPLATE, "skip_values": ["category:A"]}
    (run / "wine.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    out, _ = cards(reasons(run), ["0I1"], user_id="U0")
    assert out[0]["reason_kind"] == "one"
    t = {**TEMPLATE, "value_overrides": {"category:A": "에이 (A)"}}
    (run / "wine.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    out, _ = cards(reasons(run), ["0I1"], user_id="U0")
    assert out[0]["reason"].startswith("구매하신 「Item 0」처럼 에이 카테고리의")    # the "(A)" left out


def test_rule_sentence_and_weights(run):
    b = load_bundle(run / "export")
    spec = check_spec({"version": "1", "list_length": 5, "reason_weights": {"has_color": 10},
                       "rules": [{"name": "같은 색 올리기", "relation": "has_color", "compare_to": "purchased",
                                  "action": "boost", "level": "weak", "reason": "{verb} 상품과 색이 같아 앞에 두었어요."}]},
                      Attributes(b))
    r = Reasons.open(b, run / "wine.json", spec)
    basis = basis_of(b, Attributes(b), user_items=["0I0"])
    out, summary = r.cards(basis, [{"item_id": "0I2", "applied": ["같은 색 올리기"]}, {"item_id": "0I1", "applied": []}])
    assert out[0]["reason"] == "담아 두신 상품과 색이 같아 앞에 두었어요. 담아 두신 「Item 0」처럼 흰색 색상의 상품이에요"
    assert out[0]["reason_rule"] == "같은 색 올리기"
    assert summary == "이번 추천은 주로 색상 취향을 따라 골랐어요"           # color x10 outweighs category


def test_no_reasons_without_the_folders(tmp_path):
    write_bundle(tmp_path / "export")
    (tmp_path / "wine.json").write_text(json.dumps(TEMPLATE, ensure_ascii=False), encoding="utf-8")
    assert Reasons.open(load_bundle(tmp_path / "export"), tmp_path / "wine.json", EMPTY) is None


def test_phrases_of_another_bundle(run):
    m = json.loads((run / "phrases" / "manifest.json").read_text())
    m["bundle"]["manifestSha256"] = "0" * 64
    (run / "phrases" / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ReasonsError, match="manifest.json의 해시"):
        load_phrases(load_bundle(run / "export"))


@pytest.mark.parametrize("change, message", [
    ({"kind": ""}, "kind"),
    ({"verbs": {"user_id": "구매하신"}}, "verbs.user_items"),
    ({"relations": {"nope": "{value} "}}, "relations.nope: 번들에 없는 관계"),
    ({"relations": {"in_category": "카테고리"}}, "{value}"),
    ({"skip_values": ["color:Nope"]}, "skip_values.color:Nope"),
    ({"extra": 1}, "extra: 모르는 키"),
])
def test_bad_templates(run, change, message):
    (run / "wine.json").write_text(json.dumps({**TEMPLATE, **change}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ReasonsError, match=message):
        load_template(run / "wine.json", load_bundle(run / "export"))


def test_josa():
    assert (josa("카테고리", "과", "와"), josa("색상", "과", "와"), josa("SF", "과", "와")) == ("와", "과", "와")


def test_spec_reason_keys(run):
    attrs = Attributes(load_bundle(run / "export"))
    base = {"version": "1", "list_length": 5}
    bad_rules = [{"name": "a", "relation": "has_color", "compare_to": "purchased", "action": "exclude", "reason": "x"},
                 {"name": "b", "relation": "has_color", "compare_to": "purchased", "action": "boost", "level": "weak",
                  "reason": "가" * 81}]
    with pytest.raises(SpecError) as e:
        check_spec({**base, "rules": bad_rules, "reason_weights": {"nope": 1, "has_color": 0}}, attrs)
    text = "\n".join(e.value.problems)
    assert "상품을 올리거나 남기는 규칙" in text and "80자 이하" in text
    assert "reason_weights.nope" in text and "reason_weights.has_color: 0보다 큰 수" in text


# ---------------------------------------------------------------- the numeric detail (B-4)

def test_groups_add_up_to_the_score(run):
    b = load_bundle(run / "export")
    x = Explainer(b, load_parts(b))
    for i in range(N_ITEMS):
        for u in range(len(USERS)):
            assert sum(x.groups(i, user=u).values()) == pytest.approx(float(b.users[u] @ b.items[i]), abs=1e-5)
        g = x.groups(i, rows=[0, 3], weights=[2.0, 1.0])
        assert sum(g.values()) == pytest.approx(x.split_items([0, 3], [2.0, 1.0], i).score, abs=1e-5)
    g = x.groups(1, user=0)              # own -4, item 0 record 4.5, its paths: category A 1, white 0.5
    assert g == pytest.approx({"user_own": -4.0, "record_own": 4.5, "record_text": 0.0, "attribute_own": 1.5,
                               "attribute_text": 0.0, "second_hop": 0.0})


def test_detail(run):
    r = reasons(run)
    basis = basis_of(r.bundle, Attributes(r.bundle), user_id="U0")
    out, _ = r.cards(basis, [{"item_id": "0I1", "applied": []}], detail=True)
    d = out[0]["detail"]
    assert (d["split"], d["score"]) == (True, 2.0)
    assert d["shares"] == pytest.approx({"user_own": -2.0, "record_own": 2.25, "record_text": 0.0,
                                         "attribute_own": 0.75, "attribute_text": 0.0, "second_hop": 0.0})
    assert d["liked"] == [{"item_id": "0I0", "name": "Item 0, red", "share": 3.0}]
    assert d["paths"][0] == {"liked_id": "0I0", "via_id": "category:A", "via": "A계열", "relation": "in_category",
                             "share": 0.5}
    assert d["attributes"] == [{"value_id": "category:A", "value": "A계열", "relation": "in_category", "share": 0.5,
                                "weight": pytest.approx(1 / np.log(2 + 3), abs=1e-6)}]     # three items in A
    assert d["quote"] == {"ko": "상품 정보에 따르면 A계열 상품이에요", "en": "In A.", "source": "listing"}
    assert "detail" not in r.cards(basis, [{"item_id": "0I1", "applied": []}])[0][0]


def test_detail_of_what_is_not_split(run):
    r = reasons(run)
    photo = basis_of(r.bundle, Attributes(r.bundle), query_vector=[0, 3], vector_model=r.bundle.model_version)
    out, summary = r.cards(photo, [{"item_id": "0I1", "applied": []}], detail=True)
    assert out[0]["reason"] == "올려 주신 사진에 가까운 상품이에요" and summary is None
    assert out[0]["detail"] == {"split": False, "note": "사진 벡터 기준이라 점수를 나눌 수 없습니다"}
    basis = basis_of(r.bundle, Attributes(r.bundle), user_id="U0")
    out, _ = r.cards(basis, [{"item_id": "0X0", "applied": []}], detail=True)          # not in the bundle
    assert out[0]["detail"]["note"] == "사진 글로 만든 상품이라 점수를 나눌 수 없습니다"


def test_summary_of_the_first_items(run):
    r = reasons(run)
    basis = basis_of(r.bundle, Attributes(r.bundle), user_id="U0")
    items = [{"item_id": i, "applied": []} for i in ("0I4", "0I1", "0I2")]
    assert r.cards(basis, items)[1] == "이번 추천은 주로 카테고리와 색상 취향을 따라 골랐어요"
    assert r.cards(basis, items, summary_n=1)[1] == "구매하신 「Item 0」 중심으로 골랐어요"     # 0I4's one liked item
