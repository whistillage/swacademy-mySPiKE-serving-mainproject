"""Build a domain's rule-only attribute file from its source data (harness design 5.3, 5.4).

    python tools/build_attributes.py comics --bundle <bundle> -o attributes/comics.csv
    python tools/build_attributes.py wine --bundle <bundle> --kg <wine raw kg.csv> --meta <meta/items_meta.csv>
                                     -o attributes/wine.csv
    python tools/build_attributes.py supplement --bundle <bundle> --v1-kg <supplement_v1 raw kg.csv>
                                     --reference <supplement_v2 reference folder> -o attributes/supplement.csv
    python tools/build_attributes.py interior_dining --bundle <bundle> --products <products.csv>
                                     --complements <complements.csv> -o attributes/interior_dining.csv
                                     --rows-out attributes/interior_dining_rows.csv      (same for interior_room)

What each relation holds and how it is made: harness design 5.4. Items not in the bundle are left out (interior
shop_category alone lists the whole catalog of the domain: the scopes of products.csv the bundle's items are in).
Values given by name in the sources become the bundle's value IDs; a name that matches none stops the tool, every
such name listed. The exceptions decided on (5.4): goal_map.csv ingredients with no bundle value (KNOWN_MISSES), and
kr_function and benefit names the bundle has no value for (left out; instead every kr_function and benefit value of
the bundle must be reached, so a misspelt name still stops the tool). A new value (written as text) must not be a
value ID of the bundle.

The file is checked as the harness reads it (serving/attributes.py) before the tool reports. Interior: of the
team's data only products.csv and complements.csv are read (the same tarball holds member data).

Exit codes: 0 written, 2 a source does not match the bundle (nothing written), 3 the bundle failed a check.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.attributes import COLUMNS, AttributesError, load_attributes  # noqa: E402
from serving.bundle import BundleError, load_bundle                         # noqa: E402

DOMAINS = ("comics", "wine", "supplement", "interior_dining", "interior_room")
FEW_RATINGS = 5                     # wine: n_ratings under this -> under_5
DIET_LABELS = ("diet:vegan", "diet:gluten_free", "diet:non_gmo")
BENEFIT_PAIRS = {                   # goal_map.csv benefit names the normalization does not match (5.4)
    "stress and mood": "ben:stress_mood", "skin, hair and nails": "ben:skin_hair_nails",
    "fertility and prenatal": "ben:fertility", "liver health and detox": "ben:liver_detox",
    "urinary tract health": "ben:urinary_health"}
KNOWN_MISSES = {                    # names with no bundle value, left out by decision (5.4, 12-12)
    "goal_ingredient": {"magnesium", "vitamin_c", "vitamin_d", "zinc"}}
TOP = 3                             # complements_top3: sort_order 0 .. TOP - 1
HIDDEN_QUANTILE = 0.8
SHOWN = 30


class SourceError(Exception):
    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = problems


class Built:
    """The rows of the file in the making, and what the report says about each relation."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.rows = {}                       # relation -> {(head_type, head, tail_type, tail)} in order
        self.notes = defaultdict(list)       # relation -> lines for the report
        self.new_values = set()              # tails written as text

    def add(self, relation: str, head: str, tail: str, *, aux_head: bool = False, new_value: bool = False):
        self.rows.setdefault(relation, {})[("aux" if aux_head else "item", head, "aux", tail)] = None
        if new_value:
            self.new_values.add(tail)

    def note(self, relation: str, text: str):
        self.notes[relation].append(text)

    def table(self) -> list:
        return [(h_type, head, rel, t_type, tail) for rel, rows in self.rows.items()
                for h_type, head, t_type, tail in rows]

    def check(self):
        clash = sorted(v for v in self.new_values if v in self.bundle.auxs)
        if clash:
            raise SourceError([f"새 값이 묶음의 값 ID와 같습니다 (값 ID로 읽힘): {', '.join(clash[:SHOWN])}"])


def read_csv(path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def need(path, what: str) -> Path:
    if path is None:
        raise SourceError([f"{what}이 필요합니다"])
    if not Path(path).is_file():
        raise SourceError([f"{what}을 찾을 수 없습니다: {path}"])
    return Path(path)


def listed(names) -> str:
    names = sorted(names)
    return ", ".join(names[:SHOWN]) + (f" 외 {len(names) - SHOWN}개" if len(names) > SHOWN else "")


def values_by_relation(bundle, relation: str) -> dict:
    """item ID -> its value IDs of an item -> aux relation of the bundle."""
    out = defaultdict(list)
    for _, head, rel, _, tail in bundle.kg:
        if rel == relation:
            out[head].append(tail)
    return out


# ---------------------------------------------------------------- comics

def title_group(name: str) -> str:
    """'Naruto, Vol. 1: The Tests' -> 'naruto, vol. 1'; no ':' -> the whole name; stripped, lower case."""
    head = name.split(":", 1)[0].strip()
    return (head or name.strip()).lower()


def build_comics(b: Built, a):
    groups = defaultdict(list)
    for item, name in zip(b.bundle.item_ids, b.bundle.item_names):
        groups[title_group(name)].append(item)
    shared = {g: items for g, items in groups.items() if len(items) > 1}
    for g, items in sorted(shared.items()):
        for item in items:
            b.add("title_group", item, g, new_value=True)
    big = sorted(shared.items(), key=lambda kv: -len(kv[1]))[:4]
    b.note("title_group", f"두 상품 이상인 묶음만 적음: {len(shared):,}개 (상품 {sum(map(len, shared.values())):,}개). "
                          f"큰 묶음: " + ", ".join(f"'{g}' {len(i)}" for g, i in big))


# ---------------------------------------------------------------- wine

def build_wine(b: Built, a):
    kg, meta = need(a.kg, "--kg (wine 원본 kg.csv)"), need(a.meta, "--meta (meta/items_meta.csv)")
    items = b.bundle.item_rows
    grapes = defaultdict(list)
    for r in read_csv(kg):
        if r["relation"] == "wn:madeFromGrape":
            grapes[r["head"]].append(r["tail"])
    missing = sorted({g[0] for g in grapes.values() if g[0] not in b.bundle.auxs})
    if missing:
        raise SourceError([f"primary_grape: 묶음에 없는 품종 값 ID: {listed(missing)}"])
    rows = {r["item_id"]: r for r in read_csv(meta)}
    off = []
    for item in b.bundle.item_ids:
        if item in grapes:
            first = grapes[item][0]
            b.add("primary_grape", item, first)
            listed_first = rows[item]["grapes"].split(";")[0].strip() if item in rows else ""
            if listed_first and listed_first != b.bundle.auxs[first][0]:
                off.append(f"{item} ({b.bundle.auxs[first][0]} / {listed_first})")
    b.note("primary_grape", f"원본 kg.csv의 첫 wn:madeFromGrape. 품종이 없는 와인 "
                            f"{len(items) - len(b.rows.get('primary_grape', {})):,}개. "
                            f"items_meta.csv grapes의 첫 품종과 다른 와인 {len(off)}개" + (f": {listed(off)}" if off else ""))
    no_meta = [i for i in b.bundle.item_ids if i not in rows]
    if no_meta:
        raise SourceError([f"few_ratings: items_meta.csv에 없는 와인: {listed(no_meta)}"])
    for item in b.bundle.item_ids:
        if int(rows[item]["n_ratings"]) < FEW_RATINGS:
            b.add("few_ratings", item, f"under_{FEW_RATINGS}", new_value=True)
    b.note("few_ratings", f"n_ratings < {FEW_RATINGS}")


# ---------------------------------------------------------------- supplement

def plain(text: str) -> str:
    """kr_function and benefit names, both sides: prefix dropped, '_' as a space, lower case."""
    return text.split(":", 1)[-1].replace("_", " ").strip().lower()


def build_supplement(b: Built, a):
    v1 = need(a.v1_kg, "--v1-kg (supplement_v1 원본 kg.csv)")
    ref = Path(a.reference) if a.reference else None
    if ref is None or not ref.is_dir():
        raise SourceError(["--reference (supplement_v2 reference 폴더)가 필요합니다"])
    bundle, items = b.bundle, b.bundle.item_rows
    problems = []

    # has_allergen: the label way, then the ingredient way (allergens.csv rows with an ingredient)
    label = Counter()
    for r in read_csv(need(ref / "item_allergens.csv", "item_allergens.csv")):
        if r["item_id"] in items:
            for allergen in filter(None, (x.strip() for x in r["allergens"].split("|"))):
                b.add("has_allergen", r["item_id"], allergen, new_value=True)
                label[allergen] += 1
    contains = defaultdict(set)
    for _, head, rel, _, tail in bundle.kg:
        if rel == "contains_ingredient":
            contains[tail].add(head)
    names = dict(zip(bundle.item_ids, bundle.item_names))
    by_ingredient, keyword_only = Counter(), []
    for r in read_csv(need(ref / "allergens.csv", "allergens.csv")):
        if not r["ingredient_id"]:
            keyword_only.append(f"{r['allergen_id']} ({r['title_keywords']})")
            continue
        aux = "ing:" + r["ingredient_id"]
        if aux not in bundle.auxs:
            problems.append(f"has_allergen: allergens.csv의 성분 {r['ingredient_id']}가 묶음에 없습니다 ({aux})")
            continue
        words = [w for w in r["title_keywords"].lower().split("|") if w]
        for item in sorted(contains[aux], key=items.get):
            if not words or any(w in names[item].lower() for w in words):
                b.add("has_allergen", item, r["allergen_id"], new_value=True)
                by_ingredient[f"{r['allergen_id']}←{r['ingredient_id']}" + (f" ({'|'.join(words)})" if words else "")] += 1
    b.note("has_allergen", f"라벨 길 (item_allergens.csv): {', '.join(f'{k} {v}' for k, v in label.most_common())}")
    b.note("has_allergen", "성분 길 (묶음 contains_ingredient, 상품명 키워드가 있는 줄은 그 키워드가 이름에 든 상품만): "
                           + ", ".join(f"{k} {v}" for k, v in by_ingredient.items()))
    b.note("has_allergen", f"쓰지 않은 상품명 키워드만의 줄 {len(keyword_only)}개: {', '.join(keyword_only)}")

    # diet_label: supplement_v1 labels; no label = unknown, no row
    diet = Counter()
    for r in read_csv(v1):
        if r["relation"] == "has_diet_attribute" and r["tail"] in DIET_LABELS and r["head"] in items:
            b.add("diet_label", r["head"], r["tail"], new_value=True)
            diet[r["tail"]] += 1
    b.note("diet_label", ", ".join(f"{k} {diet[k]:,}" for k in DIET_LABELS) + " (표시가 없는 상품은 '모름'이라 적지 않음)")

    # goals: aux -> aux, goal:<goal_id> -> a bundle value
    goals = {r["goal_id"] for r in read_csv(need(ref / "health_goals.csv", "health_goals.csv"))}
    by_plain = {"kr_function": {plain(x): x for x in bundle.auxs if x.startswith("krf:")},
                "benefit": {plain(x): x for x in bundle.auxs if x.startswith("ben:")}}
    misses = defaultdict(set)
    for r in read_csv(need(ref / "goal_map.csv", "goal_map.csv")):
        kind, source, goal = r["source_type"], r["source"].strip(), r["goal_id"]
        if goal not in goals:
            problems.append(f"goal_map.csv: health_goals.csv에 없는 목표 {goal}")
            continue
        relation = {"ingredient": "goal_ingredient", "kr_function": "goal_kr_function",
                    "benefit": "goal_benefit"}.get(kind)
        if relation is None:
            problems.append(f"goal_map.csv: 모르는 source_type {kind}")
            continue
        if kind == "ingredient":
            value = "ing:" + source if "ing:" + source in bundle.auxs else None
        else:
            value = by_plain[kind].get(plain(source)) or (BENEFIT_PAIRS.get(source.lower()) if kind == "benefit" else None)
        if value is None or value not in bundle.auxs:
            misses[relation].add(source)
            continue
        b.add(relation, "goal:" + goal, value, aux_head=True)
    unknown = misses["goal_ingredient"] - KNOWN_MISSES["goal_ingredient"]
    if unknown:
        problems.append(f"goal_ingredient: 묶음의 성분 값과 맞지 않는 이름: {listed(unknown)}")
    for relation, kind in (("goal_kr_function", "kr_function"), ("goal_benefit", "benefit")):
        reached = {t for _, _, _, t in b.rows.get(relation, {})}
        unreached = set(by_plain[kind].values()) - reached
        if unreached:
            problems.append(f"{relation}: goal_map.csv의 어느 이름과도 맞지 않은 묶음 값 (이름이 틀렸을 수 있음): "
                            f"{listed(unreached)}")
    for relation in ("goal_ingredient", "goal_kr_function", "goal_benefit"):
        heads = {h for _, h, _, _ in b.rows.get(relation, {})}
        b.note(relation, f"목표 {len(heads)}개, 맞지 않아 뺀 이름 {len(misses[relation])}개"
                         + (f": {listed(misses[relation])}" if misses[relation] else ""))
    if problems:
        raise SourceError(problems)


# ---------------------------------------------------------------- interior

def variant_key(brand: str, name: str) -> str | None:
    """The team's variantKeyOf: lower-case brand | the name in lower case with only letters and digits; None
    without a brand."""
    brand = brand.strip().lower()
    if not brand:
        return None
    return brand + "|" + "".join(ch for ch in name.lower() if ch.isalnum())


def popularity(row: dict) -> float:
    return max(float(row["rating_number"] or 0), float(row["review_count"] or 0))


def hidden_thresholds(products: list) -> dict:
    """Per catalog category: the 80% quantile (numpy's default, linear) of the recommendable items' popularity."""
    pops = defaultdict(list)
    for r in products:
        if r["recommendable"] == "true":
            pops[r["category"]].append(popularity(r))
    return {c: float(np.quantile(p, HIDDEN_QUANTILE)) for c, p in pops.items()}


def build_interior(b: Built, a):
    products_path = need(a.products, "--products (products.csv)")
    complements_path = need(a.complements, "--complements (complements.csv)")
    if a.rows_out is None:
        raise SourceError(["--rows-out (줄 순서 파일)이 필요합니다"])
    bundle, items = b.bundle, b.bundle.item_rows
    products = read_csv(products_path)
    by_id = {r["item_id"]: r for r in products}
    absent = [i for i in bundle.item_ids if i not in by_id]
    if absent:
        raise SourceError([f"products.csv에 없는 묶음 상품 {len(absent):,}개: {listed(absent)}"])
    scopes = {by_id[i]["scope"] for i in bundle.item_ids}
    catalog = [r for r in products if r["scope"] in scopes]
    category_id = {name: aux for aux, (name, kind) in bundle.auxs.items() if aux.startswith("category:")}

    # shop_category: the domain's whole catalog
    texts = Counter()
    for r in catalog:
        value = category_id.get(r["category"])
        if value is None:
            texts[r["category"]] += 1
        b.add("shop_category", r["item_id"], value or r["category"], new_value=value is None)
    outside = sum(r["item_id"] not in items for r in catalog)
    b.note("shop_category", f"서비스 목록의 {', '.join(sorted(scopes))} 상품 {len(catalog):,}개 (묶음 밖 {outside:,}개). "
                            f"묶음에 없는 카테고리는 이름 그대로: "
                            + (", ".join(f"{c} {n}" for c, n in texts.items()) or "없음"))

    # complements, complements_top3 and the row order file: the domain's categories, by value ID
    domain_categories = {r["category"] for r in catalog}
    pairs = [r for r in read_csv(complements_path) if r["anchor_category"] in domain_categories]
    unknown = {r[k] for r in pairs for k in ("anchor_category", "target_category")} - set(category_id)
    if unknown:
        raise SourceError([f"complements.csv: 묶음 카테고리의 이름과 맞지 않는 카테고리: {listed(unknown)}"])
    order = []
    for r in sorted(pairs, key=lambda r: (r["anchor_category"], int(r["sort_order"]))):
        head, tail, k = category_id[r["anchor_category"]], category_id[r["target_category"]], int(r["sort_order"])
        b.add("complements", head, tail, aux_head=True)
        if k < TOP:
            b.add("complements_top3", head, tail, aux_head=True)
        order.append((head, tail, k))
    anchors = Counter(h for h, _, _ in order)
    b.note("complements", f"complements.csv {len(pairs)}줄, 기준 카테고리 {len(anchors)}개 "
                          f"(짝 {min(anchors.values())} ~ {max(anchors.values())}개)")
    b.note("complements_top3", f"sort_order 0 ~ {TOP - 1}")

    # category_finish, category_material: the catalog category | each finish / material of the bundle
    for relation, source in (("category_finish", "has_finish"), ("category_material", "made_of")):
        values = values_by_relation(bundle, source)
        for item in bundle.item_ids:
            for v in values.get(item, ()):
                b.add(relation, item, f"{by_id[item]['category']}|{bundle.auxs[v][0]}", new_value=True)
        b.note(relation, f"묶음 {source}가 있는 상품 {sum(1 for i in bundle.item_ids if values.get(i)):,}개")

    # recommendable, hidden, variant_group: the bundle's items
    thresholds = hidden_thresholds(products)
    groups = defaultdict(list)
    for item in bundle.item_ids:
        r = by_id[item]
        if r["recommendable"] == "false":
            b.add("recommendable", item, "false", new_value=True)
        elif r["recommendable"] == "true" and popularity(r) <= thresholds[r["category"]]:
            b.add("hidden", item, "hidden", new_value=True)
        key = variant_key(r["brand"], r["name"])
        if key is not None:
            groups[key].append(item)
    b.note("recommendable", "products.csv recommendable false")
    b.note("hidden", f"추천 가능 상품 중 카테고리별 인기도 max(rating_number, review_count) ≤ 서비스 목록 추천 가능 상품의 "
                     f"{int(HIDDEN_QUANTILE * 100)}% 분위수")
    shared = {k: v for k, v in groups.items() if len(v) > 1}
    for key, members in sorted(shared.items()):
        for item in members:
            b.add("variant_group", item, key, new_value=True)
    b.note("variant_group", f"두 상품 이상인 묶음 {len(shared):,}개 (상품 {sum(map(len, shared.values())):,}개), "
                            f"브랜드가 없어 묶지 않은 상품 {sum(1 for i in bundle.item_ids if not by_id[i]['brand'].strip()):,}개")
    return order


# ---------------------------------------------------------------- main

BUILDERS = {"comics": build_comics, "wine": build_wine, "supplement": build_supplement,
            "interior_dining": build_interior, "interior_room": build_interior}


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def report(b: Built, out: Path, checked) -> str:
    lines = [f"{out}: {sum(len(r) for r in b.rows.values()):,}줄, sha256 {checked.label} "
             f"({b.bundle.dataset}, 모델 {b.bundle.model_version})"]
    for relation, rows in b.rows.items():
        kind = checked.kinds[relation]
        heads = {h for _, h, _, _ in rows}
        values = Counter(t for _, _, _, t in rows)
        if kind == ("item", "aux"):
            inside = sum(h in b.bundle.item_rows for h in heads)
            where = f"묶음 상품 {inside:,}개 / {len(b.bundle.item_ids):,}개" + (
                f", 묶음 밖 상품 {len(heads) - inside:,}개" if len(heads) > inside else "")
        else:
            where = f"머리 값 {len(heads):,}개"
        lines.append(f"  {relation} ({'→'.join(kind)}): {len(rows):,}줄, {where}, 값 {len(values):,}개")
        lines += [f"      {n}" for n in b.notes[relation]]
    for relation in [r for r in b.notes if r not in b.rows]:
        lines.append(f"  {relation}: 0줄 (파일에 없음)")
        lines += [f"      {n}" for n in b.notes[relation]]
    return "\n".join(lines)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="build a domain's rule-only attribute file (harness design 5.3)")
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("--bundle", type=Path, required=True, help="the domain's serving bundle folder")
    p.add_argument("-o", "--out", type=Path, required=True, help="the attribute file to write")
    p.add_argument("--kg", type=Path, help="wine: the dataset's raw kg.csv")
    p.add_argument("--meta", type=Path, help="wine: meta/items_meta.csv")
    p.add_argument("--v1-kg", type=Path, help="supplement: supplement_v1 raw kg.csv (diet labels)")
    p.add_argument("--reference", type=Path, help="supplement: supplement_v2 reference folder")
    p.add_argument("--products", type=Path, help="interior: products.csv")
    p.add_argument("--complements", type=Path, help="interior: complements.csv")
    p.add_argument("--rows-out", type=Path, help="interior: the row order file to write")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        bundle = load_bundle(a.bundle)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
    b = Built(bundle)
    try:
        order = BUILDERS[a.domain](b, a)
        b.check()
    except SourceError as e:
        print("원본 자료 오류 (파일을 쓰지 않음):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    write_csv(a.out, COLUMNS, b.table())
    try:
        checked = load_attributes(a.out, bundle)
    except AttributesError as e:                 # a bug of this tool: the file is left for a look
        print("만든 파일이 하네스의 확인을 통과하지 못했습니다:\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    print(report(b, a.out, checked))
    if order is not None:
        write_csv(a.rows_out, ("base", "target", "order"), order)
        print(f"{a.rows_out}: 줄 순서 {len(order):,}줄 (기준 값, 대상 값, 순서)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
