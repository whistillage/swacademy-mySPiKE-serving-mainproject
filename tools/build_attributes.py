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
such name listed. The exceptions decided on (5.4): kr_function and benefit names the bundle has no value for (left out;
instead every kr_function and benefit value of the bundle must be reached, so a misspelt name still stops the tool).
A new value (written as text) must not be a value ID of the bundle.

Supplement (9-8): the rules' ingredients are the supplement site's: the KG's named through ingredients.csv, plus
Vitamin C, Vitamin D, Magnesium and Zinc put back the site's way (the KG of supplement_v2 left them out), as the
rule-only main_ingredient, ingredient and ingredient_complements; has_allergen and pregnancy_caution use them too.
A goal_map.csv ingredient must be in ingredients.csv.

The file is checked as the harness reads it (serving/attributes.py) before the tool reports. Interior: of the
team's data only products.csv and complements.csv are read (the same tarball holds member data).

Exit codes: 0 written, 2 a source does not match the bundle (nothing written), 3 the bundle failed a check.
"""

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.attributes import COLUMNS, AttributesError, load_attributes  # noqa: E402
from serving.bundle import BundleError, load_bundle                         # noqa: E402

DOMAINS = ("comics", "wine", "supplement", "interior_dining", "interior_room")
FEW_RATINGS = 5                     # wine: n_ratings under this -> under_5
DIET_LABELS = ("diet:vegan", "diet:gluten_free", "diet:non_gmo")
PREGNANCY_CAUTION = "caution:pregnancy_lactation"    # supplement: an ingredient with a 식약처 pregnancy/lactation caution
BENEFIT_PAIRS = {                   # goal_map.csv benefit names the normalization does not match (5.4)
    "stress and mood": "ben:stress_mood", "skin, hair and nails": "ben:skin_hair_nails",
    "fertility and prenatal": "ben:fertility", "liver health and detox": "ben:liver_detox",
    "urinary tract health": "ben:urinary_health"}
KNOWN_MISSES = {                    # names left out by decision (5.4). 9-8: the four supplement ingredients the
    "goal_ingredient": set()}       # KG lacks are now restored the site's way, so none is left out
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


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class IngredientTable:
    """reference/ingredients.csv the supplement site's way (its reference.py): names, synonyms and the id -> id, and
    the title pattern its restore uses."""

    def __init__(self, rows):
        self.rows = {r["ingredient_id"]: r for r in rows}
        self.lookup = {}
        for r in rows:
            en = r["name_en"]
            for name in (r["ingredient_id"].replace("_", " "), en, re.sub(r"\(.*?\)", "", en), *self.synonyms(r)):
                self.lookup.setdefault(norm_name(name), r["ingredient_id"])

    @staticmethod
    def synonyms(r) -> list:
        return [s for s in (r.get("synonyms") or "").split("|") if s]

    def of(self, name: str) -> str | None:
        """An aux name (e.g. "Vitamin D", "Yohimbe (Yohimbine)") -> an ingredient id."""
        if not name:
            return None
        key = norm_name(name)
        return self.lookup[key] if key in self.lookup else self.lookup.get(norm_name(re.sub(r"\(.*?\)", "", name)))

    def status(self, kind: str) -> set:
        return {i for i, r in self.rows.items() if r.get("kr_status") == kind}

    def pattern(self, ing: str) -> re.Pattern:
        r = self.rows[ing]
        words = {r["name_en"].lower(), *self.synonyms(r)}
        if ing == "vitamin_d":
            words |= {"d-3", "vitamin d-3", "vit d", "vit d3"}
        if ing == "vitamin_c":
            words |= {"vit c", "ester-c"}
        alts = "|".join(sorted((re.escape(w).replace(r"\ ", r"[\s-]?") for w in words if len(w) >= 2), key=len,
                               reverse=True))
        return re.compile(rf"(?<![a-z0-9])(?:{alts})(?![a-z0-9])", re.I)


def restore_ingredients(table: IngredientTable, item_ids, names: dict, main: dict, contains: dict, cats: dict,
                        doses: dict) -> dict:
    """The supplement site's restore_missing_ingredients (its bundle.py): ingredients of the reference that the KG
    never names (supplement_v2 removed Vitamin C, Vitamin D, Magnesium and Zinc as too-common aux nodes) are put back
    for the rules, from the item's DSLD label (item_doses.csv), its category name or its title. The main ingredient
    is set only when the KG has none: the one category ingredient, else the first restored ingredient the title names
    (when the item has no other ingredient but calcium). Changes main and contains; returns what it did."""
    present = set().union(*contains.values()) if contains else set()
    missing = {i for i, r in table.rows.items()
               if i not in present and r.get("kr_status") not in ("blocked_import", "drug_in_kr")}
    report = {"ingredients": sorted(missing), "contains_added": 0, "main_set": 0}
    pats = {i: table.pattern(i) for i in missing}
    for item in item_ids:
        c = {table.of(n) for n in cats.get(item, ())} & missing
        label = doses.get(item, set()) & missing
        hits = sorted(((m.start(), i) for i, p in pats.items() if (m := p.search(names[item]))), key=lambda x: x[0])
        found = c | label | {i for _, i in hits}
        new = found - contains[item]
        if new:
            contains[item] |= new
            report["contains_added"] += 1
        if not main.get(item):
            pick = next(iter(c), None) if len(c) == 1 else None
            if not pick and hits and not contains[item] - missing - {"calcium"}:
                pick = hits[0][1]
            if pick:
                main[item] = pick
                report["main_set"] += 1
    return report


def allergens_of(label, ingredients: set, name: str, by_ing: dict, by_words: dict) -> tuple[set, str]:
    """An item's allergens, the supplement site's way (rules.allergens_of): the DSLD label alone when there is one
    (even an empty one); else allergens whose ingredient the item has, or whose name keywords its name holds (with the
    row's ingredient, when the row names one); "gluten-free" in the name drops gluten. And which way decided."""
    if label is not None:
        return set(label), "라벨"
    title, found = name.lower(), set()
    for allergen, ings in by_ing.items():
        if ingredients & ings:
            found.add(allergen)
    for allergen, rows in by_words.items():
        for ing, words in rows:
            if (ing is None or ing in ingredients) and any(w in title for w in words):
                found.add(allergen)
    if "gluten" in found and "gluten-free" in title:
        found.discard("gluten")
    return found, "성분·이름"


def pregnancy_caution_ingredients(rows) -> set:
    """Ingredient ids with a 식약처 pregnancy or lactation caution (mfds_cautions.csv: pregnancy or lactation = 1)."""
    return {r["ingredient_id"] for r in rows if r["ingredient_id"] and "1" in (r["pregnancy"], r["lactation"])}


def build_supplement(b: Built, a):
    v1 = need(a.v1_kg, "--v1-kg (supplement_v1 원본 kg.csv)")
    ref = Path(a.reference) if a.reference else None
    if ref is None or not ref.is_dir():
        raise SourceError(["--reference (supplement_v2 reference 폴더)가 필요합니다"])
    bundle, items = b.bundle, b.bundle.item_rows
    problems = []

    # main_ingredient, ingredient: the KG's, named the site's way (ingredients.csv names and synonyms), plus the
    # ingredients the site restores for its rules (Vitamin C, Vitamin D, Magnesium, Zinc: restore_ingredients). The
    # rules use these instead of the KG's has_main_ingredient and contains_ingredient (9-8); the model does not
    table = IngredientTable(read_csv(need(ref / "ingredients.csv", "ingredients.csv")))
    names = dict(zip(bundle.item_ids, bundle.item_names))
    aux_name = {aux: name for aux, (name, _) in bundle.auxs.items()}
    main, ingredients, cats = {}, defaultdict(set), defaultdict(list)
    for _, head, rel, _, tail in bundle.kg:
        if rel == "has_main_ingredient" and head in items:
            main[head] = table.of(aux_name.get(tail, tail))
        elif rel == "contains_ingredient" and head in items:
            ing = table.of(aux_name.get(tail, tail))
            if ing:
                ingredients[head].add(ing)
        elif rel == "in_category" and head in items:
            cats[head].append(aux_name.get(tail, tail))
    for item in bundle.item_ids:
        if main.get(item):
            ingredients[item].add(main[item])
    doses = defaultdict(set)
    for r in read_csv(need(ref / "item_doses.csv", "item_doses.csv")):
        if r.get("ingredient_id"):
            doses[r["item_id"]].add(r["ingredient_id"])
    kg_main = sum(1 for i in bundle.item_ids if main.get(i))
    restored = restore_ingredients(table, bundle.item_ids, names, main, ingredients, cats, doses)

    def ing_value(ing: str) -> tuple[str, bool]:
        """The value of an ingredient: the bundle's aux ing:<id>, or that text as a new value when the KG has none."""
        v = "ing:" + ing
        return v, v not in bundle.auxs

    for item in bundle.item_ids:
        if main.get(item):
            v, new = ing_value(main[item])
            b.add("main_ingredient", item, v, new_value=new)
        for ing in sorted(ingredients[item]):
            v, new = ing_value(ing)
            b.add("ingredient", item, v, new_value=new)
    b.note("main_ingredient", f"지식 그래프 {kg_main:,}개 + 사이트 방식으로 되살린 주성분 {restored['main_set']:,}개 "
                              f"({', '.join(restored['ingredients'])})")
    b.note("ingredient", f"성분을 되살린 상품 {restored['contains_added']:,}개")

    # ingredient_complements: the site's pairs: the KG's complements named as ingredients, else routines.csv
    pairs = set()
    for _, head, rel, _, tail in bundle.kg:
        if rel == "complements":
            a_, b_ = table.of(aux_name.get(head, head)), table.of(aux_name.get(tail, tail))
            if a_ and b_ and a_ != b_:
                pairs.add(tuple(sorted((a_, b_))))
    source = "지식 그래프 complements"
    if not pairs:
        source = "routines.csv"
        for r in read_csv(need(ref / "routines.csv", "routines.csv")):
            ings = [i for i in r["ingredients"].split("|") if i]
            pairs |= {tuple(sorted(p)) for p in combinations(ings, 2) if p[0] != p[1]}
    held = {main[i] for i in bundle.item_ids if main.get(i)} | set().union(*ingredients.values())

    def usable(ing: str) -> bool:
        """A link value is a bundle value or an ingredient some item has (else the harness refuses the row, and the
        row could not match anything anyway)."""
        return "ing:" + ing in bundle.auxs or ing in held

    kept = [p for p in sorted(pairs) if usable(p[0]) and usable(p[1])]
    for a_, b_ in kept:
        (va, na), (vb, nb) = ing_value(a_), ing_value(b_)
        b.add("ingredient_complements", va, vb, aux_head=True, new_value=nb)
        if na:
            b.new_values.add(va)
    b.note("ingredient_complements", f"짝 {len(kept):,}개 ({source}, 양방향으로 씀)"
                                     + (f", 가진 상품이 없는 성분의 짝 {len(pairs) - len(kept)}개는 뺌"
                                        if len(kept) < len(pairs) else ""))
    b.note("ingredient", f"참고: ingredients.csv의 반입 차단 {listed(table.status('blocked_import'))}, "
                         f"의약품 {listed(table.status('drug_in_kr'))} (명세 규칙 1, 2의 값과 같아야 함)")

    # has_allergen: the supplement site's way (its rules.allergens_of, 9-8): a labelled item (item_allergens.csv)
    # has the label's allergens only; else the ingredient rows, the ingredient + name keyword rows, the name keyword
    # rows; "gluten-free" in the name drops gluten
    labels = {r["item_id"]: {a.strip() for a in r["allergens"].split("|") if a.strip()}
              for r in read_csv(need(ref / "item_allergens.csv", "item_allergens.csv")) if r["item_id"] in items}
    by_ing, by_words = defaultdict(set), defaultdict(list)
    for r in read_csv(need(ref / "allergens.csv", "allergens.csv")):
        words = [w.strip().lower() for w in r["title_keywords"].split("|") if w.strip()]
        ing = r["ingredient_id"] or None
        if ing is not None and ing not in table.rows:
            problems.append(f"has_allergen: allergens.csv의 성분 {ing}가 ingredients.csv에 없습니다")
            continue
        if ing is not None and not words:
            by_ing[r["allergen_id"]].add(ing)
        elif words:
            by_words[r["allergen_id"]].append((ing, words))
    way = Counter()
    for item in bundle.item_ids:
        found, how = allergens_of(labels.get(item), ingredients[item], names[item], by_ing, by_words)
        for allergen in sorted(found):
            b.add("has_allergen", item, allergen, new_value=True)
            way[f"{how} {allergen}"] += 1
    b.note("has_allergen", f"라벨이 있는 상품 {len(labels):,}개는 라벨만 (사이트 방식). 상품 수: "
                           + ", ".join(f"{k} {v}" for k, v in sorted(way.items())))

    # pregnancy_caution: an ingredient with a 식약처 pregnancy or lactation caution (mfds_cautions.csv), as the
    # site's rules.pregnancy_cautions (9-8)
    cautioned = pregnancy_caution_ingredients(read_csv(need(ref / "mfds_cautions.csv", "mfds_cautions.csv")))
    n = 0
    for item in bundle.item_ids:
        if ingredients[item] & cautioned:
            b.add("pregnancy_caution", item, PREGNANCY_CAUTION, new_value=True)
            n += 1
    b.note("pregnancy_caution", f"주의 성분 {len(cautioned)}개 ({listed(cautioned)}), 상품 {n:,}개")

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
    misses, unheld = defaultdict(set), set()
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
        if kind == "ingredient":         # the main_ingredient values: an ingredient the site restores is a new value
            if source not in table.rows:
                misses[relation].add(source)
                continue
            if not usable(source):       # no item has it: nothing to raise
                unheld.add(source)
                continue
            v, new = ing_value(source)
            b.add(relation, "goal:" + goal, v, aux_head=True, new_value=new)
            continue
        value = by_plain[kind].get(plain(source)) or (BENEFIT_PAIRS.get(source.lower()) if kind == "benefit" else None)
        if value is None or value not in bundle.auxs:
            misses[relation].add(source)
            continue
        b.add(relation, "goal:" + goal, value, aux_head=True)
    unknown = misses["goal_ingredient"] - KNOWN_MISSES["goal_ingredient"]
    if unknown:
        problems.append(f"goal_ingredient: ingredients.csv에 없는 성분: {listed(unknown)}")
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
    if unheld:
        b.note("goal_ingredient", f"가진 상품이 없어 뺀 성분 {len(unheld)}개: {listed(unheld)}")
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
