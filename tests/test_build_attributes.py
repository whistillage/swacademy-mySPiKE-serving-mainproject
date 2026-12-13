"""tools/build_attributes.py (harness design 5.3, 5.4) on the tiny bundle of fake_bundle.py, with small made-up
sources. The bundle's categories: A (items 0, 1, 5), B (2, 3, 5), C (none); item 4 has none."""

import csv

import numpy as np
import pytest

from fake_bundle import write_bundle
from tools import build_attributes as tool
from serving.attributes import load_attributes
from serving.bundle import load_bundle


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_bundle(tmp_path_factory.mktemp("bundle") / "b")


def write(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return str(path)


def read(path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))[1:]


# ---------------------------------------------------------------- the parts

@pytest.mark.parametrize("name, group", [
    ("Naruto, Vol. 1: The Tests of the Ninja", "naruto, vol. 1"), ("  Batman: Year One ", "batman"),
    ("Watchmen", "watchmen"), (": Untitled", ": untitled"),
])
def test_title_group(name, group):
    assert tool.title_group(name) == group


@pytest.mark.parametrize("brand, name, key", [
    (" Lenox ", "Tuscany Classics 4-Piece Set, 18 oz.", "lenox|tuscanyclassics4pieceset18oz"),
    ("Legaré", "Legaré Desk – Walnut", "legaré|legarédeskwalnut"),
    ("", "No brand", None), ("  ", "No brand", None),
])
def test_variant_key(brand, name, key):
    assert tool.variant_key(brand, name) == key


def test_plain_names():
    assert tool.plain("krf:blood_sugar") == tool.plain("Blood Sugar") == "blood sugar"


def test_hidden_thresholds_use_numpys_linear_quantile():
    rows = [{"category": "A", "recommendable": "true", "rating_number": str(n), "review_count": "0"}
            for n in (1, 1, 1, 1, 50)]
    rows += [{"category": "A", "recommendable": "false", "rating_number": "1000", "review_count": "0"},
             {"category": "B", "recommendable": "true", "rating_number": "3", "review_count": "7"}]
    assert tool.hidden_thresholds(rows) == {"A": pytest.approx(10.8), "B": 7.0}     # the team's example (4.2)
    assert np.quantile([1, 1, 1, 1, 50], 0.8) == pytest.approx(10.8)


# ---------------------------------------------------------------- comics, wine, supplement

def test_comics(folder, tmp_path, capsys):
    out = tmp_path / "comics.csv"
    assert tool.main(["comics", "--bundle", str(folder), "-o", str(out)]) == 0
    assert read(out) == []                                              # every name is its own group: no rows
    assert "title_group: 0줄 (파일에 없음)\n      두 상품 이상인 묶음만 적음: 0개" in capsys.readouterr().out


def test_wine(folder, tmp_path, capsys):
    kg = write(tmp_path / "kg.csv", ["head_type", "head", "relation", "tail_type", "tail"], [
        ("item", "0I0", "wn:madeFromGrape", "aux", "color:White"), ("item", "0I0", "wn:madeFromGrape", "aux", "color:Cherry"),
        ("item", "0I3", "wn:madeFromGrape", "aux", "color:Walnut"), ("item", "0I9", "wn:madeFromGrape", "aux", "color:Brown")])
    meta = write(tmp_path / "meta.csv", ["item_id", "grapes", "n_ratings"],
                 [(f"0I{i}", "White; Cherry" if i == 0 else "Pinot; Walnut" if i == 3 else "", n)
                  for i, n in zip(range(6), (10, 4, 5, 0, 99, 7))])
    out = tmp_path / "wine.csv"
    assert tool.main(["wine", "--bundle", str(folder), "--kg", kg, "--meta", meta, "-o", str(out)]) == 0
    assert read(out) == [["item", "0I0", "primary_grape", "aux", "color:White"],
                         ["item", "0I3", "primary_grape", "aux", "color:Walnut"],
                         ["item", "0I1", "few_ratings", "aux", "under_5"], ["item", "0I3", "few_ratings", "aux", "under_5"]]
    text = capsys.readouterr().out
    assert "품종이 없는 와인 4개" in text and "다른 와인 1개: 0I3 (Walnut / Pinot)" in text


INGREDIENTS = ["ingredient_id", "name_en", "category", "synonyms", "name_ko", "kr_status", "kr_function_tags",
               "mfds_function_ko", "review_status"]
CAUTIONS = ["source", "mfds_name", "ingredient_id", "caution", "pregnancy", "lactation", "children", "allergy",
            "anticoagulant", "surgery", "medication", "daily_min", "daily_max", "unit"]


def supplement_sources(tmp_path, allergens_rows=()) -> list:
    """The fake bundle has no ingredient: vitamin_d comes back to item 2 from its DSLD label (the site's restore); no
    item has zinc. Item 0 has a label (only its allergens count); item 3's name holds a gluten keyword."""
    ref = tmp_path / "reference"
    ref.mkdir()
    write(ref / "ingredients.csv", INGREDIENTS, [
        ("vitamin_d", "Vitamin D", "vitamin", "cholecalciferol", "비타민 D", "hfood_notified", "", "", ""),
        ("zinc", "Zinc", "mineral", "", "아연", "hfood_notified", "", "", ""),
        ("yohimbe", "Yohimbe (Yohimbine)", "herb", "", "요힘베", "blocked_import", "", "", "")])
    write(ref / "item_doses.csv", ["item_id", "dsld_id", "ingredient_id", "dsld_ingredient", "amount", "unit",
                                   "max_daily_servings", "daily_amount"], [("0I2", "3", "vitamin_d", "D", "1", "mcg", "1", "1")])
    write(ref / "mfds_cautions.csv", CAUTIONS, [("I1", "비타민 D", "vitamin_d", "x", "1", "0", "0", "0", "0", "0", "0", "", "", ""),
                                               ("I2", "아연", "zinc", "x", "0", "0", "0", "0", "0", "0", "0", "", "", "")])
    write(ref / "routines.csv", ["routine_id", "name_ko", "name_en", "ingredients", "basis"],
          [("bone", "뼈", "bone", "vitamin_d|zinc", "x")])
    write(ref / "item_allergens.csv", ["item_id", "dsld_id", "allergens", "free_of", "evidence"],
          [("0I0", "1", "soy|fish", "", ""), ("0I9", "2", "milk", "", "")])
    write(ref / "allergens.csv", ["allergen_id", "name_ko", "ingredient_id", "title_keywords", "level", "note"],
          [("milk", "우유", "", "whey|milk", "check", ""), ("fish", "생선", "vitamin_d", "", "check", ""),
           ("gluten", "글루텐", "", "item 3|item 0", "check", "")] + list(allergens_rows))
    write(ref / "health_goals.csv", ["goal_id", "name_en", "name_ko"], [("sleep", "sleep", "수면")])
    write(ref / "goal_map.csv", ["source_type", "source", "goal_id", "basis"],
          [("ingredient", "vitamin_d", "sleep", ""), ("ingredient", "zinc", "sleep", ""),
           ("kr_function", "sleep quality", "sleep", "")])
    kg = write(tmp_path / "v1_kg.csv", ["head_type", "head", "relation", "tail_type", "tail"], [
        ("item", "0I1", "has_diet_attribute", "aux", "diet:vegan"), ("item", "0I1", "has_diet_attribute", "aux", "diet:keto"),
        ("item", "0I9", "has_diet_attribute", "aux", "diet:vegan")])
    return ["--v1-kg", kg, "--reference", str(ref)]


def test_supplement(folder, tmp_path, capsys):
    out = tmp_path / "supplement.csv"
    assert tool.main(["supplement", "--bundle", str(folder), *supplement_sources(tmp_path), "-o", str(out)]) == 0
    assert read(out) == [
        ["item", "0I2", "ingredient", "aux", "ing:vitamin_d"],              # restored from the DSLD label
        ["item", "0I0", "has_allergen", "aux", "fish"], ["item", "0I0", "has_allergen", "aux", "soy"],   # label only
        ["item", "0I2", "has_allergen", "aux", "fish"],                     # the ingredient way (a restored ingredient)
        ["item", "0I3", "has_allergen", "aux", "gluten"],                   # the name keyword way
        ["item", "0I2", "pregnancy_caution", "aux", "caution:pregnancy_lactation"],
        ["item", "0I1", "diet_label", "aux", "diet:vegan"],
        ["aux", "goal:sleep", "goal_ingredient", "aux", "ing:vitamin_d"]]  # zinc: no item has it
    text = capsys.readouterr().out
    assert "지식 그래프 0개 + 사이트 방식으로 되살린 주성분 0개 (vitamin_d, zinc)" in text
    assert "가진 상품이 없는 성분의 짝 1개는 뺌" in text and "가진 상품이 없어 뺀 성분 1개: zinc" in text
    assert "반입 차단 yohimbe" in text


def test_supplement_mistakes(folder, tmp_path, capsys):
    sources = supplement_sources(tmp_path, [("fish", "생선", "omega_3", "fish oil", "check", "")])
    out = tmp_path / "supplement.csv"
    assert tool.main(["supplement", "--bundle", str(folder), *sources, "-o", str(out)]) == 2
    assert "allergens.csv의 성분 omega_3가 ingredients.csv에 없습니다" in capsys.readouterr().out
    assert not out.exists()


def test_ingredient_names_the_sites_way():
    table = tool.IngredientTable([{"ingredient_id": "vitamin_d", "name_en": "Vitamin D", "synonyms": "vitamin d3|d3",
                                   "kr_status": ""},
                                  {"ingredient_id": "yohimbe", "name_en": "Yohimbe (Yohimbine)", "synonyms": "",
                                   "kr_status": "blocked_import"}])
    assert table.of("Vitamin D") == table.of("vitamin-d3") == table.of("D3 (Cholecalciferol)") == "vitamin_d"
    assert table.of("Yohimbe") == "yohimbe" and table.of("Zinc") is None and table.of("") is None
    assert table.status("blocked_import") == {"yohimbe"}
    assert table.pattern("vitamin_d").search("NOW Vitamin D-3 5000 IU") and table.pattern("vitamin_d").search("Vit D3")
    assert not table.pattern("vitamin_d").search("Vitamin Daily")


def test_restore_ingredients_the_sites_way():
    table = tool.IngredientTable([
        {"ingredient_id": i, "name_en": n, "synonyms": "", "kr_status": ""}
        for i, n in (("vitamin_d", "Vitamin D"), ("zinc", "Zinc"), ("calcium", "Calcium"), ("fish_oil", "Fish Oil"))])
    names = {"a": "Calcium with Vitamin D", "b": "Zinc and Vitamin D", "c": "Fish Oil plus Zinc", "d": "Plain"}
    main = {"a": None, "b": None, "c": "fish_oil", "d": None}
    contains = {"a": {"calcium"}, "b": set(), "c": {"fish_oil"}, "d": set()}
    report = tool.restore_ingredients(table, list(names), names, main, contains,
                                      cats={"d": ["Zinc"]}, doses={})
    assert report["ingredients"] == ["vitamin_d", "zinc"]       # the ones no item has
    assert main == {"a": "vitamin_d", "b": "zinc", "c": "fish_oil", "d": "zinc"}   # title order; the category alone
    assert contains["c"] == {"fish_oil", "zinc"}               # contains only: c keeps its KG main
    assert report == {"ingredients": ["vitamin_d", "zinc"], "contains_added": 4, "main_set": 3}


@pytest.mark.parametrize("label, ingredients, name, found", [
    ({"soy"}, {"fish_oil"}, "Fish Oil", ({"soy"}, "라벨")),            # a label wins, even over the ingredient
    (set(), {"fish_oil"}, "Fish Oil", (set(), "라벨")),                # an empty label too
    (None, {"fish_oil"}, "Fish Oil", ({"fish"}, "성분·이름")),
    (None, {"omega_3"}, "Krill Oil Omega-3", ({"shellfish"}, "성분·이름")),   # ingredient + name keyword
    (None, {"omega_3"}, "Fish Omega-3", (set(), "성분·이름")),
    (None, set(), "Wheat Germ Oil", ({"gluten"}, "성분·이름")),          # name keyword alone
    (None, set(), "Gluten-Free Wheat Germ Oil", (set(), "성분·이름")),   # gluten-free drops gluten
])
def test_allergens_the_sites_way(label, ingredients, name, found):
    by_ing = {"fish": {"fish_oil"}}
    by_words = {"shellfish": [("omega_3", ["krill"])], "gluten": [(None, ["wheat"])]}
    assert tool.allergens_of(label, ingredients, name, by_ing, by_words) == found


def test_pregnancy_caution_ingredients():
    rows = [{"ingredient_id": "a", "pregnancy": "1", "lactation": "0"}, {"ingredient_id": "b", "pregnancy": "0",
            "lactation": "1"}, {"ingredient_id": "c", "pregnancy": "0", "lactation": "0"},
            {"ingredient_id": "", "pregnancy": "1", "lactation": "1"}]
    assert tool.pregnancy_caution_ingredients(rows) == {"a", "b"}


# ---------------------------------------------------------------- interior

PRODUCT_COLUMNS = ["item_id", "name", "category", "scope", "recommendable", "brand", "rating_number", "review_count"]
PRODUCTS = [
    ("0I0", "Oak Chair, Red", "A", "s1", "true", "Acme", "10", "2"),
    ("0I1", "Oak Chair - red", "A", "s1", "true", "acme ", "1", "0"),    # the same variant as 0I0
    ("0I2", "Table", "B", "s1", "false", "Acme", "500", "0"),
    ("0I3", "Table 2", "B", "s1", "true", "", "3", "40"),
    ("0I4", "Lamp", "Lamps", "s1", "true", "Lux", "0", "0"),              # a category the bundle does not have
    ("0I5", "Bench", "A", "s1", "true", "Acme", "100", "0"),
    ("9X1", "Outside chair", "A", "s1", "true", "Acme", "1", "1"),        # outside the bundle
    ("9X2", "Mug", "Mugs", "s2", "true", "Cup", "1", "1"),                # another domain's scope
]


def interior(folder, tmp_path, complements=None, products=PRODUCTS) -> tuple:
    p = write(tmp_path / "products.csv", PRODUCT_COLUMNS, products)
    c = write(tmp_path / "complements.csv", ["anchor_category", "target_category", "sort_order"],
              complements or [("A", "B", "0"), ("B", "A", "0"), ("B", "C", "1"), ("Mugs", "Plates", "0")])
    out, rows = tmp_path / "attrs.csv", tmp_path / "rows.csv"
    code = tool.main(["interior_room", "--bundle", str(folder), "--products", p, "--complements", c,
                      "-o", str(out), "--rows-out", str(rows)])
    return code, out, rows


def test_interior(folder, tmp_path, capsys):
    code, out, rows = interior(folder, tmp_path)
    assert code == 0
    by = {}
    for h_type, head, rel, t_type, tail in read(out):
        by.setdefault(rel, []).append((head, tail))
    assert by["shop_category"] == [("0I0", "category:A"), ("0I1", "category:A"), ("0I2", "category:B"),
                                   ("0I3", "category:B"), ("0I4", "Lamps"), ("0I5", "category:A"), ("9X1", "category:A")]
    assert by["complements"] == [("category:A", "category:B"), ("category:B", "category:A"), ("category:B", "category:C")]
    assert by["complements_top3"] == by["complements"]
    assert by["recommendable"] == [("0I2", "false")]
    # popularity among the recommendable A items 10, 1, 100, 1 (9X1 counts: the whole catalog) -> 80% at 46
    assert by["hidden"] == [("0I0", "hidden"), ("0I1", "hidden"), ("0I3", "hidden"), ("0I4", "hidden")]
    assert by["variant_group"] == [("0I0", "acme|oakchairred"), ("0I1", "acme|oakchairred")]
    assert "category_finish" not in by and "category_material" not in by          # the toy bundle has neither
    assert read(rows) == [["category:A", "category:B", "0"], ["category:B", "category:A", "0"],
                          ["category:B", "category:C", "1"]]
    checked = load_attributes(out, load_bundle(folder))
    assert checked.outside == {"shop_category": {"9X1"}}
    text = capsys.readouterr().out
    assert "묶음 밖 상품 1개" in text and "이름 그대로: Lamps 1" in text and "줄 순서 3줄" in text


def test_interior_top3(folder, tmp_path):
    """sort_order 0 - 2 only in complements_top3."""
    pairs = [("A", "B", "0"), ("A", "C", "1"), ("B", "A", "2"), ("B", "C", "3")]
    code, out, _ = interior(folder, tmp_path, pairs)
    top3 = [(h, t) for _, h, rel, _, t in read(out) if rel == "complements_top3"]
    assert code == 0 and top3 == [("category:A", "category:B"), ("category:A", "category:C"), ("category:B", "category:A")]


@pytest.mark.parametrize("complements, products, message", [
    ([("A", "Sofas", "0")], PRODUCTS, "complements.csv: 묶음 카테고리의 이름과 맞지 않는 카테고리: Sofas"),
    (None, PRODUCTS[1:], "products.csv에 없는 묶음 상품 1개: 0I0"),
])
def test_interior_mistakes(folder, tmp_path, capsys, complements, products, message):
    code, out, rows = interior(folder, tmp_path, complements, products)
    assert code == 2 and message in capsys.readouterr().out
    assert not out.exists() and not rows.exists()


def test_a_new_value_must_not_be_a_value_id(folder, tmp_path, capsys):
    products = [p if p[0] != "0I4" else ("0I4", "Lamp", "brand:X", "s1", "true", "Lux", "0", "0") for p in PRODUCTS]
    code, out, _ = interior(folder, tmp_path, None, products)
    assert code == 2 and "새 값이 묶음의 값 ID와 같습니다 (값 ID로 읽힘): brand:X" in capsys.readouterr().out


def test_missing_sources(folder, tmp_path, capsys):
    assert tool.main(["wine", "--bundle", str(folder), "-o", str(tmp_path / "w.csv")]) == 2
    assert "--kg (wine 원본 kg.csv)이 필요합니다" in capsys.readouterr().out
    assert tool.main(["comics", "--bundle", str(tmp_path), "-o", str(tmp_path / "c.csv")]) == 3
