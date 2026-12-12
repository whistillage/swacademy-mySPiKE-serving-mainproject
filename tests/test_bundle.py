"""serving/bundle.py and the self-check (harness design 2.2) on the tiny bundle of fake_bundle.py."""

import numpy as np
import pytest

from fake_bundle import (AUXS, FILES, ITEM_IDS, ITEM_NAMES, ITEMS, KG, PURCHASES, USER_IDS, rehash, replace, sha256,
                         write_bundle)
from serving.bundle import BundleError, load_bundle
from serving.recommender import Recommender


def test_load(tmp_path):
    b = load_bundle(write_bundle(tmp_path / "b"))
    assert (b.dataset, b.model_version, b.users.shape, b.items.shape) == ("toy_v1", "20261206-000000_spike", (4, 2), (6, 2))
    assert b.users.dtype == np.float64 and np.array_equal(b.items, ITEMS.astype(np.float64))
    assert (b.user_ids, b.item_ids, b.item_names) == (USER_IDS, ITEM_IDS, ITEM_NAMES)   # a name with a comma
    assert b.user_rows == {"U0": 0, "U1": 1, "U2": 2, "U3": 3}
    assert [p.tolist() for p in b.purchases] == PURCHASES                                # an empty line: no purchases
    assert b.kg == KG and b.auxs == {a: (name, t) for a, name, t in AUXS}
    assert b.relations == {"in_category": ("item", "aux"), "by_brand": ("item", "aux"), "pairs_with": ("aux", "aux"),
                           "has_style": ("item", "aux"), "has_color": ("item", "aux"), "shade_of": ("aux", "aux")}
    assert [(s.user_id, s.rank, s.item_row, s.score) for s in b.samples] == \
        [("U0", 1, 1, 2.0), ("U0", 2, 2, 2.0), ("U3", 1, 0, 1.5), ("U3", 2, 2, 1.25)]


def nan_vector(f):
    items = ITEMS.copy()
    items[0, 0] = np.nan
    items.astype("<f4").tofile(f / "item_emb.f32")
    rehash(f)


BROKEN = {
    # manifest.json
    "no manifest": (lambda f: (f / "manifest.json").unlink(), "manifest.json이 없습니다"),
    "manifest not JSON": (lambda f: (f / "manifest.json").write_text("{"), "manifest.json을 읽을 수 없습니다"),
    "no formatVersion": (lambda f: rehash(f, formatVersion=None), "formatVersion이 2가 아닙니다"),
    "formatVersion 1": (lambda f: rehash(f, formatVersion=1), "formatVersion이 2가 아닙니다"),
    "not float32": (lambda f: rehash(f, dtype="float16"), "형식이 하네스가 읽는 것"),
    "no dataset": (lambda f: rehash(f, dataset=None), "'dataset' 키가 없습니다"),
    "dim 0": (lambda f: rehash(f, dim=0), "양의 정수가 아닙니다"),
    # files and hashes
    "a file not in sha256": (lambda f: rehash(f, sha256={n: sha256(f / n) for n in FILES if n != "kg.csv"}),
                             "sha256에 없는 파일: \\['kg.csv'\\]"),
    "a file changed after export": (lambda f: replace(f, "items.csv", "Item 1\n", "Item one\n", keep_hash=True),
                                    "items.csv의 sha256이 manifest.json과 다릅니다"),
    "a file missing": (lambda f: (f / "kg.csv").unlink(), "파일이 없습니다: kg.csv"),
    # vectors and ids
    "rows not the vector size": (lambda f: rehash(f, users={"rows": 5}), "user_emb.f32의 크기"),
    "a NaN in the vectors": (nan_vector, "유한하지 않은 값"),
    "ids one short": (lambda f: replace(f, "user_ids.txt", "U3\n", ""), "user_ids.txt의 줄 수"),
    "an id twice": (lambda f: replace(f, "user_ids.txt", "U1\n", "U0\n"), "두 번 나온 ID"),
    # purchases.txt
    "purchases one line short": (lambda f: replace(f, "purchases.txt", "\n1\n", "\n"), "purchases.txt의 줄 수"),
    "a purchase out of range": (lambda f: replace(f, "purchases.txt", "3 4", "3 6"), "2번째 줄에 범위\\(0 ~ 5\\) 밖"),
    "purchases not ascending": (lambda f: replace(f, "purchases.txt", "3 4", "4 3"), "오름차순이 아니거나"),
    "a purchase not a number": (lambda f: replace(f, "purchases.txt", "3 4", "3 x"), "정수가 아닌 값"),
    # the data spec files
    "items.csv header": (lambda f: replace(f, "items.csv", "item_id,name", "id,name"), "items.csv의 머리글"),
    "items.csv not item_ids.txt": (lambda f: replace(f, "items.csv", "0I5,", "0I9,"), "item_ids.txt와 같은 순서로"),
    "an aux id twice": (lambda f: replace(f, "auxs.csv", "brand:X,X", "category:A,X"), "두 번 나온 aux_id"),
    "a node type not item or aux": (lambda f: replace(f, "relations.csv", "pairs_with,aux", "pairs_with,user"),
                                    "item, aux가 아닌 종류"),
    "a kg row short": (lambda f: replace(f, "kg.csv", "by_brand,aux,brand:X", "by_brand,aux"), "kg.csv 6번째 줄의 칸 수"),
    "a kg relation unknown": (lambda f: replace(f, "kg.csv", "0I4,by_brand", "0I4,made_by"),
                              "kg.csv 6번째 줄: relations.csv에 없는 관계 made_by"),
    "a kg node type not the relation's": (lambda f: replace(f, "kg.csv", "item,0I4,by_brand", "aux,brand:X,by_brand"),
                                          "by_brand의 머리·꼬리 종류"),
    "a kg item unknown": (lambda f: replace(f, "kg.csv", "0I4,by_brand", "0I9,by_brand"), "item_ids.txt에 없는 item ID 0I9"),
    "a kg aux unknown": (lambda f: replace(f, "kg.csv", "aux,brand:X", "aux,brand:Y"), "auxs.csv에 없는 aux ID brand:Y"),
    # sample_scores.csv and the self-check
    "no sample rows": (lambda f: replace(f, "sample_scores.csv", f.joinpath("sample_scores.csv").read_text().split("\n", 1)[1], ""),
                       "sample_scores.csv에 행이 없습니다"),
    "a sample row of another user": (lambda f: replace(f, "sample_scores.csv", "U3,3,3,1,", "U3,2,3,1,"),
                                     "사용자 행 번호가 user_ids.txt와 맞지 않습니다: U3, 행 2"),
    "a sample score off": (lambda f: replace(f, "sample_scores.csv", "1.500000", "1.600000"),
                           "자체 점검 실패: U3의 1위가 sample_scores.csv는 0I0 \\(1.600000\\), 계산은 0I0 \\(1.500000\\)"),
    "a sample item not the top one": (lambda f: replace(f, "sample_scores.csv", "U3,3,3,1,0I0,0,", "U3,3,3,1,0I1,1,"),
                                      "자체 점검 실패: U3의 1위가 sample_scores.csv는 0I1"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_bundle_is_refused(tmp_path, name):
    folder = write_bundle(tmp_path / "b")
    breaks, message = BROKEN[name]
    breaks(folder)
    with pytest.raises(BundleError, match=message):
        Recommender.open(folder)
