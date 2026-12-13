"""A tiny serving bundle, written as mySPiKE's tools/export_embeddings.py writes one (formatVersion 2).

4 users, 6 items, 2-d vectors with small exact values, so the scores and rankings can be worked out by hand:

    user  vector      scores of items 0-5            bought  ranking without the bought items
    U0    (1, 0)      3, 2, 2, 0, 1, 0.5             0       1 2 4 5 3      (1, 2 tie: the smaller row first)
    U1    (0, 1)      0, 1, 1, 3, 2, 0.5             3 4     1 2 5 0
    U2    (1, 1)      3, 3, 3, 3, 3, 1               -       0 1 2 3 4 5    (an empty purchases.txt line)
    U3    (.5, .25)   1.5, 1.25, 1.25, .75, 1, .375  1       0 2 4 3 5

Item attributes (kg.csv), for the rules:

    item  in_category   by_brand  has_style                           has_color
    0I0   A             -         Modern                              Cherry, White
    0I1   A             -         Modern_2 (also named "Modern")      Walnut
    0I2   B             -         -                                   White
    0I3   B             -         -                                   Cherry, Walnut
    0I4   -             X         -                                   -
    0I5   A, B          -         -                                   Brown
    category:C is in auxs.csv but no item has it; category:A pairs_with category:B, color:Cherry and color:Walnut are
    shade_of color:Brown (aux -> aux).
Score spread (rank 1 - last rank, at most 20): U0 2, U1 1, U2 2, U3 1.125 -> median 1.5625.
Mean of the bought items' vectors (foldin), the bought items not ranked: U0 (3, 0) 6, U1 (.5, 2.5) 2, U3 (2, 1) 4.5,
U2 bought nothing -> median 4.5. One bought item's vector, the bought items not ranked: U0 item 0 gives 6, U3 item 1
gives 4.5, U1 item 3 or 4 gives 3 or 2.5 -> median 4.5.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

USERS = np.array([[1, 0], [0, 1], [1, 1], [0.5, 0.25]], dtype=np.float32)
ITEMS = np.array([[3, 0], [2, 1], [2, 1], [0, 3], [1, 2], [0.5, 0.5]], dtype=np.float32)
USER_IDS = ["U0", "U1", "U2", "U3"]
ITEM_IDS = ["0I0", "0I1", "0I2", "0I3", "0I4", "0I5"]          # a leading zero, kept as text
ITEM_NAMES = ["Item 0, red", "Item 1", "Item 2", "Item 3", "Item 4", "Item 5"]
PURCHASES = [[0], [3, 4], [], [1]]
RANKINGS = [[1, 2, 4, 5, 3], [1, 2, 5, 0], [0, 1, 2, 3, 4, 5], [0, 2, 4, 3, 5]]
AUXS = [("category:A", "A", "category"), ("category:B", "B", "category"), ("brand:X", "X", "brand"),
        ("category:C", "C", "category"), ("style:Modern", "Modern", "style"), ("style:Modern_2", "Modern", "style"),
        ("color:Cherry", "Cherry", "color"), ("color:Walnut", "Walnut", "color"), ("color:Brown", "Brown", "color"),
        ("color:White", "White", "color")]
RELATIONS = [("in_category", "item", "aux", "{head} is in {tails}", "{tail} holds {head}"),
             ("by_brand", "item", "aux", "{head} is made by {tails}", "{tail} makes {head}"),
             ("pairs_with", "aux", "aux", "{head} pairs with {tails}", "{tail} pairs with {head}"),
             ("has_style", "item", "aux", "{head} is in {tails} style", "{tail} is the style of {head}"),
             ("has_color", "item", "aux", "{head} is {tails}", "{tail} is the color of {head}"),
             ("shade_of", "aux", "aux", "{head} is a shade of {tails}", "{tail} has the shade {head}")]
KG = [("item", "0I0", "in_category", "aux", "category:A"), ("item", "0I1", "in_category", "aux", "category:A"),
      ("item", "0I2", "in_category", "aux", "category:B"), ("item", "0I3", "in_category", "aux", "category:B"),
      ("item", "0I4", "by_brand", "aux", "brand:X"), ("aux", "category:A", "pairs_with", "aux", "category:B"),
      ("item", "0I5", "in_category", "aux", "category:A"), ("item", "0I5", "in_category", "aux", "category:B"),
      ("item", "0I0", "has_style", "aux", "style:Modern"), ("item", "0I1", "has_style", "aux", "style:Modern_2"),
      ("item", "0I0", "has_color", "aux", "color:Cherry"), ("item", "0I0", "has_color", "aux", "color:White"),
      ("item", "0I1", "has_color", "aux", "color:Walnut"), ("item", "0I2", "has_color", "aux", "color:White"),
      ("item", "0I3", "has_color", "aux", "color:Cherry"), ("item", "0I3", "has_color", "aux", "color:Walnut"),
      ("item", "0I5", "has_color", "aux", "color:Brown"),
      ("aux", "color:Cherry", "shade_of", "aux", "color:Brown"), ("aux", "color:Walnut", "shade_of", "aux", "color:Brown")]
SPREAD = 1.5625
FOLDIN_SPREAD = ONE_ITEM_SPREAD = 4.5
MODEL_VERSION = "20261206-000000_spike"
SAMPLE_USERS, SAMPLE_TOP = (0, 3), 2
FILES = ("user_emb.f32", "item_emb.f32", "user_ids.txt", "item_ids.txt", "sample_scores.csv", "purchases.txt",
         "items.csv", "kg.csv", "auxs.csv", "relations.csv")


def sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def sample_rows() -> list:
    """sample_scores.csv rows, computed as mySPiKE does: float64 dots, bought items at -inf, a stable sort."""
    rows = []
    for u in SAMPLE_USERS:
        scores = ITEMS.astype(np.float64) @ USERS[u].astype(np.float64)
        scores[PURCHASES[u]] = -np.inf
        for rank, i in enumerate(np.argsort(-scores, kind="stable")[:SAMPLE_TOP], 1):
            rows.append([USER_IDS[u], u, 3, rank, ITEM_IDS[i], int(i), f"{scores[i]:.6f}", ITEM_NAMES[i]])
    return rows


def write_bundle(folder: Path) -> Path:
    folder.mkdir(parents=True)
    USERS.astype("<f4").tofile(folder / "user_emb.f32")
    ITEMS.astype("<f4").tofile(folder / "item_emb.f32")
    for name, ids in (("user_ids.txt", USER_IDS), ("item_ids.txt", ITEM_IDS)):
        (folder / name).write_text("".join(i + "\n" for i in ids), encoding="utf-8", newline="\n")
    (folder / "purchases.txt").write_text("".join(" ".join(map(str, p)) + "\n" for p in PURCHASES),
                                          encoding="utf-8", newline="\n")
    write_csv(folder / "sample_scores.csv",
              ["user_id", "user_row", "user_train_items", "rank", "item_id", "item_row", "score", "item_name"],
              sample_rows())
    write_csv(folder / "items.csv", ["item_id", "name"], zip(ITEM_IDS, ITEM_NAMES))
    write_csv(folder / "kg.csv", ["head_type", "head", "relation", "tail_type", "tail"], KG)
    write_csv(folder / "auxs.csv", ["aux_id", "name", "aux_type"], AUXS)
    write_csv(folder / "relations.csv", ["relation", "head_type", "tail_type", "sentence", "reverse_sentence"],
              RELATIONS)
    rehash(folder)
    return folder


def rehash(folder: Path, **changes) -> None:
    """Write manifest.json with the files' current hashes; changes replace keys (None removes one)."""
    m = {"formatVersion": 2, "modelVersion": MODEL_VERSION, "dataset": "toy_v1", "score": "dot",
         "normalized": False, "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": 2,
         "users": {"vectors": "user_emb.f32", "ids": "user_ids.txt", "rows": len(USER_IDS)},
         "items": {"vectors": "item_emb.f32", "ids": "item_ids.txt", "rows": len(ITEM_IDS)},
         "sha256": {name: sha256(folder / name) for name in FILES if (folder / name).exists()}}
    for k, v in changes.items():
        if v is None:
            m.pop(k)
        else:
            m[k] = v
    (folder / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


EXTRA_IDS = ["0X0", "0X1"]                     # score-only extra items (serving/extra.py, 9-9)
EXTRA = np.array([[2, 2], [0, 4]], dtype=np.float32)
EXTRA_NAMES = ["Extra 0", "Extra 1"]


def write_extra(folder: Path, ids=EXTRA_IDS, vectors=EXTRA, names=EXTRA_NAMES, **changes) -> Path:
    """An extra items folder for the toy bundle; changes replace manifest keys (None removes one)."""
    folder.mkdir(parents=True)
    np.asarray(vectors, dtype="<f4").tofile(folder / "item_emb.f32")
    write_csv(folder / "items.csv", ["item_id", "name"], zip(ids, names))
    m = {"kind": "extra_items", "formatVersion": 1, "baseModelVersion": MODEL_VERSION, "dataset": "toy_v1", "dim": 2,
         "rows": len(ids), "method": "test", "sha256": {n: sha256(folder / n) for n in ("item_emb.f32", "items.csv")}}
    for k, v in changes.items():
        if v is None:
            m.pop(k)
        else:
            m[k] = v
    (folder / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return folder


def replace(folder: Path, name: str, old: str, new: str, *, keep_hash: bool = False) -> None:
    """Edit one bundle file; the manifest gets the new hash unless keep_hash."""
    text = (folder / name).read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, old)
    (folder / name).write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    if not keep_hash:
        rehash(folder)
