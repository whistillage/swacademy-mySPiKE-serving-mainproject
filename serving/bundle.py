"""Read a serving bundle and check it (harness design chapter 2).

A serving bundle is the export/ folder that mySPiKE's tools/export_embeddings.py writes for a training run,
formatVersion 2:

    user_emb.f32, item_emb.f32   float32, little-endian, row-major [rows, dim], no header
    user_ids.txt, item_ids.txt   line n = the id of row n
    sample_scores.csv            a few users' top items with scores, for the self-check (recommender.py)
    purchases.txt                line n = the item rows user row n bought, ascending
    items.csv, kg.csv,           the data spec's files, only the items the model knows; items.csv row n = item row n
    auxs.csv, relations.csv
    manifest.json                the format, the run it came from, the sha256 of every file above

load_bundle() refuses a bundle that fails a check of harness design 2.2 with a BundleError naming the file and the problem.
"""

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 2
FORMAT = {"score": "dot", "dtype": "float32", "byteOrder": "little", "layout": "row-major"}   # what the harness reads
SPEC_COLUMNS = {"items.csv": ("item_id", "name"),               # the data spec's columns, in its order
                "kg.csv": ("head_type", "head", "relation", "tail_type", "tail"),
                "auxs.csv": ("aux_id", "name", "aux_type"),
                "relations.csv": ("relation", "head_type", "tail_type", "sentence", "reverse_sentence")}
SAMPLE_COLUMNS = ("user_id", "user_row", "rank", "item_id", "item_row", "score")   # what the self-check reads
FILES = ("user_emb.f32", "item_emb.f32", "user_ids.txt", "item_ids.txt", "sample_scores.csv", "purchases.txt",
         *SPEC_COLUMNS)
NODE_TYPES = ("item", "aux")


class BundleError(Exception):
    pass


@dataclass
class Sample:
    """A sample_scores.csv row."""
    user_id: str
    user_row: int
    rank: int
    item_id: str
    item_row: int
    score: float                     # rounded to 6 decimals in the file


@dataclass
class Bundle:
    folder: Path
    manifest: dict
    users: np.ndarray                # [users, dim] float64: the float32 vectors in the precision scores use
    items: np.ndarray                # [items, dim] float64
    user_ids: list
    item_ids: list
    item_names: list
    purchases: list                  # user row -> its item rows (int array, ascending)
    kg: list                         # kg.csv rows (head_type, head, relation, tail_type, tail)
    auxs: dict                       # aux_id -> (name, aux_type)
    relations: dict                  # relation -> (head_type, tail_type)
    samples: list                    # sample_scores.csv rows (Sample)
    user_rows: dict = field(init=False)   # user_id -> row
    item_rows: dict = field(init=False)   # item_id -> row

    def __post_init__(self):
        self.user_rows = {u: row for row, u in enumerate(self.user_ids)}
        self.item_rows = {i: row for row, i in enumerate(self.item_ids)}

    @property
    def dataset(self) -> str:
        return self.manifest["dataset"]

    @property
    def model_version(self) -> str:
        return self.manifest["modelVersion"]


def file_hash(path: Path) -> str:
    """'sha256:<hex>', as mySPiKE writes it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def read_manifest(folder: Path) -> dict:
    file = folder / "manifest.json"
    if not file.is_file():
        raise BundleError(f"서빙 묶음 폴더가 아니거나 manifest.json이 없습니다: {folder}")
    try:
        m = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BundleError(f"manifest.json을 읽을 수 없습니다: {e}") from None
    if not isinstance(m, dict) or m.get("formatVersion") != FORMAT_VERSION:
        found = m.get("formatVersion") if isinstance(m, dict) else None
        raise BundleError(f"formatVersion이 {FORMAT_VERSION}가 아닙니다 ({found}): "
                          f"mySPiKE의 tools/export_embeddings.py로 다시 내보내세요")
    wrong = {k: m.get(k) for k, v in FORMAT.items() if m.get(k) != v}
    if wrong:
        raise BundleError(f"manifest.json의 형식이 하네스가 읽는 것({FORMAT})과 다릅니다: {wrong}")
    try:
        sizes = (m["users"]["rows"], m["items"]["rows"], m["dim"])
        m["dataset"], m["modelVersion"], m["sha256"]
    except (KeyError, TypeError) as e:
        raise BundleError(f"manifest.json에 {e} 키가 없습니다") from None
    if not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in sizes):
        raise BundleError(f"manifest.json의 행 수와 차원이 양의 정수가 아닙니다: {sizes}")
    return m


def check_hashes(folder: Path, hashes) -> None:
    if not isinstance(hashes, dict) or any(n not in hashes for n in FILES):
        missing = [n for n in FILES if not isinstance(hashes, dict) or n not in hashes]
        raise BundleError(f"manifest.json의 sha256에 없는 파일: {missing}")
    for name in FILES:
        if not (folder / name).is_file():
            raise BundleError(f"파일이 없습니다: {name}")
        if file_hash(folder / name) != hashes[name]:
            raise BundleError(f"{name}의 sha256이 manifest.json과 다릅니다 (내보낸 뒤 바뀐 파일)")


def read_vectors(file: Path, rows: int, dim: int) -> np.ndarray:
    if file.stat().st_size != rows * dim * 4:
        raise BundleError(f"{file.name}의 크기({file.stat().st_size:,}바이트)가 manifest.json의 "
                          f"{rows:,}행 x {dim}차원 float32와 맞지 않습니다")
    flat = np.fromfile(file, dtype="<f4")
    if not np.isfinite(flat).all():
        raise BundleError(f"{file.name}에 유한하지 않은 값(NaN, inf)이 있습니다")
    return flat.reshape(rows, dim).astype(np.float64)


def read_lines(file: Path) -> list:
    """The lines of a text file written with a newline after every line."""
    lines = file.read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def read_ids(file: Path, rows: int) -> list:
    ids = read_lines(file)
    if len(ids) != rows:
        raise BundleError(f"{file.name}의 줄 수({len(ids):,})가 manifest.json의 행 수({rows:,})와 다릅니다")
    if "" in ids or len(set(ids)) != rows:
        raise BundleError(f"{file.name}에 빈 ID나 두 번 나온 ID가 있습니다")
    return ids


def read_purchases(file: Path, n_users: int, n_items: int) -> list:
    lines = read_lines(file)
    if len(lines) != n_users:
        raise BundleError(f"purchases.txt의 줄 수({len(lines):,})가 사용자 행 수({n_users:,})와 다릅니다")
    out = []
    for n, line in enumerate(lines, 1):
        try:
            rows = np.array([int(x) for x in line.split()], dtype=np.int64)
        except ValueError:
            raise BundleError(f"purchases.txt {n}번째 줄에 정수가 아닌 값이 있습니다") from None
        if rows.size and (rows.min() < 0 or rows.max() >= n_items):
            raise BundleError(f"purchases.txt {n}번째 줄에 범위(0 ~ {n_items - 1:,}) 밖의 상품 행이 있습니다")
        if (np.diff(rows) <= 0).any():
            raise BundleError(f"purchases.txt {n}번째 줄이 오름차순이 아니거나 같은 상품이 두 번 있습니다")
        out.append(rows)
    return out


def read_table(folder: Path, name: str) -> list:
    """A data spec file's rows as tuples; its header must be the spec's columns."""
    with open(folder / name, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    columns = SPEC_COLUMNS[name]
    if not rows or tuple(rows[0]) != columns:
        raise BundleError(f"{name}의 머리글이 {','.join(columns)}가 아닙니다")
    bad = next((n for n, r in enumerate(rows[1:], 2) if len(r) != len(columns)), None)
    if bad:
        raise BundleError(f"{name} {bad}번째 줄의 칸 수가 {len(columns)}개가 아닙니다")
    return [tuple(r) for r in rows[1:]]


def unique(rows: list, name: str) -> dict:
    """{first column: the rest}; the first column must not repeat."""
    out = {r[0]: r[1:] for r in rows}
    if len(out) != len(rows):
        raise BundleError(f"{name}에 두 번 나온 {SPEC_COLUMNS[name][0]}가 있습니다")
    return out


def check_kg(kg: list, item_ids: list, auxs: dict, relations: dict) -> None:
    known = {"item": set(item_ids), "aux": auxs}
    where = {"item": "item_ids.txt", "aux": "auxs.csv"}
    for n, (head_type, head, relation, tail_type, tail) in enumerate(kg, 2):
        if relation not in relations:
            raise BundleError(f"kg.csv {n}번째 줄: relations.csv에 없는 관계 {relation}")
        if (head_type, tail_type) != relations[relation]:
            raise BundleError(f"kg.csv {n}번째 줄: {relation}의 머리·꼬리 종류({head_type}, {tail_type})가 "
                              f"relations.csv{relations[relation]}와 다릅니다")
        for kind, node in ((head_type, head), (tail_type, tail)):
            if node not in known[kind]:
                raise BundleError(f"kg.csv {n}번째 줄: {where[kind]}에 없는 {kind} ID {node}")


def read_samples(file: Path) -> list:
    with open(file, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in SAMPLE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise BundleError(f"sample_scores.csv에 없는 칸: {missing}")
        try:
            samples = [Sample(r["user_id"], int(r["user_row"]), int(r["rank"]), r["item_id"], int(r["item_row"]),
                              float(r["score"])) for r in reader]
        except (TypeError, ValueError) as e:
            raise BundleError(f"sample_scores.csv에 숫자가 아닌 값이 있습니다: {e}") from None
    if not samples:
        raise BundleError("sample_scores.csv에 행이 없습니다 (자체 점검을 할 수 없음)")
    return samples


def load_bundle(folder: Path) -> Bundle:
    """Read every file of the bundle and check it (harness design 2.2, all but the self-check)."""
    folder = Path(folder)
    m = read_manifest(folder)
    check_hashes(folder, m["sha256"])
    n_users, n_items, dim = m["users"]["rows"], m["items"]["rows"], m["dim"]
    users = read_vectors(folder / "user_emb.f32", n_users, dim)
    items = read_vectors(folder / "item_emb.f32", n_items, dim)
    user_ids = read_ids(folder / "user_ids.txt", n_users)
    item_ids = read_ids(folder / "item_ids.txt", n_items)
    purchases = read_purchases(folder / "purchases.txt", n_users, n_items)

    names = read_table(folder, "items.csv")
    if [r[0] for r in names] != item_ids:
        raise BundleError("items.csv의 상품 ID가 item_ids.txt와 같은 순서로 같지 않습니다")
    auxs = unique(read_table(folder, "auxs.csv"), "auxs.csv")
    relations = {r: (h, t) for r, (h, t, _, _) in unique(read_table(folder, "relations.csv"), "relations.csv").items()}
    odd = sorted({t for pair in relations.values() for t in pair} - set(NODE_TYPES))
    if odd:
        raise BundleError(f"relations.csv에 item, aux가 아닌 종류가 있습니다: {odd}")
    kg = read_table(folder, "kg.csv")
    check_kg(kg, item_ids, auxs, relations)
    return Bundle(folder, m, users, items, user_ids, item_ids, [r[1] for r in names], purchases, kg, auxs, relations,
                  read_samples(folder / "sample_scores.csv"))
