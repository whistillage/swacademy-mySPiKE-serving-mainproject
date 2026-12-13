"""Score-only extra items (9-9, the interior site): vectors of items the model never trained on, put in the bundle's
item space by another way (interior room: photo-text projections, 11,259 items), so that score_items, the cosines
of purpose similar and the plain order of purpose raw cover them as the site's own model files did. recommend and
its rules (the attribute file, the spec) stay on the bundle's trained items.

A folder that tools/make_extra_items.py writes:

    item_emb.f32     float32, little-endian, row-major [rows, dim], no header; the same scale as the bundle's
    items.csv        item_id,name; row n = vector row n
    manifest.json    {"kind": "extra_items", "formatVersion": 1, "baseModelVersion": <the bundle's modelVersion>,
                      "dim", "rows", "method", "source", "sha256": {"item_emb.f32", "items.csv"}}

load_extra() refuses a folder for another model, with a different dim, a changed file, or an item that the bundle
already holds (BundleError: the domain is not loaded, like a bundle that fails a check).
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from serving.bundle import BundleError, file_hash, read_vectors

KIND = "extra_items"
FORMAT_VERSION = 1
FILES = ("item_emb.f32", "items.csv")


@dataclass(frozen=True)
class ExtraItems:
    folder: Path
    manifest: dict
    vectors: np.ndarray          # [rows, dim] float64
    item_ids: list
    item_names: list

    @property
    def method(self) -> str:
        return self.manifest.get("method", "")


def read_items(file: Path) -> tuple:
    with open(file, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["item_id", "name"]:
        raise BundleError(f"추가 상품: {file.name}의 머리글이 item_id,name이 아닙니다")
    if any(len(r) != 2 or not r[0] for r in rows[1:]):
        raise BundleError(f"추가 상품: {file.name}에 칸이 2개가 아니거나 item_id가 빈 줄이 있습니다")
    ids = [r[0] for r in rows[1:]]
    if len(set(ids)) != len(ids):
        raise BundleError(f"추가 상품: {file.name}에 두 번 나온 item_id가 있습니다")
    return ids, [r[1] for r in rows[1:]]


def load_extra(folder, bundle) -> ExtraItems:
    """Read and check an extra items folder for `bundle` (BundleError)."""
    folder = Path(folder)
    file = folder / "manifest.json"
    if not file.is_file():
        raise BundleError(f"추가 상품 폴더가 아니거나 manifest.json이 없습니다: {folder}")
    try:
        m = json.loads(file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BundleError(f"추가 상품: manifest.json을 읽을 수 없습니다: {e}") from None
    if not isinstance(m, dict) or m.get("kind") != KIND or m.get("formatVersion") != FORMAT_VERSION:
        raise BundleError(f"추가 상품: manifest.json의 kind·formatVersion이 {KIND}·{FORMAT_VERSION}가 아닙니다 ({folder})")
    if m.get("baseModelVersion") != bundle.model_version:
        raise BundleError(f"추가 상품의 모델({m.get('baseModelVersion')})이 묶음의 모델({bundle.model_version})과 "
                          f"다릅니다. 이 모델의 공간에 놓은 벡터여야 합니다")
    dim, rows = m.get("dim"), m.get("rows")
    if dim != bundle.items.shape[1]:
        raise BundleError(f"추가 상품의 차원({dim})이 묶음의 차원({bundle.items.shape[1]})과 다릅니다")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
        raise BundleError(f"추가 상품: manifest.json의 rows가 양의 정수가 아닙니다: {rows!r}")
    hashes = m.get("sha256")
    for name in FILES:
        if not (folder / name).is_file():
            raise BundleError(f"추가 상품: 파일이 없습니다: {name}")
        if not isinstance(hashes, dict) or file_hash(folder / name) != hashes.get(name):
            raise BundleError(f"추가 상품: {name}의 sha256이 manifest.json과 다릅니다 (만든 뒤 바뀐 파일)")
    vectors = read_vectors(folder / "item_emb.f32", rows, dim)
    ids, names = read_items(folder / "items.csv")
    if len(ids) != rows:
        raise BundleError(f"추가 상품: items.csv의 상품 수({len(ids):,})가 manifest.json의 rows({rows:,})와 다릅니다")
    held = [i for i in ids if i in bundle.item_rows]
    if held:
        raise BundleError(f"추가 상품 중 묶음에 이미 있는 상품이 있습니다 ({len(held)}개): {', '.join(held[:5])}")
    return ExtraItems(folder, m, vectors, ids, names)
