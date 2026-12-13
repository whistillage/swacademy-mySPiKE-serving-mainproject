"""Make a score-only extra items folder (serving/extra.py, 9-9) from a model file that holds the bundle's items and
more: the interior site's room file, our bundle's 19,181 trained items followed by 11,259 photo-text projections.

    python tools/make_extra_items.py --bundle <bundle export folder> --source <the site's model folder>
                                     --names <products.csv> -o <new folder>

The source folder is an export the site reads (manifest.json with dim and items.ids/items.vectors, item_emb.f32,
item_ids.txt). Its rows for items the bundle holds must be the bundle's vectors (within 1e-6): the extra rows are
then in the same space. The other rows become the extra items, their names taken from the names file (item_id,name;
every extra item needs one). The new folder gets item_emb.f32 (the source's float32 rows as they are), items.csv
and manifest.json (the bundle's model version, the source and its notes, sha256 of both files); it is checked as
the server reads it before the tool reports. Point the domain's "extra_items" in configs/serve.json at it.

Exit codes: 0 written, 2 the source does not match the bundle or a name is missing (nothing written), 3 the bundle
failed a check.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.bundle import BundleError, file_hash, load_bundle, read_lines  # noqa: E402
from serving.extra import FORMAT_VERSION, KIND, load_extra  # noqa: E402

TOLERANCE = 1e-6


class SourceError(Exception):
    pass


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="make a score-only extra items folder")
    p.add_argument("--bundle", required=True, help="the domain's serving bundle (export folder)")
    p.add_argument("--source", required=True, help="the model folder holding the bundle's items and the extra ones")
    p.add_argument("--names", required=True, help="CSV with item_id and name columns (e.g. the site's products.csv)")
    p.add_argument("-o", "--out", required=True, help="the new folder (must not exist)")
    p.add_argument("--method", default="", help="how the extra vectors were made (written to the manifest)")
    return p.parse_args(argv)


def read_source(folder: Path, dim: int) -> tuple:
    """(manifest, item ids, float32 vectors [rows, dim]) of the source folder."""
    try:
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SourceError(f"원본의 manifest.json을 읽을 수 없습니다: {e}") from None
    items = m.get("items") if isinstance(m.get("items"), dict) else {}
    if m.get("dim") != dim:
        raise SourceError(f"원본의 차원({m.get('dim')})이 묶음의 차원({dim})과 다릅니다")
    if m.get("score", "dot") != "dot" or m.get("normalized"):
        raise SourceError("원본은 정규화하지 않은 내적(dot) 벡터여야 합니다 (묶음과 같은 크기)")
    ids = read_lines(folder / items.get("ids", "item_ids.txt"))
    file = folder / items.get("vectors", "item_emb.f32")
    if file.stat().st_size != len(ids) * dim * 4:
        raise SourceError(f"원본 {file.name}의 크기가 상품 {len(ids):,}개 x {dim}차원과 맞지 않습니다")
    if len(set(ids)) != len(ids) or "" in ids:
        raise SourceError("원본 item_ids에 빈 ID나 두 번 나온 ID가 있습니다")
    return m, ids, np.fromfile(file, dtype="<f4").reshape(len(ids), dim)


def read_names(file: Path) -> dict:
    with open(file, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not {"item_id", "name"} <= set(reader.fieldnames or []):
            raise SourceError(f"{file.name}에 item_id, name 칸이 없습니다")
        return {r["item_id"]: r["name"] for r in reader}


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    try:
        bundle = load_bundle(Path(a.bundle))
    except BundleError as e:
        print(f"묶음 오류: {e}", file=sys.stderr)
        return 3
    try:
        if out.exists():
            raise SourceError(f"이미 있는 폴더입니다: {out}")
        source = Path(a.source)
        m, ids, vectors = read_source(source, bundle.items.shape[1])
        if not np.isfinite(vectors).all():
            raise SourceError("원본 벡터에 유한하지 않은 값(NaN, inf)이 있습니다")
        held = [k for k, i in enumerate(ids) if i in bundle.item_rows]
        if len(held) != len(bundle.item_ids):
            raise SourceError(f"원본에 묶음 상품이 {len(held):,}개뿐입니다 (묶음 {len(bundle.item_ids):,}개): 다른 모델의 "
                              f"파일입니다")
        rows = np.array([bundle.item_rows[ids[k]] for k in held])
        diff = float(np.abs(vectors[held].astype(np.float64) - bundle.items[rows]).max())
        if diff > TOLERANCE:
            raise SourceError(f"원본의 묶음 상품 벡터가 묶음과 다릅니다 (최대 차이 {diff:.3g}): 다른 모델의 파일입니다")
        extra = [k for k, i in enumerate(ids) if i not in bundle.item_rows]
        if not extra:
            raise SourceError("원본에 묶음 밖의 상품이 없습니다")
        names = read_names(Path(a.names))
        unnamed = [ids[k] for k in extra if not names.get(ids[k])]
        if unnamed:
            raise SourceError(f"이름 파일에 없는 추가 상품 ({len(unnamed)}개): {', '.join(unnamed[:10])}")
    except (OSError, SourceError) as e:
        print(f"만들지 않았습니다: {e}", file=sys.stderr)
        return 2

    out.mkdir(parents=True)
    vectors[extra].astype("<f4").tofile(out / "item_emb.f32")
    with open(out / "items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "name"])
        w.writerows((ids[k], names[ids[k]]) for k in extra)
    notes = {k: v for k, v in m.items() if k not in ("users", "items", "dim", "score", "normalized")}
    manifest = {
        "kind": KIND, "formatVersion": FORMAT_VERSION, "baseModelVersion": bundle.model_version,
        "dataset": bundle.dataset, "dim": bundle.items.shape[1], "rows": len(extra),
        "createdAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "method": a.method,
        "source": {"folder": str(source.resolve()), "manifest": notes,
                   "item_emb_sha256": file_hash(source / (m.get("items") or {}).get("vectors", "item_emb.f32")),
                   "bundleRowsChecked": len(held), "maxDiff": diff, "names": str(Path(a.names).resolve())},
        "sha256": {name: file_hash(out / name) for name in ("item_emb.f32", "items.csv")}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_extra(out, bundle)                       # as the server reads it
    print(f"추가 상품 {len(extra):,}개를 {out}에 적었습니다 (묶음 상품 {len(held):,}개 같음, 최대 차이 {diff:.3g})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
