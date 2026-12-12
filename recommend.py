"""Look at a serving bundle from the command line (harness design 1.3): check it, or show a request's
recommendations.

    python recommend.py <bundle folder> [--spec specs/<domain>.json] [--attributes attributes/<domain>.csv]
                        [--photo-spread S]                                  check, show what it holds
    python recommend.py <bundle folder> [user_id] [--items ID,ID,...] [--weights W,W,...] [--viewing ID]
                        [--vector X,X,... --vector-model VERSION] [--input NAME=V,V,...] [--spec ...]
                        [--attributes ...] [--photo-spread S] [--rows [--row-order FILE]] [-n N] [--json]
                                                                            a request's top N items (per row)
    python recommend.py <bundle folder> [user_id] [--items ...] [--viewing ID] [--vector ...] --candidates ID,ID,...
                                                                            the candidates' scores (no rules)

The request needs a basis (harness design 3.1): a user of the dataset, a list of items (--items, a new user's
items or a cart), a photo vector (--vector, from the photo projector of the bundle's model), or the item on screen
(--viewing; an item outside the bundle that --attributes lists stands in as the mean of the bundle items sharing
its value there). --input gives the user's inputs for the spec's rules (⑥), once per name. The bundle is a mySPiKE
export/ folder (formatVersion 2). Loading it runs every check of harness design
2.2, the self-check against sample_scores.csv included. Without --spec the list is the model's score order with the
bought items and the viewing item left out; with it, the spec's rules apply (chapter 4) and N defaults to the spec's
list_length. --rows asks for the rows layout of the spec (harness design 4.8), in the order of --row-order if
given; --candidates gives the model scores and the 0 - 1 scores of a service's candidates (3.6).

Exit codes: 0 done, 2 bad request, spec or attribute file (unknown user, no basis, n out of range, a mistake in a
file), 3 the bundle failed a check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from serving.attributes import AttributesError
from serving.bundle import FILES, BundleError
from serving.recommender import MAX_CANDIDATES, MAX_N, SPREAD_RANK, SPREADS, Recommender, RequestError
from serving.spec import SpecError


def ids(text: str) -> list:
    return [x for x in text.split(",") if x]


def numbers(text: str) -> list:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"쉼표로 구분한 수가 아닙니다: {text[:40]}") from None


def named(text: str) -> tuple:
    """NAME=V,V,... -> (name, [values])."""
    name, sep, values = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"이름=값,값,... 꼴이어야 합니다: {text[:40]}")
    return name.strip(), [v for v in values.split(",") if v.strip()]


def positive(text: str) -> float:
    try:
        x = float(text)
    except ValueError:
        x = 0.0
    if not x > 0 or x == float("inf"):
        raise argparse.ArgumentTypeError(f"0보다 큰 수여야 합니다: {text}")
    return x


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="check a serving bundle or show a request's recommendations")
    p.add_argument("bundle", type=Path, help="serving bundle folder (mySPiKE data/<domain>/train/<run>/export)")
    p.add_argument("user_id", nargs="?", help="a user id of the dataset")
    p.add_argument("--items", type=ids, help="the user's items, comma separated (a new user, a cart)")
    p.add_argument("--weights", type=numbers, help="a weight for each of --items, comma separated (e.g. ratings)")
    p.add_argument("--viewing", help="the item on screen")
    p.add_argument("--vector", type=numbers, help="a photo vector, comma separated (the bundle's dimension); "
                                                  "write --vector=-0.1,... when it starts with a minus")
    p.add_argument("--vector-model", help="the model version the photo vector was made for")
    p.add_argument("--input", type=named, action="append", metavar="NAME=V,V,...",
                   help="a user input for the spec's rules, e.g. pregnancy=pregnant (repeat for more names)")
    p.add_argument("--spec", type=Path, help="the domain's spec, e.g. specs/<domain>.json (default: no rules)")
    p.add_argument("--attributes", type=Path, help="the domain's rule-only attribute file, e.g. "
                                                   "attributes/<domain>.csv")
    p.add_argument("--photo-spread", type=positive, help="the score spread of photo vectors (default: a mean "
                                                          "vector's)")
    p.add_argument("--rows", action="store_true", help="the rows layout of the spec (one row per value)")
    p.add_argument("--row-order", type=Path, help="the row order file, e.g. attributes/<domain>_rows.csv")
    p.add_argument("--candidates", type=ids, help=f"score these items (1 to {MAX_CANDIDATES:,}), comma separated, "
                                                  f"with no rules")
    p.add_argument("-n", type=int, help=f"number of items, 1 to {MAX_N} (default: the spec's list_length, else 10; "
                                        f"per row with --rows: the spec's rows.size)")
    p.add_argument("--json", action="store_true", help="print the response as JSON")
    return p.parse_args(argv)


def request_of(a: argparse.Namespace) -> dict:
    inputs = None
    if a.input:
        inputs = {}
        for name, values in a.input:
            inputs.setdefault(name, []).extend(values)
    return {"user_id": a.user_id, "user_items": a.items, "user_item_weights": a.weights, "query_vector": a.vector,
            "vector_model": a.vector_model, "viewing_item": a.viewing, "inputs": inputs}


def summary(rec: Recommender, seconds: float) -> str:
    b, spec = rec.bundle, rec.spec
    sample_users = len({s.user_row for s in b.samples})
    rules = "".join(f"\n  {k}. {r.name} ({r.summary()})" for k, r in enumerate(spec.rules, 1))
    spreads = ", ".join(f"{name} {rec.spreads[kind]:.3f}" for kind, name in SPREADS.items())
    photo = "서버 설정값" if rec.photo_spread_given else "상품 목록 평균의 폭"
    f = rec.attribute_file
    attributes = "없음" if f is None else (
        f"{f.path.name} (sha256 {f.label}), 관계 "
        + ", ".join(f"{rel} {'→'.join(kind)} {len(f.rows[rel]):,}줄"
                    + (f" (묶음 밖 상품 {len(f.outside[rel]):,}개)" if rel in f.outside else "")
                    for rel, kind in f.kinds.items()))
    inputs = f", 입력 {', '.join(spec.inputs)}" if spec.inputs else ""
    order = rec.row_order
    rows = (spec.rows.text() if spec.rows else "줄 모드: 없음") + (
        f". 줄 순서 파일 {order.path.name} (sha256 {order.label}, 기준 값 {len(order.targets):,}개)" if order else "")
    return "\n".join([
        f"묶음: {b.folder}",
        f"데이터 {b.dataset}, 모델 {b.model_version} (사용자 {len(b.user_ids):,}명, 상품 {len(b.item_ids):,}개, "
        f"{b.users.shape[1]}차원)",
        f"속성: 지식 그래프 {len(b.kg):,}줄, 값 {len(b.auxs):,}개, 관계 {len(b.relations)}개",
        f"확인 통과 ({seconds:.1f}초): 파일 {len(FILES)}개의 해시, 행 수, 구매·지식 그래프의 ID, "
        f"자체 점검 (사용자 {sample_users}명, sample_scores.csv {len(b.samples)}행)",
        f"규칙 전용 속성 파일: {attributes}",
        f"점수 폭 (1위와 {SPREAD_RANK}위 차이의 중앙값): {spreads}. 사진 벡터는 {photo}",
        f"{spec.levels_text(rec.spread)} (학습된 사용자 기준)",
        f"명세: {spec.label}, 목록 {spec.list_length}개, 산 상품 {'뺌' if spec.exclude_purchased else '안 뺌'}, "
        f"규칙 {len(spec.rules)}개{inputs}{rules}",
        rows,
    ])


def basis_text(rec: Recommender, a: argparse.Namespace) -> str:
    """What the list was scored against, e.g. "사용자 U3 (산 상품 1개는 뺌)"."""
    basis = rec.basis(**request_of(a))
    kind = {"user_id": f"사용자 {a.user_id}", "query_vector": "사진 벡터",
            "user_items": f"상품 목록의 {'가중 ' if a.weights else ''}평균",
            "viewing_item": f"보고 있는 상품 {a.viewing}"
                            + (" (묶음에 없어 같은 값 상품들의 평균)" if basis.stand_in else "")}[basis.kind]
    bought = f"산 상품 {basis.purchased.size}개{'는 뺌' if rec.spec.exclude_purchased else ''}"
    viewing = f", 보고 있는 상품 {a.viewing}은 뺌" if basis.viewing is not None else ""
    return f"{kind} ({bought}{viewing})"


def table(rec: Recommender, a: argparse.Namespace, result: dict) -> str:
    b = rec.bundle
    files = f"명세 {result['spec_version']}" + (f", 속성 파일 {result['attributes_version']}"
                                                if result["attributes_version"] else "")
    lines = [f"{b.dataset} / {b.model_version}, {files}, {basis_text(rec, a)}",
             f"순위  {'상품 ID':<10}  {'점수':>8}  {'모델 점수':>6}  이름  [적용된 규칙]"]   # a Hangul letter is two columns wide
    def rows_of(items: list) -> list:
        return [f"{it['rank']:>4}  {it['item_id']:<12}  {it['score']:>10.6f}  {it['model_score']:>10.6f}  {it['name']}"
                + (f"  {it['applied']}" if it["applied"] else "") for it in items]

    if "rows" in result:
        for k, row in enumerate(result["rows"], 1):
            lines += [f"== 줄 {k}: {row['value']} ({row['value_id']}, {len(row['items'])}개)"] + rows_of(row["items"])
    else:
        lines += rows_of(result["items"])
    lines += [f"알림: {w}" for w in result["warnings"]]
    return "\n".join(lines)


def score_table(rec: Recommender, result: dict) -> str:
    lines = [f"{rec.bundle.dataset} / {rec.bundle.model_version}, 기준 {result['basis']}, 규칙 없음",
             f"{'상품 ID':<10}  {'점수':>8}  {'0~1':>8}  이름"]
    lines += [f"{it['item_id']:<12}  " + ("      없음        없음" if it["score"] is None
                                         else f"{it['score']:>10.6f}  {it['score01']:>8.6f}  {it['name']}")
              for it in result["items"]]
    lines += [f"알림: {w}" for w in result["warnings"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    a = parse_args(argv)
    start = time.perf_counter()
    try:
        rec = Recommender.open(a.bundle, a.spec, a.attributes, a.photo_spread, a.row_order)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
    except AttributesError as e:
        print("속성 파일 오류:\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    except SpecError as e:
        print(f"명세 오류 ({a.spec}):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    request = request_of(a)
    if all(v is None for v in request.values()) and a.candidates is None:
        print(summary(rec, time.perf_counter() - start))
        return 0
    try:
        if a.candidates is not None:
            request.pop("inputs")
            result = rec.score_items(a.candidates, **request)
        else:
            result = rec.recommend(n=a.n, layout="rows" if a.rows else "list", **request)
    except RequestError as e:
        print(f"오류: {e}")
        return 2
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(score_table(rec, result) if a.candidates is not None else table(rec, a, result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
