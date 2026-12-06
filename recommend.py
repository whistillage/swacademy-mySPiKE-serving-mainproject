"""Look at a serving bundle from the command line (design 2.2): check it, or show a user's recommendations.

    python recommend.py <bundle folder> [--spec specs/<domain>.json]                      check, show what it holds
    python recommend.py <bundle folder> <user_id> [--spec ...] [-n N] [--json]            a user's top N items

The bundle is a mySPiKE export/ folder (formatVersion 2). Loading it runs every check of design 3.2, the self-check
against sample_scores.csv included, so a bundle that loads meets 완료 기준 1. Without --spec the list is the model's
score order with the user's purchased items left out; with it, the spec's rules apply (design chapter 4) and N
defaults to the spec's list_length.

Exit codes: 0 done, 2 bad request or spec (unknown user, n out of range, a spec mistake), 3 the bundle failed a check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from serving.bundle import FILES, BundleError
from serving.recommender import MAX_N, SPREAD_RANK, Recommender, RequestError
from serving.spec import SpecError


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="check a serving bundle or show a user's recommendations")
    p.add_argument("bundle", type=Path, help="serving bundle folder (mySPiKE data/<domain>/train/<run>/export)")
    p.add_argument("user_id", nargs="?", help="a user id of the dataset; leave out to check the bundle only")
    p.add_argument("--spec", type=Path, help="the domain's spec, e.g. specs/<domain>.json (default: no rules)")
    p.add_argument("-n", type=int, help=f"number of items, 1 to {MAX_N} (default: the spec's list_length, else 10)")
    p.add_argument("--json", action="store_true", help="print the response as JSON")
    return p.parse_args(argv)


def summary(rec: Recommender, seconds: float) -> str:
    b, spec = rec.bundle, rec.spec
    sample_users = len({s.user_row for s in b.samples})
    rules ="".join(f"\n  {k}. {r.name} ({r.relation}, {r.compare_to}, {r.action})" for k, r in enumerate(spec.rules, 1))
    return "\n".join([
        f"묶음: {b.folder}",
        f"데이터 {b.dataset}, 모델 {b.model_version} (사용자 {len(b.user_ids):,}명, 상품 {len(b.item_ids):,}개, "
        f"{b.users.shape[1]}차원)",
        f"속성: 지식 그래프 {len(b.kg):,}줄, 값 {len(b.auxs):,}개, 관계 {len(b.relations)}개",
        f"확인 통과 ({seconds:.1f}초): 파일 {len(FILES)}개의 해시, 행 수, 구매·지식 그래프의 ID, "
        f"자체 점검 (사용자 {sample_users}명, sample_scores.csv {len(b.samples)}행)",
        f"점수 폭 (1위와 {SPREAD_RANK}위 차이의 중앙값): {rec.spread:.3f}. {spec.levels_text(rec.spread)}",
        f"명세: {spec.label}, 목록 {spec.list_length}개, 산 상품 {'뺌' if spec.exclude_purchased else '안 뺌'}, "
        f"규칙 {len(spec.rules)}개{rules}",
    ])


def table(rec: Recommender, result: dict) -> str:
    b = rec.bundle
    bought = len(b.purchases[b.user_rows[result["user_id"]]])
    lines = [f"{b.dataset} / {b.model_version}, 명세 {result['spec_version']}, 사용자 {result['user_id']} "
             f"(산 상품 {bought}개{'는 뺌' if rec.spec.exclude_purchased else ''})",
             f"순위  {'상품 ID':<10}  {'점수':>8}  {'모델 점수':>6}  이름  [적용된 규칙]"]   # a Hangul letter is two columns wide
    lines += [f"{it['rank']:>4}  {it['item_id']:<12}  {it['score']:>10.6f}  {it['model_score']:>10.6f}  {it['name']}"
              + (f"  {it['applied']}" if it["applied"] else "") for it in result["items"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    a = parse_args(argv)
    start = time.perf_counter()
    try:
        rec = Recommender.open(a.bundle, a.spec)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
    except SpecError as e:
        print(f"명세 오류 ({a.spec}):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    if a.user_id is None:
        print(summary(rec, time.perf_counter() - start))
        return 0
    try:
        result = rec.recommend(a.user_id, a.n)
    except RequestError as e:
        print(f"오류: {e}")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2) if a.json else table(rec, result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
