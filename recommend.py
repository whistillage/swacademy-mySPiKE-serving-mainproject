"""Look at a serving bundle from the command line (design 2.2): check it, or show a user's recommendations.

    python recommend.py <bundle folder>                                check the bundle, show what it holds
    python recommend.py <bundle folder> <user_id> [-n 10] [--json]     a user's top n items

The bundle is a mySPiKE export/ folder (formatVersion 2). Loading it runs every check of design 3.2, the self-check
against sample_scores.csv included, so a bundle that loads meets 완료 기준 1. The list is the model's score order
with the user's purchased items left out (the spec's rules come in Step 8-5).

Exit codes: 0 done, 2 bad request (unknown user, n out of range), 3 the bundle failed a check.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from serving.bundle import FILES, BundleError
from serving.recommender import MAX_N, Recommender, RequestError


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="check a serving bundle or show a user's recommendations")
    p.add_argument("bundle", type=Path, help="serving bundle folder (mySPiKE data/<domain>/train/<run>/export)")
    p.add_argument("user_id", nargs="?", help="a user id of the dataset; leave out to check the bundle only")
    p.add_argument("-n", type=int, default=10, help=f"number of items, 1 to {MAX_N} (default 10)")
    p.add_argument("--json", action="store_true", help="print the response as JSON")
    return p.parse_args(argv)


def summary(rec: Recommender, seconds: float) -> str:
    b = rec.bundle
    sample_users = len({s.user_row for s in b.samples})
    return "\n".join([
        f"묶음: {b.folder}",
        f"데이터 {b.dataset}, 모델 {b.model_version} (사용자 {len(b.user_ids):,}명, 상품 {len(b.item_ids):,}개, "
        f"{b.users.shape[1]}차원)",
        f"속성: 지식 그래프 {len(b.kg):,}줄, 값 {len(b.auxs):,}개, 관계 {len(b.relations)}개",
        f"확인 통과 ({seconds:.1f}초): 파일 {len(FILES)}개의 해시, 행 수, 구매·지식 그래프의 ID, "
        f"자체 점검 (사용자 {sample_users}명, sample_scores.csv {len(b.samples)}행)",
    ])


def table(rec: Recommender, result: dict) -> str:
    b = rec.bundle
    bought = len(b.purchases[b.user_rows[result["user_id"]]])
    lines = [f"{b.dataset} / {b.model_version}, 사용자 {result['user_id']} (산 상품 {bought}개는 뺌)",
             f"순위  {'상품 ID':<10}  {'점수':>8}  이름"]                 # a Hangul letter is two columns wide
    lines += [f"{it['rank']:>4}  {it['item_id']:<12}  {it['score']:>10.6f}  {it['name']}" for it in result["items"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    a = parse_args(argv)
    start = time.perf_counter()
    try:
        rec = Recommender.open(a.bundle)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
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
