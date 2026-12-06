"""The harness (design chapter 4): a user's score for every item, the items they bought left out, the top n.
The spec's rules come in Step 8-5; until then the list is the model's score order.

Recommender.open() loads a serving bundle (bundle.py) and checks it against its own sample_scores.csv: the top items
of those users, computed here, must be the file's items with the file's scores (design 3.2, 완료 기준 1).
"""

from pathlib import Path

import numpy as np

from serving.bundle import Bundle, BundleError, load_bundle

MAX_N = 100
SAMPLE_TOLERANCE = 1e-6     # sample_scores.csv rounds to 6 decimals (off by 5e-7 at most): within this is the same


class RequestError(Exception):
    """A request the harness cannot answer (design 6.3): an unknown user, n out of range."""


class Recommender:
    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    @classmethod
    def open(cls, folder) -> "Recommender":
        """Load and check a bundle, the self-check included. Raises BundleError."""
        rec = cls(load_bundle(Path(folder)))
        rec.check_samples()
        return rec

    def scores(self, row: int) -> np.ndarray:
        """Every item's score for user row `row`: dot products of the float32 vectors in float64."""
        return self.bundle.items @ self.bundle.users[row]

    def ranking(self, row: int, exclude_purchased: bool = True) -> tuple:
        """(item rows best first, every item's score). Equal scores: the smaller item row first."""
        scores = self.scores(row)
        order = np.argsort(-scores, kind="stable")
        if exclude_purchased:
            bought = np.zeros(len(scores), dtype=bool)
            bought[self.bundle.purchases[row]] = True
            order = order[~bought[order]]
        return order, scores

    def recommend(self, user_id: str, n: int = 10) -> dict:
        """The top n items for a user of the dataset (design 6.2; the domain and spec fields come with 8-5).
        Fewer than n when fewer items are left."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_N:
            raise RequestError(f"n은 1 ~ {MAX_N} 사이의 정수여야 합니다: {n!r}")
        b = self.bundle
        row = b.user_rows.get(user_id)
        if row is None:
            raise RequestError(f"학습 데이터에 없는 사용자입니다: {user_id}")
        order, scores = self.ranking(row)
        items = [{"rank": rank, "item_id": b.item_ids[i], "name": b.item_names[i], "score": round(float(scores[i]), 6),
                  "model_score": round(float(scores[i]), 6), "applied": []} for rank, i in enumerate(order[:n], 1)]
        return {"dataset": b.dataset, "model_version": b.model_version, "user_id": user_id, "items": items}

    def check_samples(self) -> None:
        """Each sample_scores.csv user's top items, computed without rules, must be the file's (rows and scores)."""
        b = self.bundle
        by_user = {}
        for s in b.samples:
            by_user.setdefault(s.user_row, []).append(s)
        for row, rows in by_user.items():
            rows.sort(key=lambda s: s.rank)
            user = rows[0].user_id
            if not 0 <= row < len(b.user_ids) or any(s.user_id != b.user_ids[row] for s in rows):
                raise BundleError(f"sample_scores.csv의 사용자 행 번호가 user_ids.txt와 맞지 않습니다: {user}, 행 {row}")
            if [s.rank for s in rows] != list(range(1, len(rows) + 1)):
                raise BundleError(f"sample_scores.csv의 순위가 1부터 이어지지 않습니다: {user}")
            order, scores = self.ranking(row)
            if len(order) < len(rows):
                raise BundleError(f"자체 점검 실패: {user}에게 추천할 상품이 sample_scores.csv보다 적습니다")
            for s, i in zip(rows, order):
                if s.item_row != i or s.item_id != b.item_ids[i] or abs(scores[i] - s.score) > SAMPLE_TOLERANCE:
                    raise BundleError(f"자체 점검 실패: {user}의 {s.rank}위가 sample_scores.csv는 {s.item_id} "
                                      f"({s.score:.6f}), 계산은 {b.item_ids[i]} ({scores[i]:.6f})")
