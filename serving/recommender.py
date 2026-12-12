"""The harness (harness design chapter 3): a request's score for every item, the items left out by default, the
spec's rules, the top n.

Recommender.open() loads a serving bundle (bundle.py) and checks it against its own sample_scores.csv: the top items
of those users, computed here with no rules, must be the file's items with the file's scores (harness design 2.2).
Then it reads the domain's spec (spec.py), if one is given.

A request's basis (request.py) gives the vector the items are scored against, the items counted as bought (①) and
the item on screen (③). Left out by default (3.3): the bought items (unless the spec says exclude_purchased false)
and the viewing item, always.

The rules run on every item, not on a cut list (1.1, chapter 4):
    exclude, keep             drop items (in any order)
    boost, penalize           add or take the level's multiplier (the spec's levels) x the basis's score spread
                              (summed over rules)
    front                     items a front rule matches go before the others; an upper rule before a lower one
    limit                     last, while filling the list from the top: skip an item one of whose values is
                              already in the list `max` times
Equal places keep the model's order: higher score first, then the smaller item row.
A rule with nothing to compare with is left out, its if_missing too (4.5): compare_to purchased when nothing was
bought, compare_to viewing when no item is viewed or it has no value for the relation, and a keep rule whose
values to keep are none (the purchases have no value for the relation).
"""

from pathlib import Path

import numpy as np

from serving.bundle import Bundle, BundleError, load_bundle
from serving.request import Basis, RequestError, basis_of, mean_vector, trained_basis  # noqa: F401 (RequestError)
from serving.rules import Attributes
from serving.spec import EMPTY, Spec, load_spec

MAX_N = 100
SAMPLE_TOLERANCE = 1e-6     # sample_scores.csv rounds to 6 decimals (off by 5e-7 at most): within this is the same
SPREAD_RANK = 20            # score spread: median of (rank 1 score - rank 20 score), the left-out items not ranked
SPREAD_ROWS = 2000          # users it is measured on: all of them up to this many, else this many evenly spaced
ONE_ITEM_SEED = 0           # which purchased item stands for one item (score_spreads)
SPREADS = {"trained": "학습된 사용자", "foldin": "상품 목록 평균", "one_item": "상품 하나"}   # 3.4


def evenly(n: int) -> np.ndarray:
    """Up to SPREAD_ROWS of the rows 0 .. n-1, evenly spaced."""
    return np.unique(np.linspace(0, n - 1, min(n, SPREAD_ROWS)).round().astype(np.int64))


def gaps(vectors: np.ndarray, items: np.ndarray, left_out: list) -> list:
    """For each vector: rank 1 score - rank SPREAD_RANK score over the items, its left_out rows not ranked."""
    out = []
    for start in range(0, len(vectors), 256):
        scores = vectors[start:start + 256] @ items.T
        for s, drop in zip(scores, left_out[start:start + 256]):
            s = np.delete(s, drop)
            if s.size:
                k = min(SPREAD_RANK, s.size)
                top = np.partition(s, s.size - k)[s.size - k:]
                out.append(top.max() - top.min())
    return out


class Recommender:
    def __init__(self, bundle: Bundle, spec: Spec = EMPTY):
        self.bundle = bundle
        self.attributes = Attributes(bundle)
        self.spec = spec
        self.spreads = self.score_spreads()

    @classmethod
    def open(cls, folder, spec_file=None) -> "Recommender":
        """Load and check a bundle, the self-check included (BundleError), then read its spec (SpecError)."""
        rec = cls(load_bundle(Path(folder)))
        rec.check_samples()
        if spec_file is not None:
            rec.spec = load_spec(spec_file, rec.attributes)
        return rec

    @property
    def spread(self) -> float:
        """A trained user's score spread."""
        return self.spreads["trained"]

    def scores(self, row: int) -> np.ndarray:
        """Every item's score for user row `row`: dot products of the float32 vectors in float64."""
        return self.bundle.items @ self.bundle.users[row]

    def score_spreads(self) -> dict:
        """The score spread of each kind of basis (3.4): the median gap between rank 1 and rank 20 (fewer ranks when
        fewer items are left), the user's purchases not ranked, over evenly spaced users:
            trained    the user's trained vector
            foldin     the mean of the user's purchased items' vectors (users who bought something); also used for
                       query_vector, a mean vector's length
            one_item   one of the user's purchased items, picked at random with a fixed seed: an item people buy,
                       like an item people look at (evenly spaced items would mostly be rarely bought ones, whose
                       spread is 20 - 35% smaller)"""
        b = self.bundle
        users = evenly(len(b.user_ids))
        with_items = [r for r in users if b.purchases[r].size]
        bought = [b.purchases[r] for r in with_items]
        means = (np.stack([mean_vector(b, p) for p in bought]) if bought else np.zeros((0, b.items.shape[1])))
        rng = np.random.default_rng(ONE_ITEM_SEED)
        picked = np.array([rng.choice(p) for p in bought], dtype=np.int64)
        found = {"trained": gaps(b.users[users], b.items, [b.purchases[r] for r in users]),
                 "foldin": gaps(means, b.items, bought),
                 "one_item": gaps(b.items[picked], b.items, bought)}
        return {kind: float(np.median(g)) if g else 0.0 for kind, g in found.items()}

    def basis(self, **request) -> Basis:
        """The basis of a request (request.basis_of; RequestError)."""
        return basis_of(self.bundle, **request)

    def rank(self, basis: Basis, spec: Spec, n: int) -> list:
        """The top n items for `basis` under `spec` (3.5): (item row, model score, score after the rules, names of
        the rules that placed it: keep, front, boost and penalize rules it matches)."""
        b, attrs = self.bundle, self.attributes
        scores = b.items @ basis.vector
        adjusted = scores.copy()
        keep = np.ones(len(scores), dtype=bool)
        if spec.exclude_purchased:
            keep[basis.purchased] = False
        if basis.viewing is not None:
            keep[basis.viewing] = False
        spread = self.spreads[basis.spread_kind]
        fronts, placed, limits = [], [], []
        for rule in spec.rules:
            rel = attrs.relations[rule.relation]
            if rule.action == "limit":
                target = None
            elif rule.compare_to == "purchased":
                if not basis.purchased.size:
                    continue                 # nothing bought: nothing to compare with (4.5)
                target = rel.values_of(basis.purchased, attrs.n_aux)
            elif rule.compare_to == "viewing":
                if basis.viewing is None:
                    continue                 # no item on screen (4.5)
                target = rel.values_of(np.array([basis.viewing]), attrs.n_aux)
                if not target.any():
                    continue                 # the viewing item has no value for the relation (4.5)
            else:
                target = attrs.mask(rule.values)
            if rule.action == "keep" and not target.any():
                continue                     # no value to keep by: not applied
            if rule.if_missing == "exclude":
                keep &= rel.has_value
            if rule.action == "limit":
                limits.append(rule)
                continue
            match = rel.matches(target)
            if rule.action == "exclude":
                keep &= ~match
                continue
            placed.append((rule.name, match))
            if rule.action == "keep":
                keep &= match | ~rel.has_value
            elif rule.action == "front":
                fronts.append(match)
            else:
                adjusted[match] += (1 if rule.action == "boost" else -1) * spec.levels[rule.level] * spread
        candidates = np.flatnonzero(keep)
        order = candidates[np.lexsort([candidates, -adjusted[candidates], *[~f[candidates] for f in reversed(fronts)]])]
        return [(i, float(scores[i]), float(adjusted[i]), [name for name, match in placed if match[i]])
                for i in self.fill(order, limits, n)]

    def fill(self, order: np.ndarray, limits: list, n: int) -> list:
        """The first n items of `order` that the limit rules let in."""
        if not limits:
            return order[:n].tolist()
        rels = [self.attributes.relations[rule.relation] for rule in limits]
        counts = [np.zeros(self.attributes.n_aux, dtype=np.int64) for _ in limits]
        chosen = []
        for i in order.tolist():
            values = [rel.values(i) for rel in rels]
            if any((count[v] >= rule.max).any() for v, count, rule in zip(values, counts, limits)):
                continue
            for v, count in zip(values, counts):
                count[v] += 1
            chosen.append(i)
            if len(chosen) == n:
                break
        return chosen

    def recommend(self, user_id: str | None = None, n: int | None = None, *, user_items=None, user_item_weights=None,
                  query_vector=None, vector_model=None, viewing_item=None) -> dict:
        """The top n items (default: the spec's list_length) for a request (3.1; the response of MCP server design
        3.3 without the domain, which comes with the server). Fewer than n when the rules leave fewer items."""
        n = self.spec.list_length if n is None else n
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_N:
            raise RequestError(f"n은 1 ~ {MAX_N} 사이의 정수여야 합니다: {n!r}")
        basis = self.basis(user_id=user_id, user_items=user_items, user_item_weights=user_item_weights,
                           query_vector=query_vector, vector_model=vector_model, viewing_item=viewing_item)
        b = self.bundle
        items = [{"rank": rank, "item_id": b.item_ids[i], "name": b.item_names[i], "score": round(score, 6),
                  "model_score": round(model, 6), "applied": applied}
                 for rank, (i, model, score, applied) in enumerate(self.rank(basis, self.spec, n), 1)]
        return {"dataset": b.dataset, "model_version": b.model_version, "spec_version": self.spec.label,
                "user_id": user_id, "basis": basis.kind, "viewing_item": viewing_item, "items": items,
                "warnings": list(basis.warnings)}

    def check_samples(self) -> None:
        """Each sample_scores.csv user's top items, computed with no rules, must be the file's (rows and scores)."""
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
            top = self.rank(trained_basis(b, row), EMPTY, len(rows))
            if len(top) < len(rows):
                raise BundleError(f"자체 점검 실패: {user}에게 추천할 상품이 sample_scores.csv보다 적습니다")
            for s, (i, score, _, _) in zip(rows, top):
                if s.item_row != i or s.item_id != b.item_ids[i] or abs(score - s.score) > SAMPLE_TOLERANCE:
                    raise BundleError(f"자체 점검 실패: {user}의 {s.rank}위가 sample_scores.csv는 {s.item_id} "
                                      f"({s.score:.6f}), 계산은 {b.item_ids[i]} ({score:.6f})")
