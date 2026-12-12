"""The harness (harness design chapter 3): a request's score for every item, the items left out by default, the
spec's rules, the top n.

Recommender.open() loads a serving bundle (bundle.py) and checks it against its own sample_scores.csv: the top items
of those users, computed here with no rules, must be the file's items with the file's scores (harness design 2.2).
Then it reads the domain's rule-only attribute file (attributes.py) and spec (spec.py), if given.

A request's basis (request.py) gives the vector the items are scored against, the items counted as bought (①) and
the item on screen (③). Left out by default (3.3): the bought items (unless the spec says exclude_purchased false)
and the viewing item, always.

The rules run on every item, not on a cut list (1.1, chapter 4):
    exclude, keep             drop items (in any order)
    boost, penalize           add or take the level's multiplier (the spec's levels) x the basis's score spread
                              (summed over rules); with scale, x the item's share of the target values
    front                     items a front rule matches go before the others; an upper rule before a lower one
    limit                     last, while filling the list from the top: an item one of whose values is already in
                              the list `max` times waits (fill) or goes; except_ratio lets a waiting item in early
                              (fill())
Equal places keep the model's order: higher score first, then the smaller item row.
The target values (4.3, 4.4): ① the bought items' values, ③ the viewing item's (for one outside the bundle, the
attribute file's), ④ the spec's (less the bought items' values with except purchased, and the request's with except
request), ⑥ the request's inputs (through the rule's map, if any), ⑤ the values linked to one of those (pair) or
their families (family). An input value the relation does not have is left out with a warning.
A rule with nothing to compare with is left out, its if_missing too (4.5): ① when nothing was bought, ③ when no
item is viewed or it has no value for the relation (⑤ as its from), and a keep rule whose values to keep are none.
"""

from pathlib import Path

import numpy as np

from serving.attributes import load_attributes
from serving.bundle import Bundle, BundleError, load_bundle
from serving.request import Basis, RequestError, basis_of, mean_vector, trained_basis  # noqa: F401 (RequestError)
from serving.rules import Attributes
from serving.spec import EMPTY, Spec, load_spec

MAX_N = 100
SAMPLE_TOLERANCE = 1e-6     # sample_scores.csv rounds to 6 decimals (off by 5e-7 at most): within this is the same
SPREAD_RANK = 20            # score spread: median of (rank 1 score - rank 20 score), the left-out items not ranked
SPREAD_ROWS = 2000          # users it is measured on: all of them up to this many, else this many evenly spaced
ONE_ITEM_SEED = 0           # which purchased item stands for one item (score_spreads)
SPREADS = {"trained": "학습된 사용자", "foldin": "상품 목록 평균", "one_item": "상품 하나", "photo": "사진 벡터"}   # 3.4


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
    def __init__(self, bundle: Bundle, spec: Spec = EMPTY, attributes=None, photo_spread: float | None = None):
        """`attributes`: the domain's rule-only attribute file (attributes.AttributeFile), if any. `photo_spread`:
        the score spread of photo vectors (3.4, the server's setting); without it they use a mean vector's."""
        self.bundle = bundle
        self.attribute_file = attributes
        self.attributes = Attributes(bundle, attributes)
        self.spec = spec
        self.spreads = self.score_spreads()
        self.spreads["photo"] = self.spreads["foldin"] if photo_spread is None else float(photo_spread)
        self.photo_spread_given = photo_spread is not None

    @classmethod
    def open(cls, folder, spec_file=None, attributes_file=None, photo_spread=None) -> "Recommender":
        """Load and check a bundle, the self-check included (BundleError), then read its attribute file
        (AttributesError) and spec (SpecError)."""
        bundle = load_bundle(Path(folder))
        extra = None if attributes_file is None else load_attributes(attributes_file, bundle)
        rec = cls(bundle, attributes=extra, photo_spread=photo_spread)
        rec.check_samples()
        if spec_file is not None:
            rec.spec = load_spec(spec_file, rec.attributes)
        return rec

    @property
    def attributes_version(self) -> str | None:
        """The attribute file's label (sha256, 12 characters), or None."""
        return self.attribute_file.label if self.attribute_file else None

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
        return basis_of(self.bundle, self.attributes, **request)

    def input_values(self, rule, basis: Basis, warnings: list) -> np.ndarray | None:
        """The values of the rule's input (4.4): through its map, else the values of its relation (and of the link
        relation for ⑤ from request) by aux_id or exact name. None when the input is not given or gives no value;
        values it cannot use are left out with a warning."""
        given = basis.inputs.get(rule.input)
        if not given:
            return None
        attrs = self.attributes
        through = rule.link.relation if rule.link and rule.link.source == "request" else None
        values = np.zeros(attrs.n_aux, dtype=bool)
        for v in given:
            if rule.mapping is not None:
                if v not in rule.mapping:
                    warnings.append(f"inputs.{rule.input}의 값 {v!r}는 명세의 map에 없어 무시했습니다 "
                                    f"(받는 값: {', '.join(rule.mapping)})")
                    continue
                values[list(rule.mapping[v])] = True
            else:
                found = attrs.resolve(rule.relation, v, through)
                if not found:
                    where = rule.relation + (f", {through}" if through else "")
                    warnings.append(f"inputs.{rule.input}의 값 {v!r}는 {where}의 값에 없어 무시했습니다")
                    continue
                values[found] = True
        return values if values.any() else None

    def base_values(self, rule, source: str, basis: Basis, warnings: list) -> np.ndarray | None:
        """The values of the rule's relation that `source` (purchased ①, viewing ③, fixed ④, request ⑥) gives, or
        None when there is nothing to compare with (4.5): nothing bought; no viewing item, or it has no value; the
        input not given."""
        attrs = self.attributes
        rel = attrs.relations[rule.relation]
        if source == "purchased":
            return rel.values_of(basis.purchased, attrs.n_aux) if basis.purchased.size else None
        if source == "viewing":
            if basis.viewing is not None:
                values = rel.values_of(np.array([basis.viewing]), attrs.n_aux)
            elif basis.outside and rule.relation in basis.outside:          # outside the bundle: the file's values
                values = attrs.mask(basis.outside[rule.relation])
            else:
                return None
            return values if values.any() else None
        if source == "request":
            return self.input_values(rule, basis, warnings)
        values = attrs.mask(rule.values)
        if "purchased" in rule.excepts and basis.purchased.size:
            values &= ~rel.values_of(basis.purchased, attrs.n_aux)      # e.g. the audiences the user bought for
        if "request" in rule.excepts:
            asked = self.input_values(rule, basis, warnings)               # e.g. pregnant -> tgt:prenatal
            if asked is not None:
                values &= ~asked
        return values

    def target(self, rule, basis: Basis, warnings: list) -> tuple | None:
        """(the relation the items are compared on, the target values) of a rule that is not a limit, or None when
        it has nothing to compare with (4.5). ⑤ (4.3): pairs of the base values, or both sides in families."""
        attrs, link = self.attributes, rule.link
        base = self.base_values(rule, link.source if link else rule.compare_to, basis, warnings)
        if base is None:
            return None
        if link is None:
            return attrs.relations[rule.relation], base
        if link.mode == "pair":
            return attrs.relations[rule.relation], attrs.linked(link.relation, base, link.direction)
        return attrs.family_relation(rule.relation, link.relation), attrs.family_of(link.relation, base)

    def rank(self, basis: Basis, spec: Spec, n: int, warnings: list | None = None) -> list:
        """The top n items for `basis` under `spec` (3.5): (item row, model score, score after the rules, names of
        the rules that placed it: keep, front, boost and penalize rules it matches). Warnings about the request's
        inputs go to `warnings`."""
        warnings = [] if warnings is None else warnings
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
            if rule.action == "limit":
                if rule.if_missing == "exclude":
                    keep &= attrs.relations[rule.relation].has_value
                limits.append(rule)
                continue
            found = self.target(rule, basis, warnings)
            if found is None:
                continue                     # nothing to compare with: not applied, if_missing neither (4.5)
            rel, target = found
            if rule.action == "keep" and not target.any():
                continue                     # no value to keep by: not applied
            if rule.if_missing == "exclude":
                keep &= rel.has_value
            match = rel.matches(target)
            if rule.action == "exclude":
                keep &= ~match
                continue
            if rule.skip:                    # skip_items: the rule does not touch these items
                match = match & ~attrs.relations[rule.skip[0]].matches(attrs.mask(rule.skip[1]))
            placed.append((rule.name, match))
            if rule.action == "keep":
                keep &= match | ~rel.has_value
            elif rule.action == "front":
                fronts.append(match)
            else:
                step = (1 if rule.action == "boost" else -1) * spec.levels[rule.level] * spread
                if rule.query_scale is not None and basis.kind == "query_vector":
                    step *= rule.query_scale
                share = rel.share(target, rule.scale == "share_larger") if rule.scale else 1.0
                adjusted[match] += (step * share)[match] if rule.scale else step
        candidates = np.flatnonzero(keep)
        order = candidates[np.lexsort([candidates, -adjusted[candidates], *[~f[candidates] for f in reversed(fronts)]])]
        return [(i, float(scores[i]), float(adjusted[i]), [name for name, match in placed if match[i]])
                for i in self.fill(order, limits, n, adjusted)]

    def fill(self, order: np.ndarray, limits: list, n: int, score: np.ndarray) -> list:
        """The list, filled from the top of `order` under the limit rules (4.2):
            1. items in order; one that would break a limit without fill is dropped, one that breaks only limits
               with fill is put aside (deferred)
            2. before each item goes in: the best deferred item held only by a limit with except_ratio goes in
               first (over that limit's max) when the item's score < ratio x its score (> 0); again and again
            3. when the order runs out short of n: fill pass k = 1, 2, ... lifts the limits with fill <= k and
               puts the deferred items in, in order, as far as the other limits allow
        The list is in the order the items went in."""
        if not limits:
            return order[:n].tolist()
        rels = [self.attributes.relations[rule.relation] for rule in limits]
        counts = [np.zeros(self.attributes.n_aux, dtype=np.int64) for _ in limits]
        lifted = [False] * len(limits)
        ratios = [j for j, rule in enumerate(limits) if rule.except_ratio is not None]
        chosen, deferred = [], []            # deferred: in order, best first

        def broken(i: int) -> list:
            return [j for j, rule in enumerate(limits)
                    if not lifted[j] and (counts[j][rels[j].values(i)] >= rule.max).any()]

        def put(i: int) -> None:
            for rel, count in zip(rels, counts):
                count[rel.values(i)] += 1
            chosen.append(i)

        def exception(i: int) -> int | None:
            """The deferred item to put in before i, by a limit's except_ratio, or None. (Item i itself is never
            held by that limit: it would be deferred too.)"""
            best = None
            for j in ratios:
                held = next((d for d in deferred if broken(d) == [j]), None)
                if (held is not None and score[held] > 0 and score[i] < limits[j].except_ratio * score[held]
                        and (best is None or deferred.index(held) < deferred.index(best))):
                    best = held
            return best

        for i in order.tolist():
            if len(chosen) == n:
                break
            held_by = broken(i)
            if held_by:
                if all(limits[j].fill is not None for j in held_by):
                    deferred.append(i)
                continue
            while len(chosen) < n and (d := exception(i)) is not None:
                deferred.remove(d)
                put(d)
            if len(chosen) < n:
                put(i)
        passes = sorted({rule.fill for rule in limits if rule.fill is not None})
        for k in passes:
            if len(chosen) == n or not deferred:
                break
            lifted = [lifted[j] or (rule.fill is not None and rule.fill <= k) for j, rule in enumerate(limits)]
            waiting = []
            for d in deferred:
                held_by = broken(d)
                if len(chosen) < n and not held_by:
                    put(d)
                elif held_by and all(limits[j].fill is not None for j in held_by):
                    waiting.append(d)
            deferred = waiting
        return chosen

    def recommend(self, user_id: str | None = None, n: int | None = None, *, user_items=None, user_item_weights=None,
                  query_vector=None, vector_model=None, viewing_item=None, inputs=None) -> dict:
        """The top n items (default: the spec's list_length) for a request (3.1; the response of MCP server design
        3.3 without the domain, which comes with the server). Fewer than n when the rules leave fewer items."""
        n = self.spec.list_length if n is None else n
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_N:
            raise RequestError(f"n은 1 ~ {MAX_N} 사이의 정수여야 합니다: {n!r}")
        basis = self.basis(user_id=user_id, user_items=user_items, user_item_weights=user_item_weights,
                           query_vector=query_vector, vector_model=vector_model, viewing_item=viewing_item,
                           inputs=inputs)
        b = self.bundle
        warnings = list(basis.warnings)
        unused = [name for name in basis.inputs if name not in self.spec.inputs]
        if unused:
            warnings.append(f"이 도메인의 명세가 쓰지 않는 입력이라 무시했습니다: {', '.join(unused)}")
        items = [{"rank": rank, "item_id": b.item_ids[i], "name": b.item_names[i], "score": round(score, 6),
                  "model_score": round(model, 6), "applied": applied}
                 for rank, (i, model, score, applied) in enumerate(self.rank(basis, self.spec, n, warnings), 1)]
        return {"dataset": b.dataset, "model_version": b.model_version, "spec_version": self.spec.label,
                "attributes_version": self.attributes_version, "user_id": user_id, "basis": basis.kind,
                "viewing_item": viewing_item, "items": items, "warnings": list(dict.fromkeys(warnings))}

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
