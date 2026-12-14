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

The rows layout (4.8, the spec's rows): after the rules, the items left are split by their values of rows.relation
(an item with two values in both rows, one with none in no row) and each row is filled like a list, n items, the
limits counted per row and the limits on rows.relation not used. The rows: first the row order file's targets for
the viewing item's value, then the others by their first item's score; at most max_rows.

score_items (3.6): the model scores of a service's candidates and their 0 - 1 scores among them, no rules.

purpose similar (9-8, the supplement site's "비슷한 상품"): items like the given ones (user_items or viewing_item):
scores are cosines to the mean of their unit vectors, nothing counts as bought and nothing is viewed (so the rules
that compare with ① or ③ do nothing), the given items are left out; the boosts use the spread of one item's cosines.

The interior site (9-9):
    score-only extra items (extra.py)   score_items, its purpose similar and purpose raw score them too; recommend's
                                        other purposes and the rules stay on the bundle's items
    score_items purpose similar         the candidates' cosines to the given items (the site's "어울림")
    recommend purpose raw               the model's order with no rule at all: the bought items and the viewing item
                                        left out, n up to MAX_RAW_N, a list only (the site's "리뷰어로 체험하기")
    similar_users                       the users whose trained vectors are nearest (cosine), the user left out

Score reasons (stage B-4, 「SPiKE 추천 이유 설명 설계서」 6.1): with explain "card" (or "detail") recommend and score_items
add each item's reason, reason_kind and reason_rule (and "detail", the numbers behind it) and the list's
reason_summary (reasons.py). Only purpose recommend. score_items gives every candidate in the bundle its reason (null
for one outside it); its summary is over the best list_length candidates. A domain whose reasons did not load (no
"reasons" in its settings, no explain/ or phrases/ folder, or a mistake in them: reasons_problem) gives the fields as
null, with a warning; the list itself is the same either way.
"""

from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np

from serving.attributes import load_attributes, load_row_order
from serving.bundle import Bundle, BundleError, load_bundle
from serving.explain import ExplainError
from serving.extra import ExtraItems, load_extra
from serving.reasons import Reasons, ReasonsError
from serving.request import (PURPOSES, Basis, RequestError, basis_of, listed, mean_vector,  # noqa: F401 (RequestError)
                             similar_basis, text, trained_basis)
from serving.rules import Attributes
from serving.spec import EMPTY, Spec, load_spec

MAX_N = 100
MAX_RAW_N = 300                 # purpose raw: the interior site's reviewer page takes up to 240 to pick 24 from
MAX_CANDIDATES = 1000           # score_items
SCORE_PURPOSES = ("recommend", "similar")
MAX_SIMILAR_USERS = 100
DEFAULT_SIMILAR_USERS = 30
MAX_INPUT_VALUES_SHOWN = 100    # input_info: more values than this -> their count only
LAYOUTS = ("list", "rows")
EXPLAIN = ("card", "detail")
NO_REASONS = "이 도메인은 추천 이유를 만들 자료가 없어 이유를 넣지 않았습니다"
SAMPLE_TOLERANCE = 1e-6     # sample_scores.csv rounds to 6 decimals (off by 5e-7 at most): within this is the same
SPREAD_RANK = 20            # score spread: median of (rank 1 score - rank 20 score), the left-out items not ranked
SPREAD_ROWS = 2000          # users it is measured on: all of them up to this many, else this many evenly spaced
ONE_ITEM_SEED = 0           # which purchased item stands for one item (score_spreads)
SPREADS = {"trained": "학습된 사용자", "foldin": "상품 목록 평균", "one_item": "상품 하나", "photo": "사진 벡터",
           "similar": "비슷한 상품 (코사인)"}   # 3.4


def evenly(n: int) -> np.ndarray:
    """Up to SPREAD_ROWS of the rows 0 .. n-1, evenly spaced."""
    return np.unique(np.linspace(0, n - 1, min(n, SPREAD_ROWS)).round().astype(np.int64))


def unit(vectors: np.ndarray) -> np.ndarray:
    """The rows scaled to length 1 (a zero row stays zero)."""
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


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
    def __init__(self, bundle: Bundle, spec: Spec = EMPTY, attributes=None, photo_spread: float | None = None,
                 row_order=None, extra: ExtraItems | None = None):
        """`attributes`: the domain's rule-only attribute file (attributes.AttributeFile), if any. `photo_spread`:
        the score spread of photo vectors (3.4, the server's setting); without it they use a mean vector's.
        `row_order`: the row order file (attributes.RowOrder), if any. `extra`: score-only extra items (extra.py)."""
        self.bundle = bundle
        self.unit_items = unit(bundle.items)                                # purpose similar (cosines)
        self.extra = extra
        # what score_items and purpose raw score: the bundle's items, then the extra items (the same rows first)
        self.scoring = bundle if extra is None else replace(
            bundle, items=np.vstack([bundle.items, extra.vectors]), item_ids=bundle.item_ids + extra.item_ids,
            item_names=bundle.item_names + extra.item_names)
        self.scoring_unit = self.unit_items if extra is None else np.vstack([self.unit_items, unit(extra.vectors)])
        self.attribute_file = attributes
        self.attributes = Attributes(bundle, attributes)
        self.row_order = row_order
        self.spec = spec
        self.spreads = self.score_spreads()
        self.spreads["photo"] = self.spreads["foldin"] if photo_spread is None else float(photo_spread)
        self.photo_spread_given = photo_spread is not None
        self.reasons = None                  # Reasons, when the domain's reasons loaded (open())
        self.reasons_problem = None          # why they did not, when its settings name a template

    @classmethod
    def open(cls, folder, spec_file=None, attributes_file=None, photo_spread=None, row_order_file=None,
             extra_folder=None, reasons_file=None) -> "Recommender":
        """Load and check a bundle, the self-check included, and its extra items (BundleError), then read its
        attribute file and row order file (AttributesError) and spec (SpecError), then its reasons (the template
        reasons_file with the bundle's explain/ and phrases/): a problem there leaves the domain without reasons
        (reasons_problem), not out."""
        bundle = load_bundle(Path(folder))
        attributes = None if attributes_file is None else load_attributes(attributes_file, bundle)
        extra = None if extra_folder is None else load_extra(extra_folder, bundle)
        rec = cls(bundle, attributes=attributes, photo_spread=photo_spread, extra=extra)
        if row_order_file is not None:
            rec.row_order = load_row_order(row_order_file, rec.attributes.aux_index)
        rec.check_samples()
        if spec_file is not None:
            rec.spec = load_spec(spec_file, rec.attributes)
        if reasons_file is not None:
            try:
                rec.reasons = Reasons.open(rec.bundle, reasons_file, rec.spec)
                if rec.reasons is None:
                    rec.reasons_problem = "번들 옆에 explain/ 또는 phrases/ 폴더가 없습니다"
            except (ReasonsError, ExplainError) as e:
                rec.reasons_problem = str(e)
        return rec

    def check_explain(self, explain, purpose: str) -> None:
        if explain is None:
            return
        if explain not in EXPLAIN:
            raise RequestError(f"explain은 {', '.join(EXPLAIN)} 중 하나여야 합니다: {explain!r}")
        if purpose != "recommend":
            raise RequestError(f"explain은 purpose recommend에서만 씁니다 (purpose {purpose})")

    def add_reasons(self, basis: Basis, items: list, explain: str, warnings: list, summary_n=None) -> str | None:
        """Put each item's reason fields into its dict (reasons.cards) and give the summary; null fields and a
        warning for a domain without reasons."""
        if self.reasons is None:
            warnings.append(NO_REASONS)
            for it in items:
                it.update(reason=None, reason_kind=None, reason_rule=None)
                if explain == "detail":
                    it["detail"] = None
            return None
        cards, summary = self.reasons.cards(basis, items, detail=explain == "detail", summary_n=summary_n)
        for it, card in zip(items, cards):
            it.update(card)
        return summary

    @property
    def attributes_version(self) -> str | None:
        """The attribute file's label (sha256, 12 characters), or None."""
        return self.attribute_file.label if self.attribute_file else None

    def input_info(self) -> list:
        """The request inputs the spec uses (MCP server design 3.5), in order: name, the rules that use it, the
        values it takes (the map's keys; else the names of the rule relation's values, or with ⑤ from request the
        link's base values: its heads, and its tails too unless forward) or None when there are more than
        MAX_INPUT_VALUES_SHOWN, and their count."""
        attrs, found = self.attributes, {}
        for rule in self.spec.rules:
            if not rule.input:
                continue
            info = found.setdefault(rule.input, {"rules": [], "values": set()})
            info["rules"].append(rule.name)
            if rule.mapping is not None:
                info["values"] |= set(rule.mapping)
                continue
            if rule.link is not None and rule.link.source == "request":
                pairs = attrs.links[rule.link.relation]
                ks = pairs[:, 0] if rule.link.mode == "pair" and rule.link.direction == "forward" else pairs.ravel()
            else:
                ks = attrs.relations[rule.relation].auxs
            info["values"] |= {attrs.names[k] for k in np.unique(ks).tolist()}
        return [{"name": name, "rules": info["rules"], "value_count": len(info["values"]),
                 "values": sorted(info["values"]) if len(info["values"]) <= MAX_INPUT_VALUES_SHOWN else None}
                for name, info in found.items()]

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
                       spread is 20 - 35% smaller)
            similar    the same picked items' cosines (purpose similar, 9-8)"""
        b = self.bundle
        users = evenly(len(b.user_ids))
        with_items = [r for r in users if b.purchases[r].size]
        bought = [b.purchases[r] for r in with_items]
        means = (np.stack([mean_vector(b, p) for p in bought]) if bought else np.zeros((0, b.items.shape[1])))
        rng = np.random.default_rng(ONE_ITEM_SEED)
        picked = np.array([rng.choice(p) for p in bought], dtype=np.int64)
        found = {"trained": gaps(b.users[users], b.items, [b.purchases[r] for r in users]),
                 "foldin": gaps(means, b.items, bought),
                 "one_item": gaps(b.items[picked], b.items, bought),
                 "similar": gaps(self.unit_items[picked], self.unit_items, bought)}
        return {kind: float(np.median(g)) if g else 0.0 for kind, g in found.items()}

    def basis(self, purpose: str = "recommend", *, scoring: bool = False, **request) -> Basis:
        """The basis of a request (request.basis_of; with purpose similar, request.similar_basis; RequestError).
        With `scoring` (score_items) and for purpose raw, the extra items count as items too (their rows follow the
        bundle's)."""
        if purpose not in PURPOSES:
            raise RequestError(f"purpose는 {', '.join(PURPOSES)} 중 하나여야 합니다: {purpose!r}")
        wide = scoring or purpose == "raw"
        if purpose == "similar":
            return similar_basis(self.scoring if wide else self.bundle,
                                 self.scoring_unit if wide else self.unit_items, **request)
        return basis_of(self.scoring if wide else self.bundle, self.attributes, **request)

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

    def apply(self, basis: Basis, spec: Spec, warnings: list) -> tuple:
        """Steps 2 - 4 of 3.5: (model scores, scores after the rules, the items left in order, (rule name, items it
        placed) pairs, the limit rules). Warnings about the request's inputs go to `warnings`."""
        b, attrs = self.bundle, self.attributes
        scores = (self.unit_items if basis.cosine else b.items) @ basis.vector
        adjusted = scores.copy()
        keep = np.ones(len(scores), dtype=bool)
        if spec.exclude_purchased:
            keep[basis.purchased] = False
        if basis.viewing is not None:
            keep[basis.viewing] = False
        keep[basis.dropped] = False                  # purpose similar: the given items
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
        return scores, adjusted, order, placed, limits

    def rank(self, basis: Basis, spec: Spec, n: int, warnings: list | None = None) -> list:
        """The top n items for `basis` under `spec` (3.5): (item row, model score, score after the rules, names of
        the rules that placed it: keep, front, boost and penalize rules it matches). Warnings about the request's
        inputs go to `warnings`."""
        scores, adjusted, order, placed, limits = self.apply(basis, spec, [] if warnings is None else warnings)
        return [(i, float(scores[i]), float(adjusted[i]), [name for name, match in placed if match[i]])
                for i in self.fill(order, limits, n, adjusted)]

    def rank_rows(self, basis: Basis, spec: Spec, n: int, warnings: list | None = None) -> list:
        """The rows layout (4.8): (value index, its row as rank() gives a list) per row, in the rows' order."""
        rows = spec.rows
        scores, adjusted, order, placed, limits = self.apply(basis, spec, [] if warnings is None else warnings)
        rel = self.attributes.relations[rows.relation]
        limits = [rule for rule in limits if rule.relation != rows.relation]   # the row size does their work
        members = {}
        for i in order.tolist():
            for v in rel.values(i).tolist():
                members.setdefault(v, []).append(i)
        filled = {v: self.fill(np.array(items, dtype=np.int64), limits, n, adjusted) for v, items in members.items()}
        filled = {v: chosen for v, chosen in filled.items() if chosen}
        by_score = sorted(filled, key=lambda v: (-adjusted[filled[v][0]], v))
        ordered = list(dict.fromkeys([v for v in self.row_targets(rows.relation, basis) if v in filled] + by_score))
        if rows.max_rows:
            ordered = ordered[:rows.max_rows]
        return [(v, [(i, float(scores[i]), float(adjusted[i]), [name for name, match in placed if match[i]])
                     for i in filled[v]]) for v in ordered]

    def row_targets(self, relation: str, basis: Basis) -> list:
        """The row order file's targets for the viewing item's values of `relation` (its file values when it is
        outside the bundle), in order; none without the file or a viewing item."""
        if self.row_order is None:
            return []
        if basis.viewing is not None:
            base = self.attributes.relations[relation].values(basis.viewing).tolist()
        else:
            base = sorted((basis.outside or {}).get(relation, ()))
        return [t for v in base for t in self.row_order.targets.get(v, [])]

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
                  query_vector=None, vector_model=None, viewing_item=None, inputs=None, layout: str = "list",
                  purpose: str = "recommend", explain: str | None = None) -> dict:
        """The top n items (default: the spec's list_length) for a request (3.1; the response of MCP server design
        3.3 without the domain, which comes with the server). Fewer than n when the rules leave fewer items.
        layout rows (4.8): "rows" in place of "items", n items per row (default: the spec's rows.size).
        purpose similar (9-8): items like the given user_items or viewing_item (basis "similar", see the top).
        purpose raw (9-9): the model's order, no rule, extra items included, n up to MAX_RAW_N, a list only.
        explain (B-4): the reasons (module docstring); in rows, the summary is over every row."""
        if purpose not in PURPOSES:
            raise RequestError(f"purpose는 {', '.join(PURPOSES)} 중 하나여야 합니다: {purpose!r}")
        self.check_explain(explain, purpose)
        raw = purpose == "raw"
        if layout not in LAYOUTS:
            raise RequestError(f"layout은 {', '.join(LAYOUTS)} 중 하나여야 합니다: {layout!r}")
        if layout == "rows" and raw:
            raise RequestError("purpose raw는 규칙이 없어 줄을 나누지 않습니다. layout을 빼거나 list로 주세요")
        if layout == "rows" and self.spec.rows is None:
            raise RequestError("이 도메인의 명세에는 줄 모드(rows)가 없습니다. layout을 빼거나 list로 주세요")
        if n is None:
            n = self.spec.rows.size if layout == "rows" else self.spec.list_length
        most = MAX_RAW_N if raw else MAX_N
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= most:
            raise RequestError(f"n은 1 ~ {most} 사이의 정수여야 합니다" + (" (purpose raw)" if raw else "") + f": {n!r}")
        basis = self.basis(purpose, user_id=user_id, user_items=user_items, user_item_weights=user_item_weights,
                           query_vector=query_vector, vector_model=vector_model, viewing_item=viewing_item,
                           inputs=inputs)
        b = self.scoring if raw else self.bundle
        warnings = list(basis.warnings)
        unused = list(basis.inputs) if raw else [name for name in basis.inputs if name not in self.spec.inputs]
        if unused:
            why = "purpose raw는 규칙을 쓰지 않아" if raw else "이 도메인의 명세가 쓰지 않는 입력이라"
            warnings.append(f"{why} 무시했습니다: {', '.join(unused)}")
        def items(ranked: list) -> list:
            return [{"rank": rank, "item_id": b.item_ids[i], "name": b.item_names[i], "score": round(score, 6),
                     "model_score": round(model, 6), "applied": applied}
                    for rank, (i, model, score, applied) in enumerate(ranked, 1)]

        out = {"dataset": b.dataset, "model_version": b.model_version,
               "spec_version": "none" if raw else self.spec.label,
               "attributes_version": self.attributes_version, "user_id": user_id, "basis": basis.kind,
               "viewing_item": viewing_item}
        if raw:
            out["items"] = items(self.rank_raw(basis, n))
        elif layout == "rows":
            attrs = self.attributes
            out["rows"] = [{"value_id": attrs.aux_ids[v], "value": attrs.names[v], "items": items(ranked)}
                           for v, ranked in self.rank_rows(basis, self.spec, n, warnings)]
        else:
            out["items"] = items(self.rank(basis, self.spec, n, warnings))
        if explain is not None:
            listed_items = out["items"] if "items" in out else [it for row in out["rows"] for it in row["items"]]
            out["reason_summary"] = self.add_reasons(basis, listed_items, explain, warnings)
        out["warnings"] = list(dict.fromkeys(warnings))
        return out

    def rank_raw(self, basis: Basis, n: int) -> list:
        """purpose raw: the top n of the bundle's and the extra items by model score, the bought items and the
        viewing item left out, equal scores by the smaller row; in rank()'s form, no rule applied."""
        scores = self.scoring.items @ basis.vector
        keep = np.ones(len(scores), dtype=bool)
        keep[basis.purchased] = False
        if basis.viewing is not None:
            keep[basis.viewing] = False
        rows = np.flatnonzero(keep)
        order = rows[np.lexsort([rows, -scores[rows]])][:n]
        return [(i, float(scores[i]), float(scores[i]), []) for i in order.tolist()]

    def score_items(self, candidates, *, user_id=None, user_items=None, user_item_weights=None, query_vector=None,
                    vector_model=None, viewing_item=None, purpose: str = "recommend", explain: str | None = None) -> dict:
        """The candidates' model scores and 0 - 1 scores among them, in the order given (3.6; MCP server design 3.4
        without the domain). No rules, nothing left out. The extra items count as items; a candidate outside both
        gets null. purpose similar (9-9): the cosines to the given user_items or viewing_item (similar_basis)."""
        if purpose not in SCORE_PURPOSES:
            raise RequestError(f"score_items의 purpose는 {', '.join(SCORE_PURPOSES)} 중 하나여야 합니다: {purpose!r}")
        self.check_explain(explain, purpose)
        if not isinstance(candidates, (list, tuple)) or not all(text(c) for c in candidates):
            raise RequestError("candidates는 상품 ID(문자열)의 목록이어야 합니다")
        if not 1 <= len(candidates) <= MAX_CANDIDATES:
            raise RequestError(f"candidates는 1 ~ {MAX_CANDIDATES:,}개여야 합니다 ({len(candidates):,}개)")
        basis = self.basis(purpose, scoring=True, user_id=user_id, user_items=user_items,
                           user_item_weights=user_item_weights, query_vector=query_vector, vector_model=vector_model,
                           viewing_item=viewing_item)
        b = self.scoring
        vectors = self.scoring_unit if basis.cosine else b.items
        rows = [b.item_rows.get(c) for c in candidates]
        scores = {r: float(vectors[r] @ basis.vector) for r in rows if r is not None}
        low, high = (min(scores.values()), max(scores.values())) if scores else (0.0, 0.0)

        def score01(s: float) -> float:
            return 0.5 if high == low else round((s - low) / (high - low), 6)

        items = [{"item_id": c, "name": None if r is None else b.item_names[r],
                  "score": None if r is None else round(scores[r], 6),
                  "score01": None if r is None else score01(scores[r])} for c, r in zip(candidates, rows)]
        warnings = list(basis.warnings)
        missing = list(dict.fromkeys(c for c, r in zip(candidates, rows) if r is None))
        if missing:
            warnings.append(f"묶음에 없는 후보라 점수가 없습니다 ({len(missing)}개): {listed(missing)}")
        out = {"dataset": b.dataset, "model_version": b.model_version, "basis": basis.kind, "items": items}
        if explain is not None:
            scored = sorted((it for it in items if it["score"] is not None), key=lambda it: -it["score"])
            for it in items:
                if it["score"] is None:
                    it.update(reason=None, reason_kind=None, reason_rule=None)
                    if explain == "detail":
                        it["detail"] = None
            out["reason_summary"] = self.add_reasons(basis, scored, explain, warnings, self.spec.list_length)
        out["warnings"] = warnings
        return out

    @cached_property
    def unit_users(self) -> np.ndarray:
        return unit(self.bundle.users)

    def similar_users(self, user_id, n: int | None = None) -> dict:
        """The n (default DEFAULT_SIMILAR_USERS) training users whose vectors are nearest to user_id's by cosine,
        nearest first (equal ones by the smaller row), the user left out (9-9, the interior site's "비슷한 리뷰어")."""
        b = self.bundle
        if not text(user_id):
            raise RequestError("user_id는 비어 있지 않은 문자열이어야 합니다")
        row = b.user_rows.get(user_id)
        if row is None:
            raise RequestError(f"학습 데이터에 없는 사용자입니다: {user_id}")
        if n is None:
            n = DEFAULT_SIMILAR_USERS
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_SIMILAR_USERS:
            raise RequestError(f"n은 1 ~ {MAX_SIMILAR_USERS} 사이의 정수여야 합니다: {n!r}")
        cosines = self.unit_users @ self.unit_users[row]
        others = np.delete(np.arange(len(cosines)), row)
        order = others[np.lexsort([others, -cosines[others]])][:n]
        return {"dataset": b.dataset, "model_version": b.model_version, "user_id": user_id,
                "users": [{"user_id": b.user_ids[r], "cosine": round(float(cosines[r]), 6)} for r in order.tolist()]}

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
