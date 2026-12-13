"""Rule kinds (harness design 4.1 - 4.3): the item attributes rules compare, which items a rule matches, linked values
(⑤), and the degrees (4.7).

A rule compares the values an item has for one item -> aux relation (kg.csv) with a target set of values. The item
matches when the two share at least one value. An item with no value for the relation never matches; the spec's
if_missing says whether such items stay (skip) or go (exclude).

Linked values (⑤) widen the target through an aux -> aux relation:
    pair     the values linked to the base values (both directions, or head -> tail only with direction forward),
             the base values themselves left out
    family   items' values and the base values are both replaced by their family (the relation's tail; a value with
             no tail is its own family) before comparing
"""

from dataclasses import dataclass

import numpy as np

COMPARE_TO = ("purchased", "list", "viewing", "fixed", "linked", "request")   # ① ② ③ ④ ⑤ ⑥
ACTIONS = ("exclude", "keep", "front", "boost", "penalize", "limit")
IF_MISSING = ("skip", "exclude")
DEFAULT_LEVELS = {"tiebreak": 0.01, "weak": 0.1, "medium": 0.25, "strong": 0.5, "very_strong": 1.2}
#                 x the basis's score spread, in this order; a spec's levels may change them (spec.py)
LINK_FROM = ("purchased", "viewing", "fixed", "request")           # the base values of ⑤: ① ③ ④ ⑥
MODES = ("pair", "family")
DIRECTIONS = ("both", "forward")
SCALES = ("share", "share_larger")
EXCEPT = ("purchased", "request")


@dataclass
class Relation:
    """One item -> aux relation. Item row i has the values auxs[indptr[i]:indptr[i + 1]] (aux indexes, ascending)."""
    items: np.ndarray                # item row of each (item, value) pair, ascending
    auxs: np.ndarray                 # aux index of each pair
    indptr: np.ndarray               # [items + 1]
    has_value: np.ndarray            # [items] bool

    @classmethod
    def of(cls, pairs, n_items: int) -> "Relation":
        """From a set of (item row, aux index) pairs."""
        arr = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        counts = np.bincount(arr[:, 0], minlength=n_items)
        return cls(arr[:, 0], arr[:, 1], np.concatenate([[0], np.cumsum(counts)]), counts > 0)

    def values(self, item: int) -> np.ndarray:
        return self.auxs[self.indptr[item]:self.indptr[item + 1]]

    def values_of(self, items: np.ndarray, n_aux: int) -> np.ndarray:
        """Bool mask over the aux indexes: every value the given item rows have."""
        chosen = np.zeros(len(self.has_value), dtype=bool)
        chosen[items] = True
        mask = np.zeros(n_aux, dtype=bool)
        mask[self.auxs[chosen[self.items]]] = True
        return mask

    def matches(self, target: np.ndarray) -> np.ndarray:
        """Bool mask over the item rows: items sharing a value with `target` (bool mask over the aux indexes)."""
        match = np.zeros(len(self.has_value), dtype=bool)
        match[self.items[target[self.auxs]]] = True
        return match

    def share(self, target: np.ndarray, larger: bool) -> np.ndarray:
        """Per item: the values it shares with `target` / its own number of values (scale share), or / the larger of
        its number and the target's (share_larger). 0 for items with no value."""
        shared = np.bincount(self.items[target[self.auxs]], minlength=len(self.has_value))
        own = np.diff(self.indptr)
        whole = np.maximum(own, int(target.sum())) if larger else own
        return np.divide(shared, whole, out=np.zeros(len(own)), where=whole > 0)


class Attributes:
    """Every item -> aux and aux -> aux relation of a bundle and of its rule-only attribute file (attributes.py),
    indexed for the rules. Aux index k = the k-th row of auxs.csv; the file's new values come after, each named by
    its own text. Items of the file outside the bundle keep their values in `outside` (item ID -> relation -> aux
    indexes), for a viewing item outside the bundle (3.2)."""

    def __init__(self, bundle, extra=None):
        self.aux_ids = list(bundle.auxs)
        self.aux_index = {a: k for k, a in enumerate(self.aux_ids)}
        self.names = [bundle.auxs[a][0] for a in self.aux_ids]
        self.n_items = len(bundle.item_ids)
        self.file = extra
        self.outside = {}
        pairs = {rel: set() for rel, types in bundle.relations.items() if types == ("item", "aux")}
        links = {rel: set() for rel, types in bundle.relations.items() if types == ("aux", "aux")}
        for _, head, rel, _, tail in bundle.kg:
            if rel in pairs:
                pairs[rel].add((bundle.item_rows[head], self.aux_index[tail]))
            elif rel in links:
                links[rel].add((self.aux_index[head], self.aux_index[tail]))
        for rel, kind in (extra.kinds.items() if extra else ()):
            found = pairs.setdefault(rel, set()) if kind == ("item", "aux") else links.setdefault(rel, set())
            for head, tail in extra.rows[rel]:
                if kind == ("aux", "aux"):             # a tail may be a new value the file's items have (9-8)
                    found.add((self.index_of(head), self.index_of(tail)))
                elif head in bundle.item_rows:
                    found.add((bundle.item_rows[head], self.index_of(tail)))
                else:
                    self.outside.setdefault(head, {}).setdefault(rel, set()).add(self.index_of(tail))
        self.relations = {rel: Relation.of(found, self.n_items) for rel, found in pairs.items()}
        self.links = {rel: np.array(sorted(found), dtype=np.int64).reshape(-1, 2) for rel, found in links.items()}
        self._families = {}
        self._stand_ins = {}

    def index_of(self, value: str) -> int:
        """The aux index of a value ID, or of a new value (added on first sight, named by its text)."""
        if value not in self.aux_index:
            self.aux_index[value] = len(self.aux_ids)
            self.aux_ids.append(value)
            self.names.append(value)
        return self.aux_index[value]

    def stand_in_rows(self, item_id: str) -> np.ndarray:
        """The bundle items that share a value with an item outside the bundle, in a relation of the attribute file
        that lists it (interior: the same catalog category). Their mean vector stands in for it (3.2)."""
        if item_id not in self._stand_ins:
            match = np.zeros(self.n_items, dtype=bool)
            for rel, values in self.outside[item_id].items():
                match |= self.relations[rel].matches(self.mask(values))
            self._stand_ins[item_id] = np.flatnonzero(match)
        return self._stand_ins[item_id]

    @property
    def n_aux(self) -> int:
        return len(self.aux_ids)

    def mask(self, auxs) -> np.ndarray:
        mask = np.zeros(self.n_aux, dtype=bool)
        mask[list(auxs)] = True
        return mask

    def resolve(self, relation: str, value: str, link: str | None = None) -> list:
        """The aux indexes `value` can mean among the values the relation uses (and the values of the aux -> aux
        relation `link`): its aux_id, else every value with exactly that name."""
        used = set(np.unique(self.relations[relation].auxs).tolist())
        if link is not None:
            used |= set(self.links[link].ravel().tolist())
        k = self.aux_index.get(value)
        if k in used:
            return [k]
        return sorted(k for k in used if self.names[k] == value)

    def linked(self, link: str, base: np.ndarray, direction: str = "both") -> np.ndarray:
        """Pair (4.3): the values `link` joins to the base values (mask), head -> tail, and tail -> head unless
        direction is forward; the base values themselves left out."""
        heads, tails = self.links[link].T
        out = np.zeros(self.n_aux, dtype=bool)
        out[tails[base[heads]]] = True
        if direction == "both":
            out[heads[base[tails]]] = True
        return out & ~base

    def family_pairs(self, link: str) -> np.ndarray:
        """(value, family) for every aux index: the link's tails of the value, or the value itself."""
        rows = self.links[link]
        alone = np.setdiff1d(np.arange(self.n_aux), rows[:, 0])
        return np.concatenate([rows, np.stack([alone, alone], axis=1)])

    def family_of(self, link: str, base: np.ndarray) -> np.ndarray:
        """Family (4.3): the families of the base values (mask)."""
        pairs = self.family_pairs(link)
        out = np.zeros(self.n_aux, dtype=bool)
        out[pairs[base[pairs[:, 0]], 1]] = True
        return out

    def family_relation(self, relation: str, link: str) -> Relation:
        """The item -> aux relation with every value replaced by its family (each family once per item)."""
        key = (relation, link)
        if key not in self._families:
            rel, pairs = self.relations[relation], self.family_pairs(link)
            families = {}
            for value, family in pairs.tolist():
                families.setdefault(value, []).append(family)
            self._families[key] = Relation.of({(i, f) for i, a in zip(rel.items.tolist(), rel.auxs.tolist())
                                               for f in families[a]}, self.n_items)
        return self._families[key]
