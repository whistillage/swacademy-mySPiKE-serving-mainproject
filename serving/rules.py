"""Rule kinds (harness design 4.1, 4.2): the item attributes rules compare, which items a rule matches, and the
degrees (4.7).

A rule compares the values an item has for one item -> aux relation (kg.csv) with a target set of values. The item
matches when the two share at least one value. An item with no value for the relation never matches; the spec's
if_missing says whether such items stay (skip) or go (exclude).
"""

from dataclasses import dataclass

import numpy as np

COMPARE_TO = ("purchased", "list", "viewing", "fixed", "linked")   # ① ② ③ ④ ⑤ of the request form
SUPPORTED = ("purchased", "list", "viewing", "fixed")               # linked: Step 8-7-2
ACTIONS = ("exclude", "keep", "front", "boost", "penalize", "limit")
IF_MISSING = ("skip", "exclude")
DEFAULT_LEVELS = {"weak": 0.1, "strong": 0.5, "very_strong": 1.2}  # x the domain's score spread; a spec's levels
                                                                    # may change them (spec.py)


@dataclass
class Relation:
    """One item -> aux relation. Item row i has the values auxs[indptr[i]:indptr[i + 1]] (aux indexes, ascending)."""
    items: np.ndarray                # item row of each (item, value) pair, ascending
    auxs: np.ndarray                 # aux index of each pair
    indptr: np.ndarray               # [items + 1]
    has_value: np.ndarray            # [items] bool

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


class Attributes:
    """Every item -> aux relation of a bundle, indexed for the rules. Aux index k = the k-th row of auxs.csv."""

    def __init__(self, bundle):
        self.aux_ids = list(bundle.auxs)
        self.aux_index = {a: k for k, a in enumerate(self.aux_ids)}
        self.names = [bundle.auxs[a][0] for a in self.aux_ids]
        item_row = {item: row for row, item in enumerate(bundle.item_ids)}
        n_items = len(bundle.item_ids)
        pairs = {rel: set() for rel, types in bundle.relations.items() if types == ("item", "aux")}
        for _, head, rel, _, tail in bundle.kg:
            if rel in pairs:
                pairs[rel].add((item_row[head], self.aux_index[tail]))
        self.relations = {}
        for rel, found in pairs.items():
            arr = np.array(sorted(found), dtype=np.int64).reshape(-1, 2)
            counts = np.bincount(arr[:, 0], minlength=n_items)
            self.relations[rel] = Relation(arr[:, 0], arr[:, 1], np.concatenate([[0], np.cumsum(counts)]), counts > 0)

    @property
    def n_aux(self) -> int:
        return len(self.aux_ids)

    def mask(self, auxs) -> np.ndarray:
        mask = np.zeros(self.n_aux, dtype=bool)
        mask[list(auxs)] = True
        return mask

    def resolve(self, relation: str, value: str) -> list:
        """The aux indexes `value` can mean among the values the relation uses: its aux_id, else every value with
        exactly that name."""
        used = np.unique(self.relations[relation].auxs).tolist()
        k = self.aux_index.get(value)
        if k in used:
            return [k]
        return [k for k in used if self.names[k] == value]
