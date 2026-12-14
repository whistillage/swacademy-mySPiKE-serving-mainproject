"""A request's basis (harness design 3.1, 3.2): the vector every item is scored against, the items that count as
bought (① of the rules), the item on screen (③), and warnings for what the request gave but was left out.

    user_id        a user of the training data                  -> their trained vector
    user_items     item IDs: a new user's items, a supplement box, a cart; with no user_id and no query_vector
                   -> the mean of their vectors (weighted by user_item_weights when given; an ID given twice
                   counts twice)
    query_vector   a photo projected into the item space by the photo projector of the bundle's model
                   (vector_model must be the bundle's model version) -> that vector
    viewing_item   the item on screen; when nothing else is given -> its own vector. An item outside the bundle that
                   the rule-only attribute file lists (interior: any catalog item, with its category) -> the mean of
                   the bundle items sharing its value there, with a warning
    inputs         the user's inputs for the rules (⑥): name -> values, e.g. {"pregnancy": ["pregnant"]}

user_id and query_vector cannot come together: there would be two bases. ① = the user's training purchases (user_id)
and user_items. user_items that are not in the bundle are left out with a warning; when none is left, it is as if
user_items had not been given. The viewing item is always left out of the list (3.3).

The basis names which score spread its rule degrees use (3.4): a trained user's, a mean vector's (user_items and
the stand-in of an item outside the bundle), a photo vector's (the server's photo_spread; else a mean vector's), or
one item's.
"""

import math
import re
from dataclasses import dataclass, field

import numpy as np

BASES = ("user_id", "user_items", "query_vector", "viewing_item")     # in the order they are chosen
SPREAD_OF = {"user_id": "trained", "user_items": "foldin", "query_vector": "photo", "viewing_item": "one_item",
             "similar": "similar"}
PURPOSES = ("recommend", "similar", "raw")  # similar (9-8): items like the given ones, nothing counted as bought;
                                            # raw (9-9): the model's order, no rule (recommender.rank_raw)
MAX_USER_ITEMS = 500
MAX_INPUT_VALUES = 100
INPUT_NAME = re.compile(r"[a-z][a-z0-9_]*")
SHOWN = 10                       # left-out IDs a warning names


class RequestError(Exception):
    """A request the harness cannot answer (MCP server design 4): an unknown user, no basis, a bad vector, ..."""


@dataclass(frozen=True)
class Basis:
    kind: str                    # one of BASES: what the scores come from
    vector: np.ndarray           # [dim] float64
    purchased: np.ndarray        # ①: item rows, ascending, each once
    viewing: int | None = None   # ③: the viewing item's row
    warnings: tuple = ()
    viewing_id: str | None = None
    outside: dict | None = None  # ③ of a viewing item outside the bundle: relation -> its aux indexes
    stand_in: bool = False       # the vector is the mean standing in for a viewing item outside the bundle
    inputs: dict = field(default_factory=dict)   # name -> values (strings)
    cosine: bool = False         # similar: scores are cosines (unit item vectors · vector)
    dropped: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # similar: the given items
    user_row: int | None = None  # user_id: the user's row (score reasons split by it)
    given: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))     # user_items: their rows
    given_weights: np.ndarray | None = None      # user_items: their weights (None: equal)

    @property
    def spread_kind(self) -> str:
        return "foldin" if self.stand_in else SPREAD_OF[self.kind]


def trained_basis(bundle, row: int) -> Basis:
    """A training user's basis with nothing else in the request (the self-check, the spread)."""
    return Basis("user_id", bundle.users[row], bundle.purchases[row])


def similar_basis(bundle, unit_items: np.ndarray, user_items=None, viewing_item=None, inputs=None,
                  **others) -> Basis:
    """purpose similar (9-8, the supplement site's "비슷한 상품"): items like the given ones (user_items, or the one
    viewing_item): the cosine to the mean of their unit vectors. Nothing counts as bought (① empty) and there is no
    viewing item (③), so the rules that compare with them do nothing; the given items are left out. RequestError."""
    given = [k for k, v in others.items() if v is not None]
    if given:
        raise RequestError(f"purpose similar에는 user_items나 viewing_item만 줍니다 (뺄 것: {', '.join(given)})")
    if (user_items is None) == (viewing_item is None):
        raise RequestError("purpose similar에는 user_items나 viewing_item 중 하나만 줍니다 (비슷한 상품을 찾을 기준 상품)")
    if viewing_item is not None:
        if not text(viewing_item) or viewing_item not in bundle.item_rows:
            raise RequestError(f"묶음에 없는 상품입니다 (viewing_item): {viewing_item}")
        rows, warnings = np.array([bundle.item_rows[viewing_item]], dtype=np.int64), []
    else:
        rows, _, warnings = user_rows(bundle, user_items, None)
        if not rows.size:
            raise RequestError("기준이 없습니다: user_items의 상품이 모두 묶음에 없습니다. " + warnings[0])
    rows = np.unique(rows)
    return Basis("similar", unit_items[rows].mean(axis=0), np.zeros(0, dtype=np.int64), None, tuple(warnings),
                 inputs=({} if inputs is None else inputs_of(inputs)), cosine=True, dropped=rows)


def mean_vector(bundle, rows, weights=None) -> np.ndarray:
    """The (weighted) mean of item rows' vectors."""
    return np.average(bundle.items[rows], axis=0, weights=weights)


def text(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def listed(ids: list) -> str:
    more = f" 외 {len(ids) - SHOWN}개" if len(ids) > SHOWN else ""
    return ", ".join(ids[:SHOWN]) + more


def user_rows(bundle, user_items, weights) -> tuple:
    """(item rows, their weights or None, warnings) of the user_items in the bundle."""
    if not isinstance(user_items, (list, tuple)) or not all(text(i) for i in user_items):
        raise RequestError("user_items는 상품 ID(문자열)의 목록이어야 합니다")
    if len(user_items) > MAX_USER_ITEMS:
        raise RequestError(f"user_items가 너무 많습니다 ({len(user_items):,}개). {MAX_USER_ITEMS}개까지 받습니다")
    if weights is not None:
        if not isinstance(weights, (list, tuple)) or not all(number(w) for w in weights):
            raise RequestError("user_item_weights는 수의 목록이어야 합니다")
        if len(weights) != len(user_items):
            raise RequestError(f"user_item_weights의 개수({len(weights)})가 user_items({len(user_items)})와 다릅니다. "
                               f"상품마다 하나씩 주세요")
        if not all(math.isfinite(w) and w > 0 for w in weights):
            raise RequestError("user_item_weights는 0보다 큰 유한한 수여야 합니다")
    found = [(bundle.item_rows[i], k) for k, i in enumerate(user_items) if i in bundle.item_rows]
    missing = [i for i in user_items if i not in bundle.item_rows]
    warnings = [f"묶음에 없는 상품이라 user_items에서 뺐습니다 ({len(missing)}개): {listed(missing)}"] if missing else []
    rows = np.array([r for r, _ in found], dtype=np.int64)
    kept = None if weights is None else np.array([float(weights[k]) for _, k in found])
    return rows, kept, warnings


def inputs_of(inputs) -> dict:
    """The request's inputs, checked: name -> tuple of values."""
    if not isinstance(inputs, dict):
        raise RequestError('inputs는 이름 → 값 목록의 객체여야 합니다 (예: {"pregnancy": ["pregnant"]})')
    out = {}
    for name, values in inputs.items():
        if not isinstance(name, str) or not INPUT_NAME.fullmatch(name):
            raise RequestError(f"inputs의 이름은 영어 소문자로 시작하고 영어 소문자, 숫자, _만 씁니다: {name!r}")
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, (list, tuple)) or not all(text(v) for v in values):
            raise RequestError(f"inputs.{name}는 비어 있지 않은 문자열의 목록이어야 합니다")
        if len(values) > MAX_INPUT_VALUES:
            raise RequestError(f"inputs.{name}의 값이 너무 많습니다 ({len(values)}개). {MAX_INPUT_VALUES}개까지 받습니다")
        out[name] = tuple(dict.fromkeys(v.strip() for v in values))
    return out


def query_of(bundle, query_vector, vector_model) -> np.ndarray:
    if vector_model is None:
        raise RequestError("vector_model이 없습니다. query_vector를 만든 모델 버전을 함께 주세요")
    if vector_model != bundle.model_version:
        raise RequestError(f"query_vector를 만든 모델({vector_model})이 이 도메인의 모델({bundle.model_version})과 "
                           f"다릅니다. 이 모델의 사진 투영기로 만든 벡터를 주세요")
    dim = bundle.items.shape[1]
    if not isinstance(query_vector, (list, tuple)) or not all(number(x) for x in query_vector):
        raise RequestError("query_vector는 수의 목록이어야 합니다")
    if len(query_vector) != dim:
        raise RequestError(f"query_vector의 길이({len(query_vector)})가 이 도메인의 차원({dim})과 다릅니다")
    vector = np.array(query_vector, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise RequestError("query_vector에 유한하지 않은 값(NaN, inf)이 있습니다")
    return vector


def basis_of(bundle, attributes=None, user_id=None, user_items=None, user_item_weights=None, query_vector=None,
             vector_model=None, viewing_item=None, inputs=None) -> Basis:
    """The request's basis (3.2), or RequestError naming what to fix. `attributes` (rules.Attributes) knows the items
    outside the bundle that the attribute file lists."""
    if user_id is not None and query_vector is not None:
        raise RequestError("user_id와 query_vector는 함께 줄 수 없습니다 (기준이 둘이 됨). 사진으로 추천받을 때는 "
                           "user_id를 빼고, 장바구니 등은 user_items로 주세요")
    if vector_model is not None and query_vector is None:
        raise RequestError("vector_model은 query_vector와 함께 줍니다")
    if user_item_weights is not None and user_items is None:
        raise RequestError("user_item_weights는 user_items와 함께 줍니다")

    row = None
    if user_id is not None:
        if not text(user_id):
            raise RequestError("user_id는 비어 있지 않은 문자열이어야 합니다")
        row = bundle.user_rows.get(user_id)
        if row is None:
            raise RequestError(f"학습 데이터에 없는 사용자입니다: {user_id}. 새 사용자는 user_items로 요청하세요")
    items, weights, warnings = (np.zeros(0, dtype=np.int64), None, []) if user_items is None else \
        user_rows(bundle, user_items, user_item_weights)
    query = None if query_vector is None else query_of(bundle, query_vector, vector_model)
    given = {} if inputs is None else inputs_of(inputs)
    viewing, outside = None, None
    if viewing_item is not None:
        if not text(viewing_item):
            raise RequestError("viewing_item은 비어 있지 않은 상품 ID(문자열)여야 합니다")
        viewing = bundle.item_rows.get(viewing_item)
        if viewing is None:
            outside = attributes.outside.get(viewing_item) if attributes is not None else None
            if outside is None:
                raise RequestError(f"묶음에도 규칙 전용 속성 파일에도 없는 상품입니다 (viewing_item): {viewing_item}")

    bought = np.union1d(bundle.purchases[row], items) if row is not None else np.unique(items)
    if row is not None:
        kind, vector = "user_id", bundle.users[row]
    elif query is not None:
        kind, vector = "query_vector", query
    elif items.size:
        kind, vector = "user_items", mean_vector(bundle, items, weights)
    elif viewing is not None:
        kind, vector = "viewing_item", bundle.items[viewing]
    elif outside is not None:
        rows = attributes.stand_in_rows(viewing_item)
        relations = ", ".join(outside)
        if not rows.size:
            raise RequestError(f"묶음에 없는 상품이고, {relations}의 값이 같은 묶음 상품도 없어 기준을 만들 수 없습니다 "
                               f"(viewing_item): {viewing_item}")
        kind, vector = "viewing_item", mean_vector(bundle, rows)
        warnings.append(f"묶음에 없는 상품이라, {relations}의 값이 같은 묶음 상품 {rows.size:,}개의 평균으로 대신했습니다 "
                        f"(viewing_item): {viewing_item}")
    elif user_items:
        raise RequestError("기준이 없습니다: user_items의 상품이 모두 묶음에 없습니다. " + warnings[0])
    else:
        raise RequestError("기준이 없습니다: user_id, user_items, query_vector, viewing_item 중 하나는 있어야 합니다")
    stand_in = kind == "viewing_item" and outside is not None
    return Basis(kind, vector, bought.astype(np.int64), viewing, tuple(warnings), viewing_item, outside, stand_in,
                 given, user_row=row, given=items if kind == "user_items" else np.zeros(0, dtype=np.int64),
                 given_weights=weights if kind == "user_items" else None)
