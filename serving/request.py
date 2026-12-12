"""A request's basis (harness design 3.1, 3.2): the vector every item is scored against, the items that count as
bought (① of the rules), the item on screen (③), and warnings for what the request gave but was left out.

    user_id        a user of the training data                  -> their trained vector
    user_items     item IDs: a new user's items, a supplement box, a cart; with no user_id and no query_vector
                   -> the mean of their vectors (weighted by user_item_weights when given; an ID given twice
                   counts twice)
    query_vector   a photo projected into the item space by the photo projector of the bundle's model
                   (vector_model must be the bundle's model version) -> that vector
    viewing_item   the item on screen; when nothing else is given -> its own vector

user_id and query_vector cannot come together: there would be two bases. ① = the user's training purchases (user_id)
and user_items. user_items that are not in the bundle are left out with a warning; when none is left, it is as if
user_items had not been given. The viewing item is always left out of the list (3.3).

The basis names which score spread its rule degrees use (3.4): a trained user's, a mean vector's (user_items and
query_vector), or one item's.
"""

import math
from dataclasses import dataclass

import numpy as np

BASES = ("user_id", "user_items", "query_vector", "viewing_item")     # in the order they are chosen
SPREAD_OF = {"user_id": "trained", "user_items": "foldin", "query_vector": "foldin", "viewing_item": "one_item"}
MAX_USER_ITEMS = 500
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

    @property
    def spread_kind(self) -> str:
        return SPREAD_OF[self.kind]


def trained_basis(bundle, row: int) -> Basis:
    """A training user's basis with nothing else in the request (the self-check, the spread)."""
    return Basis("user_id", bundle.users[row], bundle.purchases[row])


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


def basis_of(bundle, user_id=None, user_items=None, user_item_weights=None, query_vector=None, vector_model=None,
             viewing_item=None) -> Basis:
    """The request's basis (3.2), or RequestError naming what to fix."""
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
    viewing = None
    if viewing_item is not None:
        if not text(viewing_item):
            raise RequestError("viewing_item은 비어 있지 않은 상품 ID(문자열)여야 합니다")
        viewing = bundle.item_rows.get(viewing_item)
        if viewing is None:
            raise RequestError(f"묶음에 없는 상품입니다 (viewing_item): {viewing_item}")

    bought = np.union1d(bundle.purchases[row], items) if row is not None else np.unique(items)
    if row is not None:
        kind, vector = "user_id", bundle.users[row]
    elif query is not None:
        kind, vector = "query_vector", query
    elif items.size:
        kind, vector = "user_items", mean_vector(bundle, items, weights)
    elif viewing is not None:
        kind, vector = "viewing_item", bundle.items[viewing]
    elif user_items:
        raise RequestError("기준이 없습니다: user_items의 상품이 모두 묶음에 없습니다. " + warnings[0])
    else:
        raise RequestError("기준이 없습니다: user_id, user_items, query_vector, viewing_item 중 하나는 있어야 합니다")
    return Basis(kind, vector, bought.astype(np.int64), viewing, tuple(warnings))
