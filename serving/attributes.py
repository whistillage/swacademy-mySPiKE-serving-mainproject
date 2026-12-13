"""A domain's rule-only attribute file (harness design 5.2): attributes the rules need that the bundle's kg.csv does
not hold. It is not used in training.

    head_type,head,relation,tail_type,tail          the columns of kg.csv
    item,WINE_179058,primary_grape,aux,Cabernet Sauvignon
    aux,category:Beds,complements,aux,category:Nightstands

Two kinds of relation; every row of a relation is the same kind:
    item -> aux   the tail is a value ID of the bundle (auxs.csv) or a new value written as it is. The head is an item
                  of the bundle, or (interior shop_category) an item of the service's catalog outside the bundle: its
                  rows are used when it comes as the viewing item (design 3.2)
    aux -> aux    for ⑤'s link.relation. The tail is a value ID of the bundle, or a new value that items of the file
                  have (an item -> aux tail: supplement ing:vitamin_d, put back for the rules, 9-8); the head is a
                  value ID, such a value, or a new value that only comes in a request (supplement goal:sleep)

load_attributes() checks the file against the bundle and raises AttributesError listing every problem.

The row order file (design 4.8) gives the order of the rows for a viewing item's value: base,target,order with value
IDs (interior: made from complements.csv by tools/build_attributes.py). load_row_order() reads it.
"""

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

COLUMNS = ("head_type", "head", "relation", "tail_type", "tail")
KINDS = (("item", "aux"), ("aux", "aux"))
SHOWN = 20                      # problems an error lists


class AttributesError(Exception):
    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass
class AttributeFile:
    path: Path
    sha256: str
    kinds: dict                         # relation -> (head_type, tail_type), in the file's order
    rows: dict                          # relation -> [(head, tail)]
    outside: dict = field(default_factory=dict)   # relation -> the item heads not in the bundle (a set)

    @property
    def label(self) -> str:
        """What a response names the file by (5.2): the first 12 characters of its sha256."""
        return self.sha256[:12]


ROW_ORDER_COLUMNS = ("base", "target", "order")


@dataclass
class RowOrder:
    path: Path
    sha256: str
    targets: dict                       # base aux index -> target aux indexes, in order

    @property
    def label(self) -> str:
        return self.sha256[:12]


def load_row_order(path, aux_index: dict) -> RowOrder:
    """Read a row order file; its values must be value IDs of the bundle or the attribute file (`aux_index`).
    Raises AttributesError listing every problem."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        table = list(csv.reader(raw.decode("utf-8").splitlines()))
    except OSError as e:
        raise AttributesError([f"줄 순서 파일을 읽을 수 없습니다: {e}"]) from None
    except UnicodeDecodeError as e:
        raise AttributesError([f"줄 순서 파일이 UTF-8이 아닙니다: {e}"]) from None
    if not table or tuple(table[0]) != ROW_ORDER_COLUMNS:
        raise AttributesError([f"줄 순서 파일의 머리글이 {','.join(ROW_ORDER_COLUMNS)}가 아닙니다"])
    problems, found, seen = [], {}, set()
    for n, r in enumerate(table[1:], 2):
        if len(r) != len(ROW_ORDER_COLUMNS):
            problems.append(f"{n}번째 줄: 칸 수가 {len(ROW_ORDER_COLUMNS)}개가 아닙니다")
            continue
        base, target, order = (x.strip() for x in r)
        unknown = [v for v in (base, target) if v not in aux_index]
        if unknown:
            problems.append(f"{n}번째 줄: 묶음과 속성 파일에 없는 값 ID: {', '.join(unknown)}")
            continue
        if not order.isdigit():
            problems.append(f"{n}번째 줄: 순서가 0 이상의 정수가 아닙니다 ({order!r})")
            continue
        if (base, target) in seen:
            problems.append(f"{n}번째 줄: 같은 기준 값과 대상 값이 앞에 있습니다")
            continue
        seen.add((base, target))
        found.setdefault(aux_index[base], []).append((int(order), n, aux_index[target]))
    if problems:
        more = [f"그 밖에 {len(problems) - SHOWN}개"] if len(problems) > SHOWN else []
        raise AttributesError([f"줄 순서 파일 {path.name}: {p}" for p in problems[:SHOWN]] + more)
    targets = {base: [t for _, _, t in sorted(rows)] for base, rows in found.items()}
    return RowOrder(path, hashlib.sha256(raw).hexdigest(), targets)


def load_attributes(path, bundle) -> AttributeFile:
    """Read a rule-only attribute file and check it against the bundle (5.2). Raises AttributesError."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise AttributesError([f"속성 파일을 읽을 수 없습니다: {e}"]) from None
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as e:
        raise AttributesError([f"속성 파일이 UTF-8이 아닙니다: {e}"]) from None
    table = list(csv.reader(lines))
    if not table or tuple(table[0]) != COLUMNS:
        raise AttributesError([f"속성 파일의 머리글이 {','.join(COLUMNS)}가 아닙니다"])

    problems, kinds, rows, seen = [], {}, {}, set()
    outside, items, link_tails = {}, bundle.item_rows, []

    def bad(n: int, message: str) -> None:
        problems.append(f"{n}번째 줄: {message}")

    for n, r in enumerate(table[1:], 2):
        if len(r) != len(COLUMNS):
            bad(n, f"칸 수가 {len(COLUMNS)}개가 아닙니다")
            continue
        head_type, head, relation, tail_type, tail = (x.strip() for x in r)
        if not all((head_type, head, relation, tail_type, tail)):
            bad(n, "빈 칸이 있습니다")
            continue
        if (head_type, tail_type) not in KINDS:
            bad(n, f"종류가 item→aux나 aux→aux가 아닙니다 ({head_type}→{tail_type})")
            continue
        if relation in bundle.relations:
            bad(n, f"관계 {relation}는 묶음에 이미 있습니다. 규칙 전용 관계는 다른 이름이어야 합니다")
            continue
        if kinds.setdefault(relation, (head_type, tail_type)) != (head_type, tail_type):
            bad(n, f"관계 {relation}의 줄이 모두 같은 종류가 아닙니다 ({'→'.join(kinds[relation])}와 "
                   f"{head_type}→{tail_type})")
            continue
        if (relation, head, tail) in seen:
            bad(n, "같은 줄이 앞에 있습니다")
            continue
        seen.add((relation, head, tail))
        if head_type == "item" and head not in items:
            outside.setdefault(relation, set()).add(head)
        if head_type == "aux" and tail not in bundle.auxs:
            link_tails.append((n, tail))
        rows.setdefault(relation, []).append((head, tail))
    item_values = {tail for rel, kind in kinds.items() if kind == ("item", "aux") for _, tail in rows.get(rel, ())}
    for n, tail in link_tails:
        if tail not in item_values:
            bad(n, f"값→값 관계의 꼬리 {tail}가 묶음의 값 ID(auxs.csv)도, 이 파일의 상품 관계에 나오는 값도 아닙니다")
    if problems:
        more = [f"그 밖에 {len(problems) - SHOWN}개"] if len(problems) > SHOWN else []
        raise AttributesError([f"속성 파일 {path.name}: {p}" for p in problems[:SHOWN]] + more)
    return AttributeFile(path, hashlib.sha256(raw).hexdigest(), kinds, rows, outside)
