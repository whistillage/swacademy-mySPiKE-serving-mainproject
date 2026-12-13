"""Reading an A2A message (agent·A2A design 3.2, 3.3): the customer's words and the context data.

A message needs words: one text part or more, not all blank (no_text). At most one data part, a JSON object
(bad_data). File parts (raw, url) are not taken: a photo comes as query_vector. The context data fields have the names
of the MCP tool inputs, all optional. An unknown field, or a field of the wrong form, is left out with a warning; a
list over its limit refuses the request (too_many), as does a domain the key may not use (domain_not_allowed).

Numbers in an A2A data part arrive as floats (google.protobuf.Value), so a whole float is taken for n.
The limits are the MCP server's (serving/request.py, serving/recommender.py); a test keeps them the same.
"""

import math
from dataclasses import dataclass, field

from a2a.helpers import get_data_parts
from a2a.types import Message

MAX_USER_ITEMS = 500
MAX_CANDIDATES = 1000
MAX_N = 100

TEXT_FIELDS = ("domain", "user_id", "viewing_item", "vector_model")
ID_LIST_FIELDS = {"user_items": MAX_USER_ITEMS, "candidates": MAX_CANDIDATES}
NUMBER_LIST_FIELDS = ("user_item_weights", "query_vector")
FIELDS = ("domain", "user_id", "user_items", "user_item_weights", "viewing_item", "candidates", "query_vector",
          "vector_model", "inputs", "n")


class Refusal(Exception):
    """A request refused before any work (task state rejected): code and the reason for the site."""

    def __init__(self, code: str, text: str):
        super().__init__(text)
        self.code, self.text = code, text


@dataclass
class Request:
    text: str                                   # the customer's words, the text parts joined
    data: dict                                  # the context data that passed the checks
    warnings: list = field(default_factory=list)
    has_data: bool = False                      # a data part came (even if no field in it passed)


@dataclass(frozen=True)
class Bad:
    """Why a field is left out."""
    reason: str


def text_ok(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def number_ok(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_field(name: str, value):
    """The value to keep, or Bad(reason) when the field is left out."""
    if name in TEXT_FIELDS:
        return value if text_ok(value) else Bad("문자열이어야 합니다")
    if name in ID_LIST_FIELDS:
        if not isinstance(value, list) or not value or not all(text_ok(v) for v in value):
            return Bad("상품 ID(문자열)가 하나 이상 있는 목록이어야 합니다")
        return value
    if name in NUMBER_LIST_FIELDS:
        if not isinstance(value, list) or not value or not all(number_ok(v) for v in value):
            return Bad("수가 하나 이상 있는 목록이어야 합니다")
        return [float(v) for v in value]
    if name == "inputs":
        if not isinstance(value, dict) or not value or not all(
                text_ok(v) or (isinstance(v, list) and all(text_ok(x) for x in v)) for v in value.values()):
            return Bad('이름 → 값 목록 꼴의 객체여야 합니다 (예: {"pregnancy": ["pregnant"]})')
        return value
    if name == "n":
        if not number_ok(value) or value != int(value) or not 1 <= value <= MAX_N:
            return Bad(f"1 ~ {MAX_N}의 정수여야 합니다")
        return int(value)
    raise AssertionError(name)


def read_request(message: Message, domains) -> Request:
    """The words and checked context data of a message from a site whose key may use `domains`. Raises Refusal."""
    texts, data_parts, files = [], [], 0
    for part in message.parts:
        if part.HasField("text"):
            texts.append(part.text)
        elif part.HasField("data"):
            data_parts.append(part)
        else:
            files += 1
    text = "\n".join(t.strip() for t in texts if t.strip())
    if not text:
        raise Refusal("no_text", "손님의 말이 없습니다. 글 조각(text)을 하나 이상 보내 주세요. "
                                 "데이터만 온 요청은 받지 않습니다 (정해진 입력은 MCP 도구를 직접 불러 주세요)")
    if len(data_parts) > 1:
        raise Refusal("bad_data", f"데이터 조각은 하나까지입니다 ({len(data_parts)}개)")
    raw = get_data_parts(data_parts)[0] if data_parts else {}
    if not isinstance(raw, dict):
        raise Refusal("bad_data", f"데이터 조각은 JSON 객체여야 합니다 ({type(raw).__name__})")
    for name, limit in ID_LIST_FIELDS.items():
        if isinstance(raw.get(name), list) and len(raw[name]) > limit:
            raise Refusal("too_many", f"{name}는 {limit:,}개까지입니다 ({len(raw[name]):,}개)")
    warnings, data = [], {}
    if files:
        warnings.append("파일 조각은 받지 않아 무시했습니다. 사진은 분석한 벡터를 query_vector로 보내 주세요")
    unknown = [k for k in raw if k not in FIELDS]
    if unknown:
        warnings.append(f"모르는 칸이라 무시했습니다: {', '.join(unknown)}")
    for name in FIELDS:
        if name not in raw:
            continue
        kept = check_field(name, raw[name])
        if isinstance(kept, Bad):
            warnings.append(f"형식이 틀린 칸이라 무시했습니다: {name} ({kept.reason})")
        else:
            data[name] = kept
    domain = data.get("domain")
    if domain is not None and domain not in domains:
        raise Refusal("domain_not_allowed", f"이 키로 쓸 수 없는 도메인입니다: {domain!r}. "
                                            f"이 키의 도메인: {', '.join(domains)}")
    return Request(text, data, warnings, has_data=bool(data_parts))
