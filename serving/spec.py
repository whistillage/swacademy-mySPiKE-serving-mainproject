"""Read a domain's post-processing spec and check it against the domain's bundle (harness design chapter 6).

    {"version": "1", "source": "...", "list_length": 10, "exclude_purchased": true,
     "levels": {"weak": 0.1, "strong": 0.5},
     "rules": [{"name": "...", "relation": "in_category", "compare_to": "purchased", "action": "exclude"}, ...]}

levels (optional) sets the degrees of boost and penalize: x the basis's score spread. A level left out keeps its
default (rules.DEFAULT_LEVELS); they must stay tiebreak < weak < medium < strong < very_strong.
rows (optional) allows the rows layout (4.8): {"relation": an item -> value relation, "size": items per row,
"max_rows": at most this many rows (optional)}.

Options of a rule (6.2): link (⑤: relation, from, mode, direction), input and map (⑥, ⑤ from request, except
request), scale, query_scale and skip_items (boost, penalize), except (compare_to fixed), fill and except_ratio
(limit).
Score reasons (stage B-3, 「SPiKE 추천 이유 설명 설계서」 4.3, 5.1): reason_weights (optional, top level) = relation ->
a number > 0 that multiplies the relation's weight when a reason is picked (the order only, never the shares); a
boost, keep or front rule may have reason, the sentence a card shows for the items it placed (at most MAX_REASON
characters).

load_spec() looks for every mistake before refusing: SpecError lists them all, each with its rule number and key.
"""

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from serving.rules import (ACTIONS, COMPARE_TO, DEFAULT_LEVELS, DIRECTIONS, EXCEPT, IF_MISSING, LINK_FROM, MODES,
                           SCALES, Attributes)

MAX_LIST = 100
TOP_KEYS = ("version", "source", "list_length", "exclude_purchased", "levels", "rows", "rules", "reason_weights")
ROWS_KEYS = ("relation", "size", "max_rows")
TOP_REQUIRED = ("version", "list_length", "rules")
RULE_KEYS = ("name", "relation", "compare_to", "values", "link", "input", "map", "action", "level", "max",
             "if_missing", "scale", "query_scale", "skip_items", "except", "fill", "except_ratio", "reason")
MAX_REASON = 80                  # a rule's reason sentence, in characters
PLACING = ("boost", "keep", "front")   # the actions whose rules place items (rule reasons)
RULE_REQUIRED = ("name", "relation", "compare_to", "action")
LINK_KEYS = ("relation", "from", "mode", "direction")
LINK_REQUIRED = ("relation", "from", "mode")
INPUT_NAME = re.compile(r"[a-z][a-z0-9_]*")


class SpecError(Exception):
    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Link:
    """⑤ (4.3): values joined to the base values (`source`: purchased, viewing, fixed, request) by an aux -> aux
    relation."""
    relation: str
    source: str
    mode: str
    direction: str = "both"


@dataclass(frozen=True)
class Rule:
    name: str
    relation: str
    compare_to: str
    action: str
    values: tuple = ()               # aux indexes (compare_to fixed, or linked from fixed)
    level: str | None = None         # boost, penalize
    max: int | None = None           # limit
    if_missing: str = "skip"
    link: Link | None = None         # linked
    scale: str | None = None         # boost, penalize: share, share_larger
    excepts: tuple = ()              # fixed: values left out of the comparison ("purchased")
    fill: int | None = None          # limit: the fill pass that lifts it
    except_ratio: float | None = None   # limit
    input: str | None = None         # ⑥, ⑤ from request, except request: the name in the request's inputs
    mapping: dict | None = None      # map: input value -> aux indexes
    query_scale: float | None = None    # boost, penalize: x the degree for a photo vector request
    skip: tuple | None = None        # skip_items: (relation, aux indexes): items the rule does not touch
    reason: str | None = None        # boost, keep, front: the card's sentence for the items it placed

    def summary(self) -> str:
        """e.g. "in_category, linked, keep; link pairs_with from viewing pair forward" (the options after ";")."""
        more = []
        if self.link:
            more.append(f"link {self.link.relation} from {self.link.source} {self.link.mode}"
                        + (" forward" if self.link.direction == "forward" else ""))
        if self.scale:
            more.append(f"scale {self.scale}")
        if self.excepts:
            more.append("except " + ", ".join(self.excepts))
        if self.fill is not None:
            more.append(f"fill {self.fill}")
        if self.except_ratio is not None:
            more.append(f"except_ratio {self.except_ratio:g}")
        if self.input:
            more.append(f"input {self.input}" + (f" (map {len(self.mapping)})" if self.mapping else ""))
        if self.query_scale is not None:
            more.append(f"query_scale {self.query_scale:g}")
        if self.skip:
            more.append(f"skip_items {self.skip[0]} {len(self.skip[1])}")
        return f"{self.relation}, {self.compare_to}, {self.action}" + ("; " + ", ".join(more) if more else "")


@dataclass(frozen=True)
class Rows:
    """The rows layout (4.8): one row per value of `relation`, `size` items each, at most `max_rows` rows."""
    relation: str
    size: int
    max_rows: int | None = None

    def text(self) -> str:
        return f"줄 모드: {self.relation}의 값마다 한 줄, 줄마다 {self.size}개" + (
            f", 최대 {self.max_rows}줄" if self.max_rows else "")


@dataclass(frozen=True)
class Spec:
    version: str
    source: str
    list_length: int
    exclude_purchased: bool
    rules: tuple
    sha256: str | None = None        # of the spec file
    levels: dict = field(default_factory=lambda: dict(DEFAULT_LEVELS))   # level -> x the score spread
    rows: Rows | None = None         # the rows layout, if the spec allows it
    reason_weights: dict = field(default_factory=dict)   # relation -> x its weight when a reason is picked

    @property
    def inputs(self) -> list:
        """The request inputs the rules use, in order."""
        return list(dict.fromkeys(r.input for r in self.rules if r.input))

    @property
    def label(self) -> str:
        """What a response names the spec by (6.5)."""
        return f"{self.version} (sha256 {self.sha256[:12]})" if self.sha256 else self.version

    def levels_text(self, spread: float | None = None) -> str:
        """The degrees in use, e.g. "정도 (기본값): tiebreak 0.01배 / ..."; with the spread, what each adds."""
        where = "기본값" if self.levels == DEFAULT_LEVELS else "명세의 levels"
        return f"정도 ({where}): " + " / ".join(f"{name} {m:g}배" + ("" if spread is None else f" +{m * spread:.3f}")
                                             for name, m in self.levels.items())


EMPTY = Spec("none", "규칙 없음: 모델 점수 순서, 산 상품은 뺌", 10, True, ())


def is_int(x, low: int, high: int | None = None) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= low and (high is None or x <= high)


def text(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def one_of(x, choices) -> bool:
    return isinstance(x, str) and x in choices


def check_link(link, attrs: Attributes, bad) -> Link | None:
    """The link of a rule (4.3), or None after reporting its mistakes with bad(key, message)."""
    if not isinstance(link, dict):
        bad("link", '객체여야 합니다 (예: {"relation": "pairs_with", "from": "viewing", "mode": "pair"})')
        return None
    found = []
    for key in link:
        if key not in LINK_KEYS:
            found.append(bad(f"link.{key}", f"모르는 키입니다 ({', '.join(LINK_KEYS)} 중 하나)"))
    for key in LINK_REQUIRED:
        if key not in link:
            found.append(bad(f"link.{key}", "빠진 키입니다"))
    relation, source, mode = (link.get(key) for key in LINK_REQUIRED)
    direction = link.get("direction", "both")
    if "relation" in link and not one_of(relation, attrs.links):
        found.append(bad("link.relation", f"이 도메인의 값→값 관계가 아닙니다 ({relation!r}). "
                                          f"쓸 수 있는 것: {', '.join(attrs.links) or '없음'}"))
    if "from" in link and not one_of(source, LINK_FROM):
        found.append(bad("link.from", f"{', '.join(LINK_FROM)} 중 하나여야 합니다 ({source!r})"))
    if "mode" in link and not one_of(mode, MODES):
        found.append(bad("link.mode", f"{', '.join(MODES)} 중 하나여야 합니다 ({mode!r})"))
    if "direction" in link:
        if not one_of(direction, DIRECTIONS):
            found.append(bad("link.direction", f"{', '.join(DIRECTIONS)} 중 하나여야 합니다 ({direction!r})"))
        elif mode == "family":
            found.append(bad("link.direction", "갈래(family)에는 쓰지 않습니다. 짝(pair)에만 씁니다"))
    return None if found else Link(relation, source, mode, direction)


def check_rule(k: int, r, attrs: Attributes, names: set, problems: list) -> Rule | None:
    """Rule k of the spec, or None after adding its mistakes to `problems`."""
    if not isinstance(r, dict):
        problems.append(f"규칙 {k}: JSON 객체여야 합니다")
        return None
    where = f"규칙 {k}" + (f" ({r['name']})" if text(r.get("name")) else "")
    start = len(problems)

    def bad(key: str, message: str) -> bool:
        problems.append(f"{where} {key}: {message}")
        return True

    for key in r:
        if key not in RULE_KEYS:
            bad(key, "모르는 키입니다")
    for key in RULE_REQUIRED:
        if key not in r:
            bad(key, "빠진 키입니다")
    name, relation, compare, action = (r.get(key) for key in RULE_REQUIRED)
    if "name" in r:
        if not text(name):
            bad("name", "비어 있지 않은 문자열이어야 합니다")
        elif name in names:
            bad("name", "같은 이름의 규칙이 앞에 있습니다")
        else:
            names.add(name)
    known_relation = one_of(relation, attrs.relations)
    if "relation" in r and not known_relation:
        bad("relation", f"이 도메인의 상품 속성 관계가 아닙니다 ({relation!r}). 쓸 수 있는 것: {', '.join(attrs.relations)}")
    if "compare_to" in r and not one_of(compare, COMPARE_TO):
        bad("compare_to", f"{', '.join(COMPARE_TO)} 중 하나여야 합니다 ({compare!r})")
    if "action" in r and not one_of(action, ACTIONS):
        bad("action", f"{', '.join(ACTIONS)} 중 하나여야 합니다 ({action!r})")
    if compare in COMPARE_TO and action in ACTIONS and (compare == "list") != (action == "limit"):
        bad("compare_to", "list(목록 안의 다른 상품)는 개수 제한(action limit)과만 함께 씁니다")

    link = r.get("link")
    link_from = link.get("from") if compare == "linked" and isinstance(link, dict) else None
    excepts = r.get("except", [])
    by_request = compare == "request" or link_from == "request" or (
        compare == "fixed" and isinstance(excepts, list) and "request" in excepts)
    boosting = action in ("boost", "penalize")
    needed = {"level": boosting, "max": action == "limit", "values": compare == "fixed" or link_from == "fixed",
              "link": compare == "linked", "input": by_request}
    optional = {"scale": boosting, "query_scale": boosting, "skip_items": boosting, "except": compare == "fixed",
                "fill": action == "limit", "except_ratio": action == "limit", "map": by_request}
    for key, need in needed.items():
        if need and key not in r:
            why = (f"link.from {link_from}" if key in ("values", "input") and link_from in ("fixed", "request")
                   else "except request" if key == "input" and compare == "fixed" else f"action {action}")
            bad(key, f"빠진 키입니다 (compare_to {compare}, {why}에 필요)")
        elif not need and key in r:
            bad(key, f"이 규칙(compare_to {compare}, action {action})에는 쓰지 않는 키입니다")
    reason = r.get("reason")
    if "reason" in r and action in ACTIONS and action not in PLACING:
        bad("reason", f"상품을 올리거나 남기는 규칙({', '.join(PLACING)})에만 씁니다 (action {action})")
    elif "reason" in r and not (text(reason) and len(reason) <= MAX_REASON):
        bad("reason", f"비어 있지 않은 {MAX_REASON}자 이하의 문자열이어야 합니다")
    for key, allowed in optional.items():
        if key in r and not allowed:
            bad(key, f"이 규칙(compare_to {compare}, action {action})에는 쓰지 않는 키입니다")
    if needed["level"] and "level" in r and not one_of(r["level"], DEFAULT_LEVELS):
        bad("level", f"{', '.join(DEFAULT_LEVELS)} 중 하나여야 합니다 ({r['level']!r})")
    if needed["max"] and "max" in r and not is_int(r["max"], 1):
        bad("max", f"1 이상의 정수여야 합니다 ({r['max']!r})")
    if "if_missing" in r and not one_of(r["if_missing"], IF_MISSING):
        bad("if_missing", f"{', '.join(IF_MISSING)} 중 하나여야 합니다 ({r['if_missing']!r})")
    if optional["scale"] and "scale" in r and not one_of(r["scale"], SCALES):
        bad("scale", f"{', '.join(SCALES)} 중 하나여야 합니다 ({r['scale']!r})")
    scale = r.get("query_scale")
    if optional["query_scale"] and "query_scale" in r and not (
            isinstance(scale, (int, float)) and not isinstance(scale, bool) and math.isfinite(scale) and scale > 0):
        bad("query_scale", f"0보다 큰 수여야 합니다 ({scale!r})")
    if optional["except"] and "except" in r and (
            not isinstance(excepts, list) or not excepts or not all(one_of(e, EXCEPT) for e in excepts)
            or len(set(excepts)) != len(excepts)):
        bad("except", f"{', '.join(EXCEPT)} 중에서 고른 목록이어야 합니다 ({excepts!r})")
    if optional["fill"] and "fill" in r and not is_int(r["fill"], 1):
        bad("fill", f"1 이상의 정수여야 합니다 ({r['fill']!r})")
    ratio = r.get("except_ratio")
    if optional["except_ratio"] and "except_ratio" in r and not (
            isinstance(ratio, (int, float)) and not isinstance(ratio, bool) and 0 < ratio < 1):
        bad("except_ratio", f"0보다 크고 1보다 작은 수여야 합니다 ({ratio!r})")
    if needed["input"] and "input" in r and not (isinstance(r["input"], str) and INPUT_NAME.fullmatch(r["input"])):
        bad("input", f"영어 소문자로 시작하고 영어 소문자, 숫자, _만 쓴 이름이어야 합니다 ({r['input']!r})")

    checked_link = check_link(link, attrs, bad) if needed["link"] and "link" in r else None
    via = checked_link.relation if checked_link else None

    def resolve(key: str, rel: str, v: str, through: str | None = None) -> int | None:
        """The one aux index `v` means in `rel` (and the link relation `through`), or None after a problem."""
        found = attrs.resolve(rel, v, through)
        if not found:
            bad(key, f"{v!r}는 {rel + (f', {through}' if through else '')}의 값(aux_id나 정확한 이름)에 없습니다")
        elif len(found) > 1:
            bad(key, f"이름이 {v!r}인 값이 여럿입니다: {', '.join(attrs.aux_ids[k] for k in found)}. aux_id로 적어 주세요")
        else:
            return found[0]
        return None

    resolved = []
    if needed["values"] and "values" in r:
        values = r["values"]
        if not isinstance(values, list) or not values or not all(text(v) for v in values):
            bad("values", "비어 있지 않은 문자열 목록이어야 합니다")
        elif known_relation and (link_from != "fixed" or checked_link is not None):
            resolved = [resolve("values", relation, v, via) for v in values]
    mapping = None
    if optional["map"] and "map" in r:
        m = r["map"]
        if (not isinstance(m, dict) or not m or not all(text(k) for k in m)
                or not all(isinstance(v, list) and all(text(x) for x in v) for v in m.values())):
            bad("map", '입력값 → 값 목록의 객체여야 합니다 (예: {"pregnant": ["tgt:prenatal"]}). 값 목록은 비어도 됩니다')
        elif known_relation and (link_from != "request" or checked_link is not None):
            through = via if link_from == "request" else None
            mapping = {k: tuple(sorted({resolve("map", relation, x, through) for x in v})) for k, v in m.items()}
    skip = None
    if optional["skip_items"] and "skip_items" in r:
        s = r["skip_items"]
        if (not isinstance(s, dict) or set(s) != {"relation", "values"} or not isinstance(s["values"], list)
                or not s["values"] or not all(text(v) for v in s["values"])):
            bad("skip_items", '{"relation": 상품 속성 관계, "values": [값, ...]} 꼴이어야 합니다')
        elif not one_of(s["relation"], attrs.relations):
            bad("skip_items", f"relation이 이 도메인의 상품 속성 관계가 아닙니다 ({s['relation']!r})")
        else:
            skip = (s["relation"], tuple(sorted({resolve("skip_items", s["relation"], v) for v in s["values"]})))
    if len(problems) > start:
        return None
    return Rule(name, relation, compare, action, tuple(sorted(set(resolved))), r.get("level"), r.get("max"),
                r.get("if_missing", "skip"), checked_link, r.get("scale"), tuple(excepts), r.get("fill"),
                None if ratio is None else float(ratio), r.get("input"), mapping,
                None if scale is None else float(scale), skip, r.get("reason"))


def check_levels(data, problems: list) -> dict:
    """The degrees: the defaults with the spec's levels over them (problems added for mistakes)."""
    levels = dict(DEFAULT_LEVELS)
    if not isinstance(data, dict):
        problems.append('levels: 객체여야 합니다 (예: {"weak": 0.1, "strong": 0.5, "very_strong": 1.2})')
        return levels
    start = len(problems)
    for key, m in data.items():
        if key not in DEFAULT_LEVELS:
            problems.append(f"levels.{key}: 모르는 정도입니다 ({', '.join(DEFAULT_LEVELS)} 중 하나)")
        elif isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m) or m <= 0:
            problems.append(f"levels.{key}: 0보다 큰 수여야 합니다 ({m!r})")
        else:
            levels[key] = float(m)
    values = list(levels.values())
    if len(problems) == start and not all(a < b for a, b in zip(values, values[1:])):
        problems.append(f"levels: {' < '.join(levels)}이어야 합니다 (기본값을 더해 {' / '.join(f'{m:g}' for m in values)})")
    return levels


def check_rows(data, attrs: Attributes, problems: list) -> Rows | None:
    """The rows layout (4.8), or None after adding its mistakes to `problems`."""
    if not isinstance(data, dict):
        problems.append('rows: 객체여야 합니다 (예: {"relation": "shop_category", "size": 6})')
        return None
    start = len(problems)
    problems += [f"rows.{key}: 모르는 키입니다 ({', '.join(ROWS_KEYS)} 중 하나)" for key in data if key not in ROWS_KEYS]
    problems += [f"rows.{key}: 빠진 키입니다" for key in ("relation", "size") if key not in data]
    relation, size, most = data.get("relation"), data.get("size"), data.get("max_rows")
    if "relation" in data and not one_of(relation, attrs.relations):
        problems.append(f"rows.relation: 이 도메인의 상품 속성 관계가 아닙니다 ({relation!r}). "
                        f"쓸 수 있는 것: {', '.join(attrs.relations)}")
    if "size" in data and not is_int(size, 1, MAX_LIST):
        problems.append(f"rows.size: 1 ~ {MAX_LIST}의 정수여야 합니다 ({size!r})")
    if "max_rows" in data and not is_int(most, 1):
        problems.append(f"rows.max_rows: 1 이상의 정수여야 합니다 ({most!r})")
    return None if len(problems) > start else Rows(relation, size, most)


def check_spec(data, attrs: Attributes) -> Spec:
    """A spec from its parsed JSON, checked against the bundle's attributes (6.4)."""
    if not isinstance(data, dict):
        raise SpecError(["명세는 JSON 객체여야 합니다"])
    problems = [f"{key}: 모르는 키입니다" for key in data if key not in TOP_KEYS]
    problems += [f"{key}: 빠진 키입니다" for key in TOP_REQUIRED if key not in data]
    version, source = data.get("version"), data.get("source", "")
    length, exclude, rules = data.get("list_length"), data.get("exclude_purchased", True), data.get("rules", [])
    if "version" in data and not text(version):
        problems.append("version: 비어 있지 않은 문자열이어야 합니다")
    if not isinstance(source, str):
        problems.append("source: 문자열이어야 합니다")
    if "list_length" in data and not is_int(length, 1, MAX_LIST):
        problems.append(f"list_length: 1 ~ {MAX_LIST}의 정수여야 합니다 ({length!r})")
    if not isinstance(exclude, bool):
        problems.append(f"exclude_purchased: true 또는 false여야 합니다 ({exclude!r})")
    levels = check_levels(data.get("levels", {}), problems)
    rows = check_rows(data["rows"], attrs, problems) if "rows" in data else None
    if not isinstance(rules, list):
        problems.append("rules: 배열이어야 합니다")
        rules = []
    names = set()
    checked = [check_rule(k, r, attrs, names, problems) for k, r in enumerate(rules, 1)]
    weights = data.get("reason_weights", {})
    if not isinstance(weights, dict):
        problems.append("reason_weights: 관계 이름 -> 0보다 큰 수의 객체여야 합니다")
        weights = {}
    for relation, w in weights.items():
        if not one_of(relation, attrs.relations):
            problems.append(f"reason_weights.{relation}: 이 도메인의 상품 속성 관계가 아닙니다")
        if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w > 0):
            problems.append(f"reason_weights.{relation}: 0보다 큰 수여야 합니다 ({w!r})")
    if problems:
        raise SpecError(problems)
    return Spec(version, source, length, exclude, tuple(checked), levels=levels, rows=rows,
                reason_weights={k: float(v) for k, v in weights.items()})


def load_spec(path, attrs: Attributes) -> Spec:
    """Read and check a spec file. Raises SpecError with every mistake."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise SpecError([f"명세 파일을 읽을 수 없습니다: {e}"]) from None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SpecError([f"올바른 JSON이 아닙니다: {e}"]) from None
    return dataclasses.replace(check_spec(data, attrs), sha256=hashlib.sha256(raw).hexdigest())
