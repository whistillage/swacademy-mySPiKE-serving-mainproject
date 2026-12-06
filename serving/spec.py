"""Read a domain's post-processing spec and check it against the domain's bundle (design chapter 5).

    {"version": "1", "source": "...", "list_length": 10, "exclude_purchased": true,
     "levels": {"weak": 0.1, "strong": 0.5, "very_strong": 1.2},
     "rules": [{"name": "...", "relation": "in_category", "compare_to": "purchased", "action": "exclude"}, ...]}

levels (optional) sets the degrees of boost and penalize: x the domain's score spread. A level left out keeps its
default (rules.DEFAULT_LEVELS); they must stay weak < strong < very_strong.

load_spec() looks for every mistake before refusing: SpecError lists them all, each with its rule number and key.
"""

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from serving.rules import ACTIONS, COMPARE_TO, DEFAULT_LEVELS, IF_MISSING, SUPPORTED, Attributes

MAX_LIST = 100
TOP_KEYS = ("version", "source", "list_length", "exclude_purchased", "levels", "rules")
TOP_REQUIRED = ("version", "list_length", "rules")
RULE_KEYS = ("name", "relation", "compare_to", "values", "link", "action", "level", "max", "if_missing")
RULE_REQUIRED = ("name", "relation", "compare_to", "action")


class SpecError(Exception):
    def __init__(self, problems: list):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Rule:
    name: str
    relation: str
    compare_to: str
    action: str
    values: tuple = ()               # aux indexes (compare_to fixed)
    level: str | None = None         # boost, penalize
    max: int | None = None           # limit
    if_missing: str = "skip"


@dataclass(frozen=True)
class Spec:
    version: str
    source: str
    list_length: int
    exclude_purchased: bool
    rules: tuple
    sha256: str | None = None        # of the spec file
    levels: dict = field(default_factory=lambda: dict(DEFAULT_LEVELS))   # level -> x the score spread

    @property
    def label(self) -> str:
        """What a response names the spec by (design 5.4)."""
        return f"{self.version} (sha256 {self.sha256[:12]})" if self.sha256 else self.version

    def levels_text(self, spread: float | None = None) -> str:
        """The degrees in use, e.g. "정도 (기본값): weak 0.1배 / ..."; with the spread, what each adds to a score."""
        where = "기본값" if self.levels == DEFAULT_LEVELS else "명세의 levels"
        return f"정도 ({where}): " + " / ".join(f"{name} {m:g}배" + ("" if spread is None else f" +{m * spread:.3f}")
                                             for name, m in self.levels.items())


EMPTY = Spec("none", "규칙 없음: 모델 점수 순서, 산 상품은 뺌", 10, True, ())


def is_int(x, low: int, high: int | None = None) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= low and (high is None or x <= high)


def text(x) -> bool:
    return isinstance(x, str) and x.strip() != ""


def check_rule(k: int, r, attrs: Attributes, names: set, problems: list) -> Rule | None:
    """Rule k of the spec, or None after adding its mistakes to `problems`."""
    if not isinstance(r, dict):
        problems.append(f"규칙 {k}: JSON 객체여야 합니다")
        return None
    where = f"규칙 {k}" + (f" ({r['name']})" if text(r.get("name")) else "")
    start = len(problems)

    def bad(key: str, message: str):
        problems.append(f"{where} {key}: {message}")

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
    if "relation" in r and (not isinstance(relation, str) or relation not in attrs.relations):
        bad("relation", f"이 도메인의 상품 속성 관계가 아닙니다 ({relation!r}). 쓸 수 있는 것: {', '.join(attrs.relations)}")
    if "compare_to" in r:
        if not isinstance(compare, str) or compare not in COMPARE_TO:
            bad("compare_to", f"{', '.join(COMPARE_TO)} 중 하나여야 합니다 ({compare!r})")
        elif compare not in SUPPORTED:
            bad("compare_to", f"{compare}는 아직 지원하지 않습니다 (Step 8-7, 요구사항 응답 후)")
    if "action" in r and (not isinstance(action, str) or action not in ACTIONS):
        bad("action", f"{', '.join(ACTIONS)} 중 하나여야 합니다 ({action!r})")
    if compare in COMPARE_TO and action in ACTIONS and (compare == "list") != (action == "limit"):
        bad("compare_to", "list(목록 안의 다른 상품)는 개수 제한(action limit)과만 함께 씁니다")

    needed = {"level": action in ("boost", "penalize"), "max": action == "limit",
              "values": compare == "fixed", "link": compare == "linked"}
    for key, need in needed.items():
        if need and key not in r:
            bad(key, f"빠진 키입니다 (compare_to {compare}, action {action}에 필요)")
        elif not need and key in r:
            bad(key, f"이 규칙(compare_to {compare}, action {action})에는 쓰지 않는 키입니다")
    if needed["level"] and "level" in r and (not isinstance(r["level"], str) or r["level"] not in DEFAULT_LEVELS):
        bad("level", f"{', '.join(DEFAULT_LEVELS)} 중 하나여야 합니다 ({r['level']!r})")
    if needed["max"] and "max" in r and not is_int(r["max"], 1):
        bad("max", f"1 이상의 정수여야 합니다 ({r['max']!r})")
    if "if_missing" in r and (not isinstance(r["if_missing"], str) or r["if_missing"] not in IF_MISSING):
        bad("if_missing", f"{', '.join(IF_MISSING)} 중 하나여야 합니다 ({r['if_missing']!r})")

    resolved = []
    if needed["values"] and "values" in r:
        values = r["values"]
        if not isinstance(values, list) or not values or not all(text(v) for v in values):
            bad("values", "비어 있지 않은 문자열 목록이어야 합니다")
        elif isinstance(relation, str) and relation in attrs.relations:
            for v in values:
                found = attrs.resolve(relation, v)
                if not found:
                    bad("values", f"{v!r}는 {relation}의 값(aux_id나 정확한 이름)에 없습니다")
                elif len(found) > 1:
                    bad("values", f"이름이 {v!r}인 값이 여럿입니다: {', '.join(attrs.aux_ids[k] for k in found)}. "
                                  f"aux_id로 적어 주세요")
                else:
                    resolved.append(found[0])
    if len(problems) > start:
        return None
    return Rule(name, relation, compare, action, tuple(sorted(set(resolved))), r.get("level"), r.get("max"),
                r.get("if_missing", "skip"))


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
    weak, strong, very = levels.values()
    if len(problems) == start and not weak < strong < very:
        problems.append(f"levels: weak < strong < very_strong이어야 합니다 (기본값을 더해 {weak} / {strong} / {very})")
    return levels


def check_spec(data, attrs: Attributes) -> Spec:
    """A spec from its parsed JSON, checked against the bundle's attributes (design 5.3)."""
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
    if not isinstance(rules, list):
        problems.append("rules: 배열이어야 합니다")
        rules = []
    names = set()
    checked = [check_rule(k, r, attrs, names, problems) for k, r in enumerate(rules, 1)]
    if problems:
        raise SpecError(problems)
    return Spec(version, source, length, exclude, tuple(checked), levels=levels)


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
