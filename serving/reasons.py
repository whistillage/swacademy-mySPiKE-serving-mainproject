"""Score reasons: picking them and putting them into words (stage B-3, 「SPiKE 추천 이유 설명 설계서」 4.3, 4.4, 5.1, 5.3).

For each recommended item the score is split exactly (explain.py) and one reason is picked, in this order; a kind
whose share of the score is below its threshold gives way to the next (user decision 12-14, the strict set):

    pair       the item has an attribute that liked / given items have too: the summed part of the score that comes
               through it (every liked item with it) >= PAIR_SHARE. Among those, the largest share x the relation's
               weight (commonness: 1 / log(2 + items with the value), x the spec's reason_weights) wins; the liked
               item named is the one whose path through it is largest
               "좋게 평가하신 「A」처럼 토스카나 산지의 와인이에요. <the item's sentence about it>"
    one        the liked / given item with the largest part >= ONE_SHARE   "… 「A」에 가까운 와인이에요"
    two        the two largest together >= TWO_SHARE                       "… 「A」, 「B」에 가까운 와인이에요"
    context    none of them, or a basis that is not split (a photo vector, an item outside the bundle, the extra
               items)                                                     "취향에 가까운 와인이에요"

Only what a customer can read is said: an attribute needs a Korean name (phrases/aux_names_ko.csv, the template's
value_overrides) and must not be in skip_values. The sentence quoted for a pair is the recommended item's own
sentence that mentions the attribute and passed the phrase checks (phrases/item_phrases.jsonl), the listing's first
(5.3); none, no sentence. An item a spec rule with a reason placed (boost, keep, front) gets that sentence first.

The list summary (4.4): the shared-attribute parts summed per relation over the list, x the spec's reason_weights;
when the largest averages PAIR_SHARE or more, "이번 추천은 주로 <relation>(와/과 <second>) 취향을 따라 골랐어요" (the second
when it is at least half the first); else, when one / two reasons named liked items, the two named most often
"<verb> 「A」, 「B」 중심으로 골랐어요"; else none.

The domain's template (reasons/<domain>.json) holds the sentence end (kind), the verb before liked items per basis,
the wording per relation ({value} = the Korean value), skip_values, value_overrides, summary_overrides and
name_cut (texts an item name is cut before, e.g. wine's ", a red wine from …"). A rule's reason may hold {verb}, the
basis's verb ("구매하신", "담아 두신", …).
phrases/ (serving tools/make_phrases.py) sits next to the bundle; load_phrases() checks it is the bundle's.
"""

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from serving.explain import Explainer, ExplainError, file_hash, load_parts

PAIR_SHARE, ONE_SHARE, TWO_SHARE = 0.05, 0.10, 0.15
DETAIL_TOP = 5                        # detail: liked items, paths and attributes shown
NAME_CHARS = 30                       # a liked item's name in a card, at most (longer: cut, "…")
SOURCE_ORDER = ("listing", "both", "reviews", "inferred")
TEMPLATE_KEYS = ("note", "kind", "verbs", "relations", "skip_values", "value_overrides", "summary_overrides",
                 "name_cut")
BASES = ("user_id", "user_items", "viewing_item")
PARENS = re.compile(r"\s*\([^)]*\)\s*$")


class ReasonsError(Exception):
    """The template or the phrases folder cannot be used with this bundle."""


def josa(word: str, with_final: str, without: str) -> str:
    """The particle for a Hangul word: with_final after a final consonant (과, 이), else without (와, 가)."""
    last = word[-1:] if word else ""
    if "가" <= last <= "힣":
        return with_final if (ord(last) - 0xAC00) % 28 else without
    return without


@dataclass
class Phrases:
    aux_ko: dict                  # aux_id -> Korean name (checked ones; proper names in their spelling)
    relation_ko: dict             # relation -> (name_ko, summary_ko)
    sentences: dict               # item row -> [(ko, aux ids, source, en)] of its sentences with a phrase


def load_phrases(bundle) -> Phrases | None:
    """The bundle's phrases/ folder, checked against the bundle, or None when there is none (ReasonsError)."""
    folder = Path(bundle.folder).parent / "phrases"
    if not (folder / "manifest.json").is_file():
        return None
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if m.get("modelVersion") != bundle.model_version or m.get("sample") is not None:
        raise ReasonsError(f"phrases/가 이 번들({bundle.model_version})의 전체 구절이 아닙니다")
    if m.get("bundle", {}).get("manifestSha256") != file_hash(Path(bundle.folder) / "manifest.json")[len("sha256:"):]:
        raise ReasonsError("phrases/가 확인한 번들 manifest.json의 해시가 지금 번들과 다릅니다")
    for name, h in m.get("sha256", {}).items():
        if file_hash(folder / name)[len("sha256:"):] != h:
            raise ReasonsError(f"phrases/{name}이 manifest의 해시와 다릅니다")
    with open(folder / "aux_names_ko.csv", encoding="utf-8", newline="") as f:
        aux_ko = {r["aux_id"]: r["name_ko"] for r in csv.DictReader(f) if r["check"] == "ok" and r["name_ko"]}
    with open(folder / "relations_ko.csv", encoding="utf-8", newline="") as f:
        relation_ko = {r["relation"]: (r["name_ko"], r["summary_ko"]) for r in csv.DictReader(f) if r["check"] == "ok"}
    sentences = {}
    with open(folder / "item_phrases.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            row = o["item"]
            if not 0 <= row < len(bundle.item_ids) or bundle.item_ids[row] != o["item_id"]:
                raise ReasonsError(f"phrases/item_phrases.jsonl의 상품 {o['item_id']}이 번들의 {row}행이 아닙니다")
            kept = [(s["ko"], frozenset(s["aux"]), s["source"], s["en"]) for s in o["sentences"] if s["ko"]]
            if kept:
                sentences[row] = kept
    return Phrases(aux_ko, relation_ko, sentences)


def load_template(path, bundle) -> dict:
    """A domain's reasons/<domain>.json, checked against the bundle's relations and aux values (ReasonsError)."""
    try:
        t = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ReasonsError(f"이유 틀 파일을 읽을 수 없습니다: {e}") from None
    problems = [f"{k}: 모르는 키입니다" for k in t if k not in TEMPLATE_KEYS]
    if not isinstance(t.get("kind"), str) or not t["kind"]:
        problems.append("kind: 문장 끝(예: 와인이에요)이 필요합니다")
    verbs = t.get("verbs", {})
    problems += [f"verbs.{b}: 빠졌습니다" for b in BASES if not isinstance(verbs.get(b), str)]
    for relation, pattern in t.get("relations", {}).items():
        if relation not in bundle.relations:
            problems.append(f"relations.{relation}: 번들에 없는 관계입니다")
        if not isinstance(pattern, str) or "{value}" not in pattern:
            problems.append(f"relations.{relation}: {{value}}가 든 문자열이어야 합니다")
    for key in ("skip_values", "value_overrides"):
        problems += [f"{key}.{a}: 번들에 없는 속성 값입니다" for a in t.get(key, []) if a not in bundle.auxs]
    problems += [f"summary_overrides.{r}: 번들에 없는 관계입니다" for r in t.get("summary_overrides", {})
                 if r not in bundle.relations]
    if problems:
        raise ReasonsError(problems[0] if len(problems) == 1 else "이유 틀 파일: " + "; ".join(problems))
    return t


class Reasons:
    def __init__(self, bundle, parts, phrases: Phrases, template: dict, spec):
        self.bundle, self.phrases, self.template, self.spec = bundle, phrases, template, spec
        self.explainer = Explainer(bundle, parts)
        self.n_items = len(bundle.item_ids)
        self.aux_ids = list(bundle.auxs)
        self.relations = list(bundle.relations)
        self.item_aux, count = {}, {}
        for h, t, _ in parts.edges.tolist():
            if h < self.n_items <= t:
                self.item_aux.setdefault(h, set()).add(t)
        for values in self.item_aux.values():
            for t in values:
                count[t] = count.get(t, 0) + 1
        self.common = {t: 1 / math.log(2 + c) for t, c in count.items()}

    @classmethod
    def open(cls, bundle, template_file, spec) -> "Reasons | None":
        """The domain's reasons, or None when the bundle has no explain/ or phrases/ folder (ReasonsError,
        ExplainError)."""
        template = load_template(template_file, bundle)
        parts, phrases = load_parts(bundle), load_phrases(bundle)
        if parts is None or phrases is None:
            return None
        return cls(bundle, parts, phrases, template, spec)

    # ------------------------------------------------------------ names

    def relation_of(self, r: int) -> str:
        """The relation of edge type r (both directions)."""
        return self.relations[(r - 1) % len(self.relations)]

    def value_ko(self, t: int) -> str | None:
        """The Korean name of aux node t for a card, or None when a customer could not read it."""
        aux = self.aux_ids[t - self.n_items]
        if aux in self.template.get("skip_values", []):
            return None
        name = self.template.get("value_overrides", {}).get(aux) or self.phrases.aux_ko.get(aux)
        return (PARENS.sub("", name).strip() or None) if name else None

    def item_name(self, row: int) -> str:
        name = self.bundle.item_names[row] or self.bundle.item_ids[row]
        for cut in self.template.get("name_cut", []):
            if cut in name[1:]:
                name = name[:name.index(cut, 1)]
        return name if len(name) <= NAME_CHARS else name[:NAME_CHARS - 1].rstrip() + "…"

    def summary_word(self, relation: str) -> str | None:
        over = self.template.get("summary_overrides", {}).get(relation)
        return over or (self.phrases.relation_ko.get(relation) or (None, None))[1]

    def weight(self, t: int, relation: str) -> float:
        return self.common.get(t, 1.0) * self.spec.reason_weights.get(relation, 1.0)

    # ------------------------------------------------------------ picking

    def split(self, basis, b: int):
        """The split of item b's score for the basis, or None for a basis that is not split (module docstring)."""
        if b >= self.n_items or basis.stand_in or basis.cosine or self.outside(basis):
            return None
        if basis.kind == "user_id" and basis.user_row is not None:
            return self.explainer.split_user(basis.user_row, b)
        if basis.kind == "user_items" and basis.given.size:
            return self.explainer.split_items(basis.given, basis.given_weights, b)
        if basis.kind == "viewing_item" and basis.viewing is not None:
            return self.explainer.split_items([basis.viewing], None, b)
        return None

    def outside(self, basis) -> bool:
        """Whether the basis has an extra item (score_items scores them too): its vector cannot be split."""
        return bool((basis.given.size and basis.given.max() >= self.n_items)
                    or (basis.viewing is not None and basis.viewing >= self.n_items))

    def shared(self, split) -> dict:
        """Aux node t the item shares with liked items -> (summed part, edge type, the liked item with the largest
        path through it). Only values a card can name."""
        found = {}
        mine = self.item_aux.get(split.item, set())
        for (j, t, r), v in split.paths.items():
            if t in mine:
                total, rel, best, best_v = found.get(t, (0.0, r, j, -math.inf))
                found[t] = (total + v, rel, *((j, v) if v > best_v else (best, best_v)))
        return {t: (total, r, j) for t, (total, r, j, _) in found.items() if self.value_ko(t) is not None}

    def pick(self, split) -> dict:
        """{"kind": pair | one | two | context, ...} for one split (module docstring)."""
        if split is None or split.score <= 0:
            return {"kind": "context"}
        score = split.score
        pairs = [(total / score, t, r, j) for t, (total, r, j) in self.shared(split).items()
                 if total / score >= PAIR_SHARE and self.relation_of(r) in self.template["relations"]]
        if pairs:
            share, t, r, j = max(pairs, key=lambda p: (p[0] * self.weight(p[1], self.relation_of(p[2])), -p[1]))
            return {"kind": "pair", "share": share, "aux": t, "relation": self.relation_of(r), "liked": [j]}
        liked = sorted(((v, j) for j, v in split.liked().items() if v > 0), key=lambda x: (-x[0], x[1]))
        if liked and liked[0][0] / score >= ONE_SHARE:
            return {"kind": "one", "share": liked[0][0] / score, "liked": [liked[0][1]]}
        if len(liked) >= 2 and (liked[0][0] + liked[1][0]) / score >= TWO_SHARE:
            return {"kind": "two", "share": (liked[0][0] + liked[1][0]) / score, "liked": [liked[0][1], liked[1][1]]}
        return {"kind": "context"}

    def quote(self, item: int, t: int) -> tuple | None:
        """(Korean phrase, English sentence, source) of the item's own sentence about aux node t: a listing one first
        (5.3); None when it has none."""
        aux = self.aux_ids[t - self.n_items]
        found = [(SOURCE_ORDER.index(src), k, (ko, en, src))
                 for k, (ko, auxs, src, en) in enumerate(self.phrases.sentences.get(item, [])) if aux in auxs]
        return min(found)[2] if found else None

    # ------------------------------------------------------------ words

    def words(self, picked: dict, basis, item: int) -> str:
        kind = self.template["kind"]
        verb = self.template["verbs"].get(basis.kind, "")
        if picked["kind"] == "pair":
            value = self.template["relations"][picked["relation"]].format(value=self.value_ko(picked["aux"]))
            text = f"{verb} 「{self.item_name(picked['liked'][0])}」처럼 {value}{kind}"
            quoted = self.quote(item, picked["aux"])
            return f"{text}. {quoted[0]}" if quoted else text
        if picked["kind"] == "one":
            return f"{verb} 「{self.item_name(picked['liked'][0])}」에 가까운 {kind}"
        if picked["kind"] == "two":
            a, b = (self.item_name(j) for j in picked["liked"])
            return f"{verb} 「{a}」, 「{b}」에 가까운 {kind}"
        if basis.kind == "query_vector":
            return f"올려 주신 사진에 가까운 {kind}"
        return ("고르신 조건 안에서 " if basis.inputs else "") + f"취향에 가까운 {kind}"

    def rule_sentence(self, applied: list) -> tuple:
        """(rule name, its reason) of the first spec rule with a reason that placed the item, or (None, None)."""
        for rule in self.spec.rules:
            if rule.reason and rule.name in applied:
                return rule.name, rule.reason
        return None, None

    def cards(self, basis, items: list, detail: bool = False, summary_n: int | None = None) -> tuple:
        """The reason fields for a list (dicts with item_id and applied) and the list's summary:
        ([{"reason", "reason_kind", "reason_rule"} (+ "detail")], summary or None). The summary is over the first
        summary_n items (None: all)."""
        out, picks = [], []
        for it in items:
            row = self.bundle.item_rows.get(it["item_id"], self.n_items)
            split = self.split(basis, row)
            picked = self.pick(split)
            picks.append((split, picked))
            text = self.words(picked, basis, row)
            rule, said = self.rule_sentence(it.get("applied", []))
            if said:
                said = said.replace("{verb}", self.template["verbs"].get(basis.kind, "")).strip()
            card = {"reason": f"{said} {text}" if said else text, "reason_kind": picked["kind"], "reason_rule": rule}
            if detail:
                card["detail"] = self.detail(basis, row, split, picked)
            out.append(card)
        return out, self.summary(basis, picks if summary_n is None else picks[:summary_n])

    # ------------------------------------------------------------ the numeric detail (design 8)

    def node_name(self, t: int) -> tuple:
        """(ID, name) of KG node t: an item's, or an attribute's (its Korean name when a card could say it)."""
        if t < self.n_items:
            return self.bundle.item_ids[t], self.bundle.item_names[t]
        aux = self.aux_ids[t - self.n_items]
        return aux, self.value_ko(t) or self.bundle.auxs[aux][0]

    def detail(self, basis, row: int, split, picked: dict) -> dict:
        """The numbers behind a card: the score's groups (design 2.3) as shares, the liked items and the paths with
        the largest parts, the shared attributes a pair is picked from (share, weight; the weighted order is the
        pick's), the quoted sentence. A basis or item that is not split: the reason why, only."""
        if split is None:
            why = ("사진 벡터 기준이라" if basis.kind == "query_vector" else
                   "사진 글로 만든 상품이라" if row >= self.n_items else
                   "묶음에 없는 상품이 기준이라" if basis.stand_in or self.outside(basis) else "이 기준은")
            return {"split": False, "note": f"{why} 점수를 나눌 수 없습니다"}
        score = split.score
        if basis.kind == "user_id":
            groups = self.explainer.groups(row, user=basis.user_row)
        elif basis.kind == "user_items":
            groups = self.explainer.groups(row, rows=basis.given, weights=basis.given_weights)
        else:
            groups = self.explainer.groups(row, rows=[basis.viewing])
        share = (lambda v: round(v / score, 6)) if score else (lambda v: 0.0)
        liked = sorted(split.liked().items(), key=lambda x: (-x[1], x[0]))[:DETAIL_TOP]
        paths = sorted(split.paths.items(), key=lambda x: (-x[1], x[0]))[:DETAIL_TOP]
        weighted = sorted(((total / score if score else 0.0, t, self.relation_of(r))
                           for t, (total, r, _) in self.shared(split).items()),
                          key=lambda x: (-x[0] * self.weight(x[1], x[2]), x[1]))[:DETAIL_TOP]
        quoted = self.quote(row, picked["aux"]) if picked["kind"] == "pair" else None
        return {
            "split": True, "score": round(score, 6),
            "shares": {k: share(v) for k, v in groups.items()},
            "liked": [{"item_id": self.bundle.item_ids[j], "name": self.bundle.item_names[j], "share": share(v)}
                      for j, v in liked],
            "paths": [{"liked_id": self.bundle.item_ids[j], "via_id": self.node_name(t)[0],
                       "via": self.node_name(t)[1], "relation": self.relation_of(r), "share": share(v)}
                      for (j, t, r), v in paths],
            "attributes": [{"value_id": self.node_name(t)[0], "value": self.node_name(t)[1], "relation": rel,
                            "share": round(s, 6), "weight": round(self.weight(t, rel), 6)} for s, t, rel in weighted],
            "quote": None if quoted is None else {"ko": quoted[0], "en": quoted[1], "source": quoted[2]}}

    def summary(self, basis, picks: list) -> str | None:
        by_relation = {}
        for split, _ in picks:
            if split is None or split.score <= 0:
                continue
            for t, (total, r, _) in self.shared(split).items():
                relation = self.relation_of(r)
                if relation in self.template["relations"] and total > 0:
                    by_relation[relation] = by_relation.get(relation, 0.0) + total / split.score
        weighted = sorted(((v * self.spec.reason_weights.get(k, 1.0), k) for k, v in by_relation.items()
                           if self.summary_word(k)), reverse=True)
        if weighted and weighted[0][0] / max(len(picks), 1) >= PAIR_SHARE:
            first = self.summary_word(weighted[0][1])
            if len(weighted) > 1 and weighted[1][0] >= weighted[0][0] / 2:
                second = self.summary_word(weighted[1][1])
                return f"이번 추천은 주로 {first}{josa(first, '과', '와')} {second} 취향을 따라 골랐어요"
            return f"이번 추천은 주로 {first} 취향을 따라 골랐어요"
        named = {}
        for _, picked in picks:
            if picked["kind"] in ("one", "two"):
                for j in picked["liked"]:
                    named[j] = named.get(j, 0) + 1
        if named:
            top = sorted(named, key=lambda j: (-named[j], j))[:2]
            names = ", ".join(f"「{self.item_name(j)}」" for j in top)
            return f"{self.template['verbs'].get(basis.kind, '')} {names} 중심으로 골랐어요".strip()
        return None
