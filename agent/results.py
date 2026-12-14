"""From a tool's result to the answer (agent·A2A design 3.4, 4.4, 4.5).

The answer's data is copied by code from the message's last successful recommend or score_items, never written by
Claude, so item IDs and names are the harness's. Claude reads a short form: ranks, names, IDs and each item's reason,
no scores (they only order the items) and no rule names.

The score reasons (stage B-5, 「SPiKE 추천 이유 설명 설계서」 6.2, 6.3): the harness's reason and reason_kind of each item
and the list's reason_summary are copied into the same data part (null when the domain has none). The site puts them
on its cards by code; Claude's text only talks about one or two of them (the prompt).

Claude's text is checked: every name it puts in 「」 must be in the result or quoted in its reasons (a liked item), or
be a result name's head (the name up to ", " or " (", as the reasons cut liked items' names: 「Barolo by X」 for
"Barolo by X, a red wine from …"), and it must not show a score-like number (two or more decimals). Otherwise, or when it is empty, the text becomes a
template: "추천 목록이에요: 1. 「X」, …". With no result (kind none), a text that names any item in 「」 becomes a fixed
one.
"""

import json
import re
from dataclasses import dataclass

HEAD = ("domain", "dataset", "model_version", "spec_version", "basis")
NAMED = re.compile(r"「([^」]*)」")
SCORE_LIKE = re.compile(r"\d\.\d{2,}")
TEMPLATE_SIZE = 3
HEAD_ENDS = (", ", " (")            # a name's head ends where one of these starts
NONE_TEXT = "상품 추천을 도와드릴 수 있어요. 어떤 상품을 찾으시는지 알려 주세요."
EMPTY_TEXT = "조건에 맞는 상품을 찾지 못했어요."


@dataclass(frozen=True)
class Result:
    data: dict                  # the answer's data (kind list / rows / scores)
    names: tuple                # the item names, in answer order
    quoted: tuple = ()          # the names in 「」 in its reasons and summary (liked items)


def listed(item: dict) -> dict:
    return {"rank": item["rank"], "item_id": item["item_id"], "name": item["name"], "applied": list(item["applied"]),
            **reason(item)}


def reason(item: dict) -> dict:
    return {"reason": item.get("reason"), "reason_kind": item.get("reason_kind")}


def quoted(summary, items) -> tuple:
    texts = [summary or ""] + [it["reason"] or "" for it in items]
    return tuple(dict.fromkeys(n for t in texts for n in NAMED.findall(t)))


def from_recommend(out: dict) -> Result:
    head = {k: out[k] for k in HEAD}
    if out.get("rows") is not None:
        rows = [{"value_id": r["value_id"], "value": r["value"], "items": [listed(it) for it in r["items"]]}
                for r in out["rows"]]
        every = [it for r in rows for it in r["items"]]
        return Result({"kind": "rows", **head, "rows": rows, "reason_summary": out.get("reason_summary"),
                       "warnings": list(out["warnings"])},
                      tuple(dict.fromkeys(it["name"] for it in every)),     # an item may be in two rows
                      quoted(out.get("reason_summary"), every))
    items = [listed(it) for it in out["items"]]
    return Result({"kind": "list", **head, "items": items, "reason_summary": out.get("reason_summary"),
                   "warnings": list(out["warnings"])},
                  tuple(it["name"] for it in items), quoted(out.get("reason_summary"), items))


def from_scores(out: dict, keep: int) -> Result:
    """The candidates in score order (ties keep the site's order), the first `keep`; those outside the bundle (no
    score) are left out, as the server's warning says. The summary is the server's (over the domain's list length
    of the best candidates)."""
    scored = sorted((it for it in out["items"] if it["score"] is not None), key=lambda it: -it["score"])
    items = [{"rank": k, "item_id": it["item_id"], "name": it["name"], "score01": it["score01"], **reason(it)}
             for k, it in enumerate(scored[:keep], 1)]
    head = {k: out[k] for k in HEAD if k != "spec_version"}           # no rules: no spec
    return Result({"kind": "scores", **head, "items": items, "reason_summary": out.get("reason_summary"),
                   "warnings": list(out["warnings"])},
                  tuple(it["name"] for it in items), quoted(out.get("reason_summary"), items))


def for_claude(result: Result) -> str:
    """The short form Claude reads."""
    d = result.data

    def brief(items):
        return [{"rank": it["rank"], "name": it["name"], "item_id": it["item_id"],
                 **({"reason": it["reason"]} if it.get("reason") else {})} for it in items]
    if d["kind"] == "rows":
        body = {"rows": [{"value": r["value"], "items": brief(r["items"])} for r in d["rows"]]}
    else:
        body = {"items": brief(d["items"])}
    summary = {"reason_summary": d["reason_summary"]} if d.get("reason_summary") else {}
    return json.dumps({"kind": d["kind"], "domain": d["domain"], "basis": d["basis"], **summary, **body},
                      ensure_ascii=False)


def template(result: Result) -> str:
    if not result.names:
        return EMPTY_TEXT
    return "추천 목록이에요: " + ", ".join(f"{k}. 「{n}」" for k, n in enumerate(result.names[:TEMPLATE_SIZE], 1))


def known(name: str, result: Result) -> bool:
    """A 「」 name the text may use: a result name or its head, or a name quoted in the reasons."""
    return name in result.names or name in result.quoted or (bool(name.strip()) and any(
        full.startswith(name + end) for full in result.names for end in HEAD_ENDS))


def check_text(text: str, result: Result | None) -> tuple[str, bool]:
    """The text to send, and whether Claude's was replaced."""
    text = text.strip()
    named = NAMED.findall(text)
    if result is None:
        return (NONE_TEXT, bool(text)) if not text or named else (text, False)
    if not text or SCORE_LIKE.search(text) or not all(known(n, result) for n in named):
        return template(result), bool(text)
    return text, False
