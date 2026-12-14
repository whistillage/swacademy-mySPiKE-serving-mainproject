"""The tools Claude gets (agent·A2A design 4.2, 4.3): recommend and score_items as the MCP server describes them,
changed where the agent fills in values, and the agent's own ask.

Long context data never goes through Claude: user_items, user_item_weights, candidates and query_vector are written
as placeholders ("@candidates") and the code puts the site's values in (fill). With "@query_vector" the code adds
vector_model; with "@user_items" the weights, when the site sent them. The site's inputs (e.g. its member's
allergies) are always sent: Claude's inputs are added to them (Claude's value wins for the same name). n comes from
the site when Claude gives none. A placeholder for data the site did not send, or a domain the key may not use,
comes back to Claude as a tool error, and the server is not called.

score_items gets an agent-only n: how many of the best candidates the answer keeps (the site's n, else the domain's
list length).

Both always ask for the score reasons (explain "card", stage B-5): the code fills it in, Claude does not see it.
"""

import copy

from agent.request import MAX_N

PLACEHOLDERS = ("user_items", "user_item_weights", "candidates", "query_vector")
FILLED = ("vector_model",)                  # the code adds it, Claude does not write it
HIDDEN = ("purpose", "explain")             # MCP inputs Claude does not write: purpose is for the sites' pages
                                            # (9-8); explain the agent's code fills in (stage B-5)
NEEDS = ("user_items", "candidates", "domain", "clarify")
EXPLAIN = "card"                            # the score reasons the answer carries (reasons design 6.2)

NOTES = {
    "recommend": "\n\n(에이전트 안내) 도메인 정보는 시스템 프롬프트에 있다. user_items, user_item_weights, query_vector는 "
                 "자리표(\"@user_items\" 등)로만 쓴다. 참고 데이터의 inputs와 n은 에이전트가 넣는다.",
    "score_items": "\n\n(에이전트 안내) candidates는 \"@candidates\"로만 쓴다 (사이트가 거른 후보). 답에는 점수 순서로 "
                   "앞에서 n개를 담는다. 점수 숫자는 손님에게 말하지 않는다.",
}

ASK = {
    "name": "ask",
    "description": "추천하기 전에 사이트나 손님에게 되묻는다. 부르면 이번 답은 이 질문이 되고, 사이트의 다음 메시지가 이 도구의 "
                   "결과 다음에 온다. 쓰는 때: 기준이 없다 (needs user_items), 말 속의 상품이 참고 데이터에 없다 (needs "
                   "user_items + mentions), 사이트 데이터로 거를 조건이 있는데 후보가 없다 (needs candidates + conditions), "
                   "도메인이 애매하다 (needs domain), 무엇을 원하는지 모르겠다 (needs clarify).",
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "손님이나 사이트에 보일 질문. 한국어 한 문장"},
            "needs": {"type": "array", "items": {"type": "string", "enum": list(NEEDS)}, "minItems": 1,
                      "description": "더 필요한 것"},
            "conditions": {"type": "string", "description": "사이트가 후보를 거를 조건 (needs에 candidates가 있을 때). "
                                                            "예: 3만원 이하, 레드 와인"},
            "mentions": {"type": "array", "items": {"type": "string"},
                         "description": "손님이 말한 상품 이름 (사이트가 검색해 ID로 바꾼다)"},
        },
        "required": ["question", "needs"],
    },
}


class ToolInputError(Exception):
    """A tool call the agent does not send to the server; the text goes back to Claude."""


def claude_tool(name: str, mcp_tool: dict, domains: tuple) -> dict:
    """recommend or score_items for Claude: the MCP description and input schema, the domain limited to the key's,
    the long fields as placeholders, vector_model left to the code."""
    schema = copy.deepcopy(mcp_tool["input_schema"])
    props = schema["properties"]
    props["domain"] = {"type": "string", "enum": list(domains), "description": "도메인 이름"}
    for f in PLACEHOLDERS:
        if f in props:
            props[f] = {"type": "string", "enum": [f"@{f}"],
                        "description": f"참고 데이터의 {f}. 자리표 \"@{f}\"만 쓴다 (실제 값은 에이전트가 넣는다)"}
    for f in FILLED + HIDDEN:
        props.pop(f, None)
    if name == "score_items":
        props["n"] = {"type": "integer", "minimum": 1, "maximum": MAX_N,
                      "description": "답에 담을 상위 후보 수. 빼면 참고 데이터의 n, 그것도 없으면 그 도메인의 기본 개수"}
    return {"name": name, "description": mcp_tool["description"] + NOTES[name], "input_schema": schema}


def claude_tools(catalog_tools: dict, domains: tuple) -> list:
    return [claude_tool(name, catalog_tools[name], domains) for name in ("recommend", "score_items")] + [ASK]


def fill(name: str, given: dict, data: dict, domains: tuple) -> tuple[dict, int | None]:
    """The server's arguments for Claude's call, and (score_items) how many candidates the answer keeps (None: the
    domain's default). Raises ToolInputError."""
    args = {k: v for k, v in given.items() if k not in FILLED + HIDDEN}
    args["explain"] = EXPLAIN
    keep = args.pop("n", None) if name == "score_items" else None
    if "domain" not in args and len(domains) == 1:
        args["domain"] = domains[0]
    if args.get("domain") not in domains:
        raise ToolInputError(f"쓸 수 없는 도메인입니다: {args.get('domain')!r}. 쓸 수 있는 도메인: {', '.join(domains)}")
    for f in PLACEHOLDERS:
        if f not in args:
            continue
        if args[f] != f"@{f}":
            raise ToolInputError(f'{f}에는 자리표 "@{f}"만 쓸 수 있습니다 (실제 값은 에이전트가 넣습니다)')
        if f not in data:
            raise ToolInputError(f"참고 데이터에 {f}가 없습니다. 필요하면 ask로 사이트에 달라고 하세요")
        args[f] = data[f]
    if "query_vector" in args and "vector_model" in data:
        args["vector_model"] = data["vector_model"]
    if "user_items" in args and "user_item_weights" not in args and "user_item_weights" in data:
        args["user_item_weights"] = data["user_item_weights"]
    if name == "recommend":
        if "inputs" in data:
            mine = args.get("inputs") or {}
            args["inputs"] = {**data["inputs"], **mine} if isinstance(mine, dict) else mine
        if "n" not in args and "n" in data:
            args["n"] = data["n"]
    elif keep is None:
        keep = data.get("n")
    return args, keep


def ask_problem(given: dict, asked: int, limit: int, already: bool) -> str | None:
    """Why an ask cannot end the message (the text goes back to Claude), or None."""
    if already:
        return "되묻기는 한 번에 하나만 할 수 있습니다"
    if asked >= limit:
        return (f"이 작업에서는 이미 {asked}번 되물었습니다 ({limit}번까지). 가진 것으로 추천하거나, 기준이 하나도 "
                f"없으면 추천하지 않는 이유를 짧게 말하세요")
    question, needs = given.get("question"), given.get("needs")
    if not isinstance(question, str) or not question.strip():
        return "question에 질문을 적어 주세요"
    if not isinstance(needs, list) or not needs or not all(n in NEEDS for n in needs):
        return f"needs는 {', '.join(NEEDS)} 중 하나 이상의 목록이어야 합니다"
    return None


def asked_for(given: dict) -> dict:
    """The data of an input-required answer (design 3.4)."""
    conditions, mentions = given.get("conditions"), given.get("mentions")
    return {"needs": list(given["needs"]),
            "conditions": conditions.strip() if isinstance(conditions, str) else "",
            "mentions": [m for m in mentions if isinstance(m, str) and m.strip()] if isinstance(mentions, list) else []}
