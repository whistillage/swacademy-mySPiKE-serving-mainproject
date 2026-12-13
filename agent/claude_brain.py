"""The Claude brain (agent·A2A design chapter 4, 9-3): each message is a Claude tool loop over our MCP tools.

    turn      the tool results the last turn still owes (an ask's), then the message: the customer's words and the
              conversation's context data (agent/prompt.py)
    loop      Claude answers. recommend and score_items go to our MCP server with the site's key, the placeholders
              filled (agent/tools.py); ask ends the message as input required; at most 4 tool calls; an answer
              without a tool call ends the message
    answer    completed: Claude's text, checked, and the data of the message's last successful tool result
              (agent/results.py); kind none without one

The exchange is kept per conversation and only added to; a message that fails, or that Claude refuses (its safety
check), adds nothing to it. Messages of one conversation are answered one at a time.

Settings: the model (default Claude Haiku 5.5, decision 4), effort (default: the model's own, medium), the limits.
Failures: no Anthropic credentials, the API unreachable, the key refused, rate limits and the API's server errors are
llm_unavailable; a request the API calls bad is ours (internal, its trace logged); our MCP server is mcp_unavailable.
The Claude use of a failed message is logged by itself (its tokens are spent all the same).
"""

import logging
import os
import time
from dataclasses import dataclass

import anthropic

from agent.brain import COMPLETED, INPUT_REQUIRED, Answer, BrainError
from agent.conversation import MAX_TURNS, Conversation
from agent.mcp_link import McpLink, Session
from agent.prompt import system_prompt, turn_text
from agent.request import Request
from agent.results import NAMED, Result, check_text, for_claude, from_recommend, from_scores
from agent.tools import ToolInputError, ask_problem, asked_for, claude_tools, fill
from serving.keys import SiteKey, key_prefix

log = logging.getLogger("a2a_server")

MODEL = "claude-haiku-5-5"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_TOKENS = 8192
MAX_TOOL_CALLS = 4
MAX_ASKS = 2
CLAUDE_TIMEOUT = 20.0
ASK_RESULT = "사이트의 다음 메시지가 아래에 있다."
ASK_AFTER_RESULT = ("이 메시지에서 이미 추천 결과를 받았습니다. 되묻지 말고 답 글로 끝내세요. 더 좁히고 싶은 조건이 있으면 "
                    "답 글에서 물어보세요")
REFUSAL_TEXT = "그 요청에는 답할 수 없어요. 상품 추천이라면 도와드릴게요."
# 이 메시지에서 도구로 받은 결과 없이 「상품 이름」을 쓴 답 (예: 같은 요청을 다시 받고 앞 답의 목록을 옮겨 씀): 한 번만 돌려보낸다
NO_RESULT_NUDGE = ("이 메시지에서는 아직 추천 도구의 결과를 받지 않았습니다. 「」 상품 이름은 이 메시지에서 받은 결과에만 쓸 수 "
                   "있습니다. 앞에서 같은 요청에 답했더라도 추천 도구를 다시 불러 그 결과로 답하세요. 추천이 필요 없는 답이면 "
                   "상품 이름 없이 답하세요.")
SEARCH = ("recommend", "score_items")


def make_client() -> anthropic.AsyncAnthropic:
    """The Claude API client: credentials from the environment (ANTHROPIC_API_KEY). A key not scoped to one workspace
    needs the workspace on every request: ANTHROPIC_WORKSPACE_ID, sent as the anthropic-workspace-id header (the SDK
    does not send it for an API key by itself)."""
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
    return anthropic.AsyncAnthropic(timeout=CLAUDE_TIMEOUT, max_retries=1,
                                    default_headers={"anthropic-workspace-id": workspace} if workspace else None)


def has_credentials(client) -> bool:
    return any(getattr(client, k, None) for k in ("api_key", "auth_token", "credentials"))


@dataclass(frozen=True)
class Setup:
    """A conversation's fixed part: the system prompt (cached) and the tools, from the key's catalog."""
    system: list
    tools: list
    domains: tuple                  # the key's loaded domains
    list_lengths: dict              # domain -> its default list length


class Stats:
    """What a message cost, for its log line (design 4.8): never the words or the data. The trace (Claude's tool calls
    with their inputs, and its own text) is kept apart: it goes only to the test-only dialogue file."""

    def __init__(self):
        self.calls = 0
        self.tokens = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0}
        self.tools: list = []
        self.notes: dict = {}
        self.trace: dict = {"calls": []}

    def traced(self, name: str, given: dict, outcome: str) -> None:
        self.trace["calls"].append({"tool": name, "input": dict(given), "outcome": outcome})

    def usage(self, u) -> None:
        self.calls += 1
        for name, got in (("in", u.input_tokens), ("out", u.output_tokens), ("cache_read", u.cache_read_input_tokens),
                          ("cache_write", u.cache_creation_input_tokens)):
            self.tokens[name] += got or 0

    def tool(self, name: str, how: str, start: float) -> None:
        self.tools.append(f"{name}:{how}:{(time.monotonic() - start) * 1000:.0f}ms")

    def out(self) -> dict:
        d = {"claude": self.calls, **self.tokens}
        if self.tools:
            d["tools"] = ",".join(self.tools)
        return {**d, **self.notes}


def tool_result(use_id: str, content: str, error: bool = False) -> dict:
    block = {"type": "tool_result", "tool_use_id": use_id, "content": content}
    if error:
        block["is_error"] = True
    return block


class ClaudeBrain:
    def __init__(self, client, link: McpLink, model: str = MODEL, effort: str | None = None,
                 max_tool_calls: int = MAX_TOOL_CALLS, max_tokens: int = MAX_TOKENS):
        self.client, self.link = client, link
        self.model, self.effort = model, effort
        self.max_tool_calls, self.max_tokens = max_tool_calls, max_tokens

    async def answer(self, site: SiteKey, conversation: Conversation, request: Request, task_id: str) -> Answer:
        if not has_credentials(self.client):
            raise BrainError("llm_unavailable", "Anthropic 키가 없습니다 (ANTHROPIC_API_KEY)")
        stats = Stats()
        try:
            async with conversation.lock, self.link.session(site) as mcp:
                return await self.talk(mcp, site, conversation, request, task_id, stats)
        except BaseException:
            if stats.calls:
                log.info("실패한 요청의 Claude 사용 (%s, 작업 %s): %s", key_prefix(site.key), task_id[:8],
                         " ".join(f"{k}={v}" for k, v in stats.out().items()))
            raise

    async def talk(self, mcp: Session, site: SiteKey, conversation: Conversation, request: Request, task_id: str,
                   stats: Stats) -> Answer:
        if conversation.setup is None or conversation.brain_turns >= MAX_TURNS:
            conversation.restart(await self.setup(mcp, site))
        setup = conversation.setup
        asked = conversation.asked.get(task_id, 0)
        turn = [{"role": "user", "content": [*conversation.owed, {"type": "text", "text": turn_text(
            request.text, conversation.data, asked)}]}]
        result = conversation.results.get(task_id)          # the task's, from before an ask
        calls, found, nudged = 0, False, False               # found: a good result in this message
        rounds = 0
        while rounds < self.max_tool_calls + 2 + nudged:     # the nudge brings one more round
            rounds += 1
            response = await self.create(setup, conversation.messages + turn, stats)
            if response.stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                stats.notes["refusal"] = stats.trace["refusal"] = getattr(details, "category", None) or "-"
                return Answer(COMPLETED, REFUSAL_TEXT, {"kind": "none", "warnings": []}, stats.out(), stats.trace)
            turn.append({"role": "assistant", "content": response.content})
            uses = [b for b in response.content if b.type == "tool_use"]
            if not uses:
                text = "".join(b.text for b in response.content if b.type == "text")
                if result is None and not nudged and NAMED.search(text):
                    nudged = True                            # names without a result: would be replaced. Once more
                    stats.notes["nudged"] = stats.trace["nudged"] = 1
                    turn.append({"role": "user", "content": [{"type": "text", "text": NO_RESULT_NUDGE}]})
                    continue
                self.commit(conversation, turn, [], task_id, result)
                return self.finish(text, result, stats)
            results, ask = [], None
            for use in uses:
                given = use.input if isinstance(use.input, dict) else {}
                if use.name == "ask":
                    problem = ASK_AFTER_RESULT if found else ask_problem(given, asked, MAX_ASKS, ask is not None)
                    if problem is None:
                        ask = given
                    results.append(tool_result(use.id, problem or ASK_RESULT, error=problem is not None))
                    stats.traced(use.name, given, problem or "asked")
                elif use.name not in SEARCH:
                    results.append(tool_result(use.id, f"모르는 도구입니다: {use.name}", error=True))
                    stats.traced(use.name, given, "unknown tool")
                elif calls >= self.max_tool_calls:
                    results.append(tool_result(use.id, f"이 메시지의 도구 호출 한도({self.max_tool_calls}번)를 다 "
                                                       f"썼습니다. 가진 결과로 답하세요", error=True))
                    stats.traced(use.name, given, "over the limit")
                else:
                    calls += 1
                    block, got = await self.call(mcp, setup, use.id, use.name, given, conversation.data, stats)
                    results.append(block)
                    if got is not None:
                        result, found = got, True
            if ask is not None:
                self.commit(conversation, turn, results, task_id, result)   # the results go with the site's next message
                return Answer(INPUT_REQUIRED, ask["question"].strip(), asked_for(ask), stats.out(), stats.trace)
            turn.append({"role": "user", "content": results})
        log.warning("Claude가 도구 부르기를 멈추지 않아 가진 결과로 끝냈습니다 (%s, 작업 %s)", key_prefix(site.key),
                    task_id[:8])
        stats.notes["rounds_limit"] = 1
        self.commit(conversation, turn, [], task_id, result)
        return self.finish("", result, stats)

    async def setup(self, mcp: Session, site: SiteKey) -> Setup:
        catalog = await mcp.catalog()
        domains = tuple(d["domain"] for d in catalog.domains)
        if not domains:
            raise BrainError("mcp_unavailable", f"{site.site} 키의 도메인이 MCP 서버에 하나도 올라와 있지 않습니다")
        system = system_prompt(site.site, catalog.domains, self.max_tool_calls, MAX_ASKS)
        return Setup([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                     claude_tools(catalog.tools, domains), domains,
                     {d["domain"]: d["list_length"] for d in catalog.domains})

    async def create(self, setup: Setup, messages: list, stats: Stats):
        params = {"model": self.model, "max_tokens": self.max_tokens, "system": setup.system, "tools": setup.tools,
                  "messages": messages, "cache_control": {"type": "ephemeral"}}
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        try:
            response = await self.client.messages.create(**params)
        except anthropic.BadRequestError:
            raise                                                # our request is wrong: internal
        except anthropic.APIError as e:
            raise BrainError("llm_unavailable", f"{type(e).__name__}: {e}") from e
        stats.usage(response.usage)
        return response

    async def call(self, mcp: Session, setup: Setup, use_id: str, name: str, given: dict, data: dict,
                   stats: Stats) -> tuple[dict, Result | None]:
        """One recommend or score_items: its tool_result block, and the result when it succeeded."""
        start = time.monotonic()
        try:
            args, keep = fill(name, given, data, setup.domains)
        except ToolInputError as e:
            stats.tool(name, "input", start)
            stats.traced(name, given, f"input: {e}")
            return tool_result(use_id, str(e), error=True), None
        out = await mcp.call(name, args)
        if not out.ok:
            stats.tool(name, "error", start)
            stats.traced(name, given, f"error: {out.error}")
            return tool_result(use_id, out.error, error=True), None
        result = from_recommend(out.data) if name == "recommend" else \
            from_scores(out.data, keep or setup.list_lengths[args["domain"]])
        stats.tool(name, "ok", start)
        stats.traced(name, given, "ok")
        return tool_result(use_id, for_claude(result)), result

    @staticmethod
    def commit(conversation: Conversation, turn: list, owed: list, task_id: str, result: Result | None) -> None:
        conversation.messages.extend(turn)
        conversation.owed = owed
        conversation.brain_turns += 1
        if result is not None:
            conversation.results[task_id] = result

    @staticmethod
    def finish(text: str, result: Result | None, stats: Stats) -> Answer:
        final, replaced = check_text(text, result)
        if replaced:
            stats.notes["text_replaced"] = 1
        stats.trace["text"] = text                       # Claude's own, before the check
        data = dict(result.data) if result is not None else {"kind": "none", "warnings": []}
        return Answer(COMPLETED, final, data, stats.out(), stats.trace)
