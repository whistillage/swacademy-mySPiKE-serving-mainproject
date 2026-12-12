"""A stand-in for the Claude API client (agent·A2A design 6.1, 9-3): it answers each messages.create call with the next
reply of a script, built from the SDK's own types, and keeps every call's arguments for the tests to look at.
No test reaches the real API: clean_env() also takes the Anthropic variables out of a subprocess's environment."""

import asyncio
import itertools
import os

import anthropic
import httpx2
from anthropic.types import Message, TextBlock, ThinkingBlock, ToolUseBlock, Usage
from anthropic.types.refusal_stop_details import RefusalStopDetails

ids = itertools.count(1)


def text(t: str) -> TextBlock:
    return TextBlock(type="text", text=t)


def use(name: str, **given) -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id=f"toolu_{next(ids):04d}", name=name, input=given)


def thinking() -> ThinkingBlock:
    return ThinkingBlock(type="thinking", thinking="", signature=f"sig{next(ids)}")


def reply(*blocks, stop: str | None = None, usage=(100, 20, 80, 0), category: str | None = None) -> Message:
    """A Claude reply; it stops for its tool calls when it has any, else at the end of its turn."""
    stop = stop or ("tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn")
    i, o, r, w = usage
    return Message(id=f"msg_{next(ids):04d}", type="message", role="assistant", model="claude-haiku-5-5",
                   content=[thinking(), *blocks], stop_reason=stop, stop_sequence=None,
                   stop_details=RefusalStopDetails(type="refusal", category=category) if category else None,
                   usage=Usage(input_tokens=i, output_tokens=o, cache_read_input_tokens=r, cache_creation_input_tokens=w))


def say(t: str) -> Message:
    return reply(text(t))


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def api_error(status: int):
    """The SDK's error for an HTTP status (0: no connection)."""
    if status == 0:
        return anthropic.APIConnectionError(request=REQUEST)
    response = httpx2.Response(status, request=REQUEST, json={"type": "error", "error": {"message": "x"}})
    kind = {400: anthropic.BadRequestError, 401: anthropic.AuthenticationError, 429: anthropic.RateLimitError,
            500: anthropic.InternalServerError}[status]
    return kind(f"Error code: {status}", response=response, body=None)


class FakeClaude:
    """client.messages.create(**params): the next step of the script. A step is a reply, an exception to raise, a
    number of seconds to wait first (then the next step), or a function of the call's params giving one of these."""

    def __init__(self, *script, api_key: str | None = "test-key"):
        self.script = list(script)
        self.calls: list = []
        self.api_key, self.auth_token, self.credentials = api_key, None, None
        self.messages = self

    async def create(self, **params):
        self.calls.append({**params, "messages": list(params["messages"])})
        step = self.script.pop(0)
        if callable(step) and not isinstance(step, BaseException):
            step = step(params)
        if isinstance(step, (int, float)):
            await asyncio.sleep(step)
            step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def clean_env(home) -> dict:
    """This environment without any Anthropic credential (a subprocess cannot reach the real API)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    return {**env, "HOME": str(home), "XDG_CONFIG_HOME": str(home)}


def no_credentials(monkeypatch, home) -> None:
    """The same for this process, for one test."""
    for k in [k for k in os.environ if k.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
