"""What the agent answers (agent·A2A design 3.4, chapter 4): the Brain interface, and its answers.

The executor (agent/executor.py) checks the request and keeps the conversation; a brain decides what to do with the
words: call the MCP tools, ask back, or answer. An answer's trace (what Claude called, with which inputs) holds the
customer's data: it goes only to the test-only dialogue file, never to the log. The server's brain is Claude's (agent/claude_brain.py). NoBrain
fails every request as llm_unavailable (the chatbot then says it cannot recommend now): the app's default, for tests
of the A2A side.

A brain raises BrainError for our side's failures (mcp_unavailable, llm_unavailable); the executor adds timeout and
internal.
"""

from dataclasses import dataclass, field
from typing import Protocol

from serving.keys import SiteKey
from agent.conversation import Conversation
from agent.request import Request

COMPLETED, INPUT_REQUIRED, FAILED = "completed", "input_required", "failed"
FAIL_TEXT = "지금은 추천할 수 없어요. 잠시 뒤에 다시 물어봐 주세요."
FAILURES = ("mcp_unavailable", "llm_unavailable", "timeout", "internal")


@dataclass
class Answer:
    state: str                   # COMPLETED, INPUT_REQUIRED or FAILED
    text: str                    # for the customer (completed), the question (input required), FAIL_TEXT (failed)
    data: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)       # for the log line: Claude calls, tokens, tool calls (9-3)
    trace: dict = field(default_factory=dict)       # Claude's tool calls and text, for the dialogue file only (9-4)

    @classmethod
    def failed(cls, code: str, stats: dict | None = None) -> "Answer":
        assert code in FAILURES, code
        return cls(FAILED, FAIL_TEXT, {"error": code}, stats or {})


class BrainError(Exception):
    """Our side cannot answer: mcp_unavailable or llm_unavailable."""

    def __init__(self, code: str, detail: str = ""):
        assert code in FAILURES, code
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


class Brain(Protocol):
    async def answer(self, site: SiteKey, conversation: Conversation, request: Request, task_id: str) -> Answer:
        """The answer to one message. `conversation.data` already holds this message's context data."""


class NoBrain:
    """No LLM: every request fails as llm_unavailable."""

    async def answer(self, site, conversation, request, task_id) -> Answer:
        raise BrainError("llm_unavailable", "no brain yet")
