"""The A2A task of one message (agent·A2A design 3.2 - 3.4, 4.6 - 4.8).

For every SendMessage: make the task (or take the one waiting for input), read the message (agent/request.py: a
refused request ends as rejected with its code), add its context data to the site's conversation, ask the brain and
turn the answer into the task's end state:

    completed        an artifact: the answer text + the answer data (with the request's warnings added)
    input required   the status message: the question + {"needs", "conditions", "mentions"}
    failed           the status message: "지금은 추천할 수 없어요 …" + {"error": code}
    rejected         the status message: the reason + {"error": code}

The brain gets at most `timeout` seconds (timeout); an unexpected error is internal (logged with its trace). One log
line per message: the site's key prefix, ids, state, error code, the context data's field names and sizes (never
the values: they are the customer's history), the brain's stats and the time.

For tests only (design 4.8, 9-4): a dialogue file gets every message in full, one JSON line each: the words, the
context data, Claude's tool calls with their inputs, the answer. It holds the customers' words and history, so it is
off unless asked for (a2a_server.py --save-dialogues).
"""

import asyncio
import datetime
import json
import logging
import time
from pathlib import Path

from a2a.helpers import new_data_part, new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TaskState

from agent.brain import COMPLETED, FAILED, INPUT_REQUIRED, Answer, Brain, BrainError
from agent.conversation import Conversations
from agent.request import Refusal, read_request
from serving.keys import key_prefix

log = logging.getLogger("a2a_server")

TIMEOUT = 30.0
ARTIFACT = "recommendation"


def sizes(data: dict) -> str:
    """Field names and sizes, for the log: never the values."""
    return ",".join(f"{k}:{len(v)}" if isinstance(v, (list, dict)) else k for k, v in data.items()) or "-"


class DialogueFile:
    """The test-only record of every message in full (JSON lines, added to the file)."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class RecommendExecutor(AgentExecutor):
    def __init__(self, brain: Brain, conversations: Conversations | None = None, timeout: float = TIMEOUT,
                 dialogues: DialogueFile | None = None):
        self.brain = brain
        self.conversations = conversations if conversations is not None else Conversations()
        self.timeout = timeout
        self.dialogues = dialogues

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        start = time.monotonic()
        site = context.call_context.state["site"]
        message = context.message
        task = context.current_task
        new = task is None
        if task is None:
            task = new_task(context.task_id, context.context_id, TaskState.TASK_STATE_SUBMITTED, history=[message])
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        fields = "-"
        try:
            request = read_request(message, site.domains)
        except Refusal as r:
            await updater.reject(updater.new_agent_message([new_text_part(r.text, "text/plain"),
                                                            new_data_part({"error": r.code}, "application/json")]))
            self.log(site, task, "rejected", r.code, fields, {}, start)
            self.record(site, task, "rejected", r.code, None, r.text, {"error": r.code}, {}, {}, start)
            return
        fields = sizes(request.data)
        conversation = self.conversations.get(site.site, task.context_id, site.domains)
        conversation.take(request.data, fresh=new and request.has_data)
        try:
            answer = await asyncio.wait_for(self.brain.answer(site, conversation, request, task.id), self.timeout)
        except asyncio.TimeoutError:
            answer = Answer.failed("timeout")
        except BrainError as e:
            log.warning("에이전트가 답하지 못했습니다 (%s): %s", key_prefix(site.key), e)
            answer = Answer.failed(e.code)
        except Exception:
            log.exception("에이전트 내부 오류 (%s, 작업 %s)", key_prefix(site.key), task.id)
            answer = Answer.failed("internal")
        data = await self.finish(updater, answer, request.warnings)
        if answer.state == INPUT_REQUIRED:
            conversation.asked[task.id] = conversation.asked.get(task.id, 0) + 1
        code = answer.data.get("error", "-") if answer.state == FAILED else "-"
        self.log(site, task, answer.state, code, fields, answer.stats, start)
        self.record(site, task, answer.state, code, request, answer.text, data, answer.trace, answer.stats, start)

    async def finish(self, updater: TaskUpdater, answer: Answer, warnings: list) -> dict:
        """End the task with the answer; the data sent."""
        data = dict(answer.data)
        if warnings and answer.state != FAILED:
            data["warnings"] = [*warnings, *data.get("warnings", [])]
        parts = [new_text_part(answer.text, "text/plain"), new_data_part(data, "application/json")]
        if answer.state == COMPLETED:
            await updater.add_artifact(parts, name=ARTIFACT)
            await updater.complete()
        elif answer.state == INPUT_REQUIRED:
            await updater.requires_input(updater.new_agent_message(parts))
        else:
            await updater.failed(updater.new_agent_message(parts))
        return data

    def record(self, site, task, state: str, code: str, request, text: str, data: dict, trace: dict, stats: dict,
               start: float) -> None:
        """The message in full, to the dialogue file (tests only)."""
        if self.dialogues is None:
            return
        self.dialogues.write({
            "time": datetime.datetime.now().isoformat(timespec="seconds"), "site": site.site,
            "context_id": task.context_id, "task_id": task.id, "state": state, "error": code,
            "text": request.text if request else None, "data": request.data if request else None,
            "answer": {"text": text, "data": data}, "trace": trace, "stats": stats,
            "ms": round((time.monotonic() - start) * 1000)})

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is not None:
            await TaskUpdater(event_queue, task.id, task.context_id).cancel()

    @staticmethod
    def log(site, task, state: str, code: str, fields: str, stats: dict, start: float) -> None:
        extra = " ".join(f"{k}={v}" for k, v in stats.items())
        log.info("요청 %s 대화 %s 작업 %s: %s %s, 참고 데이터 %s, %.0f ms%s", key_prefix(site.key), task.context_id[:8],
                 task.id[:8], state, code, fields, (time.monotonic() - start) * 1000, f", {extra}" if extra else "")
