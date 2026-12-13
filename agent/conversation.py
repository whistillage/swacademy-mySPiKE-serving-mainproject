"""Conversations (agent·A2A design 4.6): what the agent keeps between the messages of one contextId, in memory only.

A conversation belongs to one site: the same contextId from another key is another conversation. Its context data:
a message that starts a new task with a data part starts it afresh (9-9b: the fields of an earlier request, e.g. its
candidates or viewing item, must not carry over into a new one); a message answering a task the agent asked back in
adds to it, a field given again replacing the old value (e.g. the candidates a site sends after the agent asked for
them join that request). A new task's message without a data part keeps the earlier fields.

The brain's part (agent/claude_brain.py): its exchange with Claude (`messages`), only ever added to, never edited (the
API checks that what came before a thinking block is unchanged); the system prompt and tools it was started with
(`setup`, kept for the whole conversation for the same reason); the tool results its last turn still owes Claude
(`owed`: an ask's result is the site's next message); each task's last good tool result (`results`: the answer's
data, even when the task asked back after it, design 4.4). After 20 messages the brain starts its exchange afresh (the
context data is kept).

A conversation 30 minutes past its last message is dropped. Restarting the agent forgets every conversation.
"""

import asyncio
import time
from dataclasses import dataclass, field

IDLE_SECONDS = 30 * 60
MAX_TURNS = 20


@dataclass
class Conversation:
    site: str
    context_id: str
    domains: tuple                                    # the site's key's domains
    data: dict = field(default_factory=dict)
    turns: int = 0                                    # messages received
    asked: dict = field(default_factory=dict)         # task id -> times the agent asked back in that task
    last: float = 0.0
    # the brain's
    setup: object = None                              # its system prompt and tools, fixed when its exchange starts
    messages: list = field(default_factory=list)      # its exchange with Claude, only added to
    owed: list = field(default_factory=list)          # tool results its last turn still owes
    results: dict = field(default_factory=dict)       # task id -> the task's last good recommend / score_items
    brain_turns: int = 0                             # messages in `messages` since it started
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)    # one message at a time

    def restart(self, setup) -> None:
        """Start the brain's exchange afresh (the context data stays)."""
        self.setup, self.messages, self.owed, self.brain_turns = setup, [], [], 0

    def take(self, data: dict, fresh: bool = False) -> None:
        """Add a message's context data; a field given again replaces the old value. fresh (a new task's data part):
        the earlier fields are dropped first. With one domain on the key, that domain is the conversation's when the
        site names none."""
        if fresh:
            self.data = {}
        self.data.update(data)
        if "domain" not in self.data and len(self.domains) == 1:
            self.data["domain"] = self.domains[0]
        self.turns += 1


class Conversations:
    def __init__(self, idle_seconds: float = IDLE_SECONDS, clock=time.monotonic):
        self.idle_seconds = idle_seconds
        self.clock = clock
        self.by_key: dict = {}

    def get(self, site: str, context_id: str, domains) -> Conversation:
        """The site's conversation of this contextId (a new one if none, or if it was idle too long)."""
        now = self.clock()
        for key in [k for k, c in self.by_key.items() if now - c.last > self.idle_seconds]:
            del self.by_key[key]
        conv = self.by_key.get((site, context_id))
        if conv is None:
            conv = self.by_key[(site, context_id)] = Conversation(site, context_id, tuple(domains))
        conv.last = now
        return conv

    def __len__(self) -> int:
        return len(self.by_key)
