"""The agent's link to our MCP server (agent·A2A design 4.2, 4.7, decision 14): MCP over HTTP, with the calling site's
key, so the server's key check decides the domains.

One session per message, opened when the brain first needs the server and closed with the message. What a key may
use (the recommend and score_items tools, list_domains) is read once per key and kept; a failed connection forgets
it, so a restarted server is read again. Every connection failure is mcp_unavailable (BrainError). A tool's own error
(e.g. a user not in the training data) is a result, for Claude to read.
"""

import contextlib
import logging
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from agent.brain import BrainError
from serving.keys import SiteKey

log = logging.getLogger("a2a_server")

DEFAULT_URL = "http://127.0.0.1:9301/mcp"
TOOLS = ("recommend", "score_items")
TIMEOUT = 15.0


@dataclass(frozen=True)
class Catalog:
    """What a key may use: recommend and score_items as the server describes them, and its loaded domains."""
    tools: dict                 # name -> {"description", "input_schema"}
    domains: tuple              # list_domains' entries (dicts), in the server's order


@dataclass(frozen=True)
class Outcome:
    ok: bool
    data: dict | None           # the structured result, when ok
    error: str = ""             # the tool's error text, when not


def plain_client(headers: dict) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(headers=headers, timeout=TIMEOUT)


class McpLink:
    def __init__(self, url: str = DEFAULT_URL, http_client=plain_client):
        """`http_client(headers)` makes the HTTP client (tests give one bound to an in-process server)."""
        self.url = url
        self.http_client = http_client
        self.catalogs: dict = {}            # site key -> Catalog

    @contextlib.asynccontextmanager
    async def session(self, site: SiteKey):
        session = Session(self, site)
        try:
            yield session
        finally:
            await session.close()


class Session:
    def __init__(self, link: McpLink, site: SiteKey):
        self.link, self.site = link, site
        self.stack: contextlib.AsyncExitStack | None = None
        self.client: Client | None = None

    async def open(self) -> Client:
        if self.client is None:
            self.stack = contextlib.AsyncExitStack()
            try:
                http = await self.stack.enter_async_context(
                    self.link.http_client({"Authorization": f"Bearer {self.site.key}"}))
                self.client = await self.stack.enter_async_context(
                    Client(streamable_http_client(self.link.url, http_client=http)))
            except Exception as e:
                self.failed(e)
        return self.client

    async def catalog(self) -> Catalog:
        """The key's tools and domains (read once per key)."""
        kept = self.link.catalogs.get(self.site.key)
        if kept is not None:
            return kept
        client = await self.open()
        try:
            tools = (await client.list_tools()).tools
            listed = await client.call_tool("list_domains", {})
        except Exception as e:
            self.failed(e)
        found = {t.name: {"description": t.description, "input_schema": t.input_schema} for t in tools
                 if t.name in TOOLS}
        if listed.is_error or set(found) != set(TOOLS):
            self.failed(RuntimeError(f"MCP 서버의 도구가 다릅니다: {sorted(t.name for t in tools)}"))
        catalog = Catalog({name: found[name] for name in TOOLS}, tuple(listed.structured_content["domains"]))
        self.link.catalogs[self.site.key] = catalog
        return catalog

    async def call(self, name: str, args: dict) -> Outcome:
        client = await self.open()
        try:
            result = await client.call_tool(name, args)
        except Exception as e:
            self.failed(e)
        if result.is_error:
            return Outcome(False, None, "\n".join(c.text for c in result.content if c.type == "text"))
        return Outcome(True, result.structured_content)

    def failed(self, e: Exception):
        """The server cannot be used: forget the key's catalog, and fail the message as mcp_unavailable."""
        self.link.catalogs.pop(self.site.key, None)
        cause = e
        while isinstance(cause, BaseExceptionGroup) and cause.exceptions:     # the task group's: say what failed
            cause = cause.exceptions[0]
        raise BrainError("mcp_unavailable", f"{self.link.url}: {type(cause).__name__}: {cause}") from e

    async def close(self) -> None:
        if self.stack is not None:
            with contextlib.suppress(Exception):
                await self.stack.aclose()
