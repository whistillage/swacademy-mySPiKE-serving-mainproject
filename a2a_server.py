"""The recommendation agent's A2A server (agent·A2A design): A2A 1.0 JSON-RPC over HTTP, on the official a2a-sdk.

    .venv/bin/python a2a_server.py [--host 127.0.0.1] [--port 9302] [--keys configs/keys.json]

The agent card is at /.well-known/agent-card.json, open to all; its address is the one the caller used. Everything
else needs a site's key (Authorization: Bearer, the MCP server's keys, serving/keys.py), or it gets HTTP 401 and no
task is made. A site sees only its own tasks and conversations. A request is SendMessage at "/" (the A2A-Version: 1.0
header is needed: without it the SDK takes the request as 0.3 and refuses it).

9-2 is the skeleton: the card, the key check, the request checks and the task states, with no LLM (agent/brain.py
NoBrain: every request with words fails as llm_unavailable). The Claude brain comes in 9-3.

For the demo the sites' docker containers call http://host.docker.internal:9302/ (as for the MCP server, 9-1): run
with --host 0.0.0.0.

Exit codes (when it does not start): 4 the key file is missing or has mistakes.
"""

import argparse
import logging
import sys

import agent  # noqa: F401  first: it turns the SDK's old tracing off before the SDK is imported
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.response_helpers import agent_card_to_dict
from a2a.server.routes import create_jsonrpc_routes
from a2a.server.routes.common import DefaultServerCallContextBuilder
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from starlette.applications import Starlette
from starlette.authentication import AuthCredentials, BaseUser
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent.brain import Brain, NoBrain
from agent.card import agent_card
from agent.conversation import Conversations
from agent.executor import TIMEOUT, RecommendExecutor
from serving.keys import DEFAULT_KEYS, Keys, KeysError, SiteKey, key_prefix, read_keys

log = logging.getLogger("a2a_server")

DEFAULT_PORT = 9302
RPC_PATH = "/"


class SiteUser(BaseUser):
    """The site a request's key belongs to; its name owns the site's tasks in the task store."""

    def __init__(self, site: SiteKey):
        self.site = site

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def display_name(self) -> str:
        return self.site.site


class KeyMiddleware:
    """Every request but the agent card needs a site's key, or HTTP 401 before the A2A handler (no task made)."""

    def __init__(self, app, keys: Keys):
        self.app = app
        self.keys = keys

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (scope["path"] == AGENT_CARD_WELL_KNOWN_PATH and scope["method"] in ("GET", "HEAD")):
            return await self.app(scope, receive, send)
        given = Headers(scope=scope).get("authorization", "")
        site = self.keys.find(given[7:]) if given[:7].lower() == "bearer " else None
        if site is None:
            if given:
                log.warning("맞지 않는 키라 막았습니다 (%s)", key_prefix(given[7:]))
            response = JSONResponse({"error": "invalid_token", "error_description": "사이트 접근 키가 없거나 맞지 않습니다"},
                                    status_code=401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
            return await response(scope, receive, send)
        scope["user"] = SiteUser(site)
        scope["auth"] = AuthCredentials(list(site.domains))
        await self.app(scope, receive, send)


class SiteContextBuilder(DefaultServerCallContextBuilder):
    """The SDK's call context, with the caller's site (its key goes on to the MCP server, 9-3) and without the
    Authorization header among the headers it keeps."""

    def build(self, request: Request):
        context = super().build(request)
        context.state["headers"].pop("authorization", None)
        context.state["site"] = request.scope["user"].site
        return context


async def card(request: Request) -> JSONResponse:
    """The agent card, its address the one this request came to."""
    return JSONResponse(agent_card_to_dict(agent_card(str(request.base_url))))


def build_app(keys: Keys, brain: Brain | None = None, *, conversations: Conversations | None = None,
              timeout: float = TIMEOUT) -> Starlette:
    """The A2A app: the card, and SendMessage (and the other A2A methods) at "/" for the sites' keys."""
    executor = RecommendExecutor(brain or NoBrain(), conversations, timeout)
    handler = DefaultRequestHandler(agent_executor=executor, task_store=InMemoryTaskStore(),
                                    agent_card=agent_card(f"http://127.0.0.1:{DEFAULT_PORT}{RPC_PATH}"))
    routes = [Route(AGENT_CARD_WELL_KNOWN_PATH, card, methods=["GET"]),
              *create_jsonrpc_routes(handler, rpc_url=RPC_PATH, context_builder=SiteContextBuilder())]
    return Starlette(routes=routes, middleware=[Middleware(KeyMiddleware, keys=keys)])


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="the recommendation agent's A2A server")
    p.add_argument("--host", default="127.0.0.1", help="the address to listen on (default: 127.0.0.1, this computer "
                                                       "only; 0.0.0.0 for the sites' docker containers)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"default: {DEFAULT_PORT}")
    p.add_argument("--keys", default=DEFAULT_KEYS, help="the key file (default: configs/keys.json)")
    return p.parse_args(argv)


def start(argv=None) -> Starlette | int:
    """The app, or the exit code when it cannot start."""
    a = parse_args(argv)
    try:
        keys = read_keys(a.keys)
    except KeysError as e:
        log.error("%s", e)
        return 4
    for s in keys.sites:
        log.info("키 %s (%s): %s", s.site, key_prefix(s.key), ", ".join(s.domains))
    log.warning("9-2: 아직 LLM이 없어 말이 있는 요청은 모두 llm_unavailable로 실패합니다")
    return build_app(keys)


def main(argv=None) -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = parse_args(argv)
    app = start(argv)
    if isinstance(app, int):
        return app
    import uvicorn
    log.info("A2A로 받습니다: http://%s:%d%s (카드: %s)", a.host, a.port, RPC_PATH, AGENT_CARD_WELL_KNOWN_PATH)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
