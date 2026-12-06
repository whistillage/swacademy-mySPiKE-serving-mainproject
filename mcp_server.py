"""The MCP server (design chapter 6): the harness's recommendations as MCP tools, over stdio.

    .venv/bin/python mcp_server.py [--config configs/serve.json]

On start it loads every domain of the settings file (serving/config.py): each bundle is checked (design 3.2, the
self-check included) and each spec is checked (5.3). A domain that fails is left out and the reason is logged; with
no domain left the server does not start. Specs and bundles are read once: restart the server to apply a change.

Two tools: recommend (a user's list) and list_domains. No tool shows or changes a spec.
stdout carries the MCP messages, so every log line goes to stderr.

Exit codes (when it does not start): 2 the settings file has mistakes, 3 no domain could be loaded.
"""

import argparse
import inspect
import logging
import sys
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from serving.config import DEFAULT_CONFIG, ConfigError, load_domains, read_config
from serving.recommender import MAX_N, Recommender, RequestError

log = logging.getLogger("mcp_server")

INSTRUCTIONS = """\
SPiKE 추천 서버. 도메인(쇼핑몰 분야)마다 학습된 추천 모델과 그 도메인의 후처리 규칙으로, 학습 데이터에 있는 사용자에게
추천할 상품 목록을 만든다. 도메인 이름은 list_domains로 알 수 있다."""

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


class Item(BaseModel):
    rank: int = Field(description="순위 (1부터)")
    item_id: str = Field(description="상품 ID")
    name: str = Field(description="상품 이름")
    score: float = Field(description="규칙을 적용한 뒤의 점수. 순서를 정하는 값일 뿐 확률이나 평점이 아니다")
    model_score: float = Field(description="모델의 점수 (점수 올리기·내리기 규칙이 걸리면 score와 다르다)")
    applied: list[str] = Field(description="이 상품의 자리에 영향을 준 규칙의 이름")


class Recommendation(BaseModel):
    domain: str
    dataset: str = Field(description="학습 데이터의 이름과 버전")
    model_version: str = Field(description="모델 (학습 실행) 버전")
    spec_version: str = Field(description="적용한 후처리 명세의 버전. none이면 규칙 없음 (산 상품만 뺌)")
    user_id: str
    items: list[Item] = Field(description="순위 순서. 규칙 때문에 요청한 개수보다 적을 수 있다")


class Domain(BaseModel):
    domain: str = Field(description="recommend의 domain에 쓰는 이름")
    dataset: str
    model_version: str
    spec_version: str
    users: int = Field(description="추천할 수 있는 사용자 수")
    items: int = Field(description="추천할 수 있는 상품 수")
    list_length: int = Field(description="recommend에서 n을 빼면 돌려주는 상품 수")


class DomainList(BaseModel):
    domains: list[Domain]


def build_server(domains: dict) -> MCPServer:
    """An MCP server with the two tools over the loaded domains ({name: Recommender})."""
    server = MCPServer("mySPiKE-serving", instructions=INSTRUCTIONS)

    def recommender(domain: str) -> Recommender:
        if domain not in domains:
            raise ToolError(f"모르는 도메인입니다: {domain!r}. 올라와 있는 도메인: {', '.join(domains)}")
        return domains[domain]

    def tool(fn):
        """Register fn as a read-only tool; its docstring, without the code's indentation, is the description."""
        server.add_tool(fn, description=inspect.cleandoc(fn.__doc__), annotations=READ_ONLY)
        return fn

    @tool
    def recommend(
        domain: Annotated[str, Field(description="도메인 이름 (list_domains의 domain). 예: interior_dining")],
        user_id: Annotated[str, Field(description="그 도메인의 학습 데이터에 있는 사용자 ID")],
        n: Annotated[int | None, Field(ge=1, le=MAX_N, description=f"상품 개수, 1 ~ {MAX_N}. "
                                                                   f"빼면 그 도메인의 기본 개수")] = None,
    ) -> Recommendation:
        """한 사용자에게 추천할 상품 목록을 순위 순서로 돌려준다.

        어떤 도메인의 특정 사용자에게 상품을 추천할 때 쓴다. user_id는 그 도메인의 학습 데이터에 있는 사용자여야
        한다 (새 손님은 아직 받지 않는다). 그 도메인의 후처리 규칙(예: 이미 산 상품 빼기)이 적용된 목록이다.
        score는 순서를 정하는 값일 뿐 확률이나 평점이 아니다. 규칙 때문에 n개보다 적게 올 수 있다.
        """
        try:
            result = recommender(domain).recommend(user_id, n)
        except RequestError as e:
            raise ToolError(str(e)) from None
        return Recommendation(domain=domain, **result)

    @tool
    def list_domains() -> DomainList:
        """추천할 수 있는 도메인과 각 도메인의 데이터·모델·명세 버전, 사용자·상품 수, 기본 목록 길이를 돌려준다.

        recommend에 쓸 도메인 이름을 모를 때 먼저 부른다.
        """
        return DomainList(domains=[
            Domain(domain=name, dataset=r.bundle.dataset, model_version=r.bundle.model_version,
                   spec_version=r.spec.label, users=len(r.bundle.user_ids), items=len(r.bundle.item_ids),
                   list_length=r.spec.list_length)
            for name, r in domains.items()])

    return server


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="the MCP server over stdio")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file (default: configs/serve.json)")
    return p.parse_args(argv)


def start(argv=None) -> MCPServer | int:
    """Load the domains and build the server, or the exit code when it cannot start."""
    a = parse_args(argv)
    try:
        entries = read_config(a.config)
    except ConfigError as e:
        log.error("%s", e)
        return 2
    domains, failures = load_domains(entries)
    for f in failures:
        log.warning("도메인 %s를 올리지 못했습니다: %s", f.name, f.reason)
    if not domains:
        log.error("올린 도메인이 없어 서버를 켜지 않습니다 (%s)", a.config)
        return 3
    for name, r in domains.items():
        log.info("도메인 %s: %s / %s, 명세 %s", name, r.bundle.dataset, r.bundle.model_version, r.spec.label)
    return build_server(domains)


def main(argv=None) -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = start(argv)
    if isinstance(server, int):
        return server
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
