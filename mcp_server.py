"""The MCP server (MCP server design): the harness as MCP tools, over stdio or HTTP.

    .venv/bin/python mcp_server.py [--config configs/serve.json]
    .venv/bin/python mcp_server.py --transport http [--host 127.0.0.1] [--port 9301] [--keys configs/keys.json]
                                   [--allow-host NAME ...]

On start it loads every domain of the settings file (serving/config.py): each bundle is checked (harness design 2.2,
the self-check included), then its rule-only attribute file and row order file (5.2, 4.8) and its spec (6.4). A
domain that fails is left out and the reason is logged; with no domain left the server does not start. Everything is
read once: restart the server to apply a change.

Four tools (MCP server design chapter 3): recommend (a list, or rows), score_items (a service's candidates scored,
no rules), similar_users (9-9: the nearest training users) and list_domains. No tool shows or changes a spec. stdout
carries the MCP messages, so every log line goes to stderr.

recommend and score_items take explain (stage B-4, 「SPiKE 추천 이유 설명 설계서」 6.1): the score reasons, for our
agent (it fills the input itself; its Claude does not see it) and the numeric detail screen. It is not in the sites'
call guide, but no key is kept from it: the agent calls with the site's key. The reason fields are in an answer only
when explain is given.

stdio (5.2) needs no key and may use every loaded domain. HTTP (5.3) is MCP's Streamable HTTP at /mcp: every request
must carry a site's key (Authorization: Bearer, serving/keys.py, 5.4), or it gets HTTP 401 before any tool runs, and
a key may use only its own domains. The SDK checks the Host header (against DNS rebinding): 127.0.0.1, localhost and
[::1] are allowed, --allow-host adds a name (e.g. host.docker.internal for the sites' docker containers).

For the demo (decided in 9-1): docker runs inside WSL, so a container cannot reach 127.0.0.1 there. The server runs
with --host 0.0.0.0 --allow-host host.docker.internal, and each site container calls
http://host.docker.internal:9301/mcp, with extra_hosts "host.docker.internal:host-gateway" in its compose file.
WSL's default (NAT) network keeps the port off other computers; the key is required in any case.

Exit codes (when it does not start): 2 the settings file has mistakes, 3 no domain could be loaded, 4 the key file
(HTTP only) is missing or has mistakes.
"""

import argparse
import inspect
import json
import logging
import sys
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

from serving.config import DEFAULT_CONFIG, ConfigError, load_domains, read_config
from serving.keys import DEFAULT_KEYS, Keys, KeysError, key_prefix, read_keys
from serving.recommender import (DEFAULT_SIMILAR_USERS, MAX_CANDIDATES, MAX_N, MAX_RAW_N, MAX_SIMILAR_USERS,
                                 Recommender, RequestError)
from serving.request import MAX_USER_ITEMS

log = logging.getLogger("mcp_server")

DEFAULT_PORT = 9301
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")

INSTRUCTIONS = """\
SPiKE 추천 서버. 도메인(쇼핑몰 분야)마다 학습된 추천 모델과 그 도메인의 후처리 규칙으로 추천 상품 목록을 만들고
(recommend), 서비스가 가진 후보 상품에 점수를 매긴다 (score_items). 기준은 학습 데이터의 사용자, 상품 목록(새 사용자,
장바구니), 보고 있는 상품, 사진 벡터 중 하나다. 학습 데이터의 사용자와 취향이 가까운 사용자도 찾는다 (similar_users).
도메인 이름과 받을 수 있는 입력은 list_domains로 알 수 있다."""

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

# the basis of a request (harness design 3.1), the same in recommend and score_items
UserId = Annotated[str | None, Field(description="그 도메인의 학습 데이터에 있는 사용자 ID. 새 사용자는 user_items로")]
UserItems = Annotated[list[str] | None, Field(description=f"사용자의 상품 ID 목록 ({MAX_USER_ITEMS}개까지). 새 사용자가 "
                                                          f"본·산·저장한 상품, 복용 중인 영양제, 장바구니")]
Weights = Annotated[list[float] | None, Field(description="user_items마다의 가중치 (양수, 예: 별점). user_items와 같은 "
                                                          "개수")]
QueryVector = Annotated[list[float] | None, Field(description="사진 투영 벡터 (길이 = list_domains의 dim). user_id와 "
                                                              "함께 줄 수 없다")]
VectorModel = Annotated[str | None, Field(description="query_vector를 만든 모델 버전 (list_domains의 model_version). "
                                                      "query_vector와 함께")]
ViewingItem = Annotated[str | None, Field(description="지금 보고 있는 상품 ID. 목록에서 빠지고, 그 상품과 비교하는 "
                                                      "규칙이 걸린다")]
Explain = Annotated[Literal["card", "detail"] | None, Field(
    description="추천 이유 (에이전트와 상세 화면용, purpose recommend만). card: 상품마다 reason(이유 문장), "
                "reason_kind(pair 같은 속성 / one·two 가까운 상품 / context 맥락만), reason_rule(문장을 붙인 규칙), "
                "목록에 reason_summary. detail: card + 상품마다 detail(점수의 몫, 좋아한 상품·경로·속성의 몫, 인용 구절)")]
REASON_KIND = "이유의 종류: pair (좋아한 상품과 같은 속성), one / two (가까운 좋아한 상품), context (요청 맥락만)"


class Item(BaseModel):
    rank: int = Field(description="순위 (1부터. 줄 모드면 줄 안의 순위)")
    item_id: str = Field(description="상품 ID")
    name: str = Field(description="상품 이름")
    score: float = Field(description="규칙을 적용한 뒤의 점수. 순서를 정하는 값일 뿐 확률이나 평점이 아니다")
    model_score: float = Field(description="모델의 점수 (점수 올리기·내리기 규칙이 걸리면 score와 다르다)")
    applied: list[str] = Field(description="이 상품의 자리에 영향을 준 규칙의 이름")
    reason: str | None = Field(None, description="추천 이유 문장 (explain을 줄 때만)")
    reason_kind: str | None = Field(None, description=REASON_KIND)
    reason_rule: str | None = Field(None, description="이유 문장 앞에 제 문장을 붙인 규칙의 이름")
    detail: dict | None = Field(None, description="explain detail일 때 점수의 몫과 경로")


class Row(BaseModel):
    value_id: str = Field(description="이 줄을 나눈 값의 ID (예: category:Chairs)")
    value: str = Field(description="그 값의 이름")
    items: list[Item] = Field(description="줄 안의 순위 순서")


class Recommendation(BaseModel):
    domain: str
    dataset: str = Field(description="학습 데이터의 이름과 버전")
    model_version: str = Field(description="모델 (학습 실행) 버전")
    spec_version: str = Field(description="적용한 후처리 명세의 버전. none이면 규칙 없음 (산 상품만 뺌)")
    attributes_version: str = Field(description="규칙 전용 속성 파일의 sha256 앞 12자리. 없으면 none")
    user_id: str | None = Field(description="요청의 사용자 ID")
    basis: str = Field(description="점수의 기준: user_id / user_items / query_vector / viewing_item, "
                                   "purpose similar면 similar")
    viewing_item: str | None = Field(description="요청의 보고 있는 상품")
    items: list[Item] | None = Field(None, description="목록 (layout list). 순위 순서. 규칙 때문에 n개보다 적을 수 있다")
    rows: list[Row] | None = Field(None, description="줄 모드 (layout rows)일 때 items 대신 온다. 줄의 순서대로")
    reason_summary: str | None = Field(None, description="목록의 추천 이유 요약 한 줄 (explain을 줄 때만, 없으면 null)")
    warnings: list[str] = Field(description="처리했지만 무시하거나 대신한 것 (묶음에 없는 상품, 모르는 입력값 등)")


class Score(BaseModel):
    item_id: str = Field(description="후보 상품 ID")
    name: str | None = Field(description="상품 이름. 묶음에 없는 후보는 null")
    score: float | None = Field(description="모델 점수. 묶음에 없는 후보는 null")
    score01: float | None = Field(description="이 후보들 안에서 0 ~ 1로 바꾼 점수 (모두 같으면 0.5). 묶음에 없는 후보는 null")
    reason: str | None = Field(None, description="추천 이유 문장 (explain을 줄 때만). 묶음에 없는 후보는 null")
    reason_kind: str | None = Field(None, description=REASON_KIND)
    reason_rule: str | None = Field(None, description="score_items는 규칙이 없어 늘 null")
    detail: dict | None = Field(None, description="explain detail일 때 점수의 몫과 경로")


class Scores(BaseModel):
    domain: str
    dataset: str = Field(description="학습 데이터의 이름과 버전")
    model_version: str = Field(description="모델 (학습 실행) 버전")
    basis: str = Field(description="점수의 기준: user_id / user_items / query_vector / viewing_item, "
                                   "purpose similar면 similar")
    items: list[Score] = Field(description="받은 순서 그대로")
    reason_summary: str | None = Field(None, description="점수가 높은 후보(그 도메인의 기본 목록 길이만큼)의 추천 이유 "
                                                         "요약 한 줄 (explain을 줄 때만, 없으면 null)")
    warnings: list[str]


class SimilarUser(BaseModel):
    user_id: str = Field(description="학습 데이터의 사용자 ID")
    cosine: float = Field(description="사용자 벡터끼리의 코사인 (-1 ~ 1, 클수록 가깝다)")


class SimilarUsers(BaseModel):
    domain: str
    dataset: str = Field(description="학습 데이터의 이름과 버전")
    model_version: str = Field(description="모델 (학습 실행) 버전")
    user_id: str = Field(description="요청의 사용자 ID")
    users: list[SimilarUser] = Field(description="가까운 순서. 요청의 사용자는 빠진다")


class InputInfo(BaseModel):
    name: str = Field(description="recommend의 inputs에 쓰는 이름")
    rules: list[str] = Field(description="이 입력을 쓰는 규칙의 이름")
    values: list[str] | None = Field(description="받을 수 있는 값. 너무 많으면 null (value_count만)")
    value_count: int = Field(description="받을 수 있는 값의 수")


class RowsInfo(BaseModel):
    relation: str = Field(description="줄을 나누는 상품 속성 (예: shop_category)")
    size: int = Field(description="줄마다의 기본 상품 수")
    max_rows: int | None = Field(description="최대 줄 수. null이면 상품이 남은 값 모두")


class Domain(BaseModel):
    domain: str = Field(description="recommend의 domain에 쓰는 이름")
    dataset: str
    model_version: str = Field(description="모델 버전. query_vector의 vector_model은 이것이어야 한다")
    spec_version: str
    attributes_version: str = Field(description="규칙 전용 속성 파일의 sha256 앞 12자리. 없으면 none")
    users: int = Field(description="user_id로 추천할 수 있는 사용자 수 (학습 데이터)")
    items: int = Field(description="추천할 수 있는 상품 수")
    extra_items: int = Field(description="score_items와 purpose raw만 점수를 매기는 추가 상품 수 (학습하지 않은 상품을 "
                                         "사진 글 투영 등으로 모델 공간에 놓은 것). 없으면 0")
    list_length: int = Field(description="recommend에서 n을 빼면 돌려주는 상품 수")
    rows: RowsInfo | None = Field(description="줄 모드(layout rows)를 쓸 수 있으면 그 설정, 없으면 null")
    inputs: list[InputInfo] = Field(description="recommend의 inputs로 받는 사용자 입력값")
    dim: int = Field(description="query_vector의 길이")


class DomainList(BaseModel):
    domains: list[Domain]


def structured(model: BaseModel, drop: tuple = ()) -> CallToolResult:
    """A tool result from a response model, the fields in `drop` left out (rows mode has no items, a list no rows),
    and the fields the answer did not set (the reason fields without explain)."""
    data = {k: v for k, v in model.model_dump(mode="json", exclude_unset=True).items() if k not in drop}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False, indent=2))],
                          structured_content=data)


class KeyVerifier:
    """The site keys as the SDK's token check (MCP server design 5.4): the key's site is the client, its domains are
    the scopes. A request without a right key gets HTTP 401 from the SDK."""

    def __init__(self, keys: Keys):
        self.keys = keys

    async def verify_token(self, token: str) -> AccessToken | None:
        site = self.keys.find(token)
        if site is None:
            log.warning("맞지 않는 키라 막았습니다 (%s)", key_prefix(token))
            return None
        return AccessToken(token=token, client_id=site.site, scopes=list(site.domains))


def build_server(domains: dict, keys: Keys | None = None) -> MCPServer:
    """An MCP server with the four tools over the loaded domains ({name: Recommender}). With keys (HTTP), every
    request needs a site's key and may use only that key's domains; without (stdio, in-process), every domain."""
    auth = {} if keys is None else {
        "token_verifier": KeyVerifier(keys),
        # the SDK wants an issuer, though no one issues tokens here (no OAuth routes are made without a provider)
        "auth": AuthSettings(issuer_url="http://127.0.0.1", resource_server_url=None)}
    server = MCPServer("mySPiKE-serving", instructions=INSTRUCTIONS, **auth)

    def allowed(ctx: Context) -> list | None:
        """The domains this request may use: None for all (no keys), else its key's (none if it came without one)."""
        if keys is None:
            return None
        request = ctx.request_context.request
        user = None if request is None else request.scope.get("user")
        token = getattr(user, "access_token", None)
        return [] if token is None else list(token.scopes)

    def recommender(domain: str, ctx: Context) -> Recommender:
        mine = allowed(ctx)
        if mine is not None and domain not in mine:            # before the loaded check: no other domain is shown
            raise ToolError(f"이 키로 쓸 수 없는 도메인입니다: {domain!r}. 이 키의 도메인: {', '.join(mine) or '없음'}")
        if domain not in domains:
            shown = [d for d in domains if mine is None or d in mine]
            raise ToolError(f"모르는 도메인입니다: {domain!r}. 올라와 있는 도메인: {', '.join(shown) or '없음'}")
        return domains[domain]

    def tool(fn):
        """Register fn as a read-only tool; its docstring, without the code's indentation, is the description."""
        server.add_tool(fn, description=inspect.cleandoc(fn.__doc__), annotations=READ_ONLY)
        return fn

    # every tool takes the request (ctx, filled in by the SDK, not part of the input schema) for its key's domains
    @tool
    def recommend(
        ctx: Context,
        domain: Annotated[str, Field(description="도메인 이름 (list_domains의 domain). 예: interior_dining")],
        user_id: UserId = None,
        user_items: UserItems = None,
        user_item_weights: Weights = None,
        query_vector: QueryVector = None,
        vector_model: VectorModel = None,
        viewing_item: ViewingItem = None,
        inputs: Annotated[dict[str, list[str] | str] | None, Field(
            description='사용자 입력값. 이름 → 값 목록 (예: {"pregnancy": ["pregnant"]}). 이름과 받는 값은 '
                        'list_domains의 inputs')] = None,
        n: Annotated[int | None, Field(ge=1, le=MAX_RAW_N, description=f"상품 개수 (줄 모드면 줄마다), 1 ~ {MAX_N} "
                                                                       f"(purpose raw는 {MAX_RAW_N}까지). 빼면 그 "
                                                                       f"도메인의 기본 개수")] = None,
        layout: Annotated[Literal["list", "rows"], Field(
            description="list: 목록 하나 (기본). rows: 값(예: 카테고리)마다 한 줄 (list_domains의 rows가 있는 "
                        "도메인만)")] = "list",
        purpose: Annotated[Literal["recommend", "similar", "raw"], Field(
            description="recommend: 추천 (기본). similar: 주어진 상품(user_items 또는 viewing_item)과 비슷한 상품 "
                        "(벡터 방향이 가까운 순서, 그 상품들은 뺌, 산 상품·보고 있는 상품과 비교하는 규칙은 걸리지 "
                        "않고 안전 규칙·목록 규칙·입력값 규칙만 걸림). raw: 규칙 없이 모델 점수 순서 그대로 (산 "
                        "상품과 보고 있는 상품만 뺌, 추가 상품도 들어감, 목록만, spec_version은 none)")] = "recommend",
        explain: Explain = None,
    ) -> Recommendation:
        """추천 상품 목록을 순위 순서로 돌려준다. 그 도메인의 후처리 규칙(예: 이미 산 상품 빼기)이 적용된 목록이다.

        쓰는 때: 학습 데이터의 사용자에게 개인 추천 (user_id), 새 사용자나 장바구니·복용 중인 영양제 같은 상품
        목록으로 추천 (user_items), 지금 보고 있는 상품과 어울리는 상품 (viewing_item), 사진으로 추천 (query_vector).
        기준인 user_id, user_items, query_vector, viewing_item 중 하나는 있어야 하고, user_id와 query_vector는 함께
        줄 수 없다. user_id는 그 도메인의 학습 데이터에 있는 사용자여야 한다. 새 사용자는 user_items로 부른다.
        사용자 입력값(inputs)의 이름과 받는 값은 list_domains에 있다.
        score는 순서를 정하는 값일 뿐 확률이나 평점이 아니다. 규칙 때문에 n개보다 적게 올 수 있다.
        묶음에 없는 상품이나 모르는 입력값처럼 무시하거나 대신한 것은 warnings에 적힌다.
        """
        try:
            result = recommender(domain, ctx).recommend(
                user_id, n, user_items=user_items, user_item_weights=user_item_weights, query_vector=query_vector,
                vector_model=vector_model, viewing_item=viewing_item, inputs=inputs, layout=layout, purpose=purpose,
                explain=explain)
        except RequestError as e:
            raise ToolError(str(e)) from None
        result["attributes_version"] = result["attributes_version"] or "none"
        return structured(Recommendation(domain=domain, **result), ("items",) if layout == "rows" else ("rows",))

    @tool
    def score_items(
        ctx: Context,
        domain: Annotated[str, Field(description="도메인 이름 (list_domains의 domain)")],
        candidates: Annotated[list[str], Field(description=f"점수를 매길 상품 ID, 1 ~ {MAX_CANDIDATES:,}개")],
        user_id: UserId = None,
        user_items: UserItems = None,
        user_item_weights: Weights = None,
        query_vector: QueryVector = None,
        vector_model: VectorModel = None,
        viewing_item: ViewingItem = None,
        purpose: Annotated[Literal["recommend", "similar"], Field(
            description="recommend: 모델 점수 (기본). similar: 주어진 상품과 벡터 방향이 가까운 정도. viewing_item "
                        "하나면 그 상품과의 코사인, user_items면 그 상품들의 단위 벡터 평균과의 내적 (다른 기준은 "
                        "함께 주지 않는다)")] = "recommend",
        explain: Explain = None,
    ) -> Scores:
        """서비스가 가진 후보 상품들에 SPiKE 점수를 매겨 받은 순서 그대로 돌려준다.

        서비스가 자기 후보 목록(예: 카탈로그 정렬, 비슷한 상품)에 SPiKE 점수를 섞을 때 쓴다. 후처리 규칙과 산 상품
        빼기는 적용하지 않는다. 기준(user_id, user_items, query_vector, viewing_item)은 recommend와 같다.
        score는 모델 점수, score01은 이 후보들 안에서 0 ~ 1로 바꾼 값이다 (모두 같으면 0.5). 둘 다 순서를 정하는
        값일 뿐 확률이 아니고, 다른 요청의 값과 비교하면 안 된다. 묶음에 없는 후보는 이름과 점수가 null이다.
        list_domains의 extra_items(추가 상품)도 점수를 받는다.
        """
        try:
            result = recommender(domain, ctx).score_items(
                candidates, user_id=user_id, user_items=user_items, user_item_weights=user_item_weights,
                query_vector=query_vector, vector_model=vector_model, viewing_item=viewing_item, purpose=purpose,
                explain=explain)
        except RequestError as e:
            raise ToolError(str(e)) from None
        return structured(Scores(domain=domain, **result))

    @tool
    def similar_users(
        ctx: Context,
        domain: Annotated[str, Field(description="도메인 이름 (list_domains의 domain)")],
        user_id: Annotated[str, Field(description="그 도메인의 학습 데이터에 있는 사용자 ID")],
        n: Annotated[int, Field(ge=1, le=MAX_SIMILAR_USERS, description=f"사용자 수, 1 ~ {MAX_SIMILAR_USERS}")]
            = DEFAULT_SIMILAR_USERS,
    ) -> SimilarUsers:
        """학습 데이터의 사용자와 취향이 가까운 다른 사용자를 가까운 순서로 돌려준다 (사용자 벡터끼리의 코사인).

        서비스가 "비슷한 사람들이 고른 상품"을 자기 구매·리뷰 기록으로 만들 때 쓴다. 요청의 사용자는 빠진다.
        """
        try:
            result = recommender(domain, ctx).similar_users(user_id, n)
        except RequestError as e:
            raise ToolError(str(e)) from None
        return SimilarUsers(domain=domain, **result)

    @tool
    def list_domains(ctx: Context) -> DomainList:
        """추천할 수 있는 도메인과 각 도메인의 정보를 돌려준다.

        recommend나 score_items를 부르기 전에, 도메인 이름과 그 도메인이 받는 사용자 입력값(inputs), 줄 모드(rows),
        사진 벡터의 길이(dim)를 알고 싶을 때 부른다. 데이터·모델·명세·속성 파일 버전과 사용자·상품 수, 기본 목록
        길이도 있다. 접근 키로 부르면 그 키로 쓸 수 있는 도메인만 나온다.
        """
        mine = allowed(ctx)
        out = []
        for name, r in domains.items():
            if mine is not None and name not in mine:
                continue
            rows = r.spec.rows
            out.append(Domain(
                domain=name, dataset=r.bundle.dataset, model_version=r.bundle.model_version, spec_version=r.spec.label,
                attributes_version=r.attributes_version or "none", users=len(r.bundle.user_ids),
                items=len(r.bundle.item_ids), extra_items=0 if r.extra is None else len(r.extra.item_ids),
                list_length=r.spec.list_length,
                rows=None if rows is None else RowsInfo(relation=rows.relation, size=rows.size, max_rows=rows.max_rows),
                inputs=[InputInfo(**info) for info in r.input_info()], dim=r.bundle.items.shape[1]))
        return DomainList(domains=out)

    return server


def host_name(text: str) -> str:
    """An --allow-host value: a host name or address, without a port or scheme."""
    if not text or any(c in text for c in ":/ *") or text != text.strip():
        raise argparse.ArgumentTypeError(f"포트나 http:// 없이 이름만 적어 주세요: {text!r}")
    return text


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="the MCP server, over stdio (default) or HTTP")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file (default: configs/serve.json)")
    p.add_argument("--transport", choices=("stdio", "http"), default="stdio", help="default: stdio")
    p.add_argument("--host", default="127.0.0.1", help="HTTP: the address to listen on (default: 127.0.0.1, this "
                                                       "computer only)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP: the port (default: {DEFAULT_PORT})")
    p.add_argument("--keys", default=DEFAULT_KEYS, help="HTTP: the key file (default: configs/keys.json)")
    p.add_argument("--allow-host", action="append", default=[], type=host_name, metavar="NAME",
                   help="HTTP: another name requests may call the server by (the Host header), e.g. "
                        "host.docker.internal. 127.0.0.1, localhost and [::1] always may. Repeatable")
    return p.parse_args(argv)


def transport_security(extra_hosts: list) -> TransportSecuritySettings:
    """The SDK's Host and Origin check (against DNS rebinding), on for every HTTP server, with any port."""
    hosts = [*LOCAL_HOSTS, *extra_hosts]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=[f"{h}:*" for h in hosts],
                                     allowed_origins=[f"http://{h}:*" for h in hosts])


def start(argv=None) -> MCPServer | int:
    """Load the domains (and for HTTP the keys) and build the server, or the exit code when it cannot start."""
    a = parse_args(argv)
    try:
        entries = read_config(a.config)
    except ConfigError as e:
        log.error("%s", e)
        return 2
    keys = None
    if a.transport == "http":
        try:
            keys = read_keys(a.keys)
        except KeysError as e:
            log.error("%s", e)
            return 4
    domains, failures = load_domains(entries)
    for f in failures:
        log.warning("도메인 %s를 올리지 못했습니다: %s", f.name, f.reason)
    if not domains:
        log.error("올린 도메인이 없어 서버를 켜지 않습니다 (%s)", a.config)
        return 3
    for name, r in domains.items():
        log.info("도메인 %s: %s / %s, 명세 %s, 속성 파일 %s, 추천 이유 %s", name, r.bundle.dataset,
                 r.bundle.model_version, r.spec.label, r.attributes_version or "none",
                 "있음" if r.reasons is not None else "없음")
        if r.reasons_problem:
            log.warning("도메인 %s는 추천 이유 없이 올렸습니다: %s", name, r.reasons_problem)
    for s in [] if keys is None else keys.sites:
        log.info("키 %s (%s): %s", s.site, key_prefix(s.key), ", ".join(s.domains))
        missing = [d for d in s.domains if d not in domains]
        if missing:
            log.warning("키 %s의 도메인 중 올라오지 않은 것: %s", s.site, ", ".join(missing))
    return build_server(domains, keys)


def main(argv=None) -> int:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = parse_args(argv)
    server = start(argv)
    if isinstance(server, int):
        return server
    if a.transport == "stdio":
        server.run("stdio")
    else:
        log.info("HTTP로 받습니다: http://%s:%d/mcp (Host 허용: %s)", a.host, a.port,
                 ", ".join([*LOCAL_HOSTS, *a.allow_host]))
        server.run("streamable-http", host=a.host, port=a.port, json_response=True,
                   transport_security=transport_security(a.allow_host))
    return 0


if __name__ == "__main__":
    sys.exit(main())
