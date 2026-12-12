"""The agent card (agent·A2A design 3.1): who the agent is and how to call it, at /.well-known/agent-card.json.

One skill, recommend: what to do is decided by the agent reading the customer's words (decision 7). JSON-RPC over
HTTP, A2A 1.0, no streaming, the site's key as a Bearer token. The card's address is the one the caller used (the
server fills it in per request), so a site container that reaches us as host.docker.internal gets that address back.
"""

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT, TransportProtocol

VERSION = "0.2.0"          # 9-2: the A2A skeleton, no LLM yet
MODES = ["text/plain", "application/json"]

SKILL = AgentSkill(
    id="recommend",
    name="추천",
    description="손님에게 맞는 상품을 추천한다. 학습 데이터의 손님, 새 손님(본·산·저장한 상품), 보고 있는 상품과 "
                "어울리거나 비슷한 상품, 방 사진(interior), 사이트가 거른 후보의 순위를 다룬다. 손님의 말은 꼭 "
                "보내고, 사용자 ID·상품 목록·후보 같은 참고 데이터는 데이터 조각 하나로 함께 보낸다. 더 필요한 것이 "
                "있으면 작업을 되묻기(input-required) 상태로 끝내고 needs에 적는다.",
    tags=["recommendation", "spike"],
    examples=['이 만화랑 비슷한 거 추천해 줘 + {"viewing_item": "…"}',
              '3만원 이하 레드 와인 중에 골라 줘 + {"user_id": "…"}',
              '임신 중인데 먹을 만한 영양제 있어? + {"inputs": {"pregnancy": ["pregnant"]}}'],
    input_modes=MODES,
    output_modes=MODES,
)


def agent_card(url: str) -> AgentCard:
    """The card, reached at `url` (the JSON-RPC endpoint)."""
    return AgentCard(
        name="SPiKE 추천 에이전트",
        description="도메인 사이트의 챗봇이 손님의 말과 참고 데이터를 보내면, 그 도메인의 학습된 모델과 후처리 "
                    "규칙으로 만든 추천 목록과 짧은 답을 돌려준다.",
        version=VERSION,
        supported_interfaces=[AgentInterface(url=url, protocol_binding=TransportProtocol.JSONRPC.value,
                                             protocol_version=PROTOCOL_VERSION_CURRENT)],
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        security_schemes={"site_key": SecurityScheme(http_auth_security_scheme=HTTPAuthSecurityScheme(
            scheme="bearer", description="사이트 접근 키 (spk_<사이트>_…). MCP 서버와 같은 키"))},
        security_requirements=[SecurityRequirement(schemes={"site_key": StringList(list=[])})],
        default_input_modes=MODES,
        default_output_modes=MODES,
        skills=[SKILL],
    )
