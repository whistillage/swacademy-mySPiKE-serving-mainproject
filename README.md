# mySPiKE-serving

SPiKE 기반 다중 도메인 추천 시스템 (서빙 파트). 학습된 벡터로 추천 목록을 만들고, 도메인별 후처리 명세를 적용해 MCP(페이지 추천)와 A2A 추천 에이전트(챗봇)로 제공한다.
모델 학습과 서빙 묶음 만들기는 알고리즘 파트 저장소 [swacademy-mySPiKE-mainproject](https://github.com/whistillage/swacademy-mySPiKE-mainproject)에서 한다. 설계는 `docs/`의 설계서들을 따른다 (아래 「문서」). 시연 실행 묶음은 [swacademy-mySPiKE-demo-mainproject](https://github.com/whistillage/swacademy-mySPiKE-demo-mainproject)에 있다.

지금 올리는 도메인은 다섯이다: `comics`, `interior_dining`, `interior_room`, `supplement`, `wine` (`configs/serve.json`).

## 구조

```
mySPiKE-serving/
├── serving/
│   ├── bundle.py        serving bundle: read and check (harness design ch. 2)
│   ├── request.py       a request's inputs, checked, and its basis vector (harness design 3.1 - 3.4)
│   ├── attributes.py    rule-only attribute file and row order file: read and check (harness design 4.8, 5.2)
│   ├── spec.py          a domain's spec: read and check against its bundle (harness design ch. 6)
│   ├── rules.py         rule kinds: item attributes, which items a rule matches, links, degrees (harness design ch. 4)
│   ├── recommender.py   the harness: scores, the rules, filling the list, rows, score_items, self-check (harness design ch. 3, 4)
│   ├── extra.py         score-only extra items (harness design 3.7)
│   ├── explain.py       score reasons: a score split exactly into parts, from the bundle's explain/ (reasons design ch. 4)
│   ├── reasons.py       score reasons: picking one per item, the card sentence, the list summary, the detail (ch. 4, 5)
│   ├── keys.py          the sites' access keys (MCP design 5.4)
│   └── config.py        the server's settings: which domains it serves, loading them (MCP design 2.1)
├── mcp_server.py        the MCP server (stdio / HTTP): tools recommend, score_items, similar_users, list_domains (MCP design ch. 3)
├── a2a_server.py        the recommendation agent's A2A server (agent design)
├── agent/               the agent: Claude tool loop over the MCP tools, asking back, result check
├── recommend.py         check a bundle / show one request's recommendations from the command line
├── check_spec.py        check a spec against a bundle, before restarting the server
├── tools/
│   ├── build_attributes.py   build a domain's rule-only attribute file (and interior's row order file)
│   ├── make_extra_items.py   interior's extra items folder, from the site's file
│   ├── make_key.py           make a site's access key into configs/keys.json
│   ├── dialogue_test.py      real Claude dialogue tests of the agent (dialogues.py)
│   └── make_phrases.py       Korean phrases of the score reasons, with their sources (Claude Haiku, batch)
├── clients/spike_client.py  the sites' client (MCP + A2A, standard library only): the one original, copied as it is
│                        into the Python sites by mySPiKE-demo/tools/sync_clients.sh (tests/test_spike_client.py)
├── configs/serve.json   the domains the server serves: name -> bundle folder, spec, attribute file, ...
├── specs/               one spec per domain (_example.json: the request form's example rules on interior dining)
├── attributes/          one rule-only attribute file per domain, interior row order files
├── reasons/             one score reasons template per domain: sentence ends, verbs, wording per relation
├── tests/               pytest (fake_bundle.py: a tiny bundle for the tests)
└── docs/                design documents (PDF)
```

## 환경

Python 3.10 이상, `numpy`, `mcp` (공식 MCP Python SDK 2.x), 에이전트는 `a2a-sdk[http-server]`와 `anthropic`, 테스트는 `pytest` (`requirements.txt`). GPU와 torch는 필요 없다 (계산은 내적과 정렬뿐). 저장소 안의 `.venv`에 설치한다 (Git에는 올리지 않음).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m pytest
```

아래 명령의 `python`은 `.venv/bin/python`이다. 실제 묶음이 있어야 하는 테스트 몇 개는 묶음이 없으면 건너뛴다.

## 서빙 묶음

mySPiKE의 `tools/export_embeddings.py`가 학습 하나에서 만드는 `<학습 폴더>/export/` 폴더다 (`formatVersion` 2). 벡터, ID, 사용자별 산 상품, 데이터 명세서 형식의 속성 파일, 확인용 `sample_scores.csv`, 이들의 해시를 적은 `manifest.json`이 들어 있다 (하네스 설계서 2.1절). 두 저장소는 `~/Github_Projects/` 아래에 나란히 둔다고 본다.

## 사용

```bash
# 묶음 확인: 파일 해시, 행 수, 구매·지식 그래프의 ID, 자체 점검 (sample_scores.csv의 상위 상품과 점수를 다시 계산해 같은지)
python recommend.py ../mySPiKE/data/<domain>/train/<YYYYMMDD-HHMMSS>_spike/export [--spec specs/<domain>.json] [--attributes attributes/<domain>.csv]
#   통과하면 담긴 것(데이터, 모델, 사용자·상품 수), 점수 폭, 정도가 점수를 얼마나 바꾸는지를 보여 준다
#   --spec을 주면 명세도 검사하고 규칙을 보여 준다. 묶음을 읽을 때마다 같은 확인을 한다

# 한 요청의 추천
python recommend.py <묶음 폴더> [user_id] [--spec ...] [--attributes ...] [-n N] [--json]
#   기준 (하나 이상): user_id (데이터셋의 사용자), --items ID,ID,... (새 사용자, 장바구니. --weights 수,수,...),
#                     --viewing ID (보고 있는 상품), --vector 수,수,... --vector-model 버전 (사진 벡터)
#   --input 이름=값,값 (사용자 입력값, 여러 번), --rows (줄 모드, --row-order 파일), --photo-spread 수
#   --candidates ID,ID,... : 추천 목록 대신 이 후보들의 점수 (MCP 도구 score_items)
#   -n: 1 ~ 100. --json: MCP 도구의 응답에서 domain만 뺀 모양 (MCP 서버 설계서 3.3절, 3.4절)
#   종료 코드: 0 완료 / 2 요청·명세 오류 (데이터에 없는 사용자, 범위 밖 n, 명세의 틀린 곳 등) / 3 묶음 오류 (확인 실패)

# 명세만 검사 (명세를 고친 뒤, 서버를 다시 켜기 전에)
python check_spec.py specs/<domain>.json --bundle <묶음 폴더> [--attributes attributes/<domain>.csv]
#   틀린 곳을 모두 규칙 번호·키와 함께 보여 준다. 종료 코드: 0 통과 / 2 명세 오류 / 3 묶음 오류
```

## 규칙 전용 속성 파일 (`attributes/`)

규칙에만 쓰고 학습에는 쓰지 않는 상품 속성이다 (예: 와인의 주 품종, 영양제의 알레르기 성분, interior의 서비스 카테고리와 짝 카테고리). 칸은 묶음의 `kg.csv`와 같은 다섯 칸 (`head_type,head,relation,tail_type,tail`)이고, 상품→값과 값→값 관계를 담는다 (하네스 설계서 5장). `tools/build_attributes.py`가 도메인마다의 원본 자료에서 만든다. 같은 원본으로 다시 만들면 같은 파일이 나온다.

```bash
python tools/build_attributes.py <domain> --bundle <묶음 폴더> -o attributes/<domain>.csv [원본 자료 옵션]
#   wine: --kg, --meta / supplement: --v1-kg, --reference / interior: --products, --complements, --rows-out (줄 순서 파일)
#   comics는 묶음만으로 만든다. 옵션의 뜻은 python tools/build_attributes.py -h
```

## MCP 서버

두 가지로 켠다. stdio: MCP 클라이언트(Claude Code 같은 프로그램)가 이 프로그램을 실행하고 표준 입출력으로 주고받는다. HTTP: 사이트가 `http://<호스트>:9301/mcp`로 부르며 사이트 접근 키가 필요하다. 기록은 표준 오류(stderr)로만 낸다.

```bash
python mcp_server.py [--config configs/serve.json]
#   켤 때 도메인마다 묶음 확인(자체 점검 포함), 규칙 전용 속성 확인, 명세 검사를 한다 (다섯 도메인에 4 ~ 6초)
#   못 올린 도메인은 이유(묶음 오류, 속성 파일 오류, 명세 오류)를 기록하고 나머지만 올린다
#   종료 코드 (켜지 못할 때): 2 설정 파일 오류 / 3 올린 도메인이 없음 / 4 키 파일 오류 (HTTP)

python tools/make_key.py <사이트> <도메인…>        # configs/keys.json (git에 올리지 않음)에 키를 만들고 한 번만 보여 준다
python mcp_server.py --transport http [--host 0.0.0.0 --allow-host host.docker.internal] [--port 9301]
```

| 도구 | 입력 | 돌려주는 것 |
|---|---|---|
| `recommend` | `domain` (필수). 기준: `user_id`, `user_items` (500개까지, `user_item_weights`), `viewing_item`, `query_vector` + `vector_model`. `inputs` (사용자 입력값), `n` (1 ~ 100, `raw`는 300), `layout` (`list` / `rows`), `purpose` (`recommend` / `similar` / `raw`), `explain` (아래) | 추천 목록 또는 줄마다의 목록 (MCP 서버 설계서 3.3절). 상품마다 규칙 뒤 점수, 모델 점수, 적용된 규칙. 쓴 기준, 알림, 데이터·모델·명세·속성 파일 버전 |
| `score_items` | `domain`, 기준 (`recommend`와 같음), `candidates` (1 ~ 1,000개), `purpose`, `explain` | 후보마다 모델 점수와 후보 안의 0 ~ 1 점수 (규칙은 적용하지 않음, 3.4절) |
| `similar_users` | `domain`, `user_id`, `n` (1 ~ 100) | 취향이 가까운 학습 사용자 (MCP 서버 설계서 3.6절) |
| `list_domains` | 없음 | 올라와 있는 도메인과 데이터, 모델, 명세·속성 파일 버전, 사용자·상품 수, 기본 목록 길이, 줄 모드, 받을 수 있는 입력값, 벡터 길이 (3.5절) |

- 응답은 구조화된 결과다. 도구마다 출력 형식(스키마)을 알리고, 같은 내용을 JSON 글자로도 보낸다.
- 오류는 한국어 메시지의 도구 오류다 (모르는 도메인, 데이터에 없는 사용자, 범위 밖 n, 너무 많은 입력 등, MCP 서버 설계서 4장). 묶음에 없는 상품, 모르는 입력값은 오류가 아니라 빼고 `warnings`에 적는다.
- 명세를 보여 주거나 바꾸는 도구는 없다. 명세, 속성 파일, 묶음을 바꾸면 서버를 다시 켠다.

**설정 (`configs/serve.json`)**: 도메인 이름 → 아래 키. 도메인 이름은 클라이언트가 부르는 이름이고 데이터 버전과 떼어 둔다 (데이터 이름에서 버전을 뺀 것, 예: `interior_dining`).

- **묶음의 위치**: `bundle`, `extra_items` 는 데이터 폴더(이 저장소에 없음) 안의 경로다. 데이터 폴더는 환경 변수 `SPIKE_DATA_ROOT` 가 있으면 그것 (docker 에서는 예: `/data`), 없으면 설정의 `"data_root"` (지금 `../mySPiKE/data`, 이 저장소 기준), 그것도 없으면 이 저장소 폴더다.
- 나머지 파일(`spec`, `attributes`, `row_order`, `reasons`)은 이 저장소 안에 있고, 경로는 이 저장소 폴더에서 시작한다.

| 키 | 뜻 | 필수 |
|---|---|---|
| `bundle` | 서빙 묶음 폴더 | 예 |
| `spec` | 명세 파일. 없으면 규칙 없이 모델 점수 순서이고 산 상품만 뺀다 | 아니오 |
| `attributes` | 규칙 전용 속성 파일 | 아니오 |
| `row_order` | 줄 순서 파일 (줄 모드에서 줄을 놓는 순서) | 아니오 |
| `photo_spread` | 사진 벡터 요청의 점수 폭 (양수) | 아니오 |
| `extra_items` | 점수만 매기는 추가 상품 폴더 | 아니오 |
| `reasons` | 추천 이유 틀 파일 (`reasons/<도메인>.json`). 번들 곁 `explain/`, `phrases/`와 함께 쓴다. 없거나 그 폴더들에 문제가 있으면 도메인은 이유 없이 올라온다 (켤 때 기록) | 아니오 |

**Claude Code에 등록 (이 컴퓨터에만)**: Windows의 Claude Code에서 WSL 안의 서버를 실행하는 예.

```bash
claude mcp add --scope local myspike-serving -- wsl.exe -d Ubuntu -- \
    /home/<user>/Github_Projects/mySPiKE-serving/.venv/bin/python /home/<user>/Github_Projects/mySPiKE-serving/mcp_server.py
claude mcp get myspike-serving      # Status: Connected. 지우기: claude mcp remove myspike-serving -s local
```

## 추천 에이전트 (A2A)

사이트의 챗봇이 손님의 말과 참고 데이터를 보내면 Claude(Haiku 5.5)가 MCP 도구를 불러 목록과 짧은 답을 돌려준다. MCP 서버(HTTP)가 먼저 켜져 있어야 한다.

```bash
export ANTHROPIC_API_KEY=… ANTHROPIC_WORKSPACE_ID=…     # 없으면 켜지지만 챗봇 요청은 llm_unavailable
python a2a_server.py [--host 0.0.0.0] [--port 9302] [--mcp-url http://127.0.0.1:9301/mcp] [--model …]
python tools/dialogue_test.py -h                        # 실제 Claude 대화 시험 (비용이 든다)
```

에이전트 카드는 `http://<호스트>:9302/.well-known/agent-card.json`. 요청·응답은 「SPiKE 사이트 호출 안내서」, 판단은 「SPiKE 추천 에이전트·A2A 설계서」.

## 추천 이유

`recommend`, `score_items`에 `explain`을 주면 추천 이유가 붙는다 (단계 B-4, 「SPiKE 추천 이유 설명 설계서」 6.1절). 추천
에이전트와 숫자 상세 화면이 쓰는 입력이라 사이트 호출 안내서에는 없다. `purpose` `recommend`에서만 쓴다.

- `card`: 상품마다 `reason` (이유 문장), `reason_kind` (`pair` 좋아한 상품과 같은 속성 / `one`, `two` 가까운 좋아한 상품 /
  `context` 요청 맥락만), `reason_rule` (제 문장을 앞에 붙인 규칙), 목록에 `reason_summary` (한 줄 요약, 없으면 null).
  `score_items`의 요약은 점수가 높은 후보 중 그 도메인의 기본 목록 길이만큼으로 만든다. 묶음에 없는 후보는 이유가 null이다.
- `detail`: `card` + 상품마다 `detail`: 점수의 몫 (`shares`: 손님 고유, 기록의 고유·글, 1단계 속성의 고유·글, 2단계. 합 1),
  몫이 큰 좋아한 상품·경로·공유 속성 (속성은 관계 가중치와 함께), 인용한 구절 (한국어, 영어 원문, 근거).
  사진 벡터 기준, 사진 글로 만든 추가 상품처럼 나눌 수 없으면 `split` false와 그 까닭만.
- 이유 자료가 없는 도메인은 이유 칸이 null이고 `warnings`에 적힌다. `explain`이 없으면 응답은 전과 같다.

### 한국어 구절

추천 이유에 쓰는 한국어 구절(단계 B-2, 「SPiKE 추천 이유 설명 설계서」 5.2절)은 도메인마다 한 번 만든다. 비용이 들고 (다섯 도메인 약 $13.5),
결과는 번들 곁 `<학습 폴더>/phrases/`(git 밖)에 생긴다. 구절마다 근거(상품 정보, 후기, 둘 다, 설명 글의 판단)를 첫머리로 밝힌다.

```bash
python tools/make_phrases.py <도메인> --dry                       # 보낼 요청만 센다
python tools/make_phrases.py <도메인> --sample 40 --out <폴더>    # 표본: 단가와 review.md
python tools/make_phrases.py <도메인>                             # 전체 (멈춘 뒤 다시 실행하면 같은 배치를 기다린다)
```

## 명세 (`specs/`)

도메인마다 JSON 파일 하나다 (`<domain>.json`). 형식, 키의 뜻, 요청서 엑셀 양식과의 대응은 하네스 설계서 6장에, 다섯 도메인 명세의 규칙은 6.6절에 있다. `specs/_example.json`은 요청서의 작성 예시를 interior dining의 관계에 맞춘 예시이고, 도메인팀의 회신이 아니다.

| 동작 (`action`) | 뜻 | 추가 키 |
|---|---|---|
| `exclude`, `keep`, `front` | 빼기, 남기기, 맨 앞으로 | |
| `boost`, `penalize` | 점수 올리기, 내리기 | `level` |
| `limit` | 목록 안의 개수 제한 (`compare_to`가 `list`일 때만) | `max` |

| 비교 대상 (`compare_to`) | 상품의 값을 무엇과 비교하나 |
|---|---|
| `purchased` ① | 산 상품 (또는 요청의 상품 목록)의 값 |
| `list` ② | 목록에 이미 들어간 상품의 값 |
| `viewing` ③ | 지금 보고 있는 상품의 값 |
| `fixed` ④ | 명세에 적은 값 (`values`) |
| `linked` ⑤ | 기준 값과 이어진 값 (`link`: 관계, 기준 `from`, `pair` 짝 / `family` 갈래, `direction`) |
| `request` ⑥ | 요청의 사용자 입력값 (`input`, 선택 `map`) |

- 정도 (`level`)는 다섯 단계다: `tiebreak` 0.01, `weak` 0.1, `medium` 0.25, `strong` 0.5, `very_strong` 1.2. 올리거나 내리는 양 = 배수 × 그 도메인의 점수 폭이다. 명세의 `levels`로 배수를 바꿀 수 있고 (room은 `strong` 1.5, `very_strong` 3.6), 순서는 지켜야 한다.
- 규칙 옵션: `if_missing` (값이 없는 상품을 둘지 `skip` / 뺄지 `exclude`), `scale` (투톤 비율만큼), `except` (산 값·요청 값은 빼지 않음), `fill` (목록 채우기 단계), `except_ratio` (미룬 상품을 점수 비율로 다시 비교), `query_scale` (사진 요청에서의 배수), `skip_items` (이 값의 상품에는 걸지 않음). 자세한 뜻은 하네스 설계서 4.2절.
- 요청에 없는 입력을 쓰는 규칙은 건너뛴다. 남기기(`keep`)인데 기준에 그 관계의 값이 하나도 없으면, 그 요청에는 그 규칙을 적용하지 않는다.
- 줄 모드는 명세의 `rows` (`relation`, `size`, 선택 `max_rows`)가 있는 도메인만 쓸 수 있다 (지금은 interior 두 도메인).
- 명세의 값은 그 도메인의 묶음이나 속성 파일에 있는 값이어야 한다. 바꾼 뒤에는 `check_spec.py`로 검사하고 서버를 다시 켠다.

## 문서 (`docs/`)

| 문서 | 내용 |
|---|---|
| SPiKE_추천_서빙_설계서 | Step 8, 9 전체 설계: 층 구성, 저장소와 사이트 fork, 요청 흐름, 도메인별 현황, 사이트 연결, 단계 계획과 커밋 |
| SPiKE_하네스_설계서 | 서빙 묶음, 추천 계산, 규칙, 규칙 전용 속성, 명세와 다섯 도메인 명세, 테스트, 사이트 규칙과의 차이 |
| SPiKE_MCP_서버_설계서 | 서버 설정, 도구 넷의 입력과 실제 응답, 추천 이유 `explain`, 오류, stdio·HTTP 연결, 접근 키 |
| SPiKE_추천_에이전트_A2A_설계서 | 에이전트의 필수 기능, A2A 규약(추천 이유 칸 포함), 판단(Claude, 되묻기, 결과 검사, 고장), 대화 시험 결과, HITL 명세 변경 (단계 C) |
| SPiKE_사이트_호출_안내서 | 도메인 사이트가 부르는 법: 주소와 키, MCP 순서, A2A 메시지, 되묻기, 도메인별 입력, 대체 목록, 문제 해결 |
| SPiKE_추천_이유_설명_설계서 | 단계 B: 챗봇 카드의 추천 이유. SPiKE의 설명 가능성과 추천 이유의 관계 (발표용), 측정 결과, 결정, 점수의 몫 나누기, 근거 고르기, 틀 문장과 한국어 구절, MCP·A2A, 사이트별 카드, 숫자 상세 화면, 시험 결과, 커밋 |
