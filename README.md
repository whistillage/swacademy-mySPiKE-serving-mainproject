# mySPiKE-serving

SPiKE 기반 다중 도메인 추천 시스템 (서빙 파트). 학습된 벡터로 추천 목록을 만들고, 도메인별 후처리 명세를 적용해 MCP로 제공한다.
모델 학습과 서빙 묶음 만들기는 알고리즘 파트 저장소 [swacademy-mySPiKE-mainproject](https://github.com/whistillage/swacademy-mySPiKE-mainproject)에서 한다. 설계는 `docs/`의 설계서들을 따른다 (아래 「문서」).

## 구조

```
mySPiKE-serving/
├── serving/
│   ├── bundle.py        serving bundle: read and check (harness design ch. 2)
│   ├── spec.py          a domain's spec: read and check against its bundle (harness design ch. 6)
│   ├── rules.py         rule kinds: item attributes, which items a rule matches, degrees (harness design ch. 4)
│   ├── recommender.py   the harness: scores, purchased items left out, the rules, top n, self-check (harness design ch. 3, 4)
│   └── config.py        the server's settings: which domains it serves, loading them (MCP design 2.1)
├── mcp_server.py        the MCP server over stdio: tools recommend, list_domains (MCP design)
├── recommend.py         check a bundle / show a user's recommendations from the command line
├── check_spec.py        check a spec against a bundle, before restarting the server
├── configs/serve.json   the domains the server serves: name -> bundle folder (+ spec)
├── specs/               one spec per domain (_example.json: the request form's example rules on interior dining)
├── tests/               pytest (fake_bundle.py: a tiny bundle for the tests)
└── docs/                design documents (PDF)
```

## 환경

Python 3.10 이상, `numpy`, `mcp` (공식 MCP Python SDK 2.x), `pytest` (`requirements.txt`). GPU와 torch는 필요 없다 (계산은 내적과 정렬뿐). 저장소 안의 `.venv`에 설치한다 (Git에는 올리지 않음).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m pytest
```

아래 명령의 `python`은 `.venv/bin/python`이다.

## 서빙 묶음

mySPiKE의 `tools/export_embeddings.py`가 학습 하나에서 만드는 `<학습 폴더>/export/` 폴더다 (`formatVersion` 2). 벡터, ID, 사용자별 산 상품, 데이터 명세서 형식의 속성 파일, 확인용 `sample_scores.csv`, 이들의 해시를 적은 `manifest.json`이 들어 있다 (하네스 설계서 2.1절). 두 저장소는 `~/Github_Projects/` 아래에 나란히 둔다고 본다.

## 사용

```bash
# 묶음 확인: 파일 해시, 행 수, 구매·지식 그래프의 ID, 자체 점검 (sample_scores.csv의 상위 상품과 점수를 다시 계산해 같은지)
python recommend.py ../mySPiKE/data/<domain>/train/<YYYYMMDD-HHMMSS>_spike/export [--spec specs/<domain>.json]
#   통과하면 담긴 것(데이터, 모델, 사용자·상품 수)을 보여 준다. 묶음을 읽을 때마다 같은 확인을 한다
#   점수 폭과 정도(weak, strong, very_strong)가 점수를 얼마나 바꾸는지도 보여 준다. --spec을 주면 명세도 검사하고 규칙을 보여 준다

# 한 사용자의 추천 (데이터셋에 있는 사용자 ID)
python recommend.py <묶음 폴더> <user_id> [--spec specs/<domain>.json] [-n N] [--json]
#   --spec 없이: 규칙 없이 점수 순서, 산 상품은 뺌. --spec: 명세의 규칙을 적용 (하네스 설계서 4장), N의 기본값은 명세의 list_length
#   -n: 1 ~ 100. --json: MCP 도구 recommend의 응답에서 domain만 뺀 모양 (MCP 서버 설계서 3.3절). 상품마다 규칙 뒤 점수, 모델 점수, 적용된 규칙
#   종료 코드: 0 완료 / 2 요청·명세 오류 (데이터에 없는 사용자, 범위 밖 n, 명세의 틀린 곳) / 3 묶음 오류 (확인 실패)

# 명세만 검사 (명세를 고친 뒤, 서버를 다시 켜기 전에)
python check_spec.py specs/<domain>.json --bundle <묶음 폴더>
#   틀린 곳을 모두 규칙 번호·키와 함께 보여 준다. 종료 코드: 0 통과 / 2 명세 오류 / 3 묶음 오류
```

## MCP 서버

로컬 서버(stdio)다. MCP 클라이언트(Claude Code 같은 프로그램)가 이 프로그램을 실행하고, 표준 입출력으로 주고받는다. 기록은 표준 오류(stderr)로만 낸다.

```bash
python mcp_server.py [--config configs/serve.json]
#   켤 때 도메인마다 묶음 확인(자체 점검 포함)과 명세 검사를 한다. 못 올린 도메인은 이유를 기록하고 나머지만 올린다
#   종료 코드 (켜지 못할 때): 2 설정 파일 오류 / 3 올린 도메인이 없음
```

| 도구 | 입력 | 돌려주는 것 |
|---|---|---|
| `recommend` | `domain`, `user_id`, `n` (선택, 1 ~ 100, 기본은 명세의 `list_length`) | 추천 목록 (MCP 서버 설계서 3.3절 모양). 오류: 모르는 도메인, 데이터에 없는 사용자, 범위 밖 n |
| `list_domains` | 없음 | 올라와 있는 도메인과 데이터, 모델, 명세 버전, 사용자·상품 수, 기본 목록 길이 |

- 응답은 구조화된 결과다. 도구마다 출력 형식(스키마)을 알리고, 같은 내용을 JSON 글자로도 보낸다.
- 명세를 보여 주거나 바꾸는 도구는 없다. 명세나 묶음을 바꾸면 서버를 다시 켠다.

**설정 (`configs/serve.json`)**: 도메인 이름 → 서빙 묶음 폴더(`bundle`)와 명세(`spec`, 선택). 도메인 이름은 클라이언트가 부르는 이름이고 데이터 버전과 떼어 둔다 (데이터 이름에서 버전을 뺀 것, 예: `interior_dining`). 명세를 빼면 규칙 없이 모델 점수 순서이고 산 상품만 뺀다. 상대 경로는 이 저장소 폴더에서 시작한다.

**Claude Code에 등록 (이 컴퓨터에만)**: Windows의 Claude Code에서 WSL 안의 서버를 실행하는 예.

```bash
claude mcp add --scope local myspike-serving -- wsl.exe -d Ubuntu -- \
    /home/<user>/Github_Projects/mySPiKE-serving/.venv/bin/python /home/<user>/Github_Projects/mySPiKE-serving/mcp_server.py
claude mcp get myspike-serving      # Status: Connected. 지우기: claude mcp remove myspike-serving -s local
```

## 명세 (`specs/`)

도메인마다 JSON 파일 하나다. 형식, 키의 뜻, 요청서 엑셀 양식과의 대응은 하네스 설계서 6장에 있다. `specs/_example.json`은 요청서의 작성 예시를 interior dining의 관계에 맞춘 예시이고, 도메인팀의 회신이 아니다.

| 동작 (`action`) | 비교 대상 (`compare_to`) | 추가 키 |
|---|---|---|
| `exclude` 빼기, `keep` 남기기, `front` 맨 앞으로 | `purchased` 산 상품, `fixed` 정해진 값 | `fixed`면 `values` |
| `boost` 점수 올리기, `penalize` 내리기 | `purchased`, `fixed` | `level`: `weak` / `strong` / `very_strong` |
| `limit` 개수 제한 | `list` 목록 안의 다른 상품 | `max` |

- 모든 규칙에 `if_missing`: 값이 없는 상품을 둘지(`skip`, 기본) 뺄지(`exclude`).
- 정도의 배수는 명세의 `levels`로 정한다 (선택). 올리거나 내리는 양 = 배수 × 그 도메인의 점수 폭이다. 적지 않은 정도는 기본값(`weak` 0.1, `strong` 0.5, `very_strong` 1.2)을 쓰고, `weak` < `strong` < `very_strong`이어야 한다. 바꾼 뒤에는 `check_spec.py`로 검사하고 서버를 다시 켠다. `recommend.py <묶음 폴더> --spec ...`이 각 정도가 점수를 얼마나 올리는지 보여 준다.
- 남기기(`keep`)이고 `purchased`인데 사용자가 산 상품에 그 관계의 값이 하나도 없으면, 그 사용자에게는 그 규칙을 적용하지 않는다 (`if_missing`도 적용하지 않음).
- `viewing`(지금 보고 있는 상품), `linked`(이어진 값)는 요구사항 응답을 보고 8-7에서 더한다.

## 문서 (`docs/`)

| 문서 | 내용 |
|---|---|
| SPiKE_추천_서빙_설계서 | Step 8 전체 설계: 층 구성(서빙 묶음, 하네스, MCP 서버, 에이전트), 저장소, 요청 흐름, 도메인별 현황, 단계 계획 |
| SPiKE_하네스_설계서 | 서빙 묶음, 추천 계산(요청 입력, 기준 점수, 점수 함수), 규칙, 규칙 전용 속성, 명세와 도메인 명세 초안, 테스트 |
| SPiKE_MCP_서버_설계서 | 서버 설정, 도구(`recommend`, `list_domains`, 8-7에서 `score_items`)의 입력과 응답, 오류, 연결과 Claude Code 등록 |
| SPiKE_추천_에이전트_A2A_설계서 | (논의 단계) 추천 에이전트의 필수 기능, HITL 명세 변경, 추천 이유와 SPiKE의 설명 가능성 |
