# mySPiKE-serving

SPiKE 기반 다중 도메인 추천 시스템 (서빙 파트). 학습된 벡터로 추천 목록을 만들고, 도메인별 후처리 명세를 적용해 MCP로 제공한다.
모델 학습과 서빙 묶음 만들기는 알고리즘 파트 저장소 [swacademy-mySPiKE-mainproject](https://github.com/whistillage/swacademy-mySPiKE-mainproject)에서 한다. 설계는 「SPiKE 추천 서빙 설계서」(`docs/`)를 따른다.

## 구조

```
mySPiKE-serving/
├── serving/
│   ├── bundle.py        serving bundle: read and check (design ch. 3)
│   └── recommender.py   the harness: scores, purchased items left out, top n, self-check (design ch. 4)
├── recommend.py         check a bundle / show a user's recommendations from the command line
├── tests/               pytest (fake_bundle.py: a tiny bundle for the tests)
└── docs/                design documents (PDF)
```

명세(`spec.py`, `rules.py`, `check_spec.py`, `specs/`)는 Step 8-5, MCP 서버(`mcp_server.py`, `configs/serve.json`)는 8-6에서 더한다 (설계서 7.2절).

## 환경

Python 3.10 이상, `numpy` (`requirements.txt`). GPU와 torch는 필요 없다 (계산은 내적과 정렬뿐).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -m pytest
```

## 서빙 묶음

mySPiKE의 `tools/export_embeddings.py`가 학습 하나에서 만드는 `<학습 폴더>/export/` 폴더다 (`formatVersion` 2). 벡터, ID, 사용자별 산 상품, 데이터 명세서 형식의 속성 파일, 확인용 `sample_scores.csv`, 이들의 해시를 적은 `manifest.json`이 들어 있다 (설계서 3.1절). 두 저장소는 `~/Github_Projects/` 아래에 나란히 둔다고 본다.

## 사용

```bash
# 묶음 확인: 파일 해시, 행 수, 구매·지식 그래프의 ID, 자체 점검 (sample_scores.csv의 상위 상품과 점수를 다시 계산해 같은지)
python recommend.py ../mySPiKE/data/<domain>/train/<YYYYMMDD-HHMMSS>_spike/export
#   통과하면 담긴 것(데이터, 모델, 사용자·상품 수)을 보여 준다. 묶음을 읽을 때마다 같은 확인을 한다

# 한 사용자의 추천 (데이터셋에 있는 사용자 ID. 지금은 규칙 없이 점수 순서, 산 상품은 뺌)
python recommend.py <묶음 폴더> <user_id> [-n 10] [--json]
#   -n: 1 ~ 100. --json: MCP 도구가 돌려줄 모양 (설계서 6.2절)
#   종료 코드: 0 완료 / 2 요청 오류 (데이터에 없는 사용자, 범위 밖 n) / 3 묶음 오류 (확인 실패)
```

## 문서 (`docs/`)

| 문서 | 내용 |
|---|---|
| SPiKE_추천_서빙_설계서 | Step 8 설계: 서빙 묶음, 추천 계산과 규칙, 명세 형식, MCP 서버, 구현 스텝 |
