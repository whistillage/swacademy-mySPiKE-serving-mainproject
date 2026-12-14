# SPiKE 서버 이미지: MCP 서버(mcp_server.py)와 A2A 에이전트(a2a_server.py)가 한 이미지를 쓴다.
# 학습 묶음(데이터)과 접근 키(configs/keys.json)는 이미지에 넣지 않는다. 켤 때 연결한다:
#   /data                      학습 묶음이 있는 폴더 (SPIKE_DATA_ROOT)
#   /app/configs/keys.json     사이트 접근 키 (읽기 전용으로 연결)
# 켜는 법은 mySPiKE-demo 저장소의 compose.yaml 에 있다.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 SPIKE_DATA_ROOT=/data
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd --create-home spike
USER spike

EXPOSE 9301 9302
CMD ["python", "mcp_server.py", "--transport", "http", "--host", "0.0.0.0", "--port", "9301"]
