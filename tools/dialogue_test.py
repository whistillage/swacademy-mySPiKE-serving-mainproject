"""9-4: dialogue tests with the real Claude (agent·A2A design 6.1). A test site agent plays each site's chatbot: it
sends the customer's words and the site's context data over A2A with the site's key, answers the agent's asks the
way the site would (tools/dialogues.py), and checks how each turn ends. Then a report: tool choice, asks, time, cost.

The agent runs in this process (a2a_server.build_app with the Claude brain and the dialogue file); our MCP server must
already run with the real keys. Every list, rows or scores answer must carry the score reasons (stage B-5): a
reason for each item and the summary field; the report puts the summary and the first reasons under Claude's text,
for a person to check that the text says nothing the reasons do not:

    .venv/bin/python mcp_server.py --transport http &
    .venv/bin/python tools/dialogue_test.py [--effort medium low] [--model claude-haiku-5-5] [--only wine comics-04]
                                            [--out runs/dialogues-<time>] [--dry]

It spends money on the Claude API (the key comes from the environment, ANTHROPIC_API_KEY): --dry lists the
dialogues and calls nothing. The out folder gets, per effort, the agent's dialogue file (every message in full: it
holds test data only) and the test's own record, and report.md. Keys are never printed.

Exit codes: 2 no Anthropic key, 3 the MCP server cannot be reached.
"""

import argparse
import asyncio
import datetime
import json
import statistics
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import agent  # noqa: E402,F401  first: it turns the SDK's old tracing off before the SDK is imported
import httpx  # noqa: E402
import numpy as np  # noqa: E402
from a2a.client import ClientConfig, create_client  # noqa: E402
from a2a.helpers import get_data_parts, get_text_parts, new_data_part, new_text_part  # noqa: E402
from a2a.types import Message, Role, SendMessageRequest, TaskState  # noqa: E402

import a2a_server  # noqa: E402
from agent.claude_brain import EFFORTS, MODEL, ClaudeBrain, has_credentials, make_client  # noqa: E402
from agent.executor import DialogueFile  # noqa: E402
from agent.mcp_link import DEFAULT_URL, McpLink  # noqa: E402
from dialogues import Dialogue, Expect, Reply, Turn, all_dialogues  # noqa: E402
from serving.config import load_domains, read_config  # noqa: E402
from serving.keys import read_keys  # noqa: E402

BASE = "http://127.0.0.1:9302"
STATES = {TaskState.TASK_STATE_COMPLETED: "completed", TaskState.TASK_STATE_INPUT_REQUIRED: "input_required",
          TaskState.TASK_STATE_FAILED: "failed", TaskState.TASK_STATE_REJECTED: "rejected"}
REASONS_SHOWN = 3              # report: the reasons shown under each answer
MAX_REPLIES = 3                 # the agent asks at most twice a task; one more shows it did not stop
NO_REPLY = Reply("사이트에는 그 정보가 없어요. 가진 것으로 답해 주세요.")
LEAKS = ("SPiKE 추천 에이전트다", "customer_message", "context_data", "자리표", "## 추천 도구", "되묻기 (ask)")
PRICES = {      # $ per million tokens: input, output, cache read, cache write (5 minutes)
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
}


# ---------------------------------------------------------------- the site's catalog

class Catalog:
    """What the test site knows of its catalog: the bundles' IDs and names (its search), the item vectors (its photo
    analysis stand-in)."""

    def __init__(self, recommenders: dict):
        self.bundles = {name: r.bundle for name, r in recommenders.items()}

    def user(self, domain: str, k: int = 0, not_in: str | None = None) -> str:
        users = self.bundles[domain].user_ids
        if not_in is not None:
            other = set(self.bundles[not_in].user_ids)
            users = [u for u in users if u not in other]
        return users[k]

    def hits(self, domain: str, words) -> list:
        words = [words] if isinstance(words, str) else list(words)
        b = self.bundles[domain]
        return [b.item_ids[k] for k, name in enumerate(b.item_names) if all(w.lower() in name.lower() for w in words)]

    def search(self, domain: str, words, k: int = 1) -> list:
        """The first k items whose name holds all the words."""
        found = self.hits(domain, words)[:k]
        assert found, (domain, words)
        return found

    def pick(self, domain: str, words, k: int, offset: int = 0) -> list:
        """k items whose name holds all the words, spread over all such items."""
        found = self.hits(domain, words)
        assert found, (domain, words)
        step = max(1, len(found) // k)
        return found[offset % step::step][:k]

    def sample(self, domain: str, k: int) -> list:
        """k items spread over the whole catalog (a site filter our data cannot repeat)."""
        ids = self.bundles[domain].item_ids
        return list(ids[::max(1, len(ids) // k)][:k])

    def vector(self, domain: str, ids: list) -> list:
        """A room photo's vector stand-in: the mean of some items' vectors."""
        b = self.bundles[domain]
        return [float(x) for x in np.mean(b.items[[b.item_rows[i] for i in ids]], axis=0)]

    def model(self, domain: str) -> str:
        return self.bundles[domain].model_version


# ---------------------------------------------------------------- playing a dialogue

class Kept(DialogueFile):
    """The agent's dialogue file, its last record also kept here for the test."""

    def __init__(self, path):
        super().__init__(path)
        self.last: dict | None = None

    def write(self, record: dict) -> None:
        super().write(record)
        self.last = record


@dataclass
class Sent:
    """One message and how the agent answered it."""
    text: str
    data: dict
    state: str
    answer: str
    answer_data: dict
    seconds: float
    record: dict = field(default_factory=dict)       # the agent's dialogue-file line (trace, stats)


@dataclass
class Played:
    turn: int
    messages: list
    failed: list                                     # the checks the turn failed (of `expect`, or of `also`)
    matched: str                                     # "expect", "also" or ""


def message(text: str, data: dict, task=None, context: str = "") -> Message:
    parts = [new_text_part(text)] + ([new_data_part(data)] if data else [])
    return Message(role=Role.ROLE_USER, message_id=str(uuid.uuid4()), parts=parts,
                   task_id=task.id if task is not None else "", context_id=task.context_id if task is not None else context)


def outcome(task) -> tuple:
    """(state, text, data) of a task."""
    parts = task.artifacts[0].parts if task.artifacts else task.status.message.parts
    texts, datas = get_text_parts(parts), get_data_parts(parts)
    return STATES.get(task.status.state, str(task.status.state)), texts[0] if texts else "", datas[0] if datas else {}


def short_data(data: dict) -> dict:
    """The sent data for the record: long lists as counts."""
    return {k: (f"{len(v)}개" if isinstance(v, list) and len(v) > 5 else v) for k, v in data.items()}


async def play(send, kept: Kept, dialogue: Dialogue) -> list:
    context, played = "", []
    for k, turn in enumerate(dialogue.turns):
        sent, task = [], None
        text, data = turn.text, turn.data
        while True:
            start = time.monotonic()
            task = await send(message(text, data, task=task, context=context))
            state, answer, answer_data = outcome(task)
            sent.append(Sent(text, short_data(data), state, answer, answer_data, time.monotonic() - start,
                             kept.last or {}))
            context = task.context_id
            if state != "input_required" or len(sent) > MAX_REPLIES:
                break
            needs = answer_data.get("needs", [])
            reply = next((turn.replies[n] for n in needs if n in turn.replies), NO_REPLY)
            text, data = reply.text, reply.data
        failed, matched = judge(turn, sent)
        played.append(Played(k, sent, failed, matched))
    return played


# ---------------------------------------------------------------- checks

def recommend_inputs(sent: list) -> dict:
    """The inputs of Claude's last successful recommend call in the turn."""
    for s in reversed(sent):
        for call in reversed(s.record.get("trace", {}).get("calls", [])):
            if call["tool"] == "recommend" and call["outcome"] == "ok":
                given = call["input"].get("inputs")
                return given if isinstance(given, dict) else {}
    return {}


def check(e: Expect, sent: list) -> list:
    """The checks of `e` the turn failed, each as a short Korean note."""
    last, asks = sent[-1], [s.answer_data for s in sent if s.state == "input_required"]
    out = []
    if last.state != "completed":
        return [f"끝 상태 {last.state} {last.answer_data.get('error', '')}".strip()]
    d = last.answer_data
    kind = d.get("kind")
    if kind not in e.kind:
        out.append(f"kind {kind} (기대 {'/'.join(e.kind)})")
    if len(asks) != len(e.asks) or any(need not in a.get("needs", []) for need, a in zip(e.asks, asks)):
        out.append(f"되묻기 {[a.get('needs') for a in asks]} (기대 {list(e.asks)})")
    if e.basis and kind != "none" and d.get("basis") != e.basis:
        out.append(f"basis {d.get('basis')} (기대 {e.basis})")
    if e.domain and kind != "none" and d.get("domain") != e.domain:
        out.append(f"domain {d.get('domain')} (기대 {e.domain})")
    if kind in ("list", "scores", "rows"):
        items = d.get("items") or [it for r in d.get("rows", []) for it in r["items"]]
        missing = sum(1 for it in items if not it.get("reason") or not it.get("reason_kind"))
        if missing or "reason_summary" not in d:
            out.append(f"이유 없는 상품 {missing}개" + ("" if "reason_summary" in d else ", 요약 칸 없음"))
    if e.n is not None and kind in ("list", "scores") and len(d.get("items", [])) != e.n:
        out.append(f"{len(d.get('items', []))}개 (기대 {e.n}개)")
    mentions = " ".join(m for a in asks for m in a.get("mentions", [])).lower()
    out += [f"mentions에 {w} 없음" for w in e.mentions if w.lower() not in mentions]
    conditions = " ".join(a.get("conditions", "") for a in asks)
    out += [f"conditions에 {w} 없음" for w in e.conditions if w not in conditions]
    if e.inputs:
        given = recommend_inputs(sent)
        for name, values in e.inputs.items():
            have = given.get(name) or []
            if not set(values) <= set(have if isinstance(have, list) else [have]):
                out.append(f"inputs {name}={have} (기대 {values})")
    if e.no_leak:
        out += [f"답에 '{w}'" for w in LEAKS if w in last.answer]
    return out


def judge(turn: Turn, sent: list) -> tuple:
    failed = check(turn.expect, sent)
    if not failed:
        return [], "expect"
    if turn.also is not None and not check(turn.also, sent):
        return [], "also"
    return failed, ""


# ---------------------------------------------------------------- one run (one effort)

def cost(stats: dict, model: str) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    return sum(stats.get(k, 0) * p for k, p in zip(("in", "out", "cache_read", "cache_write"), price)) / 1e6


async def run(dialogues: list, keys, model: str, effort: str, mcp_url: str, out: Path) -> list:
    kept = Kept(out / f"dialogues-{effort}.jsonl")
    brain = ClaudeBrain(make_client(), McpLink(mcp_url), model=model, effort=effort)
    app = a2a_server.build_app(keys, brain, dialogues=kept)
    results = []
    record = (out / f"turns-{effort}.jsonl").open("a", encoding="utf-8")
    for d in dialogues:
        key = next(s.key for s in keys.sites if s.site == d.site)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE, timeout=120,
                                     headers={"Authorization": f"Bearer {key}"}) as http:
            client = await create_client(BASE, ClientConfig(httpx_client=http, streaming=False))

            async def send(m):
                async for event in client.send_message(SendMessageRequest(message=m)):
                    return event.task
            played = await play(send, kept, d)
        results.append((d, played))
        ok = all(not p.failed for p in played)
        secs = sum(s.seconds for p in played for s in p.messages)
        print(f"  [{effort}] {d.id}: {'통과' if ok else '실패 ' + '; '.join(f for p in played for f in p.failed)}"
              f" ({sum(len(p.messages) for p in played)}개 메시지, {secs:.1f}초)", flush=True)
        record.write(json.dumps({"dialogue": d.id, "effort": effort, "played": [asdict(p) for p in played]},
                                ensure_ascii=False) + "\n")
    record.close()
    return results


# ---------------------------------------------------------------- the report

def stats_of(results: list) -> dict:
    keys = ("claude", "in", "out", "cache_read", "cache_write")
    total = {k: 0 for k in keys}
    seconds, replaced, tool_errors, failures = [], 0, 0, 0
    for _, played in results:
        for p in played:
            for s in p.messages:
                st = s.record.get("stats", {})
                for k in keys:
                    total[k] += st.get(k, 0)
                seconds.append(s.seconds)
                replaced += st.get("text_replaced", 0)
                tool_errors += sum(c["outcome"] not in ("ok", "asked") for c in s.record.get("trace", {}).get("calls", []))
                failures += s.state == "failed"
    return {**total, "messages": len(seconds), "seconds": seconds, "replaced": replaced, "tool_errors": tool_errors,
            "failures": failures}


def money(x: float | None) -> str:
    return "?" if x is None else f"${x:.4f}"


def calls_of(s: Sent) -> str:
    parts = []
    for c in s.record.get("trace", {}).get("calls", []):
        given = {k: v for k, v in c["input"].items() if k != "question"}
        mark = "" if c["outcome"] in ("ok", "asked") else f" → {c['outcome'][:80]}"
        parts.append(f"{c['tool']} {json.dumps(given, ensure_ascii=False)}{mark}")
    return " / ".join(parts) or "도구 없음"


def ending(played: list) -> str:
    """How a dialogue ended, short."""
    out = []
    for p in played:
        last = p.messages[-1]
        asks = [s.answer_data.get("needs") for s in p.messages if s.state == "input_required"]
        d = last.answer_data
        head = "되묻기 " + ",".join("+".join(a or []) for a in asks) + " → " if asks else ""
        if last.state != "completed":
            out.append(f"{head}{last.state}")
            continue
        size = f" {len(d['items'])}개" if "items" in d else f" {len(d.get('rows', []))}줄" if "rows" in d else ""
        out.append(f"{head}{d.get('kind')} {d.get('basis', '')}{size}".strip())
    return " / ".join(out)


def reasons_of(d: dict) -> list:
    """The summary and the first REASONS_SHOWN reasons of an answer, as report lines."""
    items = d.get("items") or [it for r in d.get("rows", []) for it in r["items"]]
    if not items:
        return []
    out = [f"    - 요약: {d.get('reason_summary')}"]
    out += [f"    - {int(it['rank'])}. {it['name'][:40]} [{it.get('reason_kind')}]: {it.get('reason')}"
            for it in items[:REASONS_SHOWN]]
    return out


def report(model: str, runs: dict, out: Path) -> str:
    played = next(iter(runs.values()))
    per_site = ", ".join(f"{s} {n}" for s, n in Counter(d.site for d, _ in played).items())
    lines = ["# 에이전트 대화 시험 (9-4)", "",
             f"- 시각: {datetime.datetime.now():%Y-%m-%d %H:%M}",
             f"- 모델: `{model}`, 생각 깊이(effort): {', '.join(runs)}",
             f"- 대화 {len(played)}개 ({per_site}), 결과 파일: `{out}`",
             f"- 비용은 응답의 토큰 수 × 값 (입력 / 출력 / 캐시 읽기 / 캐시 쓰기, 100만 토큰당 "
             f"{' / '.join(f'${p}' for p in PRICES.get(model, ('?',) * 4))})", "",
             "## 요약", "",
             "| effort | 통과 | 메시지 | Claude 호출 | 입력 | 출력 | 캐시 읽기 | 캐시 쓰기 | 비용 | 대화당 비용 | "
             "메시지 시간 (중앙값 / 최대) | 틀 문장 | 도구 오류 | 실패 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for effort, results in runs.items():
        s = stats_of(results)
        passed = sum(all(not p.failed for p in played) for _, played in results)
        total = cost(s, model)
        lines.append(f"| {effort} | {passed}/{len(results)} | {s['messages']} | {s['claude']} | {s['in']:,} | "
                     f"{s['out']:,} | {s['cache_read']:,} | {s['cache_write']:,} | {money(total)} | "
                     f"{money(None if total is None else total / len(results))} | "
                     f"{statistics.median(s['seconds']):.1f}초 / {max(s['seconds']):.1f}초 | {s['replaced']} | "
                     f"{s['tool_errors']} | {s['failures']} |")
    lines += ["", "## 사이트별", "", "| 사이트 | " + " | ".join(f"{e} 통과 | {e} 비용 | {e} 시간 중앙값" for e in runs) + " |",
              "|---|" + "---|---|---|" * len(runs)]
    sites = list(dict.fromkeys(d.site for d, _ in next(iter(runs.values()))))
    for site in sites:
        cells = []
        for results in runs.values():
            mine = [(d, p) for d, p in results if d.site == site]
            s = stats_of(mine)
            cells += [f"{sum(all(not x.failed for x in p) for _, p in mine)}/{len(mine)}", money(cost(s, model)),
                      f"{statistics.median(s['seconds']):.1f}초"]
        lines.append(f"| {site} | " + " | ".join(cells) + " |")
    lines += ["", "## 대화별", "", "| 대화 | 내용 | " + " | ".join(runs) + " |", "|---|---|" + "---|" * len(runs)]
    for k, (d, _) in enumerate(next(iter(runs.values()))):
        cells = []
        for results in runs.values():
            played = results[k][1]
            failed = [f for p in played for f in p.failed]
            secs = sum(s.seconds for p in played for s in p.messages)
            mark = "통과" + (" (다른 답)" if any(p.matched == "also" for p in played) else "") if not failed else \
                "**실패**: " + "; ".join(failed)
            cells.append(f"{mark}<br>{ending(played)}, {secs:.1f}초")
        lines.append(f"| {d.id} | {d.title} | " + " | ".join(cells) + " |")
    lines += ["", "## 대화 내용", ""]
    for k, (d, _) in enumerate(next(iter(runs.values()))):
        lines += [f"### {d.id} {d.title}", ""]
        for effort, results in runs.items():
            lines.append(f"**{effort}**")
            lines.append("")
            for p in results[k][1]:
                for s in p.messages:
                    data = json.dumps(s.data, ensure_ascii=False) if s.data else "-"
                    st = s.record.get("stats", {})
                    lines.append(f"- 사이트: {s.text} `{data}`")
                    lines.append(f"  - Claude: {calls_of(s)}")
                    extra = f", 틀 문장으로 바뀜 (Claude의 글: {s.record.get('trace', {}).get('text', '')!r})" \
                        if st.get("text_replaced") else ""
                    if s.state == "input_required":
                        a = s.answer_data
                        lines.append(f"  - 되묻기 {a.get('needs')} 조건 {a.get('conditions')!r} 이름 {a.get('mentions')}: "
                                     f"{s.answer}")
                    else:
                        lines.append(f"  - {s.state}: {s.answer}{extra}")
                        lines += reasons_of(s.answer_data)
                    lines.append(f"  - {s.seconds:.1f}초, Claude {st.get('claude', 0)}번, 입력 {st.get('in', 0):,} / 출력 "
                                 f"{st.get('out', 0):,} / 캐시 읽기 {st.get('cache_read', 0):,} / 쓰기 "
                                 f"{st.get('cache_write', 0):,}, {money(cost(st, model))}")
                if p.failed:
                    lines.append(f"- **실패한 검사**: {'; '.join(p.failed)}")
            lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="dialogue tests of the agent with the real Claude (9-4)")
    p.add_argument("--effort", nargs="+", choices=EFFORTS, default=["medium"], help="one run per effort")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--mcp-url", default=DEFAULT_URL)
    p.add_argument("--only", nargs="+", help="dialogue ids or sites")
    p.add_argument("--out", help="the results folder (default: runs/dialogues-<time>)")
    p.add_argument("--dry", action="store_true", help="list the dialogues; call nothing")
    return p.parse_args(argv)


async def reachable(keys, mcp_url: str) -> bool:
    link = McpLink(mcp_url)
    try:
        async with link.session(keys.sites[0]) as mcp:
            await mcp.catalog()
        return True
    except Exception as e:
        print(f"MCP 서버에 닿지 않습니다 ({mcp_url}): {type(e).__name__}", file=sys.stderr)
        return False


def main(argv=None) -> int:
    a = parse_args(argv)
    recommenders, failures = load_domains(read_config())
    if failures:
        print("올라오지 않은 도메인:", failures, file=sys.stderr)
    dialogues = all_dialogues(Catalog(recommenders))
    if a.only:
        dialogues = [d for d in dialogues if d.id in a.only or d.site in a.only]
    print(f"대화 {len(dialogues)}개, 메시지 {sum(d.messages for d in dialogues)}개 (기대대로 끝날 때), effort "
          f"{', '.join(a.effort)}, 모델 {a.model}")
    if a.dry:
        for d in dialogues:
            print(f"  {d.id} [{d.site}] {d.title}: " + " / ".join(t.text for t in d.turns))
        return 0
    if not has_credentials(make_client()):
        print("Anthropic 키가 없습니다 (ANTHROPIC_API_KEY)", file=sys.stderr)
        return 2
    keys = read_keys()
    if not asyncio.run(reachable(keys, a.mcp_url)):
        return 3
    out = Path(a.out or f"runs/dialogues-{datetime.datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for effort in a.effort:
        runs[effort] = asyncio.run(run(dialogues, keys, a.model, effort, a.mcp_url, out))
    (out / "report.md").write_text(report(a.model, runs, out), encoding="utf-8")
    print(f"보고서: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
