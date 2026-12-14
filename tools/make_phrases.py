"""Make the Korean phrases the score reasons quote (stage B-2, 「SPiKE 추천 이유 설명 설계서」 5.2), with Claude Haiku
5.5 over the Message Batches API.

    python tools/make_phrases.py <domain>                            -> <run>/phrases/ (next to the bundle's export/)
    python tools/make_phrases.py <domain> --sample 40 --out <folder>  a seeded sample of items, to read and to price
    python tools/make_phrases.py <domain> --dry                        count what would be sent, send nothing

The domain is a name in configs/serve.json; its bundle's manifest names the profile its model trained on
(mySPiKE data/<domain>/profile/<version>/llm/item_llm_profiles.jsonl, English, one text per item row, which Haiku
wrote from raw/item_raw_profiles.jsonl: the listing's facts, then up to 5 reviews, marked by review_spans). Each
request carries both, so Haiku can tell where a sentence came from. Writes:

    item_phrases.jsonl  one line per item: {"item": row, "item_id", "sentences": [{"en", "source", "source_ko", "ko",
                        "rejected", "aux", "aux_model", "check"}]}. Every sentence of the profile, in order.
                        source = where the sentence came from (SOURCES): listing (the product data), reviews, both,
                        or inferred (the profile writer's judgment, e.g. who it suits). ko = a short Korean phrase for
                        a card (해요체, about 40 characters) that opens with its source's words (OPENERS), so a reader
                        sees the basis; null when a check failed (check names it; rejected keeps what Haiku wrote, for
                        review). aux = the item's own
                        attributes (aux ids) whose name the sentence contains (whole words, any case): the ones a
                        reason may quote it for. aux_model = the ones Haiku marked, kept to compare
    aux_names_ko.csv    aux_id, name, aux_type, name_ko, kept, check: every aux value. Names of people, brands,
                        wineries, product lines, series and publishers keep their spelling (kept 1, PROPER_TYPES);
                        the rest get the usual Korean term
    relations_ko.csv    relation, name_ko (a label, e.g. 품종), summary_ko (fits "이번 추천은 주로 ___ 취향을 따라 골랐어요")
    review.md           30 seeded sentences and every changed aux name, for a person to read
    manifest.json       the bundle and profile hashes, the model and settings, requests, usage and cost, check counts,
                        file hashes

A judgment written "상품 정보와 후기로 보면" for an item without reviews gets the opener "상품 정보로 보면" (the
listing was all there was to judge from; counted under checks.fixes).
Checks (a failed one leaves ko or name_ko empty, the card then goes without it): the first three words Haiku copied
are the sentence's (else misaligned: a phrase moved between sentences), a known source (reviews or both
only for an item with reviews), the phrase opens with its source's words, Korean letters present, length, every
number in the Korean is in the English (as digits, or 1 to 12 as a word), every word in Latin letters is in the
English or the item's raw profile, accents aside, or is SF, DIY, LED, TV or USB (no invented names), and for
supplement no wording that claims an effect.

It spends money on the Claude API: credentials from the environment (ANTHROPIC_API_KEY, and ANTHROPIC_WORKSPACE_ID
for a key not scoped to one workspace). The batch and its results are kept in <out>.work/ until the folder is
written, so running the same command again after a stop waits for the same batch instead of paying twice.

Exit codes: 0 written (or --dry), 1 the API failed, 2 usage error (unknown domain, folder already there, no key).
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = "claude-haiku-5-5"
PRICE = (0.10, 0.50)                  # $ per million input / output tokens (Claude Haiku 5.5, prompts up to 100K)
BATCH_DISCOUNT = 0.5                  # the Batches API bills half
EFFORT = "low"
MAX_TOKENS = 16000
FORMAT_VERSION = 1
ITEMS_PER_REQUEST, SENTENCES_PER_REQUEST, CHARS_PER_REQUEST = 12, 50, 60000
AUX_PER_REQUEST = 100
MAX_KO, MAX_NAME_KO = 70, 30          # longest Korean phrase (with its opening words) / aux name that passes
SOURCES = {"listing": "상품 정보", "reviews": "구매 후기", "both": "상품 정보와 후기", "inferred": "설명 글의 판단"}
OPENERS = {"listing": "상품 정보에 따르면", "reviews": "후기에 따르면", "both": "상품 정보와 후기에 따르면",
           "inferred": "상품 정보와 후기로 보면"}
INFERRED_NO_REVIEWS = "상품 정보로 보면"      # the judgment's opener for an item without reviews


def openers(source: str, has_reviews: bool) -> tuple:
    """The words a phrase from this source may start with: a judgment names what it was judged from, the listing
    alone or (only for an item with reviews) the listing and the reviews."""
    if source == "inferred":
        return (OPENERS["inferred"], INFERRED_NO_REVIEWS) if has_reviews else (INFERRED_NO_REVIEWS,)
    return (OPENERS[source],)
REVIEW_SENTENCES = 30
POLL_SECONDS = 30
ROUNDS = 2                            # one more batch for the requests that failed in the first
SEED = 7
SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')           # mySPiKE tools/explain_measure.py's sentence split
PROPER_TYPES = {"winery", "person", "franchise", "publisher", "brand", "product_line", "brand_form", "product_family"}
HANGUL = re.compile(r"[가-힣]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
LATIN = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'’&.\-]*[A-Za-zÀ-ÿ0-9]")
CLAIM = re.compile(r"치료|예방|완치|효능|효과가 있|효과적|낫게|낫는|낫습|보장")     # supplement: no effect claims
ABBREVIATIONS = {"sf", "diy", "led", "tv", "usb"}       # Latin words a Korean phrase may use for English words
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
                "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "single": "1", "double": "2", "twice": "2"}
SHOP = {"wine": "wine", "comics": "comics and manga", "supplement": "dietary supplement",
        "interior_dining": "tableware and dining", "interior_room": "furniture and home decor"}
PARENS = re.compile(r"\s*\([^)]*\)\s*$")

ITEM_SYSTEM = """You turn the English sentences of product descriptions into short Korean phrases for recommendation \
cards in a Korean {shop} shop. Each item comes with the material its description was written from: "listing" (the \
product data) and "reviews" (customer reviews, may be empty).
First decide the sentence's source:
- "listing": what it says is in the listing
- "reviews": what it says comes from the reviews (also when the sentence does not say "reviewers")
- "both": it combines listing facts with what reviews say
- "inferred": it is in neither, but the writer's own judgment or advice, e.g. who the product suits or what a buyer \
should check
Then write one Korean phrase that starts with the opening words of its source, so a customer sees the basis:
- listing: "상품 정보에 따르면 ..." / reviews: "후기에 따르면 ..." (예: "후기에 따르면 무거운 기기는 잘 고정되지 않는다는 \
평이 있어요") / both: "상품 정보와 후기에 따르면 ..." / inferred: "상품 정보와 후기로 보면 ..." (or \
"상품 정보로 보면 ..." when the item's reviews are empty) and end it as a judgment (예: "상품 정보와 후기로 보면 국수를 \
즐기는 분께 어울릴 것 같아요")
- ONE short sentence of 30 to 55 Korean characters with the opening words, never more than 65: keep only the \
sentence's single main point and leave out lists, examples and side details (예: "A set of ten palm wood long-handle \
drink spoons with a natural, dark-wood finish, suited for stirring cocktails, coffee and tea." -> "상품 정보에 따르면 \
짙은 나무 마감의 긴 손잡이 음료 스푼 세트예요")
- polite 해요체 ending (예: "~예요", "~해요"); state what the source says, never give the customer advice of your own
- only what the sentence says, never add a fact
- never write the product's own name or title (the card shows it); describe it ("이 제품은" is not needed)
- a number only where the sentence writes it in digits, exactly as written; never turn words into numbers \
("made entirely from" is not "100%", "four-panel" is not "4컷")
- names of people, brands, wineries, product lines, series and publishers in their original spelling (Latin letters), \
never translated or transliterated
- every other word in Korean: grape varieties (예: Merlot -> 메를로), regions, countries, colors, materials, styles, \
genres, ingredients, foods{extra}
For each sentence also copy its first three words exactly as "start" (예: "Reviewers describe it"), so the \
phrase stays with its own sentence: never move content from one sentence to another.
Also list which of the item's numbered attributes the sentence mentions (their numbers; an empty list if none).
Answer for every item and every sentence number you are given."""
SUPPLEMENT_EXTRA = """
- this is a dietary supplement: never claim an effect. Write what it is marketed, labeled or intended for (예: "상품 \
정보에 따르면 관절 건강용으로 나온 제품이에요"), never that it treats, prevents, cures, improves or works for anything"""
AUX_SYSTEM = """You give the usual short Korean term (a few words) for attribute values of products in a Korean {shop} \
shop, as a Korean shop would label them (예: "high acidity" -> "높은 산도", "Bamboo" -> "대나무", "Area Rugs" -> \
"러그"). Keep numbers exactly. Place names in the usual Korean spelling. Answer for every number you are given."""
REL_SYSTEM = """You name the relations of a product knowledge graph of a Korean {shop} shop in Korean. For each relation \
give name_ko, a short label (예: "품종", "산지", "브랜드"), and summary_ko, a short noun that fits the sentence \
"이번 추천은 주로 ___ 취향을 따라 골랐어요" (often the same as the label). Answer for every number you are given."""


def obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


ITEM_SCHEMA = obj({"items": {"type": "array", "items": obj({
    "item": {"type": "integer"},
    "sentences": {"type": "array", "items": obj({"i": {"type": "integer"}, "start": {"type": "string"},
                                                  "source": {"type": "string", "enum": list(SOURCES)},
                                                  "ko": {"type": "string"},
                                                  "mentions": {"type": "array", "items": {"type": "integer"}}})}})}})
AUX_SCHEMA = obj({"names": {"type": "array", "items": obj({"n": {"type": "integer"}, "ko": {"type": "string"}})}})
REL_SCHEMA = obj({"relations": {"type": "array", "items": obj({"n": {"type": "integer"}, "name_ko": {"type": "string"},
                                                               "summary_ko": {"type": "string"}})}})


class UsageError(Exception):
    pass


class ApiError(Exception):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sentences(text: str) -> list:
    return [s for s in SPLIT.split(text.strip()) if s]


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- the domain's data

class Domain:
    """The bundle's items, aux values, item -> aux links and relations, and the profile texts by item row."""

    def __init__(self, name: str, bundle: Path):
        self.name, self.bundle = name, bundle
        if not (bundle / "manifest.json").is_file():
            raise UsageError(f"번들이 없습니다: {bundle}")
        self.manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        version = self.manifest["source"]["profileVersion"]
        self.profile = bundle.parents[2] / "profile" / version / "llm" / "item_llm_profiles.jsonl"
        if not self.profile.is_file():
            raise UsageError(f"상품 프로필이 없습니다: {self.profile}")
        self.item_ids = (bundle / "item_ids.txt").read_text(encoding="utf-8").splitlines()
        self.auxs = read_csv(bundle / "auxs.csv")
        self.aux_by_id = {a["aux_id"]: a for a in self.auxs}
        self.relations = read_csv(bundle / "relations.csv")
        row_of = {iid: n for n, iid in enumerate(self.item_ids)}
        self.item_aux = {}                       # item row -> its aux ids, in kg.csv order
        for r in read_csv(bundle / "kg.csv"):
            if r["head_type"] == "item" and r["tail_type"] == "aux" and r["tail"] in self.aux_by_id:
                self.item_aux.setdefault(row_of[r["head"]], []).append(r["tail"])
        self.texts = {}
        with open(self.profile, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    self.texts[int(o["item_idx"])] = o["text"]
        self.raw_file = self.profile.parents[1] / "raw" / "item_raw_profiles.jsonl"
        if not self.raw_file.is_file():
            raise UsageError(f"상품 원재료 프로필이 없습니다: {self.raw_file}")
        self.raw = {}                            # item row -> {"listing": text, "reviews": [text, ...]}
        with open(self.raw_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    self.raw[int(o["item_idx"])] = split_raw(o["text"], o.get("review_spans") or [])
        self.shop = SHOP.get(name, name.replace("_", " "))

    def has_reviews(self, item: int) -> bool:
        return bool(self.raw.get(item, {}).get("reviews"))

    def own_aux(self, item: int) -> list:
        return list(dict.fromkeys(self.item_aux.get(item, [])))


REVIEWS_LEAD = re.compile(r"\s*Some users say:\s*'?$")       # the raw profile's lead before its first review


def split_raw(text: str, spans: list) -> dict:
    """A raw profile as the listing part (the text before the first review, without the "Some users say:" lead) and
    the reviews (the review_spans)."""
    start = min((s for s, _ in spans), default=len(text))
    listing = REVIEWS_LEAD.sub("", text[:start].rstrip()).strip()
    return {"listing": listing, "reviews": [text[s:e].strip() for s, e in spans]}


def name_pattern(name: str):
    """A whole-word, any-case pattern for an aux name, without a trailing "(Country)" (wine regions, wineries)."""
    core = PARENS.sub("", name).strip()
    if len(core) < 2:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(core) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def mentioned(sentence: str, aux_ids: list, aux_by_id: dict, patterns: dict) -> list:
    out = []
    for a in aux_ids:
        if a not in patterns:
            patterns[a] = name_pattern(aux_by_id[a]["name"])
        if patterns[a] is not None and patterns[a].search(sentence):
            out.append(a)
    return out


# ---------------------------------------------------------------- requests

def params(system: str, content: dict, schema: dict) -> dict:
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": {"type": "disabled"},
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}},
            "system": system, "messages": [{"role": "user", "content": json.dumps(content, ensure_ascii=False)}]}


def build_requests(dom: Domain, items: list, aux_ids: list) -> list:
    """[(custom_id, params)]: the items' sentences in groups, the aux names to translate, the relations."""
    extra = SUPPLEMENT_EXTRA if dom.name == "supplement" else ""
    system = ITEM_SYSTEM.format(shop=dom.shop, extra=extra)
    out, group, count, chars = [], [], 0, 0

    def flush():
        nonlocal group, count, chars
        if group:
            out.append((f"items-{len(out):05d}", params(system, {"items": group}, ITEM_SCHEMA)))
        group, count, chars = [], 0, 0

    for item in items:
        sents = sentences(dom.texts[item])
        if not sents:
            continue
        raw = dom.raw.get(item, {"listing": "", "reviews": []})
        size = len(dom.texts[item]) + len(raw["listing"]) + sum(len(r) for r in raw["reviews"])
        if group and (len(group) >= ITEMS_PER_REQUEST or count + len(sents) > SENTENCES_PER_REQUEST
                      or chars + size > CHARS_PER_REQUEST):
            flush()
        attrs = [{"n": k, "name": dom.aux_by_id[a]["name"], "type": dom.aux_by_id[a]["aux_type"]}
                 for k, a in enumerate(dom.own_aux(item))]
        group.append({"item": item, "listing": raw["listing"], "reviews": raw["reviews"], "attributes": attrs,
                      "sentences": [{"i": i, "text": s} for i, s in enumerate(sents)]})
        count += len(sents)
        chars += size
    flush()
    names = [a for a in aux_ids if dom.aux_by_id[a]["aux_type"] not in PROPER_TYPES]
    for k in range(0, len(names), AUX_PER_REQUEST):
        chunk = names[k:k + AUX_PER_REQUEST]
        content = {"values": [{"n": n, "name": dom.aux_by_id[a]["name"], "type": dom.aux_by_id[a]["aux_type"]}
                              for n, a in enumerate(chunk, k)]}
        out.append((f"aux-{k // AUX_PER_REQUEST:04d}", params(AUX_SYSTEM.format(shop=dom.shop), content, AUX_SCHEMA)))
    rels = {"relations": [{"n": n, "relation": r["relation"], "head": r["head_type"], "tail": r["tail_type"],
                           "sentence": r["sentence"]} for n, r in enumerate(dom.relations)]}
    out.append(("rel-0000", params(REL_SYSTEM.format(shop=dom.shop), rels, REL_SCHEMA)))
    return out


def pick(dom: Domain, sample: int | None) -> tuple:
    """(item rows, aux ids): every item with a profile and every aux value, or a seeded sample of items with their
    own aux values."""
    items = sorted(dom.texts)
    if sample is None:
        return items, [a["aux_id"] for a in dom.auxs]
    items = sorted(random.Random(SEED).sample(items, min(sample, len(items))))
    return items, list(dict.fromkeys(a for i in items for a in dom.own_aux(i)))


# ---------------------------------------------------------------- the batch

def make_client():
    import anthropic
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
    client = anthropic.Anthropic(default_headers={"anthropic-workspace-id": workspace} if workspace else None)
    if not any(getattr(client, k, None) for k in ("api_key", "auth_token", "credentials")):
        raise UsageError("Anthropic 키가 없습니다 (ANTHROPIC_API_KEY)")
    return client


def run_batches(client, requests: list, work: Path, log=print) -> dict:
    """custom_id -> {"text", "usage"} for every request that succeeded, after up to ROUNDS batches (a later one
    resends only the failed requests). The batch ids and the results are kept in work/ as they come, so a second
    run picks them up."""
    state_file, results_file = work / "batches.json", work / "results.jsonl"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {"batches": []}
    done = {}
    if results_file.is_file():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["custom_id"]] = r
    by_id = dict(requests)
    for round_no in range(ROUNDS):
        if round_no < len(state["batches"]):
            batch = state["batches"][round_no]
        else:
            todo = [cid for cid in by_id if cid not in done]
            if not todo:
                break
            created = client.messages.batches.create(
                requests=[{"custom_id": cid, "params": by_id[cid]} for cid in todo])
            batch = {"id": created.id, "requests": len(todo), "createdAt": now(), "downloaded": False}
            state["batches"].append(batch)
            state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
            log(f"배치 {batch['id']}: 요청 {len(todo):,}개 보냄")
        if not batch["downloaded"]:
            while True:
                b = client.messages.batches.retrieve(batch["id"])
                if b.processing_status == "ended":
                    break
                c = b.request_counts
                log(f"  {now()} 진행 중: 처리 중 {c.processing:,}, 성공 {c.succeeded:,}, 실패 {c.errored:,}")
                time.sleep(POLL_SECONDS)
            with open(results_file, "a", encoding="utf-8") as f:
                for r in client.messages.batches.results(batch["id"]):
                    if r.result.type != "succeeded":
                        continue
                    msg = r.result.message
                    text = next((blk.text for blk in msg.content if blk.type == "text"), "")
                    u = msg.usage
                    row = {"custom_id": r.custom_id, "text": text, "stop": msg.stop_reason,
                           "usage": {"in": u.input_tokens, "out": u.output_tokens,
                                     "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}}
                    done[r.custom_id] = row
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            batch["downloaded"] = True
            state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
            log(f"배치 {batch['id']} 끝: 성공 누적 {len(done):,} / {len(by_id):,}")
    return done


# ---------------------------------------------------------------- checks and files

def numbers(text: str) -> set:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def fold(text: str) -> str:
    """Lower case without accents (Talajić -> talajic)."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def check_phrase(en: str, ko: str, domain: str, source: str = "listing", has_reviews: bool = True,
                 known: str = "") -> str:
    """'ok' or what failed. A number may also be one the English writes as a word (three-capsule -> 3캡슐, 1 to 12),
    and a word in Latin letters may also come from the item's raw profile (known: its listing and reviews) or be a
    common abbreviation (SF), accents aside."""
    if source not in SOURCES or (source in ("reviews", "both") and not has_reviews):
        return "source"
    if not ko or not HANGUL.search(ko):
        return "no_korean"
    if not ko.startswith(openers(source, has_reviews)):
        return "opener"
    if len(ko) > MAX_KO:
        return "too_long"
    spelled = {NUMBER_WORDS[w] for w in WORD.findall(en.lower()) if w in NUMBER_WORDS}
    if not numbers(ko) <= numbers(en) | spelled:
        return "number"
    low, known = fold(en), fold(known)
    if any(fold(w) not in low and fold(w) not in known and w.lower() not in ABBREVIATIONS for w in LATIN.findall(ko)):
        return "name"
    if domain == "supplement" and CLAIM.search(ko):
        return "claim"
    return "ok"


WORD = re.compile(r"[A-Za-z0-9À-ÿ]+")


def same_start(en: str, start: str) -> bool:
    """Whether the words Haiku copied (two or three; any case, quotes and punctuation left out) begin the sentence:
    its phrase was written for this sentence, not moved from another."""
    words, copied = WORD.findall(en.lower()), WORD.findall(start.lower())[:3]
    return len(copied) >= min(2, len(words)) > 0 and words[:len(copied)] == copied


def check_name(name: str, ko: str) -> str:
    """'ok' or what failed. A name without Korean letters passes only as the original's own spelling (B12, GABA)."""
    if not ko:
        return "no_korean"
    if not HANGUL.search(ko) and ko.strip().lower() != name.strip().lower():
        return "no_korean"
    if len(ko) > MAX_NAME_KO:
        return "too_long"
    if numbers(ko) != numbers(name):
        return "number"
    return "ok"


def parse(text: str, stop: str | None) -> dict | None:
    if stop == "max_tokens":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def assemble(dom: Domain, items: list, aux_ids: list, requests: list, done: dict) -> dict:
    """The output rows from the results: item lines, aux rows, relation rows, and the counts of each check."""
    answers = {}                              # item row -> {sentence i: (source, ko, mentions)}
    aux_ko, rel_ko = {}, {}
    for cid, p in requests:
        r = done.get(cid)
        data = parse(r["text"], r.get("stop")) if r else None
        if data is None:
            continue
        content = json.loads(p["messages"][0]["content"])
        if cid.startswith("items-"):
            asked = {g["item"] for g in content["items"]}
            for g in data["items"]:
                if g["item"] in asked:
                    answers.setdefault(g["item"], {}).update(
                        {s["i"]: (s.get("source"), s["ko"], s["mentions"], s.get("start", "")) for s in g["sentences"]})
        elif cid.startswith("aux-"):
            names = {v["n"] for v in content["values"]}
            aux_ko.update({v["n"]: v["ko"] for v in data["names"] if v["n"] in names})
        else:
            rel_ko.update({v["n"]: v for v in data["relations"] if 0 <= v["n"] < len(dom.relations)})

    counts = {"sentences": {}, "sources": {}, "fixes": {}, "aux": {}, "relations": {}}
    bump = lambda kind, key: counts[kind].__setitem__(key, counts[kind].get(key, 0) + 1)    # noqa: E731
    lines, patterns = [], {}
    for item in items:
        own = dom.own_aux(item)
        rows = []
        for i, en in enumerate(sentences(dom.texts[item])):
            got = answers.get(item, {}).get(i)
            source, ko, marks, start = got if got else (None, None, [], "")
            reviews = dom.has_reviews(item)
            if source == "inferred" and not reviews and ko and ko.startswith(OPENERS["inferred"]):
                ko = INFERRED_NO_REVIEWS + ko[len(OPENERS["inferred"]):]    # judged from the listing: the only material
                bump("fixes", "opener")
            if not got:
                check = "missing"
            elif not same_start(en, start):
                check = "misaligned"
            else:
                raw = dom.raw.get(item, {"listing": "", "reviews": []})
                check = check_phrase(en, ko, dom.name, source, reviews, raw["listing"] + " " + " ".join(raw["reviews"]))
            bump("sentences", check)
            if source in SOURCES:
                bump("sources", source)
            rows.append({"en": en, "source": source if source in SOURCES else None,
                         "source_ko": SOURCES.get(source), "ko": ko if check == "ok" else None,
                         "rejected": None if check == "ok" else ko,
                         "aux": mentioned(en, own, dom.aux_by_id, patterns),
                         "aux_model": [own[k] for k in dict.fromkeys(marks) if isinstance(k, int) and 0 <= k < len(own)],
                         "check": check})
        lines.append({"item": item, "item_id": dom.item_ids[item], "sentences": rows})

    translated = [a for a in aux_ids if dom.aux_by_id[a]["aux_type"] not in PROPER_TYPES]
    index = {a: n for n, a in enumerate(translated)}
    aux_rows = []
    for a in aux_ids:
        row = dom.aux_by_id[a]
        if row["aux_type"] in PROPER_TYPES:
            name_ko, kept, check = row["name"], 1, "ok"
        else:
            ko = aux_ko.get(index[a])
            check = check_name(row["name"], ko) if ko is not None else "missing"
            name_ko, kept = (ko if check == "ok" else ""), 0
        bump("aux", "kept" if kept else check)
        aux_rows.append({"aux_id": a, "name": row["name"], "aux_type": row["aux_type"], "name_ko": name_ko,
                         "kept": kept, "check": check})

    rel_rows = []
    for n, r in enumerate(dom.relations):
        v = rel_ko.get(n)
        ok = v is not None and all(HANGUL.search(v[k] or "") and len(v[k]) <= MAX_NAME_KO
                                   for k in ("name_ko", "summary_ko"))
        check = "ok" if ok else ("missing" if v is None else "no_korean")
        bump("relations", check)
        rel_rows.append({"relation": r["relation"], "name_ko": v["name_ko"] if ok else "",
                         "summary_ko": v["summary_ko"] if ok else "", "check": check})
    return {"items": lines, "aux": aux_rows, "relations": rel_rows, "counts": counts}


def usage_of(done: dict) -> dict:
    total = {"in": 0, "out": 0, "cache_read": 0}
    for r in done.values():
        for k in total:
            total[k] += r["usage"].get(k, 0)
    cost = (total["in"] * PRICE[0] + total["out"] * PRICE[1]) / 1e6 * BATCH_DISCOUNT
    return {**total, "costUsd": round(cost, 4)}


def review_text(dom: Domain, out: dict) -> str:
    rng = random.Random(SEED)
    pool = [(line["item_id"], s) for line in out["items"] for s in line["sentences"]]
    lines = [f"# {dom.name} 구절 검토", "", f"## 문장 {min(REVIEW_SENTENCES, len(pool))}개 (무작위, 시드 {SEED})", ""]
    for n, (iid, s) in enumerate(sorted(rng.sample(pool, min(REVIEW_SENTENCES, len(pool))), key=lambda x: x[0]), 1):
        aux = ", ".join(dom.aux_by_id[a]["name"] for a in s["aux"]) or "-"
        ko = s["ko"] or f"(구절 없음: {s['check']}) {s['rejected'] or ''}"
        lines += [f"{n}. `{iid}` {s['en']}", f"   - {ko}", f"   - 속성: {aux}", ""]
    lines += ["## 한국어로 바꾼 속성 이름", ""]
    lines += [f"- {r['name']} ({r['aux_type']}) -> {r['name_ko'] or '(없음: ' + r['check'] + ')'}"
              for r in out["aux"] if not r["kept"]]
    lines += ["", "## 관계 이름", ""]
    lines += [f"- {r['relation']} -> {r['name_ko'] or '(없음)'} / 요약: {r['summary_ko'] or '(없음)'}" for r in out["relations"]]
    return "\n".join(lines) + "\n"


def write_folder(tmp: Path, dom: Domain, out: dict, usage: dict, requests: list, sample: int | None, items: list):
    tmp.mkdir(parents=True)
    with open(tmp / "item_phrases.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for line in out["items"]:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    for name, rows, cols in (("aux_names_ko.csv", out["aux"], ("aux_id", "name", "aux_type", "name_ko", "kept", "check")),
                             ("relations_ko.csv", out["relations"], ("relation", "name_ko", "summary_ko", "check"))):
        with open(tmp / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    (tmp / "review.md").write_text(review_text(dom, out), encoding="utf-8", newline="\n")
    files = ("item_phrases.jsonl", "aux_names_ko.csv", "relations_ko.csv", "review.md")
    n_sent = sum(len(line["sentences"]) for line in out["items"])
    doc = {
        "formatVersion": FORMAT_VERSION, "domain": dom.name, "createdAt": now(),
        "modelVersion": dom.manifest.get("modelVersion"),
        "bundle": {"folder": str(dom.bundle), "manifestSha256": file_hash(dom.bundle / "manifest.json")},
        "profile": {"file": str(dom.profile), "sha256": file_hash(dom.profile),
                    "raw": str(dom.raw_file), "rawSha256": file_hash(dom.raw_file)},
        "sources": {"names": SOURCES, "openers": OPENERS, "inferredWithoutReviews": INFERRED_NO_REVIEWS},
        "sample": {"items": len(items), "seed": SEED} if sample is not None else None,
        "model": MODEL, "settings": {"effort": EFFORT, "thinking": "disabled", "batch": True, "maxTokens": MAX_TOKENS,
                                     "itemsPerRequest": ITEMS_PER_REQUEST, "sentencesPerRequest": SENTENCES_PER_REQUEST,
                                     "auxPerRequest": AUX_PER_REQUEST},
        "prompts": {"items": ITEM_SYSTEM, "supplementExtra": SUPPLEMENT_EXTRA, "aux": AUX_SYSTEM, "relations": REL_SYSTEM},
        "properTypes": sorted(PROPER_TYPES),
        "rows": {"items": len(out["items"]), "sentences": n_sent, "aux": len(out["aux"]),
                 "relations": len(out["relations"]), "requests": len(requests)},
        "checks": out["counts"],
        "usage": usage, "price": {"inputPerMTok": PRICE[0], "outputPerMTok": PRICE[1], "batchDiscount": BATCH_DISCOUNT},
        "sha256": {name: file_hash(tmp / name) for name in files},
    }
    (tmp / "manifest.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def estimate(dom: Domain, done: dict, n_sent: int, n_names: int) -> dict:
    """The whole domain's cost from a sample's: the item requests' cost per sentence x every sentence, the aux
    requests' cost per name x every name to translate, and the relation request as it was."""
    part = lambda prefix: usage_of({k: v for k, v in done.items() if k.startswith(prefix)})["costUsd"]   # noqa: E731
    n_all = sum(len(sentences(t)) for t in dom.texts.values())
    general = sum(1 for a in dom.auxs if a["aux_type"] not in PROPER_TYPES)
    cost = part("items-") / max(n_sent, 1) * n_all + (part("aux-") / n_names * general if n_names else 0) + part("rel-")
    return {"sentencesAll": n_all, "auxToTranslateAll": general, "costUsdAll": round(cost, 4)}


def make(domain: str, out: Path | None, sample: int | None, dry: bool, client=None, config: Path | None = None,
         log=print) -> dict:
    from serving.config import DEFAULT_CONFIG
    cfg = json.loads((config or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    entry = cfg["domains"].get(domain)
    if entry is None:
        raise UsageError(f"설정에 없는 도메인입니다: {domain} (있는 것: {', '.join(sorted(cfg['domains']))})")
    bundle = (ROOT / entry["bundle"]).resolve()
    dom = Domain(domain, bundle)
    if out is None:
        if sample is not None:
            raise UsageError("--sample은 --out 폴더와 함께 씁니다")
        out = bundle.parent / "phrases"
    items, aux_ids = pick(dom, sample)
    requests = build_requests(dom, items, aux_ids)
    n_sent = sum(len(sentences(dom.texts[i])) for i in items)
    chars = sum(len(p["messages"][0]["content"]) + len(p["system"]) for _, p in requests)
    log(f"{domain}: 상품 {len(items):,}개, 문장 {n_sent:,}개, 번역할 속성 이름 "
        f"{sum(1 for a in aux_ids if dom.aux_by_id[a]['aux_type'] not in PROPER_TYPES):,}개, 관계 {len(dom.relations)}개 "
        f"-> 요청 {len(requests):,}개 (입력 {chars:,}자)")
    if dry:
        return {"requests": len(requests), "sentences": n_sent, "chars": chars}
    if out.exists():
        raise UsageError(f"이미 있습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    work, tmp = out.with_name(out.name + ".work"), out.with_name(out.name + ".tmp")
    work.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    key_file = work / "requests.sha256"
    if key_file.is_file() and key_file.read_text().strip() != key:
        raise UsageError(f"{work}에 다른 요청의 배치가 있습니다 (지우고 다시 하세요)")
    key_file.write_text(key)
    client = client or make_client()
    done = run_batches(client, requests, work, log)
    result = assemble(dom, items, aux_ids, requests, done)
    usage = usage_of(done)
    shutil.rmtree(tmp, ignore_errors=True)
    doc = write_folder(tmp, dom, result, usage, requests, sample, items)
    if sample is not None:
        n_names = sum(1 for a in aux_ids if dom.aux_by_id[a]["aux_type"] not in PROPER_TYPES)
        doc["estimate"] = estimate(dom, done, n_sent, n_names)
        log(f"전체 어림: 문장 {doc['estimate']['sentencesAll']:,}개, 속성 이름 {doc['estimate']['auxToTranslateAll']:,}개 "
            f"-> ${doc['estimate']['costUsdAll']}")
        (tmp / "manifest.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.rename(out)
    shutil.rmtree(work, ignore_errors=True)
    log(f"완료: {out} (요청 {len(requests):,}개 중 성공 {len(done):,}개, 입력 {usage['in']:,} / 출력 {usage['out']:,} 토큰, "
        f"${usage['costUsd']:.4f}) 검사 {result['counts']}")
    return doc


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="make the Korean phrases of a domain's score reasons (Claude Haiku, batch)")
    p.add_argument("domain", help="a domain name in configs/serve.json")
    p.add_argument("--out", type=Path, help="output folder (default <run>/phrases next to the bundle)")
    p.add_argument("--sample", type=int, help="only this many items, seeded (needs --out)")
    p.add_argument("--dry", action="store_true", help="count the requests, send nothing")
    p.add_argument("--config", type=Path, help="settings file (default configs/serve.json)")
    return p.parse_args(argv)


def main(argv=None, client=None) -> int:
    a = parse_args(argv)
    try:
        if a.sample is not None and a.sample < 1:
            raise UsageError(f"--sample은 1 이상이어야 합니다: {a.sample}")
        make(a.domain, a.out, a.sample, a.dry, client, a.config)
    except UsageError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    except Exception as e:                       # the API (network, credentials) or its answers
        if type(e).__module__.startswith("anthropic"):
            print(f"API 오류: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
