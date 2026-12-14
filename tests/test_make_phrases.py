"""tools/make_phrases.py on a toy bundle with a fake Batches API (no money spent)."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_phrases as mph  # noqa: E402

TEXTS = {0: "Tignanello is a red wine from Tuscany (Italy) made from Sangiovese. It has 13.5% alcohol.",
         1: "A crisp white from Marlborough. Pairs with glasses of nothing in particular.",
         2: "Made by Antinori in Tuscany."}
AUXS = [("grape:sangiovese", "Sangiovese", "grape"), ("region:tuscany", "Tuscany (Italy)", "region"),
        ("winery:antinori", "Antinori", "winery"), ("type:red", "Red", "wine_type"), ("type:white", "White", "wine_type"),
        ("food:glass", "Glass", "food")]
KG = [("i0", "madeFromGrape", "grape:sangiovese"), ("i0", "producedInRegion", "region:tuscany"),
      ("i0", "madeByWinery", "winery:antinori"), ("i0", "isWineType", "type:red"), ("i1", "isWineType", "type:white"),
      ("i1", "pairsWithFood", "food:glass"), ("i2", "madeByWinery", "winery:antinori"),
      ("i2", "producedInRegion", "region:tuscany")]
RELATIONS = ["isWineType", "madeByWinery", "madeFromGrape", "pairsWithFood", "producedInRegion"]
RAW = {0: ("'Tignanello' is made from 'Sangiovese'. Some users say: ", ["Lovely cherry notes.", "A bit pricey."]),
       1: ("'Crisp White' is a 'White' wine.", []),                                    # no reviews
       2: ("'Antinori Red' is made by 'Antinori'. Some users say: ", ["Great with steak."])}


def raw_line(i):
    listing, reviews = RAW[i]
    text, spans = listing, []
    for k, r in enumerate(reviews):
        text += ", " if k else ""
        spans.append([len(text) + 1, len(text) + 1 + len(r)])
        text += f"'{r}'"
    return json.dumps({"item_idx": i, "text": text, "review_spans": spans})


def write_csv(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)


class Toy:
    def __init__(self, export, config):
        self.export, self.config = export, config


@pytest.fixture
def toy(tmp_path):
    export = tmp_path / "data" / "toy" / "train" / "run1" / "export"
    export.mkdir(parents=True)
    (export / "manifest.json").write_text(json.dumps({"modelVersion": "run1", "source": {"profileVersion": "v1"}}))
    (export / "item_ids.txt").write_text("i0\ni1\ni2\n")
    write_csv(export / "auxs.csv", ("aux_id", "name", "aux_type"), AUXS)
    write_csv(export / "kg.csv", ("head_type", "head", "relation", "tail_type", "tail"),
              [("item", h, r, "aux", t) for h, r, t in KG])
    write_csv(export / "relations.csv", ("relation", "head_type", "tail_type", "sentence", "reverse_sentence"),
              [(r, "item", "aux", f"{{head}} {r} {{tails}}", "") for r in RELATIONS])
    llm = tmp_path / "data" / "toy" / "profile" / "v1" / "llm"
    llm.mkdir(parents=True)
    (llm / "item_llm_profiles.jsonl").write_text("".join(json.dumps({"item_idx": i, "text": t}) + "\n"
                                                         for i, t in TEXTS.items()))
    (llm.parent / "raw").mkdir()
    (llm.parent / "raw" / "item_raw_profiles.jsonl").write_text("".join(raw_line(i) + "\n" for i in RAW))
    config = tmp_path / "serve.json"
    config.write_text(json.dumps({"domains": {"wine": {"bundle": str(export)},
                                              "supplement": {"bundle": str(export)}}}))
    return Toy(export, config)


def good_answer(params):
    """What a well-behaved model answers: a Korean phrase per sentence from the listing, attribute 0 (and a wrong 99)
    marked."""
    content = json.loads(params["messages"][0]["content"])
    if "items" in content:
        return {"items": [{"item": g["item"], "sentences": [{"i": s["i"], "start": " ".join(s["text"].split()[:3]),
                                                             "source": "listing",
                                                             "ko": "상품 정보에 따르면 설명 문장이에요", "mentions": [0, 99]}
                                                            for s in g["sentences"]]}
                          for g in content["items"]]}
    if "values" in content:
        return {"names": [{"n": v["n"], "ko": "이름" + "가나다라마바"[v["n"]]} for v in content["values"]]}
    return {"relations": [{"n": r["n"], "name_ko": f"관계{r['n']}", "summary_ko": f"요약{r['n']}"}
                          for r in content["relations"]]}


class FakeBatches:
    def __init__(self, answer=good_answer, fail=()):
        self.answer, self.fail = answer, set(fail)
        self.created, self.requests = [], {}

    def create(self, requests):
        bid = f"batch_{len(self.created)}"
        self.created.append([r["custom_id"] for r in requests])
        self.requests[bid] = requests
        return NS(id=bid)

    def retrieve(self, bid):
        return NS(processing_status="ended", request_counts=NS(processing=0, succeeded=0, errored=0))

    def results(self, bid):
        for r in self.requests[bid]:
            if r["custom_id"] in self.fail:
                self.fail.discard(r["custom_id"])        # fails once
                yield NS(custom_id=r["custom_id"], result=NS(type="errored"))
                continue
            msg = NS(content=[NS(type="text", text=json.dumps(self.answer(r["params"]), ensure_ascii=False))],
                     stop_reason="end_turn", usage=NS(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0))
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg))


def client(batches):
    return NS(messages=NS(batches=batches))


def run(toy, *args, batches=None):
    return mph.main(["wine", "--config", str(toy.config), *args], client=client(batches or FakeBatches()))


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_make(toy):
    batches = FakeBatches()
    assert run(toy, batches=batches) == 0
    out = toy.export.parent / "phrases"
    assert sorted(p.name for p in out.iterdir()) == ["aux_names_ko.csv", "item_phrases.jsonl", "manifest.json",
                                                     "relations_ko.csv", "review.md"]
    assert not (toy.export.parent / "phrases.work").exists() and not (toy.export.parent / "phrases.tmp").exists()
    # one batch: the 3 items in one request, the 5 aux names to translate in one, the relations in one
    assert batches.created == [["items-00000", "aux-0000", "rel-0000"]]
    params = batches.requests["batch_0"][0]["params"]
    assert (params["model"], params["thinking"], params["output_config"]["effort"]) == \
        ("claude-haiku-5-5", {"type": "disabled"}, "low")
    assert params["output_config"]["format"]["schema"] == mph.ITEM_SCHEMA
    sent = json.loads(params["messages"][0]["content"])["items"][0]
    assert sent["attributes"][0] == {"n": 0, "name": "Sangiovese", "type": "grape"}
    assert (sent["listing"], sent["reviews"]) == ("'Tignanello' is made from 'Sangiovese'.",
                                                  ["Lovely cherry notes.", "A bit pricey."])   # the raw profile, split
    assert [s["text"] for s in sent["sentences"]] == ["Tignanello is a red wine from Tuscany (Italy) made from Sangiovese.",
                                                      "It has 13.5% alcohol."]

    lines = read_lines(out / "item_phrases.jsonl")
    assert [(x["item"], x["item_id"]) for x in lines] == [(0, "i0"), (1, "i1"), (2, "i2")]
    first = lines[0]["sentences"][0]
    assert first["ko"] == "상품 정보에 따르면 설명 문장이에요" and first["check"] == "ok"
    assert (first["source"], first["source_ko"]) == ("listing", "상품 정보")
    # whole words of the item's own attributes, "(Italy)" left off; the model's marks kept apart (99 dropped)
    assert first["aux"] == ["grape:sangiovese", "region:tuscany", "type:red"]
    assert first["aux_model"] == ["grape:sangiovese"]
    assert lines[1]["sentences"][1]["aux"] == []                         # "glasses" is not the word "Glass"
    assert lines[2]["sentences"][0]["aux"] == ["winery:antinori", "region:tuscany"]

    aux = {r["aux_id"]: r for r in read_rows(out / "aux_names_ko.csv")}
    assert (aux["winery:antinori"]["name_ko"], aux["winery:antinori"]["kept"]) == ("Antinori", "1")   # a proper name
    assert {r["name_ko"] for r in aux.values() if r["kept"] == "0"} == {"이름가", "이름나", "이름다", "이름라", "이름마"}
    rel = read_rows(out / "relations_ko.csv")
    assert (rel[0]["relation"], rel[0]["name_ko"], rel[0]["summary_ko"]) == ("isWineType", "관계0", "요약0")

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["rows"] == {"items": 3, "sentences": 5, "aux": 6, "relations": 5, "requests": 3}
    assert m["checks"]["sentences"] == {"ok": 5} and m["checks"]["sources"] == {"listing": 5} and m["checks"]["aux"] == {"ok": 5, "kept": 1}
    assert m["usage"] == {"in": 3000, "out": 600, "cache_read": 0, "costUsd": round((3000 * 0.1 + 600 * 0.5) / 1e6 / 2, 4)}
    assert m["sample"] is None and "estimate" not in m
    assert m["sha256"]["item_phrases.jsonl"] == mph.file_hash(out / "item_phrases.jsonl")
    review = (out / "review.md").read_text(encoding="utf-8")
    assert review.startswith("# wine 구절 검토") and "Tuscany (Italy) (region) -> 이름나" in review


@pytest.mark.parametrize("en, ko, domain, check", [
    ("It has 13.5% alcohol.", "상품 정보에 따르면 알코올이 13.5%예요", "wine", "ok"),
    ("It has 13.5% alcohol.", "상품 정보에 따르면 알코올이 14%예요", "wine", "number"),      # an invented number
    ("Made by Antinori.", "상품 정보에 따르면 Antinori가 만들었어요", "wine", "ok"),
    ("Made by Antinori.", "상품 정보에 따르면 Frescobaldi가 만들었어요", "wine", "name"),   # an invented name
    ("A red wine.", "상품 정보에 따르면 " + "가" * 70, "wine", "too_long"),
    ("A red wine.", "red wine", "wine", "no_korean"),
    ("A red wine.", "레드 와인이에요", "wine", "opener"),                                    # the basis is not said
    ("Marketed for joint health.", "상품 정보에 따르면 관절 건강용으로 나온 제품이에요", "supplement", "ok"),
    ("Marketed for joint health.", "상품 정보에 따르면 관절 통증을 치료해요", "supplement", "claim"),
    ("Marketed for joint health.", "상품 정보에 따르면 관절 통증을 치료해요", "wine", "ok"),  # the claim rule is supplement's
])
def test_check_phrase(en, ko, domain, check):
    assert mph.check_phrase(en, ko, domain) == check


@pytest.mark.parametrize("en, ko, known, check", [
    ("A three-capsule serving.", "상품 정보에 따르면 한 번에 3캡슐이에요", "", "ok"),            # a number written as a word
    ("Take it half an hour before sleep.", "상품 정보에 따르면 잠들기 30분 전에 드세요", "", "number"),
    ("Made entirely from Merlot.", "상품 정보에 따르면 메를로 100%예요", "", "number"),
    ("Drawn by Dalibor Talajić.", "상품 정보에 따르면 Dalibor Talajic이 그렸어요", "", "ok"),     # accents aside
    ("A crossover comic.", "상품 정보에 따르면 Stan Lee가 참여한 크로스오버예요", "'X' is written by 'Stan Lee'.", "ok"),
    ("A crossover comic.", "상품 정보에 따르면 Stan Lee가 참여한 크로스오버예요", "", "name"),     # in neither
    ("European-style science fiction.", "상품 정보에 따르면 유럽식 SF예요", "", "ok"),           # a common abbreviation
])
def test_check_phrase_loosened(en, ko, known, check):
    assert mph.check_phrase(en, ko, "wine", "listing", True, known) == check


def test_a_judgment_without_reviews_gets_the_listing_opener(toy):
    def answer(params):
        a = good_answer(params)
        if "items" in a:
            s = a["items"][1]["sentences"][0]                               # item 1 has no reviews
            s["source"], s["ko"] = "inferred", "상품 정보와 후기로 보면 가벼운 식사에 어울릴 것 같아요"
        return a

    assert run(toy, batches=FakeBatches(answer)) == 0
    out = toy.export.parent / "phrases"
    s = read_lines(out / "item_phrases.jsonl")[1]["sentences"][0]
    assert (s["ko"], s["check"]) == ("상품 정보로 보면 가벼운 식사에 어울릴 것 같아요", "ok")
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["checks"]["fixes"] == {"opener": 1}


@pytest.mark.parametrize("source, ko, has_reviews, check", [
    ("reviews", "후기에 따르면 체리 향이 좋다는 평이 있어요", True, "ok"),
    ("reviews", "후기에 따르면 체리 향이 좋다는 평이 있어요", False, "source"),            # no reviews to come from
    ("both", "상품 정보와 후기에 따르면 체리 향이 나요", True, "ok"),
    ("inferred", "상품 정보와 후기로 보면 고기 요리에 어울릴 것 같아요", True, "ok"),
    ("inferred", "상품 정보로 보면 고기 요리에 어울릴 것 같아요", False, "ok"),       # no reviews to judge from
    ("inferred", "상품 정보와 후기로 보면 고기 요리에 어울릴 것 같아요", False, "opener"),
    ("inferred", "상품 정보로 보면 고기 요리에 어울릴 것 같아요", True, "ok"),            # judged from the listing alone
    ("inferred", "후기에 따르면 고기 요리에 어울려요", True, "opener"),                   # a judgment told as a review
    ("guess", "상품 정보에 따르면 레드 와인이에요", True, "source"),
    (None, "상품 정보에 따르면 레드 와인이에요", True, "source"),
])
def test_check_phrase_source(source, ko, has_reviews, check):
    assert mph.check_phrase("A red wine with cherry notes.", ko, "wine", source, has_reviews) == check


@pytest.mark.parametrize("en, start, same", [
    ('"Snow Blind" is a graphic novel.', "Snow Blind is", True),          # quotes and case left out
    ("It has 13.5% alcohol.", "It has 13", True),
    ("It has 13.5% alcohol.", "Reviewers describe it", False),
    ("It has 13.5% alcohol.", "", False),
    ('"Imadoki!: Nowadays," written by Yuu Watase.', '"Imadoki!: Nowadays,"', True),   # two words are enough
    ("Reviewers praise its art.", "Reviewers praise", True),
    ("Reviewers praise its art.", "Reviewers", False),                   # one word says too little
    ("Its sturdy construction helps.", "Reviewers describe it", False),
    ("Nice.", "Nice", True),                                              # a one-word sentence
])
def test_same_start(en, start, same):
    assert mph.same_start(en, start) is same


def test_split_raw():
    text = "'A' is red. Some users say: 'Nice.', 'Too sweet.'"
    spans = [[text.index("Nice") , text.index("Nice") + 5], [text.index("Too"), text.index("Too") + 10]]
    assert mph.split_raw(text, spans) == {"listing": "'A' is red.", "reviews": ["Nice.", "Too sweet."]}
    assert mph.split_raw("'B' is white.", []) == {"listing": "'B' is white.", "reviews": []}


@pytest.mark.parametrize("name, ko, check", [
    ("high acidity", "높은 산도", "ok"),
    ("GABA", "GABA", "ok"),                                              # kept as the original spelling
    ("science fiction", "SF", "no_korean"),                              # Latin letters that are not the name
    ("fortified-level alcohol (16% or more)", "알코올 16% 이상", "ok"),
    ("fortified-level alcohol (16% or more)", "알코올 15% 이상", "number"),
    ("Area Rugs", "가" * 31, "too_long"),
])
def test_check_name(name, ko, check):
    assert mph.check_name(name, ko) == check


def test_a_bad_answer_leaves_the_phrase_out(toy):
    def answer(params):
        a = good_answer(params)
        if "items" in a:
            a["items"][0]["sentences"][1]["ko"] = "상품 정보에 따르면 알코올이 15%예요"   # not the sentence's 13.5%
            del a["items"][1]["sentences"][0]                               # a sentence left out
            a["items"][2]["sentences"][0]["start"] = "Pairs with glasses"    # another sentence's words
        return a

    assert run(toy, batches=FakeBatches(answer)) == 0
    lines = read_lines(toy.export.parent / "phrases" / "item_phrases.jsonl")
    assert (lines[0]["sentences"][1]["ko"], lines[0]["sentences"][1]["check"]) == (None, "number")
    assert lines[0]["sentences"][1]["rejected"] == "상품 정보에 따르면 알코올이 15%예요"   # kept for review
    assert lines[0]["sentences"][0]["rejected"] is None and lines[1]["sentences"][0]["rejected"] is None
    assert (lines[1]["sentences"][0]["ko"], lines[1]["sentences"][0]["check"]) == (None, "missing")
    m = json.loads((toy.export.parent / "phrases" / "manifest.json").read_text(encoding="utf-8"))
    assert (lines[2]["sentences"][0]["ko"], lines[2]["sentences"][0]["check"]) == (None, "misaligned")
    assert m["checks"]["sentences"] == {"ok": 2, "number": 1, "missing": 1, "misaligned": 1}


def test_failed_requests_go_again_once(toy):
    batches = FakeBatches(fail={"aux-0000"})
    assert run(toy, batches=batches) == 0
    assert batches.created == [["items-00000", "aux-0000", "rel-0000"], ["aux-0000"]]
    assert all(r["check"] == "ok" for r in read_rows(toy.export.parent / "phrases" / "aux_names_ko.csv"))


def test_a_stopped_run_waits_for_its_batch(toy):
    """A run stopped after sending its batch: the next run reads the saved batch id instead of sending again."""
    dom = mph.Domain("wine", toy.export)
    sent = [{"custom_id": c, "params": p} for c, p in mph.build_requests(dom, *mph.pick(dom, None))]
    work = toy.export.parent / "phrases.work"
    work.mkdir()
    (work / "batches.json").write_text(json.dumps({"batches": [{"id": "batch_0", "requests": 3, "createdAt": "x",
                                                                "downloaded": False}]}))
    batches = FakeBatches()
    batches.requests["batch_0"] = sent
    assert run(toy, batches=batches) == 0
    assert batches.created == []                                         # nothing sent again
    assert (toy.export.parent / "phrases" / "item_phrases.jsonl").is_file()


def test_other_requests_in_the_work_folder(toy, capsys):
    work = toy.export.parent / "phrases.work"
    work.mkdir()
    (work / "requests.sha256").write_text("something else")
    assert run(toy) == 2
    assert "다른 요청의 배치가 있습니다" in capsys.readouterr().err


def test_sample(toy, tmp_path):
    out = tmp_path / "sample"
    batches = FakeBatches()
    assert run(toy, "--sample", "2", "--out", str(out), batches=batches) == 0
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["sample"] == {"items": 2, "seed": mph.SEED} and m["rows"]["items"] == 2
    assert m["estimate"]["sentencesAll"] == 5 and m["estimate"]["auxToTranslateAll"] == 5
    assert m["estimate"]["costUsdAll"] > 0
    items = json.loads(batches.requests["batch_0"][0]["params"]["messages"][0]["content"])["items"]
    dom = mph.Domain("wine", toy.export)
    own = {a for g in items for a in dom.own_aux(g["item"])}
    assert {r["aux_id"] for r in read_rows(out / "aux_names_ko.csv")} == own    # only the sampled items' values


def test_supplement_prompt_forbids_claims(toy):
    dom = mph.Domain("supplement", toy.export)
    assert "never claim an effect" in mph.build_requests(dom, *mph.pick(dom, None))[0][1]["system"]
    dom = mph.Domain("wine", toy.export)
    assert "never claim an effect" not in mph.build_requests(dom, *mph.pick(dom, None))[0][1]["system"]


def test_groups_of_items():
    texts = {i: " ".join(f"Sentence {k} of {i}." for k in range(20)) for i in range(7)}
    dom = NS(name="wine", shop="wine", texts=texts, raw={}, aux_by_id={}, own_aux=lambda i: [], relations=[])
    requests = mph.build_requests(dom, list(texts), [])
    sizes = [len(json.loads(p["messages"][0]["content"])["items"]) for c, p in requests if c.startswith("items-")]
    assert sizes == [2, 2, 2, 1]                                         # at most 50 sentences a request


def test_dry_and_usage_errors(toy, capsys):
    batches = FakeBatches()
    assert run(toy, "--dry", batches=batches) == 0 and batches.created == []
    assert "요청 3개" in capsys.readouterr().out
    assert run(toy, "--sample", "2", batches=batches) == 2
    assert "--sample은 --out 폴더와 함께" in capsys.readouterr().err
    assert mph.main(["nope", "--config", str(toy.config)], client=client(batches)) == 2
    assert "설정에 없는 도메인" in capsys.readouterr().err
    (toy.export.parent / "phrases").mkdir()
    assert run(toy, batches=batches) == 2
    assert "이미 있습니다" in capsys.readouterr().err
