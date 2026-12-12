"""serving/keys.py and tools/make_key.py (MCP server design 5.4): the key file, its checks and making a key."""

import json
import os
import sys
from pathlib import Path

import pytest

from serving.keys import KEY, KeysError, SiteKey, check_keys, key_prefix, new_key, read_keys, write_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import make_key  # noqa: E402

WINE, INTERIOR = new_key("wine"), new_key("interior")
GOOD = {"keys": {"wine": {"key": WINE, "domains": ["wine"]},
                 "interior": {"key": INTERIOR, "domains": ["interior_dining", "interior_room"]}}}


def test_new_key():
    k = new_key("wine")
    assert k.startswith("spk_wine_") and len(k) == len("spk_wine_") + 32 and KEY.fullmatch(k)
    assert len({new_key("wine") for _ in range(100)}) == 100
    with pytest.raises(ValueError, match="사이트 이름은"):
        new_key("Wine")


def test_read_keys(tmp_path):
    path = tmp_path / "keys.json"
    write_keys(path, GOOD)
    keys = read_keys(path)
    assert keys.sites == [SiteKey("wine", WINE, ("wine",)), SiteKey("interior", INTERIOR,
                                                                    ("interior_dining", "interior_room"))]
    assert keys.find(INTERIOR).site == "interior" and keys.find(WINE).domains == ("wine",)
    assert keys.find(new_key("wine")) is None and keys.find("") is None and keys.find(None) is None
    assert keys.find(WINE + " ") is None and keys.find(WINE.upper()) is None
    assert keys.domains() == {"wine", "interior_dining", "interior_room"}


def test_a_key_is_never_shown_whole():
    assert key_prefix(WINE) == "spk_wine_…" and key_prefix("password") == "(키 모양이 아님)"
    assert key_prefix(None) == "(키 모양이 아님)"
    assert WINE not in repr(SiteKey("wine", WINE, ("wine",))) and "spk_wine_…" in repr(SiteKey("wine", WINE, ()))


@pytest.mark.skipif(os.name == "nt", reason="file modes")
def test_the_file_is_only_for_its_owner(tmp_path):
    path = tmp_path / "keys.json"
    path.write_text("{}", encoding="utf-8")
    os.chmod(path, 0o644)
    write_keys(path, GOOD)
    assert path.stat().st_mode & 0o777 == 0o600


BAD = [
    ([], '키 파일은 {"keys": {...}} 꼴의 객체여야 합니다'),
    ({"keys": {}}, "keys: 사이트가 하나 이상 있는 객체여야 합니다"),
    ({**GOOD, "port": 1}, '키 파일은 {"keys": {...}} 꼴'),
    ({"keys": {"Wine": {"key": WINE, "domains": ["wine"]}}}, "'Wine': 사이트 이름은 영어 소문자로 시작하고"),
    ({"keys": {"wine": WINE}}, "wine: 객체여야 합니다"),
    ({"keys": {"wine": {"key": WINE, "domains": ["wine"], "note": ""}}}, "wine.note: 모르는 키입니다 (key, domains 중 하나)"),
    ({"keys": {"wine": {"domains": ["wine"]}}}, "wine.key: spk_wine_ 뒤에 영어 소문자와 숫자 32글자여야 합니다"),
    ({"keys": {"wine": {"key": WINE[:-1], "domains": ["wine"]}}}, "wine.key: spk_wine_ 뒤에"),
    ({"keys": {"wine": {"key": WINE[:-1] + "A", "domains": ["wine"]}}}, "wine.key: spk_wine_ 뒤에"),
    ({"keys": {"wine": {"key": INTERIOR, "domains": ["wine"]}}},
     "wine.key: 다른 사이트의 키입니다 (spk_interior_…). spk_wine_로 시작해야 합니다"),
    ({"keys": {"wine": {"key": WINE, "domains": []}}}, "wine.domains: 도메인 이름이 하나 이상 있는 목록이어야 합니다"),
    ({"keys": {"wine": {"key": WINE, "domains": "wine"}}}, "wine.domains: 도메인 이름이 하나 이상 있는 목록"),
    ({"keys": {"wine": {"key": WINE, "domains": ["wine", "Wine 2", 3]}}}, "wine.domains: 도메인 이름이 아닙니다: 'Wine 2', 3"),
    ({"keys": {"wine": {"key": WINE, "domains": ["wine", "wine"]}}}, "wine.domains: 두 번 적은 도메인: wine"),
]


@pytest.mark.parametrize("data, message", BAD)
def test_a_bad_key_file(tmp_path, data, message):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(KeysError) as e:
        read_keys(path)
    assert message in str(e.value) and str(path) in str(e.value)
    assert INTERIOR not in str(e.value)                                     # not even another site's key


def test_every_problem_at_once():
    with pytest.raises(KeysError) as e:
        check_keys({"keys": {"wine": {"key": "x", "domains": []}, "Bad": {}, "interior": {"key": INTERIOR,
                                                                                           "domains": ["a"]}}})
    assert str(e.value).count("\n  ") == 3


@pytest.mark.parametrize("text, message", [
    ("{", "키 파일이 올바른 JSON이 아닙니다"),
    ('{"keys": {"wine": {"key": "%s", "domains": ["wine"]}, "wine": {"key": "%s", "domains": ["wine"]}}}'
     % (WINE, new_key("wine")), "두 번 적은 이름이 있습니다: wine"),
])
def test_a_key_file_that_is_not_json(tmp_path, text, message):
    path = tmp_path / "keys.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(KeysError, match=message):
        read_keys(path)


def test_no_key_file(tmp_path):
    with pytest.raises(KeysError, match="키 파일을 읽을 수 없습니다"):
        read_keys(tmp_path / "none.json")


# ---------------------------------------------------------------- tools/make_key.py

def test_make_key(tmp_path, capsys):
    path, config = tmp_path / "configs" / "keys.json", tmp_path / "serve.json"
    config.write_text(json.dumps({"domains": {"wine": {}, "interior_dining": {}}}), encoding="utf-8")
    args = ["--keys", str(path), "--config", str(config)]
    assert make_key.main(["wine", "wine", *args]) == 0
    out, err = capsys.readouterr()
    key = out.strip()
    assert KEY.fullmatch(key) and key.startswith("spk_wine_") and key not in err
    assert "wine의 키를" in err and "한 번만" in err and "알림" not in err
    assert read_keys(path).find(key).domains == ("wine",)
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600

    assert make_key.main(["interior", "interior_dining", "interior_room", *args]) == 0
    out, err = capsys.readouterr()
    assert "알림: 설정 파일" in err and "없는 도메인입니다: interior_room" in err
    assert [s.site for s in read_keys(path).sites] == ["wine", "interior"]

    assert make_key.main(["wine", "wine", *args]) == 1                    # has one
    assert "--replace" in capsys.readouterr().err and read_keys(path).find(key) is not None
    assert make_key.main(["wine", "wine", "--replace", *args]) == 0
    new = capsys.readouterr().out.strip()
    assert new != key and read_keys(path).find(key) is None and read_keys(path).find(new).site == "wine"


@pytest.mark.parametrize("argv, message", [
    (["Wine", "wine"], "사이트 이름은"),
    (["wine", "Wine"], "도메인 이름이 아닙니다: 'Wine'"),
    (["wine", "wine", "wine"], "두 번 적은 도메인: wine"),
])
def test_make_key_mistakes(tmp_path, capsys, argv, message):
    path = tmp_path / "keys.json"
    assert make_key.main([*argv, "--keys", str(path)]) == 2
    assert message in capsys.readouterr().err and not path.exists()


def test_make_key_keeps_a_bad_file(tmp_path, capsys):
    path = tmp_path / "keys.json"
    path.write_text('{"keys": {"wine": {"key": "x", "domains": ["wine"]}}}', encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    assert make_key.main(["comics", "comics", "--keys", str(path)]) == 2
    assert "아무것도 바꾸지 않았습니다" in capsys.readouterr().err and path.read_text(encoding="utf-8") == before


def test_the_example_file():
    """configs/keys.example.json has the form of the key file, with placeholders that are not keys."""
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "configs" / "keys.example.json").read_text(encoding="utf-8"))
    assert sorted(data["keys"]) == ["comics", "interior", "supplement", "wine"]
    assert data["keys"]["interior"]["domains"] == ["interior_dining", "interior_room"]
    with pytest.raises(KeysError, match="spk_comics_ 뒤에"):
        check_keys(data)
    assert "configs/keys.json" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
