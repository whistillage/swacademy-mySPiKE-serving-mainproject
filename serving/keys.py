"""The access keys of the HTTP server (MCP server design 5.4): one key per site, from configs/keys.json.

    {"keys": {"wine": {"key": "spk_wine_<32 letters>", "domains": ["wine"]},
              "interior": {"key": "spk_interior_<32 letters>", "domains": ["interior_dining", "interior_room"]}}}

A site sends its key on every request (Authorization: Bearer <key>) and may use only its key's domains. The A2A agent
passes the same key on. The file is not in git (configs/keys.example.json is); tools/make_key.py makes a key.

read_keys() checks the whole file and reports every problem at once (KeysError): the site names (the rule of domain
names), the keys' form (spk_<site>_ with the entry's own site, so no two sites can share a key), a name written twice,
the domain names. Whether a domain is loaded is not checked here: a key that points at a domain that failed to load is
only logged by the server. A key is never logged whole: key_prefix() is.

This module needs only the standard library, so tools/make_key.py runs without the harness.
"""

import hmac
import json
import os
import re
import secrets
import string
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # this repository
DEFAULT_KEYS = ROOT / "configs" / "keys.json"
NAME = re.compile(r"[a-z][a-z0-9_]*")                  # the same rule as domain names (serving/config.py)
SECRET_LENGTH = 32
SECRET_LETTERS = string.ascii_lowercase + string.digits
KEY = re.compile(rf"spk_([a-z][a-z0-9_]*)_([a-z0-9]{{{SECRET_LENGTH}}})")
ENTRY_KEYS = ("key", "domains")


class KeysError(Exception):
    """The key file cannot be used."""


@dataclass(frozen=True)
class SiteKey:
    site: str
    key: str
    domains: tuple

    def __repr__(self) -> str:                         # never the whole key, not even in a test failure
        return f"SiteKey(site={self.site!r}, key={key_prefix(self.key)!r}, domains={self.domains!r})"


def key_prefix(key: str) -> str:
    """What a log may show of a key: spk_<site>_…"""
    m = KEY.fullmatch(key) if isinstance(key, str) else None
    return f"spk_{m.group(1)}_…" if m else "(키 모양이 아님)"


def new_key(site: str) -> str:
    """A new random key for a site."""
    if not NAME.fullmatch(site):
        raise ValueError(f"사이트 이름은 영어 소문자로 시작하고 영어 소문자, 숫자, _만 씁니다: {site!r}")
    return f"spk_{site}_" + "".join(secrets.choice(SECRET_LETTERS) for _ in range(SECRET_LENGTH))


def check_keys(data) -> list:
    """The sites' keys (SiteKey) of a parsed key file. Raises KeysError with every problem."""
    if not isinstance(data, dict) or set(data) != {"keys"}:
        raise KeysError('키 파일은 {"keys": {...}} 꼴의 객체여야 합니다')
    sites = data["keys"]
    if not isinstance(sites, dict) or not sites:
        raise KeysError("keys: 사이트가 하나 이상 있는 객체여야 합니다")
    problems, out = [], []
    for site, entry in sites.items():
        if not NAME.fullmatch(site):
            problems.append(f"{site!r}: 사이트 이름은 영어 소문자로 시작하고 영어 소문자, 숫자, _만 씁니다")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{site}: 객체여야 합니다")
            continue
        found = len(problems)
        problems += [f"{site}.{k}: 모르는 키입니다 ({', '.join(ENTRY_KEYS)} 중 하나)" for k in entry
                     if k not in ENTRY_KEYS]
        key = entry.get("key")
        m = KEY.fullmatch(key) if isinstance(key, str) else None
        if m is None:
            problems.append(f"{site}.key: spk_{site}_ 뒤에 영어 소문자와 숫자 {SECRET_LENGTH}글자여야 합니다. "
                            f"tools/make_key.py로 만들어 주세요")
        elif m.group(1) != site:                       # so no two sites can share a key
            problems.append(f"{site}.key: 다른 사이트의 키입니다 ({key_prefix(key)}). spk_{site}_로 시작해야 합니다")
        domains = entry.get("domains")
        if not isinstance(domains, list) or not domains:
            problems.append(f"{site}.domains: 도메인 이름이 하나 이상 있는 목록이어야 합니다")
        else:
            bad = [d for d in domains if not isinstance(d, str) or not NAME.fullmatch(d)]
            if bad:
                problems.append(f"{site}.domains: 도메인 이름이 아닙니다: {', '.join(map(repr, bad))}")
            twice = sorted({d for d in domains if isinstance(d, str) and domains.count(d) > 1})
            if twice:
                problems.append(f"{site}.domains: 두 번 적은 도메인: {', '.join(twice)}")
        if len(problems) == found:
            out.append(SiteKey(site, key, tuple(domains)))
    if problems:
        raise KeysError("키 파일의 틀린 곳:\n" + "\n".join(f"  {p}" for p in problems))
    return out


def unique(pairs: list) -> dict:
    """A JSON object, refused when it names something twice (json would keep only the last silently)."""
    names = [k for k, _ in pairs]
    twice = sorted({k for k in names if names.count(k) > 1})
    if twice:
        raise KeysError(f"두 번 적은 이름이 있습니다: {', '.join(twice)}")
    return dict(pairs)


def read_keys(path=DEFAULT_KEYS) -> "Keys":
    """The key file's keys. Raises KeysError."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        return Keys(check_keys(data))
    except OSError as e:
        raise KeysError(f"키 파일을 읽을 수 없습니다: {e}") from None
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise KeysError(f"키 파일이 올바른 JSON이 아닙니다 ({path}): {e}") from None
    except KeysError as e:
        raise KeysError(f"{e} ({path})") from None


class Keys:
    """The sites' keys, looked up by the key a request sends."""

    def __init__(self, site_keys: list):
        self.sites = list(site_keys)

    def find(self, token: str) -> SiteKey | None:
        """The site whose key this is, or None. Every key is compared, each in constant time (hmac.compare_digest)."""
        if not isinstance(token, str):
            return None
        given = token.encode("utf-8")
        found = None
        for s in self.sites:
            if hmac.compare_digest(given, s.key.encode("utf-8")):
                found = s
        return found

    def domains(self) -> set:
        """Every domain some key may use."""
        return {d for s in self.sites for d in s.domains}


def write_keys(path, data: dict) -> None:
    """Write a key file readable only by its owner (on systems with file modes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, 0o600)
