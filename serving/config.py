"""The server's settings (design 6.5): which domains it serves, from configs/serve.json.

    {"domains": {"interior_dining": {"bundle": "../mySPiKE/data/.../export", "spec": "specs/interior_dining.json"}}}

A domain name is what clients call it by, kept apart from the data version: a new bundle keeps the name. "spec" may
be left out: the domain then has no rules (the model's order, purchased items left out). Relative paths start at
the root of this repository.

load_domains() loads every domain it can: a domain whose bundle fails a check or whose spec has mistakes is left out,
with the reason, and the others still load. A mistake in the settings file itself stops everything (ConfigError).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from serving.bundle import BundleError
from serving.recommender import Recommender
from serving.spec import SpecError

ROOT = Path(__file__).resolve().parents[1]            # this repository
DEFAULT_CONFIG = ROOT / "configs" / "serve.json"
NAME = re.compile(r"[a-z][a-z0-9_]*")
ENTRY_KEYS = ("bundle", "spec")


class ConfigError(Exception):
    """The settings file cannot be used."""


@dataclass(frozen=True)
class DomainEntry:
    name: str
    bundle: Path
    spec: Path | None


@dataclass(frozen=True)
class Failure:
    name: str
    reason: str


def read_config(path=DEFAULT_CONFIG, root: Path = ROOT) -> list:
    """The domains the settings file lists (DomainEntry), with paths resolved. Raises ConfigError."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"설정 파일을 읽을 수 없습니다: {e}") from None
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ConfigError(f"설정 파일이 올바른 JSON이 아닙니다 ({path}): {e}") from None
    if not isinstance(data, dict) or set(data) != {"domains"}:
        raise ConfigError(f'설정은 {{"domains": {{...}}}} 꼴의 객체여야 합니다 ({path})')
    domains = data["domains"]
    if not isinstance(domains, dict) or not domains:
        raise ConfigError(f"domains: 도메인이 하나 이상 있는 객체여야 합니다 ({path})")
    problems, entries = [], []
    for name, entry in domains.items():
        if not NAME.fullmatch(name):
            problems.append(f"{name!r}: 도메인 이름은 영어 소문자로 시작하고 영어 소문자, 숫자, _만 씁니다")
            continue
        if not isinstance(entry, dict):
            problems.append(f"{name}: 객체여야 합니다")
            continue
        problems += [f"{name}.{key}: 모르는 키입니다 ({', '.join(ENTRY_KEYS)} 중 하나)" for key in entry
                     if key not in ENTRY_KEYS]
        if not isinstance(entry.get("bundle"), str) or not entry["bundle"].strip():
            problems.append(f"{name}.bundle: 서빙 묶음 폴더의 경로(문자열)가 있어야 합니다")
        if "spec" in entry and (not isinstance(entry["spec"], str) or not entry["spec"].strip()):
            problems.append(f"{name}.spec: 명세 파일의 경로(문자열)여야 합니다. 명세가 없으면 키를 빼 주세요")
        if not problems:
            entries.append(DomainEntry(name, root / entry["bundle"],
                                       root / entry["spec"] if "spec" in entry else None))
    if problems:
        raise ConfigError(f"설정 파일의 틀린 곳 ({path}):\n" + "\n".join(f"  {p}" for p in problems))
    return entries


def load_domains(entries: list) -> tuple:
    """({name: Recommender} for the domains that loaded, [Failure] for the others)."""
    loaded, failures = {}, []
    for e in entries:
        try:
            loaded[e.name] = Recommender.open(e.bundle, e.spec)
        except BundleError as err:
            failures.append(Failure(e.name, f"묶음 오류: {err}"))
        except SpecError as err:
            failures.append(Failure(e.name, f"명세 오류 ({e.spec}): " + " / ".join(err.problems)))
    return loaded, failures
