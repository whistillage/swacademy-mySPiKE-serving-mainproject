"""The server's settings (MCP server design 2.1): which domains it serves, from configs/serve.json.

    {"data_root": "../mySPiKE/data",
     "domains": {"interior_room": {"bundle": "interior_room_v4b_mu3/train/.../export",
                                   "spec": "specs/interior_room.json",
                                   "attributes": "attributes/interior_room.csv",
                                   "row_order": "attributes/interior_room_rows.csv", "photo_spread": 0.736,
                                   "extra_items": "interior_room_v4b_mu3/train/.../extra_photo_text",
                                   "reasons": "reasons/interior_room.json"}}}

Where the data is (10-4): the bundles and extra item folders are not in this repository, so their paths start at the
data root: the environment variable SPIKE_DATA_ROOT when set (e.g. /data in a container), else "data_root" (relative
to this repository), else this repository itself. The other files (spec, attributes, row_order, reasons) are in this
repository and their paths start here.

A domain name is what clients call it by, kept apart from the data version: a new bundle keeps the name. "spec" may
be left out: the domain then has no rules (the model's order, purchased items left out). "attributes" (the rule-only
attribute file), "row_order" (the row order file) and "photo_spread" (the score spread of photo vectors, harness
design 3.4) may be left out too (MCP server design 2.1), and so may "extra_items" (the score-only extra items
folder, extra.py, 9-9) and "reasons" (the score reasons' template, reasons.py, B-4: without it, or when the bundle
has no explain/ or phrases/ folder, the domain gives no reasons).

load_domains() loads every domain it can: a domain whose bundle fails a check or whose attribute file, row order file
or spec has mistakes is left out, with the reason, and the others still load. A problem with the reasons only
leaves the domain without them (Recommender.reasons_problem). A mistake in the settings file itself
stops everything (ConfigError).
"""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from serving.attributes import AttributesError
from serving.bundle import BundleError
from serving.recommender import Recommender
from serving.spec import SpecError

ROOT = Path(__file__).resolve().parents[1]            # this repository
DEFAULT_CONFIG = ROOT / "configs" / "serve.json"
NAME = re.compile(r"[a-z][a-z0-9_]*")
ENTRY_KEYS = ("bundle", "spec", "attributes", "row_order", "photo_spread", "extra_items", "reasons")
FILE_KEYS = {"spec": "명세 파일", "attributes": "규칙 전용 속성 파일", "row_order": "줄 순서 파일",
             "extra_items": "추가 상품 폴더", "reasons": "이유 틀 파일"}
DATA_KEYS = ("bundle", "extra_items")        # under the data root; the other paths are in this repository
DATA_ROOT_ENV = "SPIKE_DATA_ROOT"


def data_root(setting, root: Path = ROOT) -> Path:
    """Where the bundles are: $SPIKE_DATA_ROOT, else the settings' data_root (relative to root), else root."""
    env = os.environ.get(DATA_ROOT_ENV, "").strip()
    if env:
        return root / env                    # an absolute path stays as it is
    return root / setting if setting else root


class ConfigError(Exception):
    """The settings file cannot be used."""


@dataclass(frozen=True)
class DomainEntry:
    name: str
    bundle: Path
    spec: Path | None
    attributes: Path | None = None
    row_order: Path | None = None
    photo_spread: float | None = None
    extra_items: Path | None = None
    reasons: Path | None = None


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
    if not isinstance(data, dict) or "domains" not in data or set(data) - {"domains", "data_root"}:
        raise ConfigError(f'설정은 {{"domains": {{...}}}} 꼴의 객체여야 합니다 (그 밖에는 "data_root"만) ({path})')
    domains = data["domains"]
    if not isinstance(domains, dict) or not domains:
        raise ConfigError(f"domains: 도메인이 하나 이상 있는 객체여야 합니다 ({path})")
    problems, entries = [], []
    setting = data.get("data_root")
    if "data_root" in data and (not isinstance(setting, str) or not setting.strip()):
        problems.append("data_root: 묶음이 있는 폴더의 경로(문자열)여야 합니다. 없으면 키를 빼 주세요")
    base = data_root(setting if isinstance(setting, str) and setting.strip() else None, root)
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
        for key, what in FILE_KEYS.items():
            if key in entry and (not isinstance(entry[key], str) or not entry[key].strip()):
                problems.append(f"{name}.{key}: {what}의 경로(문자열)여야 합니다. 없으면 키를 빼 주세요")
        spread = entry.get("photo_spread")
        if "photo_spread" in entry and not (isinstance(spread, (int, float)) and not isinstance(spread, bool)
                                            and math.isfinite(spread) and spread > 0):
            problems.append(f"{name}.photo_spread: 0보다 큰 수여야 합니다 ({spread!r})")
        if not problems:
            paths = {key: (base if key in DATA_KEYS else root) / entry[key] if key in entry else None
                     for key in FILE_KEYS}
            entries.append(DomainEntry(name, base / entry["bundle"], paths["spec"], paths["attributes"],
                                       paths["row_order"], None if spread is None else float(spread),
                                       paths["extra_items"], paths["reasons"]))
    if problems:
        raise ConfigError(f"설정 파일의 틀린 곳 ({path}):\n" + "\n".join(f"  {p}" for p in problems))
    return entries


def load_domains(entries: list) -> tuple:
    """({name: Recommender} for the domains that loaded, [Failure] for the others)."""
    loaded, failures = {}, []
    for e in entries:
        try:
            loaded[e.name] = Recommender.open(e.bundle, e.spec, e.attributes, e.photo_spread, e.row_order,
                                             e.extra_items, e.reasons)
        except BundleError as err:
            failures.append(Failure(e.name, f"묶음 오류: {err}"))
        except AttributesError as err:
            failures.append(Failure(e.name, "속성 파일 오류: " + " / ".join(err.problems)))
        except SpecError as err:
            failures.append(Failure(e.name, f"명세 오류 ({e.spec}): " + " / ".join(err.problems)))
    return loaded, failures
