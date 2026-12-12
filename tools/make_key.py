"""Make a site's access key for the HTTP MCP server and write it to the key file (MCP server design 5.4).

    python tools/make_key.py wine wine
    python tools/make_key.py interior interior_dining interior_room
    python tools/make_key.py wine wine --replace                  (a new key for a site that has one)

The key (spk_<site>_ and 32 random letters) is printed once, on stdout, for the site's settings; the file keeps it.
The file (configs/keys.json, not in git) is made if there is none, readable only by its owner. A domain that
configs/serve.json does not list is written anyway, with a warning (it may be added later). Restart the server to use
the new key.

Exit codes: 0 written, 1 the site has a key already (give --replace), 2 a mistake in the arguments or in the key file
(nothing written).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.keys import DEFAULT_KEYS, NAME, KeysError, check_keys, new_key, unique, write_keys  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "serve.json"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="make a site's access key")
    p.add_argument("site", help="site name (e.g. wine)")
    p.add_argument("domains", nargs="+", help="the domains the key may use")
    p.add_argument("--keys", default=DEFAULT_KEYS, help="key file (default: configs/keys.json)")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="settings file, to warn of unknown domains "
                                                            "(default: configs/serve.json)")
    p.add_argument("--replace", action="store_true", help="replace the site's key (the old key stops working)")
    return p.parse_args(argv)


def served_domains(config: Path) -> set | None:
    """The domain names of the settings file, or None when it cannot be read (no warning then)."""
    try:
        return set(json.loads(Path(config).read_text(encoding="utf-8"))["domains"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def main(argv=None) -> int:
    a = parse_args(argv)
    problems = []
    if not NAME.fullmatch(a.site):
        problems.append(f"사이트 이름은 영어 소문자로 시작하고 영어 소문자, 숫자, _만 씁니다: {a.site!r}")
    problems += [f"도메인 이름이 아닙니다: {d!r}" for d in a.domains if not NAME.fullmatch(d)]
    problems += [f"두 번 적은 도메인: {d}" for d in sorted(set(a.domains)) if a.domains.count(d) > 1]
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    path = Path(a.keys)
    data = {"keys": {}}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
            check_keys(data)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeysError) as e:
            print(f"키 파일을 쓸 수 없어 아무것도 바꾸지 않았습니다 ({path}):\n{e}", file=sys.stderr)
            return 2
    if a.site in data["keys"] and not a.replace:
        print(f"{a.site}의 키가 이미 있습니다. 새 키로 바꾸려면 --replace를 주세요 (옛 키는 더 쓸 수 없게 됩니다)",
              file=sys.stderr)
        return 1
    served = served_domains(a.config)
    unknown = [d for d in a.domains if served is not None and d not in served]
    if unknown:
        print(f"알림: 설정 파일({a.config})에 없는 도메인입니다: {', '.join(unknown)}", file=sys.stderr)
    key = new_key(a.site)
    data["keys"][a.site] = {"key": key, "domains": a.domains}
    check_keys(data)
    write_keys(path, data)
    print(f"{a.site}의 키를 {path}에 적었습니다 (도메인: {', '.join(a.domains)}). 키는 지금 한 번만 보여 줍니다. "
          f"서버를 다시 켜야 쓸 수 있습니다.", file=sys.stderr)
    print(key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
