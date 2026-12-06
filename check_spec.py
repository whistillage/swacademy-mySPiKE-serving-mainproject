"""Check a spec against a serving bundle without starting the server (design 5.3). Run it after editing a spec,
before restarting the server.

    python check_spec.py specs/<domain>.json --bundle <bundle folder>

Prints every mistake, each with its rule number and key. Exit codes: 0 passed, 2 the spec has mistakes,
3 the bundle failed a check.
"""

import argparse
import sys
from pathlib import Path

from serving.bundle import BundleError, load_bundle
from serving.rules import Attributes
from serving.spec import SpecError, load_spec


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="check a spec against a serving bundle")
    p.add_argument("spec", type=Path, help="spec file, e.g. specs/<domain>.json")
    p.add_argument("--bundle", type=Path, required=True, help="the domain's serving bundle folder")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        bundle = load_bundle(a.bundle)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
    try:
        spec = load_spec(a.spec, Attributes(bundle))
    except SpecError as e:
        print(f"명세 오류 {len(e.problems)}개 ({a.spec}):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    print(f"통과: {a.spec} 버전 {spec.label}, {bundle.dataset}, 목록 {spec.list_length}개, 규칙 {len(spec.rules)}개"
          + f"\n{spec.levels_text()}" + "".join(f"\n  {k}. {r.name} ({r.relation}, {r.compare_to}, {r.action})" for k, r in enumerate(spec.rules, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
