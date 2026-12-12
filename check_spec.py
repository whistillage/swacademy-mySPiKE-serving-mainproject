"""Check a spec against a serving bundle without starting the server (harness design 6.4). Run it after editing a spec,
before restarting the server.

    python check_spec.py specs/<domain>.json --bundle <bundle folder> [--attributes attributes/<domain>.csv]

With --attributes the spec may use the rule-only relations and values of that file (and the file is checked too).
Prints every mistake, each with its rule number and key. Exit codes: 0 passed, 2 the spec or the attribute file
has mistakes, 3 the bundle failed a check.
"""

import argparse
import sys
from pathlib import Path

from serving.attributes import AttributesError, load_attributes
from serving.bundle import BundleError, load_bundle
from serving.rules import Attributes
from serving.spec import SpecError, load_spec


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="check a spec against a serving bundle")
    p.add_argument("spec", type=Path, help="spec file, e.g. specs/<domain>.json")
    p.add_argument("--bundle", type=Path, required=True, help="the domain's serving bundle folder")
    p.add_argument("--attributes", type=Path, help="the domain's rule-only attribute file")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        bundle = load_bundle(a.bundle)
    except BundleError as e:
        print(f"묶음 오류: {e}")
        return 3
    try:
        extra = None if a.attributes is None else load_attributes(a.attributes, bundle)
    except AttributesError as e:
        print(f"속성 파일 오류 {len(e.problems)}개 ({a.attributes}):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    try:
        spec = load_spec(a.spec, Attributes(bundle, extra))
    except SpecError as e:
        print(f"명세 오류 {len(e.problems)}개 ({a.spec}):\n" + "\n".join(f"  {p}" for p in e.problems))
        return 2
    files = "" if extra is None else f", 속성 파일 {a.attributes.name} (sha256 {extra.label})"
    inputs = f", 입력 {', '.join(spec.inputs)}" if spec.inputs else ""
    print(f"통과: {a.spec} 버전 {spec.label}, {bundle.dataset}{files}, 목록 {spec.list_length}개, "
          f"규칙 {len(spec.rules)}개{inputs}"
          + f"\n{spec.levels_text()}" + (f"\n{spec.rows.text()}" if spec.rows else "") + "".join(f"\n  {k}. {r.name} ({r.summary()})" for k, r in enumerate(spec.rules, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
