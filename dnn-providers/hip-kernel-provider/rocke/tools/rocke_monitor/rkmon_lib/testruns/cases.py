# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tests a job's output lists, read from its JUnit files or its results file. Standard library only and no import
of the package, so the job script runs this file alone on the job's node to pick the tests its flaky rerun reruns:
`python3 cases.py failing --output <folder> --results json|junit --out <file>` writes the failing tests (`failing`),
one `<test><tab><module>` a line (a test whose name or module holds a tab or a line break left out; none when the
output does not read), and exits 0.

- TAIL_LINES: the lines of a case's output kept as its tail (20).
- RESULTS_FILE: the results file a `json` job writes in its output folder (`testruns_results.json`); JUNIT_FOLDER: the
  folder of a `junit` job's files in its output folder (`junit`, every `*.xml` under it).
- `junit(output) -> [test] | None`: the cases of every JUnit file under OUTPUT's JUNIT_FOLDER, in file and document
  order, as a results file's tests: `classname` -> `module`, `name` -> `test`; `<failure>` -> fail, `<error>` -> error,
  `<skipped>` -> skip, else pass; the first line of the message (or of the element's text) -> `reason`; the last
  TAIL_LINES lines of `<system-out>` -> `tail`; every `<property>` of the case's suites, then of the case,
  -> `properties`, [{name, value}] as they are. None when there is no JUnit file; ValueError naming a file that does
  not parse.
- `tests(output, how) -> [test] | None`: the tests of OUTPUT for a job whose `results` is HOW: `json` RESULTS_FILE's
  `tests`, `junit` `junit(output)`; None when there are none to read (no file, or another kind). ValueError for a
  file that does not read.
- `failing(tests) -> [(module, test)]`: the tests that failed or errored, apart from those that also fail on base
  (`base: fails`), each module and name once (a test with no module has the module "").
- `key(test) -> (module, test)`: what tells a test apart from another of the same name: its module (or "") and its
  name, as strings.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

TAIL_LINES = 20
RESULTS_FILE = "testruns_results.json"
JUNIT_FOLDER = "junit"
_STATUS = (("failure", "fail"), ("error", "error"), ("skipped", "skip"))


def _first_line(el) -> str:
    text = el.get("message") or (el.text or "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def _properties(el) -> list:
    props = el.find("properties")
    if props is None:
        return []
    return [
        {"name": p.get("name"), "value": p.get("value", p.text)}
        for p in props.findall("property")
    ]


def _cases(el, inherited: list) -> list:
    out = []
    here = inherited + (_properties(el) if el.tag == "testsuite" else [])
    for child in el:
        if child.tag == "testsuite":
            out += _cases(child, here)
        elif child.tag == "testcase":
            case = {
                "module": child.get("classname") or "",
                "test": child.get("name") or "",
                "status": "pass",
            }
            for tag, status in _STATUS:
                found = child.find(tag)
                if found is not None:
                    case["status"] = status
                    reason = _first_line(found)
                    if reason:
                        case["reason"] = reason
                    break
            sysout = child.find("system-out")
            if sysout is not None and (sysout.text or "").strip():
                case["tail"] = sysout.text.rstrip("\n").splitlines()[-TAIL_LINES:]
            props = here + _properties(child)
            if props:
                case["properties"] = props
            out.append(case)
    return out


def junit(output) -> list | None:
    """The cases of OUTPUT's JUnit files, or None when it has none."""
    files = sorted(
        glob.glob(
            os.path.join(str(output), JUNIT_FOLDER, "**", "*.xml"), recursive=True
        )
    )
    if not files:
        return None
    out = []
    for path in files:
        try:
            root = ET.parse(path).getroot()
        except (ET.ParseError, OSError) as exc:
            raise ValueError(f"{os.path.relpath(path, str(output))}: {exc}") from None
        out += _cases(root if root.tag == "testsuites" else _wrap(root), [])
    return out


def _wrap(el):
    top = ET.Element("testsuites")
    top.append(el)
    return top


def tests(output, how: str) -> list | None:
    """The tests OUTPUT lists for a job whose `results` is HOW."""
    if how == "junit":
        return junit(output)
    if how != "json":
        return None
    try:
        with open(os.path.join(str(output), RESULTS_FILE), encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"{RESULTS_FILE}: {exc}") from None
    got = doc.get("tests") if isinstance(doc, dict) else None
    return [t for t in got if isinstance(t, dict)] if isinstance(got, list) else None


def failing(found: list) -> list:
    """The failed or errored tests' (module, name), those that also fail on base left out."""
    out = []
    for t in found or []:
        one = key(t)
        if (
            t.get("status") in ("fail", "error")
            and t.get("base") != "fails"
            and one not in out
        ):
            out.append(one)
    return out


def key(test: dict) -> tuple:
    """TEST's module and name."""
    return (str(test.get("module") or ""), str(test.get("test") or ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cases.py")
    ap.add_argument("action", choices=("failing",))
    ap.add_argument("--output", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        keys = failing(tests(a.output, a.results) or [])
    except ValueError:
        keys = []
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(
            f"{test}\t{module}\n"
            for module, test in keys
            if test and not any(c in module + test for c in "\t\n\r")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
