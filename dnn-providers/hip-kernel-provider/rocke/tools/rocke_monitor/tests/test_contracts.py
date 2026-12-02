# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/contracts.py, the tree check `contracts`: options a program's command line does not accept, and new
opt-out switches that callers passing the program's other ones do not pass. Made-up programs and callers
(tests/tree_repo.py)."""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import contracts  # noqa: E402

RUN = f"{K}/tools/kit_run.py"
QUICK = f"{K}/ci/quick.py"
SH = f"{K}/scripts/ci.sh"
CMAKE = f"{K}/CMakeLists.txt"
TEST = f"{K}/tests/test_kit_run.py"
PROGRAM = """import argparse


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true")
    p.add_argument("--no-lint", action="store_true")
    p.add_argument("--no-docs", action="store_true")
    p.add_argument("--jobs", "-j", type=int, default=1)
    p.parse_args(argv)
    return 0
"""
QUICK_PY = """import subprocess
import sys

RUNNER = "tools/kit_run.py"


def quick():
    return subprocess.call([sys.executable, RUNNER, "--no-lint", "--no-docs"])


def full():
    return subprocess.call([sys.executable, "tools/kit_run.py", "--jobs", "4", "--legacy"])
"""
CI_SH = (
    "#!/bin/bash\nset -e\npython3 tools/kit_run.py --fast \\\n  --jobs 4 && echo done\n"
)
CMAKE_TXT = (
    "add_custom_target(check\n"
    "  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/kit_run.py --fast\n"
    ")\n"
)
REFUSAL = """
    def test_refuses_{0}(self):
        r = subprocess.run([sys.executable, "tools/kit_run.py", "--{0}"], capture_output=True, text=True)
        self.assertIn("unrecognized arguments", r.stderr)
"""
TEST_PY = (
    "import subprocess\nimport sys\nimport unittest\n\n\nclass TestRunAll(unittest.TestCase):"
    + REFUSAL.format("gone")
)
BASE = {RUN: PROGRAM, QUICK: QUICK_PY, SH: CI_SH, CMAKE: CMAKE_TXT, TEST: TEST_PY}

SPECIAL = """import argparse
import sys

# p.add_argument("--in-a-comment")


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--color", action=argparse.BooleanOptionalAction)
    p.add_argument("--then", nargs=argparse.REMAINDER)
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
    return p.parse_args()
"""


def items(base: dict, pr: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        return contracts.check(Repo(d, base, pr).trees(), {})


def call(path: str, hint: str, *options: str) -> contracts.Call:
    return contracts.Call(
        path, 1, frozenset({1}), "run.py", hint, tuple((o, 1) for o in options)
    )


def found(path: str, text: str) -> list[tuple]:
    """(line, hint, options) of each call of kit_run.py in TEXT."""
    return [
        (c.line, c.hint, c.options) for c in contracts.calls(path, text, {"kit_run.py"})
    ]


class TestPrograms(unittest.TestCase):
    def test_what_a_program_accepts(self):
        p = contracts.program(RUN, PROGRAM)
        self.assertEqual(
            p.options, {"--fast", "--no-lint", "--no-docs", "--jobs", "-j"}
        )
        self.assertTrue(p.known and p.abbrev)
        for option, ok in (
            ("--fast", True),
            ("--fa", True),
            ("--help", True),
            ("--jobs", True),
            ("--slow", False),
        ):
            with self.subTest(option=option):
                self.assertEqual(contracts.accepts([p], option), ok)
        self.assertIsNone(contracts.program(f"{K}/lib.py", "def f():\n    pass\n"))
        self.assertIsNone(contracts.program(f"{K}/run.sh", PROGRAM))

    def test_twins_the_rest_of_the_line_names_it_reads_and_no_abbreviations(self):
        p = contracts.program(RUN, SPECIAL)
        self.assertEqual(p.options, {"--color", "--no-color", "--then"})
        self.assertEqual(p.mentioned, {"--legacy"})
        self.assertEqual(p.rest, {"--then"})
        self.assertFalse(p.abbrev)
        for option, ok in (
            ("--no-color", True),
            ("--legacy", True),
            ("--col", False),
            ("--in-a-comment", False),
        ):
            with self.subTest(option=option):
                self.assertEqual(contracts.accepts([p], option), ok)
        passes = call(QUICK, "run.py", "--bad", "--then", "--after")
        self.assertEqual(contracts.unaccepted(passes, [p]), [("--bad", 1)])
        self.assertEqual(
            contracts.unaccepted(passes, [p, contracts.program(RUN, PROGRAM)]),
            [("--bad", 1)],
        )

    def test_a_program_whose_text_does_not_hold_its_options_accepts_any(self):
        head = "import argparse\n\n\ndef main():\n    p = argparse.ArgumentParser()\n"
        for tail in (
            "    for name in NAMES:\n        p.add_argument(name)\n",
            "    return p.parse_known_args()\n",
            "    q = argparse.ArgumentParser(parents=[common()])\n",
            "    add_shared_options(p)\n",
        ):
            with self.subTest(tail=tail):
                p = contracts.program(RUN, head + tail)
                self.assertFalse(p.known)
                self.assertTrue(contracts.accepts([p], "--anything"))
        own = (
            head
            + "    add_mine(p)\n\n\ndef add_mine(p):\n    p.add_argument('--mine')\n"
        )
        p = contracts.program(RUN, own)
        self.assertTrue(p.known)
        self.assertEqual(p.options, {"--mine"})


class TestCalls(unittest.TestCase):
    def test_python_lists_strings_path_joins_and_assigned_names(self):
        text = '''"""Calls tools/kit_run.py --gone in a docstring."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
HERE = os.path.dirname(__file__)


def lint(n):
    cmd = [sys.executable, str(ROOT / "tools" / "kit_run.py"), "--no-lint", "--jobs", str(n), "--", "--x"]
    subprocess.call(cmd)
    os.system(f"python3 {ROOT}/tools/kit_run.py --fast --jobs=3")
    subprocess.call([sys.executable, os.path.join(HERE, "..", "tools", "kit_run.py"), "--fast"])
    # subprocess.call(["tools/kit_run.py", "--gone"])
    runner = ROOT / "tools" / "kit_run.py"
    return subprocess.call([sys.executable, runner, "--no-docs"])


def other():
    return [runner, "--not-this-one"]


def wrapped():
    return subprocess.call([sys.executable, "tools/ci.py", "--runner", "tools/kit_run.py", "--jobs", "4"])
'''
        hint = "tools/kit_run.py"
        self.assertEqual(
            found(f"{K}/ci/lint.py", text),
            [
                (12, hint, (("--no-lint", 12), ("--jobs", 12))),
                (14, hint, (("--fast", 14), ("--jobs", 14))),
                (15, "../" + hint, (("--fast", 15),)),
                (17, hint, ()),
                (18, hint, (("--no-docs", 18),)),
            ],
        )

    def test_a_test_that_expects_a_refusal_calls_nothing(self):
        text = TEST_PY + (
            "\n    def test_runs(self):\n"
            '        subprocess.run(["python3", "tools/kit_run.py", "--fast"], check=True)\n'
        )
        self.assertEqual(
            found(TEST, text), [(12, "tools/kit_run.py", (("--fast", 12),))]
        )
        self.assertEqual(len(found(f"{K}/ci/refusal.py", text)), 2)

    def test_a_command_line_in_a_string_of_a_test_is_sample_text(self):
        text = (
            'HOOKS = """\n'
            "  - entry: python3 tools/kit_run.py --strict\n"
            '"""\n'
            "\n\ndef test_hooks():\n"
            '    subprocess.run(["python3", "tools/kit_run.py", "--fast"], check=True)\n'
        )
        self.assertEqual(found(TEST, text), [(7, "tools/kit_run.py", (("--fast", 7),))])
        self.assertEqual(
            [c[0] for c in found(f"{K}/ci/hooks.py", text)],
            [2, 7],
        )

    def test_shell_yaml_and_cmake_commands(self):
        sh = (
            "#!/bin/bash\n"
            "# python3 tools/kit_run.py --gone\n"
            "python3 tools/kit_run.py --fast \\\n"
            "  --jobs 4 && echo --done\n"
            "X=$(python3 ${ROOT}/tools/kit_run.py --no-lint) ; echo --also\n"
            "python3 tools/ci.py --runner tools/kit_run.py --jobs 4\n"
            "python3 -m pytest tools/kit_run.py --capture=no\n"
            "check --runner=tools/kit_run.py --jobs 2\n"
        )
        self.assertEqual(
            found(SH, sh),
            [
                (3, "tools/kit_run.py", (("--fast", 3), ("--jobs", 4))),
                (5, "tools/kit_run.py", (("--no-lint", 5),)),
            ],
        )
        yml = (
            "jobs:\n  check:\n    steps:\n"
            "      - run: python3 prov/kit/tools/kit_run.py --fast --jobs 2  # nightly --gone\n"
        )
        self.assertEqual(
            found(f"{K}/ci/pipeline.yml", yml),
            [(4, "prov/kit/tools/kit_run.py", (("--fast", 4), ("--jobs", 4)))],
        )
        cmake = (
            CMAKE_TXT.replace("--fast\n", "--fast\n  COMMAND echo --not-an-option\n")
            + "# add_test(NAME x COMMAND kit_run.py --gone)\n"
        )
        self.assertEqual(
            found(CMAKE, cmake), [(2, "tools/kit_run.py", (("--fast", 2),))]
        )
        self.assertEqual(found(f"{K}/notes.md", sh), [])

    def test_a_call_runs_the_programs_its_path_names_or_the_nearest(self):
        paths = ["a/tools/run.py", "b/tools/run.py", "a/x/run.py"]
        for c, want in (
            (call("c/ci.sh", "x/run.py"), ["a/x/run.py"]),
            (call("a/ci/c.py", "../tools/run.py"), ["a/tools/run.py"]),
            (call("b/ci/c.py", "run.py"), ["b/tools/run.py"]),
            (call("c/d.py", "tools/run.py"), ["a/tools/run.py", "b/tools/run.py"]),
            (call("c/d.py", "run.py"), paths),
            (call("c/d.py", "y/run.py"), []),
        ):
            with self.subTest(call=c):
                self.assertEqual(contracts.resolve(c, paths), want)


class TestCheck(unittest.TestCase):
    def test_an_option_no_program_defines_is_a_flag_one_passed_before_a_lead(self):
        pr = {
            QUICK: QUICK_PY.replace('"4", "--legacy"]', '"8", "--legacy", "--strict"]'),
            SH: CI_SH + "python3 tools/kit_run.py --fast --jobs=2 --keep-going\n",
            TEST: TEST_PY + REFUSAL.format("fsat"),
            RUN: PROGRAM.replace(
                "ArgumentParser()",
                'ArgumentParser(epilog="example: kit_run.py --fast --verbose")',
            ),
        }
        self.assertEqual(
            items(BASE, pr),
            [
                {
                    "at": f"{QUICK}:12",
                    "what": f"passes `--legacy` to {RUN}, which does not define it, as before the PR",
                    "lead": True,
                },
                {
                    "at": f"{QUICK}:12",
                    "what": f"passes `--strict` to {RUN}, which does not define it",
                },
                {
                    "at": f"{SH}:5",
                    "what": f"passes `--keep-going` to {RUN}, which does not define it",
                },
            ],
        )

    def test_an_option_the_pr_removes_is_a_flag_at_every_call_that_passes_it(self):
        pr = {
            RUN: PROGRAM.replace(
                '    p.add_argument("--fast", action="store_true")\n', ""
            )
        }
        what = f"passes `--fast` to {RUN}, which accepted it before the PR and does not now"
        self.assertEqual(
            items(BASE, pr),
            [{"at": f"{CMAKE}:2", "what": what}, {"at": f"{SH}:3", "what": what}],
        )

    def test_a_new_opt_out_switch_is_a_lead_where_a_call_passes_the_others(self):
        new = '    p.add_argument("--no-types", action="store_true")\n'
        pr = {
            RUN: PROGRAM.replace(
                '    p.add_argument("--jobs"', new + '    p.add_argument("--jobs"'
            )
        }
        self.assertEqual(
            items(BASE, pr),
            [
                {
                    "at": f"{QUICK}:8",
                    "what": f"passes the opt-out switches `--no-docs`, `--no-lint` of {RUN} but not the "
                    "`--no-types` the PR adds: what that turns off now runs in this call",
                    "lead": True,
                }
            ],
        )
        self.assertEqual(
            items({**BASE, QUICK: QUICK_PY.replace('"--no-docs"', '"--fast"')}, pr), []
        )

    def test_calls_outside_the_project_roots_and_programs_without_a_command_line(self):
        pr = {
            "other/run.sh": "python3 prov/kit/tools/kit_run.py --gone\n",
            f"{K}/ci/lib_user.sh": "python3 lib.py --gone\n",
            f"{K}/lib.py": "def f():\n    pass\n",
        }
        self.assertEqual(items(BASE, pr), [])


if __name__ == "__main__":
    unittest.main()
