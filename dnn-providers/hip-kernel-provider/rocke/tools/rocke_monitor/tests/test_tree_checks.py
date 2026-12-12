# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/tree_checks.py (a family of the peer checks: tools/peer_checks.py) and its checks, each on a small made-up repository: a base branch,
a PR branch made from it, and a base branch that moved on after the fork."""

import json
import pathlib
import shlex
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rkmon_lib import (  # noqa: E402
    ctest_entries,
    gitops,
    paths,
    peer_carry,
    peer_checks,
    pr_lines,
    registry,
    review,
    tree_checks,
)
from rkmon_lib.cmake_tests import Entry, Install  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tree_repo import K, Repo, commit, g  # noqa: E402

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "peer_checks.py"

HELPER = (
    "function(kit_test name)\n"
    '  cmake_parse_arguments(PARSE_ARGV 1 ARG "GPU" "" "FILES;ARGS")\n'
    "  add_test(NAME ${name} COMMAND ${KIT_PY} ${KIT_WORKERS} ${ARG_ARGS} ${ARG_FILES})\n"
    "  set_tests_properties(${name} PROPERTIES TIMEOUT ${KIT_TIMEOUT})\n"
    "  if(ARG_GPU)\n"
    "    set_tests_properties(${name} PROPERTIES LABELS gpu RESOURCE_LOCK ${KIT_GPU_LOCK})\n"
    "  endif()\n"
    "endfunction()\n"
)
BASE_LIST = (
    "kit_test(kit_one FILES test_one.py)\n"
    "kit_test(kit_two FILES test_two.py)\n"
    "kit_test(kit_three FILES test_three.py)\n"
    "kit_test(kit_four FILES test_four.py)\n"
    "kit_test(kit_g1 GPU FILES test_g1.py)\n"
    "kit_test(kit_g2 GPU FILES test_g2.py)\n"
    "kit_test(kit_g3 GPU FILES test_g3.py)\n"
    "kit_test(kit_g4 GPU FILES test_g4.py)\n"
    "add_test(NAME kit_odd COMMAND ${KIT_PY} ${KIT_WORKERS} test_odd.py)\n"
    "set_tests_properties(kit_odd PROPERTIES TIMEOUT 5)\n"
    'string(APPEND _KIT_INSTALLED "add_test(kit_inst_one \\"${KIT_PY}\\" \\"test_one.py\\")\\n")\n'
)
PR_LIST = (
    "kit_test(kit_dup FILES test_one.py test_new.py)\n"
    'add_test(NAME kit_raw COMMAND ${KIT_PY} --ignore="tests/x" test_raw.py)\n'
    "set_tests_properties(kit_raw PROPERTIES TIMEOUT 60)\n"
    "kit_test(kit_gone FILES test_gone.py)\n"
    "add_test(NAME kit_g5 COMMAND ${KIT_PY} ${KIT_WORKERS} test_g5.py)\n"
    "set_tests_properties(kit_g5 PROPERTIES LABELS gpu TIMEOUT ${KIT_TIMEOUT})\n"
    "kit_test(kit_main ARGS --ignore=${CMAKE_CURRENT_SOURCE_DIR}/core/test_win.py "
    "FILES ${CMAKE_CURRENT_SOURCE_DIR}/core)\n"
    "if(NOT WIN32)\n  kit_test(kit_win FILES ${CMAKE_CURRENT_SOURCE_DIR}/core/test_win.py)\nendif()\n"
    'kit_test(kit_fast ARGS -m "not slow" FILES test_split.py)\n'
    "kit_test(kit_slow ARGS -m slow FILES test_split.py)\n"
    "if(WIN32)\n  kit_test(kit_os_w FILES test_os.py)\nelse()\n  kit_test(kit_os FILES test_os.py)\nendif()\n"
    "kit_test(kit_late_too FILES ${CMAKE_CURRENT_SOURCE_DIR}/../late/test_late.py)\n"
)


def tests(*names) -> dict:
    return {f"{K}/tests/{n}": "def test_x():\n    pass\n" for n in names}


BASE = {
    f"{K}/cmake/KitTest.cmake": HELPER,
    f"{K}/tests/CMakeLists.txt": BASE_LIST,
    f"{K}/tests/pending.py": 'PENDING = ["tests/test_new.py", "tests/test_one.py"]\n',
    **tests(
        "test_one.py",
        "test_two.py",
        "test_three.py",
        "test_four.py",
        "test_odd.py",
        *(f"test_g{k}.py" for k in range(1, 5)),
    ),
}
PR = {
    f"{K}/tests/CMakeLists.txt": BASE_LIST + PR_LIST,
    **tests(
        "test_new.py",
        "test_raw.py",
        "test_g5.py",
        "test_split.py",
        "test_os.py",
        "core/test_c1.py",
        "core/test_win.py",
    ),
}
LATER = {
    f"{K}/late/CMakeLists.txt": "kit_test(kit_late FILES test_late.py)\n",
    f"{K}/late/test_late.py": "def test_x():\n    pass\n",
}


PENDING = {"pending_registries": [f"{K}/tests/pending.py"]}


def shown(x: dict) -> str:
    """An item's text as its section shows it: its "more" after it."""
    return x["what"] + (f" {x['more']}" if x.get("more") else "")


class TestCtestCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Repo(cls.tmp.name, BASE, PR, LATER)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def whats(self, items) -> list[str]:
        return [f"{x['at']}: {shown(x)}" for x in items]

    def test_each_rule_on_the_merged_tree(self):
        got = self.whats(ctest_entries.check(self.repo.trees(), PENDING))
        self.assertEqual(
            got,
            [
                "tests/CMakeLists.txt:12: kit_dup runs tests/test_one.py, which kit_one also runs: CI runs it twice "
                "(kit_one at tests/CMakeLists.txt:1)",
                "tests/CMakeLists.txt:29: kit_late_too runs late/test_late.py, which kit_late also runs: CI runs it "
                "twice (kit_late at late/CMakeLists.txt:1)",
                'tests/CMakeLists.txt:13: kit_raw: the argument --ignore="tests/x" keeps its quotes, so the program '
                "gets them",
                "tests/CMakeLists.txt:15: kit_gone runs test_gone.py, which the merged tree does not have",
                "tests/CMakeLists.txt:13: kit_raw: TIMEOUT is 60, where 9 of 10 entries of its kind take it from a "
                "variable; no ${KIT_WORKERS}, which 10 of 10 entries of its kind run with",
                "tests/CMakeLists.txt:16: kit_g5: no RESOURCE_LOCK, which 4 of 4 entries labelled gpu set",
                "tests/CMakeLists.txt:18: kit_main leaves out tests/core/test_win.py, which only kit_win runs, under "
                "NOT WIN32: no entry runs it otherwise",
                "tests/CMakeLists.txt:12: kit_dup enrols tests/test_new.py, which tests/pending.py still records as "
                "run by no CI entry",
            ],
        )

    def test_a_file_left_out_only_where_its_runner_is_registered_runs_everywhere(self):
        core = "${CMAKE_CURRENT_SOURCE_DIR}/core"
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": f"kit_test(kit_main FILES {core})\n",
            **tests("core/test_c1.py", "core/test_cli.py"),
        }
        setup = (
            'set(KIT_CLI_ENV "")\nif(TARGET kit_cli AND NOT WIN32)\n  set(KIT_CLI_ENV "KIT_CLI=kit_cli")\n'
            f"endif()\nif(KIT_CLI_ENV)\n  kit_test(kit_cli_parity FILES {core}/test_cli.py)\nendif()\n"
        )
        always = (
            setup
            + f"kit_test(kit_main ARGS --ignore={core}/test_cli.py FILES {core})\n"
        )
        where_run = setup + (
            f'set(KIT_MAIN_ARGS "")\nif(KIT_CLI_ENV)\n  list(APPEND KIT_MAIN_ARGS --ignore={core}/test_cli.py)\n'
            f"endif()\nkit_test(kit_main ARGS ${{KIT_MAIN_ARGS}} FILES {core})\n"
        )
        got = {}
        for name, text in (("always", always), ("where_run", where_run)):
            with tempfile.TemporaryDirectory() as d:
                repo = Repo(d, base, {f"{K}/tests/CMakeLists.txt": text})
                got[name] = self.whats(ctest_entries.check(repo.trees(), {}))
        self.assertEqual(
            got,
            {
                "always": [
                    "tests/CMakeLists.txt:8: kit_main leaves out tests/core/test_cli.py, which only kit_cli_parity "
                    "runs, under TARGET kit_cli AND NOT WIN32: no entry runs it otherwise"
                ],
                "where_run": [],
            },
        )

    def test_the_base_tip_stands_in_when_there_is_no_merge(self):
        self.assertEqual(
            self.whats(ctest_entries.check(self.repo.trees(merged=False), PENDING)),
            self.whats(ctest_entries.check(self.repo.trees(), PENDING)),
        )
        helper = (
            "function(kit_test name)\n"
            '  cmake_parse_arguments(PARSE_ARGV 1 ARG "GPU" "" "FILES")\n'
            "  add_test(NAME ${name} COMMAND ${KIT_PY} ${ARG_FILES})\n"
            "  if(ARG_GPU)\n"
            "    set_tests_properties(${name} PROPERTIES LABELS gpu{lock})\n"
            "  endif()\n"
            "endfunction()\n"
        )
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        ) + "".join(f"kit_test(kit_g{k} GPU FILES test_g{k}.py)\n" for k in range(1, 5))
        base = {
            f"{K}/cmake/KitTest.cmake": helper.replace("{lock}", ""),
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_old FILES test_old.py)\n",
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d", "old"))),
            **tests(*(f"test_g{k}.py" for k in range(1, 5))),
        }
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_new FILES test_old.py)\n"
            + "add_test(NAME kit_g5 COMMAND ${KIT_PY} test_g5.py)\n"
            + "set_tests_properties(kit_g5 PROPERTIES LABELS gpu)\n",
            **tests("test_g5.py"),
        }
        later = {
            f"{K}/cmake/KitTest.cmake": helper.replace(
                "{lock}", " RESOURCE_LOCK gpu_lock"
            )
        }
        for moved, want in (
            (
                True,
                [
                    "tests/CMakeLists.txt:10: kit_g5: no RESOURCE_LOCK, which 4 of 4 entries labelled gpu set"
                ],
            ),
            (False, []),
        ):
            with self.subTest(base_moved_on=moved), tempfile.TemporaryDirectory() as d:
                repo = Repo(d, base, pr, later if moved else None)
                got = ctest_entries.check(repo.trees(merged=False), {})
                self.assertEqual(self.whats(got), want)

    def test_only_the_problems_the_pr_brings_and_what_an_interpreter_runs(self):
        common = (
            "kit_test(kit_one FILES test_one.py)\n"
            "kit_test(kit_two FILES test_two.py)\n"
            "kit_test(kit_three FILES test_three.py)\n"
            "kit_test(kit_four FILES test_four.py)\n"
        )
        pr_list = (
            common
            + "add_test(NAME kit_old COMMAND ${KIT_PY} test_one.py test_two.py)\n"
            "add_test(NAME kit_script COMMAND python ${CMAKE_CURRENT_SOURCE_DIR}/test_three.py --native x)\n"
            "add_test(NAME kit_gone_script COMMAND python3 -u tool_gone.py)\n"
            "add_test(NAME kit_mod COMMAND ${Python3_EXECUTABLE} -m pytest test_four.py)\n"
            "add_test(NAME kit_tool COMMAND python -m kit.tool --check)\n"
            "if(KIT_EXTRA)\n"
            "  kit_test(kit_x FILES ${CMAKE_CURRENT_SOURCE_DIR}/extra/test_x.py)\n"
            "  kit_test(kit_rest ARGS --ignore=${CMAKE_CURRENT_SOURCE_DIR}/extra/test_x.py "
            "FILES ${CMAKE_CURRENT_SOURCE_DIR}/extra)\n"
            "endif()\n"
        )
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": common
            + "add_test(NAME kit_old COMMAND ${KIT_PY} test_one.py)\n",
            **tests("test_one.py", "test_two.py", "test_three.py", "test_four.py"),
        }
        pr = {
            f"{K}/tests/CMakeLists.txt": pr_list,
            **tests("extra/test_x.py", "extra/test_y.py"),
        }
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr)
            items = ctest_entries.check(repo.trees(), {})
        self.assertEqual(
            self.whats(x for x in items if not x.get("lead")),
            [
                "tests/CMakeLists.txt:5: kit_old runs tests/test_two.py, which kit_two also runs: CI runs it twice "
                "(kit_two at tests/CMakeLists.txt:2)",
                "tests/CMakeLists.txt:8: kit_mod runs tests/test_four.py, which kit_four also runs: CI runs it twice "
                "(kit_four at tests/CMakeLists.txt:4)",
                "tests/CMakeLists.txt:7: kit_gone_script runs tool_gone.py, which the merged tree does not have",
            ],
        )
        # the merge base's kit_old already ran test_one.py beside kit_one: a lead, in what the PR touches
        self.assertEqual(
            self.whats(x for x in items if x.get("lead")),
            [
                "tests/CMakeLists.txt:5: kit_old runs tests/test_one.py, which kit_one also runs: CI runs it twice "
                "(the base has it too: not the PR's) (kit_one at tests/CMakeLists.txt:1)"
            ],
        )

    def test_marks_split_a_file_and_only_whole_file_records_count(self):
        mix = (
            "import unittest\n\nimport pytest\n\n\n"
            "class TestCpu(unittest.TestCase):\n    def test_a(self):\n        pass\n\n\n"
            "@pytest.mark.gpu\nclass TestGpu(unittest.TestCase):\n    def test_b(self):\n        pass\n\n\n"
            "def test_c():\n    pass\n"
        )
        registry = (
            "def waiting(path, whole_file=False):\n    return path\n\n\n"
            "def group(*paths, whole_file=False):\n    return list(paths)\n\n\n"
            '_LATER = ["tests/test_p2.py"]\n'
            "RECORDS = [\n"
            '    waiting("tests/test_p1.py", whole_file=True),\n'
            '    waiting("tests/test_p3.py"),\n'
            "    *group(*_LATER, whole_file=True),\n"
            "]\n"
        )
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        )
        cpu = 'kit_test(kit_cpu ARGS -m "not gpu" FILES test_mix.py)\n'
        quoted = (
            'add_test(NAME kit_q COMMAND ${KIT_PY} ${KIT_WORKERS} --ignore="tests/x" test_q.py{v})\n'
            "set_tests_properties(kit_q PROPERTIES TIMEOUT ${KIT_TIMEOUT})\n"
        )
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": common + cpu + quoted.replace("{v}", ""),
            f"{K}/tests/test_mix.py": mix,
            f"{K}/tests/pending.py": registry,
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d", "q"))),
            **tests("test_p1.py", "test_p2.py", "test_p3.py"),
        }
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + cpu
            + quoted.replace("{v}", " -v")
            + "kit_test(kit_gpu GPU FILES test_mix.py::TestGpu)\n"
            + "kit_test(kit_cpu_too FILES test_mix.py::TestCpu)\n"
            + 'kit_test(kit_k ARGS -k "not test_c" FILES test_mix.py::test_c)\n'
            + "kit_test(kit_p FILES test_p1.py test_p2.py test_p3.py)\n",
        }
        registries = {"pending_registries": [f"{K}/tests/pending.py"]}
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr)
            whole = self.whats(
                ctest_entries.check(
                    repo.trees(), dict(registries, pending_whole_file="whole_file")
                )
            )
            every = self.whats(ctest_entries.check(repo.trees(), registries))
        self.assertEqual(
            whole,
            [
                "tests/CMakeLists.txt:9: kit_cpu_too runs tests/test_mix.py, which kit_cpu also runs: CI runs it "
                "twice (kit_cpu at tests/CMakeLists.txt:5; both select TestCpu::test_a)",
                "tests/CMakeLists.txt:11: kit_p enrols tests/test_p1.py (+1 more), which tests/pending.py still "
                "records as run by no CI entry",
                'tests/CMakeLists.txt:6: kit_q: the argument --ignore="tests/x" keeps its quotes, so the program '
                "gets them (the base has it too: not the PR's)",
            ],
        )
        self.assertIn(
            "tests/CMakeLists.txt:11: kit_p enrols tests/test_p1.py (+2 more), which tests/pending.py still "
            "records as run by no CI entry",
            every,
        )

    def test_a_problem_the_base_tip_has_and_a_guessed_landing_are_leads(self):
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        )
        marked = (
            "import pytest\n\n\n"
            "@pytest.mark.slow\ndef test_s():\n    pass\n\n\n"
            "def test_f():\n    pass\n"
        )
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": common + "kit_test(kit_x FILES test_x.py)\n",
            f"{K}/tests/test_x.py": marked,
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d", "z"))),
        }
        # the base branch added an entry of its own that runs the file the PR's changed entry runs
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_x ARGS -v FILES test_x.py)\n"
        }
        later = {f"{K}/dev/CMakeLists.txt": "kit_test(kit_dev FILES test_x.py)\n"}
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr, later)
            items = ctest_entries.check(repo.trees(), {})
        self.assertEqual(
            [(x["at"], shown(x), x.get("lead")) for x in items],
            [
                (
                    "tests/CMakeLists.txt:5",
                    "kit_x runs tests/test_x.py, which kit_dev also runs: CI runs it twice (the base has it too: "
                    "not the PR's) (kit_dev at dev/CMakeLists.txt:1)",
                    True,
                )
            ],
        )
        # the base branch split the entry the PR changes: the merge fails, and the stand-in's pair is a guess;
        # a pair of the PR's own entries is the PR's whatever the merge
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_x FILES test_x.py test_z.py)\n"
            + "kit_test(kit_z FILES test_z.py)\n"
        }
        later = {
            f"{K}/tests/CMakeLists.txt": common
            + 'kit_test(kit_x ARGS -m "not slow" FILES test_x.py)\n'
            + "kit_test(kit_xs ARGS -m slow FILES test_x.py)\n"
        }
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr, later)
            self.assertIsNone(repo.merged)
            items = ctest_entries.check(repo.trees(), {})
        self.assertEqual(
            [(x["at"], shown(x), x.get("lead")) for x in items],
            [
                (
                    "tests/CMakeLists.txt:5",
                    "kit_x runs tests/test_z.py, which kit_z also runs: CI runs it twice (kit_z at "
                    "tests/CMakeLists.txt:6)",
                    None,
                ),
                (
                    "tests/CMakeLists.txt:5",
                    "kit_x runs tests/test_x.py, which kit_xs also runs: CI runs it twice (the base branch changed "
                    "this entry too and the merge fails: how it lands is a guess) (kit_xs at tests/CMakeLists.txt:6; "
                    "both select test_s)",
                    True,
                ),
            ],
        )

    def test_a_deselect_splits_a_file_between_two_entries(self):
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        )
        two = (
            "import pytest\n\n\nclass TestCpu:\n    def test_a(self):\n        pass\n\n\n"
            "@pytest.mark.gpu\nclass TestGpu:\n    def test_b(self):\n        pass\n"
        )
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": common,
            f"{K}/tests/test_two.py": two,
            f"{K}/tests/test_three.py": two,
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d"))),
            **tests("sub/test_y.py", "sub/test_w.py"),
        }
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_host ARGS --deselect=${CMAKE_CURRENT_SOURCE_DIR}/test_two.py::TestGpu "
            "FILES test_two.py)\n"
            + "kit_test(kit_gpu GPU FILES test_two.py::TestGpu)\n"
            + "kit_test(kit_rest ARGS --deselect sub/test_y.py FILES ${CMAKE_CURRENT_SOURCE_DIR}/sub)\n"
            + "kit_test(kit_y FILES sub/test_y.py)\n"
            + "kit_test(kit_all FILES test_three.py)\n"
            + "kit_test(kit_some ARGS --deselect=test_three.py::TestCpu::test_a FILES test_three.py)\n"
        }
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr)
            items = ctest_entries.check(repo.trees(), {})
        self.assertEqual(
            self.whats(items),
            [
                "tests/CMakeLists.txt:9: kit_all runs tests/test_three.py, which kit_some also runs: CI runs it "
                "twice (kit_some at tests/CMakeLists.txt:10; both select TestGpu::test_b)"
            ],
        )

    def test_an_installed_entry_runs_what_the_install_copies(self):
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        )
        # the folder rule leaves the test_local_ files out; a files rule puts one of them back
        install = (
            "install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/ DESTINATION share/kit/tests "
            'PATTERN "test_local_*.py" EXCLUDE)\n'
            "install(FILES ${KIT_DIR}/test_local_z.py DESTINATION share/kit/tests/core)\n"
        )

        def inst(name, arg):
            return f'string(APPEND _KIT_INSTALLED "add_test({name} \\"${{KIT_PY}}\\" \\"{arg}\\")\\n")\n'

        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": "set(KIT_DIR core)\n" + common + install,
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d"))),
            **tests("core/test_c1.py", "core/test_local_y.py", "core/test_local_z.py"),
        }
        pr = {
            f"{K}/tests/CMakeLists.txt": "set(KIT_DIR core)\n"
            + common
            + install
            + inst("kit_inst_core", "${KIT_TESTS}/core")
            + inst("kit_inst_c1", "core/test_c1.py")
            + inst("kit_inst_local", "core/test_local_y.py")
            + inst("kit_inst_z", "core/test_local_z.py")
            + "kit_test(kit_core FILES ${CMAKE_CURRENT_SOURCE_DIR}/core)\n"
            + "kit_test(kit_local FILES core/test_local_y.py)\n"
        }
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr)
            items = ctest_entries.check(repo.trees(), {})
        # the build tree holds every file; the installed tree lacks the ones the install leaves out, and holds the
        # one a files rule copies
        self.maxDiff = None
        self.assertEqual(
            self.whats(items),
            [
                "tests/CMakeLists.txt:12: kit_core runs tests/core/test_local_y.py, which kit_local also runs: CI "
                "runs it twice (kit_local at tests/CMakeLists.txt:13)",
                "tests/CMakeLists.txt:8: kit_inst_core runs tests/core/test_local_z.py, which kit_inst_z also runs: "
                "CI runs it twice (kit_inst_z at tests/CMakeLists.txt:11)",
                "tests/CMakeLists.txt:9: kit_inst_c1 runs tests/core/test_c1.py, which kit_inst_core also runs: CI "
                "runs it twice (kit_inst_core at tests/CMakeLists.txt:8)",
                "tests/CMakeLists.txt:10: kit_inst_local runs tests/core/test_local_y.py, which the install "
                "leaves out",
            ],
        )

    def test_a_script_is_a_kind_of_its_own_and_a_copied_text_one_entry(self):
        def inst(name, args, env=True):
            props = (
                f'set_tests_properties({name} PROPERTIES ENVIRONMENT \\"PYTHONPATH=lib\\")\\n'
                if env
                else ""
            )
            return f'string(APPEND _KIT_INSTALLED "add_test({name} python {args})\\n{props}")\n'

        common = "".join(
            inst(f"kit_e{k}", f"-m pytest test_e{k}.py") for k in range(1, 5)
        )
        base = {
            f"{K}/tests/CMakeLists.txt": common,
            **tests(*(f"test_e{k}.py" for k in range(1, 5))),
        }
        # the pair's text is written under a condition into a variable that is appended to the CTestTestfile's text
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + 'set(_PAIR "")\n'
            + "if(TARGET kit_native)\n"
            + '  string(APPEND _PAIR "add_test(kit_pair python pair_cli.py --native x)\\n")\n'
            + "endif()\n"
            + 'string(APPEND _KIT_INSTALLED "${_PAIR}")\n'
            + inst("kit_e5", "-m pytest test_e5.py", env=False),
            f"{K}/tests/pair_cli.py": "print(1)\n",
            **tests("test_e5.py"),
        }
        with tempfile.TemporaryDirectory() as d:
            items = ctest_entries.check(Repo(d, base, pr).trees(), {})
        self.assertEqual(
            self.whats(items),
            [
                "tests/CMakeLists.txt:10: kit_e5: no ENVIRONMENT, which 4 of 4 entries of its kind set"
            ],
        )

    def test_a_record_stands_while_no_pull_request_entry_runs_a_test_of_the_file(self):
        common = "".join(
            f"kit_test(kit_{n} FILES test_{n}.py)\n" for n in ("a", "b", "c", "d")
        )
        base = {
            f"{K}/cmake/KitTest.cmake": HELPER,
            f"{K}/tests/CMakeLists.txt": common,
            f"{K}/tests/pending.py": (
                'PENDING = ["tests/test_p1.py", "tests/test_p2.py", "tests/test_p3.py"]\n'
            ),
            f"{K}/tests/test_p2.py": (
                "import pytest\n\npytestmark = pytest.mark.slow\n\n\ndef test_s():\n    pass\n"
            ),
            **tests(*(f"test_{n}.py" for n in ("a", "b", "c", "d", "p1", "p3"))),
        }
        # a tier only scheduled CI runs, and an entry whose -m selects none of the file's tests
        pr = {
            f"{K}/tests/CMakeLists.txt": common
            + "kit_test(kit_p1 FILES test_p1.py)\n"
            + "set_tests_properties(kit_p1 PROPERTIES LABELS comprehensive)\n"
            + 'kit_test(kit_p2 ARGS -m "not slow" FILES test_p2.py)\n'
            + "kit_test(kit_p3 FILES test_p3.py)\n"
        }
        data = {"pending_registries": [f"{K}/tests/pending.py"]}
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, base, pr)
            tiers = self.whats(
                ctest_entries.check(
                    repo.trees(), dict(data, scheduled_labels=["comprehensive", "full"])
                )
            )
            every = self.whats(ctest_entries.check(repo.trees(), data))
        p3 = (
            "tests/CMakeLists.txt:8: kit_p3 enrols tests/test_p3.py, which tests/pending.py still records as run "
            "by no CI entry"
        )
        self.assertEqual(tiers, [p3])
        self.assertEqual(
            every,
            [
                "tests/CMakeLists.txt:5: kit_p1 enrols tests/test_p1.py, which tests/pending.py still records as "
                "run by no CI entry",
                p3,
            ],
        )

    def test_a_pr_that_changes_no_cmake_file_is_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(
                d, BASE, {f"{K}/tests/test_two.py": "def test_y():\n    pass\n"}
            )
            self.assertEqual(ctest_entries.check(repo.trees(), PENDING), [])


class TestCtestParts(unittest.TestCase):
    def test_touched_entries(self):
        a = Entry("a", "f", 1, ["p", "x"])
        b = Entry("b", "f", 2, ["p"], {"TIMEOUT": "5"})
        a2 = Entry("a", "f", 9, ["p", "x"])  # moved only
        b2 = Entry("b", "f", 2, ["p"], {"TIMEOUT": "6"})
        c = Entry("c", "f", 3, ["p"], generated=True)
        self.assertEqual(
            ctest_entries.touched([a2, b2, c], [a, b]), {("b", False), ("c", True)}
        )

    def test_a_cmake_file_is_what_the_pr_line_rules_call_one(self):
        self.assertIs(ctest_entries.CMAKE_FILE, pr_lines.CMAKE_FILE)
        for path, cmake in (
            ("k/CMakeLists.txt", True),
            ("k/tests/ctest_lists.cmake", True),
            ("k/CMakeLists.txt.orig", False),
            ("k/notes_cmake.md", False),
        ):
            self.assertEqual(bool(ctest_entries.CMAKE_FILE.search(path)), cmake, path)

    def test_paths_resolve_by_their_longest_suffix_near_the_cmake_file(self):
        p = ctest_entries._Paths(
            ["k/a/test_x.py", "k/b/test_x.py", "k/b/sub/test_y.py", "k/c/test_z.py"]
        )
        self.assertEqual(p.resolve("${D}/test_x.py", "k/b", "file"), "k/b/test_x.py")
        self.assertIsNone(p.resolve("test_x.py", "k/c", "file"))
        self.assertEqual(p.resolve("/install/b/sub", "k", "dir"), "k/b/sub")
        self.assertEqual(p.resolve("./c/test_z.py", "k", "file"), "k/c/test_z.py")
        self.assertEqual(p.resolve("${D}/b", "k", "dir"), "k/b")

    def test_what_an_install_copies(self):
        paths = ctest_entries._Paths(
            [
                "k/t/test_a.py",
                "k/t/test_local_b.py",
                "k/t/sub/test_local_c.py",
                "k/u/test_d.py",
            ]
        )
        rule = Install("k/t/CMakeLists.txt", 1, ("k/t",), ("test_local_*",), ())
        again = Install("k/CMakeLists.txt", 1, ("${ROOT}/t/sub",), (), ())
        kept = ctest_entries.installed([rule, again], paths)
        # a file one rule leaves out and another copies is copied; one no rule's folder holds counts as copied
        self.assertEqual(
            [f for f in paths.tests if kept(f)],
            ["k/t/sub/test_local_c.py", "k/t/test_a.py", "k/u/test_d.py"],
        )
        self.assertFalse(
            ctest_entries.installed([rule], paths)("k/t/sub/test_local_c.py")
        )

    def test_selectors_that_split_two_entries(self):
        e = Entry("e", "f", 1, [])
        r = ctest_entries.Runs(
            {}, frozenset(), frozenset(), "gpu and not slow", None, ()
        )
        s = ctest_entries.Runs({}, frozenset(), frozenset(), "slow", None, ())
        t = ctest_entries.Runs({}, frozenset(), frozenset(), "gpu", None, ())
        self.assertTrue(ctest_entries._split(e, r, e, s))
        self.assertFalse(ctest_entries._split(e, r, e, t))
        self.assertTrue(
            ctest_entries._split(
                Entry("a", "f", 1, [], conditions=("NOT (X)",)),
                t,
                Entry("b", "f", 1, [], conditions=("X",)),
                t,
            )
        )


class TestPytestSelection(unittest.TestCase):
    def test_expressions(self):
        has = {"gpu", "slow"}.__contains__
        for expr, want in (
            (None, True),
            ("gpu", True),
            ("not gpu", False),
            ("gpu and not slow", False),
            ("not (gpu and slow) or exhaustive", False),
            ("(gpu or x) and slow", True),
            ("not not gpu", True),
            ("gpu and", None),
            ("mark(x=1)", None),
            ("(gpu", None),
            ("gpu slow", None),
        ):
            with self.subTest(expr=expr):
                self.assertIs(ctest_entries.evaluate(expr, has), want)

    def test_file_tests_carry_their_marks(self):
        text = textwrap.dedent(
            """\
            import pytest
            from pytest import mark

            pytestmark = [pytest.mark.slow]


            def test_f():
                pass


            @mark.gpu
            def test_g():
                pass


            def helper():
                pass


            @pytest.mark.timeout(5)
            class TestA:
                pytestmark = pytest.mark.exhaustive

                @pytest.mark.parametrize('x', [1])
                def test_m(self, x):
                    pass

                def other(self):
                    pass


            class Inherits(Base.TestCase):
                pass


            class Helper:
                def test_no(self):
                    pass
            """
        )
        Unit = ctest_entries.Unit
        self.assertEqual(
            ctest_entries.file_tests(text),
            [
                Unit("", "test_f", frozenset({"slow"})),
                Unit("", "test_g", frozenset({"slow", "gpu"})),
                Unit(
                    "TestA",
                    "test_m",
                    frozenset({"slow", "timeout", "exhaustive", "parametrize"}),
                ),
                Unit("Inherits", "", frozenset({"slow"})),
            ],
        )
        self.assertIsNone(ctest_entries.file_tests("def f(:\n"))
        self.assertIsNone(ctest_entries.file_tests(None))

    def test_two_entries_share_the_tests_both_select(self):
        units = ctest_entries.file_tests(
            "import pytest\n\n\n"
            "@pytest.mark.gpu\nclass TestG:\n    def test_a(self):\n        pass\n\n\n"
            "class TestH:\n    def test_b(self):\n        pass\n"
        )

        def runs(markers=None, keyword=None, dropped=()):
            return ctest_entries.Runs(
                {}, frozenset(), frozenset(), markers, keyword, (), frozenset(dropped)
            )

        whole, g = frozenset({""}), frozenset({"TestG"})
        h = frozenset({"TestH::test_b[1]"})
        shared, path = ctest_entries._shared, "t/test_x.py"
        self.assertIsNone(shared(runs("not gpu"), whole, runs(), g, units, path))
        self.assertEqual(
            shared(runs("not gpu"), whole, runs(), h, units, path), ["TestH::test_b"]
        )
        self.assertIsNone(shared(runs(), g, runs(), h, units, path))
        self.assertIsNone(
            shared(runs(keyword="not TestH"), whole, runs(), h, units, path)
        )
        self.assertEqual(
            shared(runs(keyword="test_x"), whole, runs(), h, units, path),
            ["TestH::test_b"],
        )
        # both run the file whole: every test, none named
        self.assertEqual(shared(runs(), whole, runs(), whole, units, path), [])
        # tests not read: the node ids alone decide
        self.assertEqual(shared(runs("not gpu"), whole, runs(), g, None, path), [])
        self.assertIsNone(shared(runs(), g, runs(), h, None, path))
        # a --deselect leaves the tests it names out of its entry's run
        drop_h, drop_a = [(path, "TestH")], [(path, "TestG::test_a")]
        self.assertIsNone(shared(runs(dropped=drop_h), whole, runs(), h, units, path))
        self.assertEqual(
            shared(runs(dropped=drop_a), whole, runs(), whole, units, path),
            ["TestH::test_b"],
        )
        self.assertIsNone(shared(runs(dropped=drop_h), whole, runs(), h, None, path))
        self.assertEqual(
            shared(runs(dropped=[(path, "TestG")]), whole, runs(), h, None, path), []
        )
        self.assertEqual(
            shared(
                runs(dropped=[("t/other.py", "TestH")]), whole, runs(), h, units, path
            ),
            ["TestH::test_b"],
        )

    def test_an_entry_runs_a_test_of_the_file_it_selects(self):
        units = ctest_entries.file_tests(
            "import pytest\n\n\n"
            "@pytest.mark.gpu\nclass TestG:\n    def test_a(self):\n        pass\n"
        )
        path = "t/test_x.py"
        host = ctest_entries.Runs({}, frozenset(), frozenset(), "not gpu", None, ())
        every = ctest_entries.Runs({}, frozenset(), frozenset(), None, None, ())
        whole = frozenset({""})
        self.assertFalse(ctest_entries.selected(host, whole, units, path))
        self.assertTrue(ctest_entries.selected(every, whole, units, path))
        self.assertFalse(
            ctest_entries.selected(
                every._replace(dropped=frozenset({(path, "TestG")})), whole, units, path
            )
        )
        self.assertTrue(ctest_entries.selected(host, whole, None, path))

    def test_registry_records(self):
        text = (
            "A = ['k/test_a.py', 'k/test_b.py']\n"
            "R = [w('k/test_c.py', whole_file=True), w('k/test_d.py'), *g(*A, whole_file=True),\n"
            "     g(['k/test_e.py'], whole_file=True), w('k/test_f.py', whole_file=False)]\n"
        )
        whole = ctest_entries.recorded(text, "whole_file")
        names = [f"k/test_{c}.py" for c in "abcdef"]
        self.assertEqual(
            [p for p in names if whole(p)],
            ["k/test_a.py", "k/test_b.py", "k/test_c.py", "k/test_e.py"],
        )
        self.assertTrue(ctest_entries.recorded(text)("k/test_d.py"))
        self.assertFalse(ctest_entries.recorded(text)("k/test_z.py"))
        self.assertFalse(
            ctest_entries.recorded("not python (", "whole_file")("k/test_c.py")
        )
        self.assertFalse(ctest_entries.recorded(None)("k/test_c.py"))


class TestFramework(unittest.TestCase):
    """The tree checks as a family of the peer checks: run, rendered and given their values by peer_checks."""

    def test_a_check_that_cannot_read_its_trees_is_not_run(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Repo(d, BASE, PR)
            res = peer_checks.run(
                "registration",
                types.SimpleNamespace(
                    repo=d, head="0" * 40, base="develop", rocke_path=K, values={}
                ),
            )
            self.assertEqual(
                peer_checks.render(res),
                [
                    "NOT RUN: the head 0000000000 is not in the mirror",
                    "REGISTRATION skip NOT RUN: the head 0000000000 is not in the mirror",
                ],
            )
            self.assertTrue(repo.head)

    def test_registered_in_the_peer_checks_one_registry(self):
        for check, (tag, key, title, lead) in tree_checks.CHECKS.items():
            with self.subTest(check=check):
                self.assertEqual(peer_checks.CHECKS[check], (tag, key, title, lead))
                self.assertIn(check, peer_checks.LINE_CHECKS)
                self.assertEqual(peer_checks.section(check), "tree_checks")
                self.assertEqual(peer_checks.TIME_LIMIT_S[check], 300)
                self.assertIn(check, peer_checks.NICE)
                self.assertEqual(peer_checks.NEEDS[check], ("meta", "merged"))
                self.assertEqual(peer_carry.items_file(check), f"peer_{check}.json")
                self.assertIn(check, peer_carry.line_flags())
        # The package's values are blank: a repository states its own.
        self.assertEqual(
            peer_checks.values({}, "registration"),
            {
                "pending_registries": [],
                "pending_whole_file": "",
                "scheduled_labels": [],
            },
        )
        self.assertEqual(
            peer_checks.values(
                {"tree_checks": {"pending_registries": ["<ROCKE_PATH>/t/p.py"]}},
                "registration",
            )["pending_registries"],
            ["<ROCKE_PATH>/t/p.py"],
        )
        # The other peer checks keep the package's own section, time box and priority.
        self.assertEqual(peer_checks.section("trackers"), "peer_checks")
        self.assertNotIn("trackers", peer_checks.TIME_LIMIT_S)
        self.assertNotIn("trackers", peer_checks.NICE)

    def test_render_items_and_the_status_line(self):
        items = [{"at": f"f:{k}", "what": "w"} for k in range(1, 5)]
        res = {"check": "registration", "items": items, "error": None, "secs": 0.1}
        out = peer_checks.render(res)
        self.assertEqual(out[0], "FLAG f:1: w")
        self.assertEqual(
            out[-1], "REGISTRATION fail 4 registration problems: f:1, f:2, f:3 +1"
        )
        clean = peer_checks.LINE_CHECKS["registration"][3]
        res["items"] = []
        self.assertEqual(peer_checks.render(res), [f"REGISTRATION pass {clean}"])
        res["items"] = [{"at": "f:1", "what": "w", "lead": True}]
        self.assertEqual(
            peer_checks.render(res),
            ["LEAD f:1: w", f"REGISTRATION pass {clean} (+1 lead)"],
        )
        res["items"].append(
            {"at": "f:2", "what": "w", "more": "(a file of that name is at g)"}
        )
        self.assertEqual(
            peer_checks.render(res),
            [
                "FLAG f:2: w (a file of that name is at g)",
                "LEAD f:1: w",
                "REGISTRATION fail 1 registration problem (+1 lead): f:2",
            ],
        )
        # The status line's lead count is what the brief's leads line reads.
        self.assertTrue(peer_checks.LEAD_COUNT.search(peer_checks.verdict(res)[1]))
        self.assertTrue(peer_checks.LEAD_COUNT.search(f"{clean} (+2 leads)"))
        self.assertFalse(peer_checks.LEAD_COUNT.search(clean))

    def test_flags_come_first_and_the_rest_is_counted_by_kind(self):
        leads = [{"at": f"l:{k}", "what": "w", "lead": True} for k in range(30)]
        flags = [{"at": f"f:{k}", "what": "w"} for k in range(3)]
        res = {"check": "registration", "items": leads + flags, "error": None}
        out = peer_checks.render(res)
        self.assertEqual(out[:3], ["FLAG f:0: w", "FLAG f:1: w", "FLAG f:2: w"])
        self.assertEqual(out[peer_checks.SHOWN], f"LEAD +{33 - peer_checks.SHOWN} more")
        flags = [{"at": f"f:{k}", "what": "w"} for k in range(30)]
        res["items"] = leads[:2] + flags
        out = peer_checks.render(res)
        self.assertEqual(
            out[-3:-1], [f"FLAG +{30 - peer_checks.SHOWN} more", "LEAD +2 more"]
        )

    def test_grep_reads_the_lines_that_hold_a_text_under_folders(self):
        base = {
            f"{K}/a.py": "x = kit_run\ny = 1\nkit_run_more = 2\n",
            f"{K}/b/c.sh": "echo kit_run\n",
            "other/d.py": "kit_run\n",
            f"{K}/blob.bin": "kit_run\0\n",
        }
        with tempfile.TemporaryDirectory() as d:
            t = Repo(d, base, {f"{K}/a.py": "x = 0\n"}).trees()
            self.assertEqual(
                t.grep(t.mb, {"kit_run", ""}, [K]),
                {f"{K}/a.py": {1, 3}, f"{K}/b/c.sh": {1}},
            )
            self.assertEqual(
                t.grep(t.mb, ["kit_run"], [K], words=True),
                {f"{K}/a.py": {1}, f"{K}/b/c.sh": {1}},
            )
            self.assertEqual(t.grep(t.head, ["kit_run"], [K]), {f"{K}/b/c.sh": {1}})
            self.assertEqual(t.grep(t.head, ["kit_run"], [])["other/d.py"], {1})
            self.assertEqual(t.grep(t.head, [], [K]), {})
            # No revision: the clone's working tree, as it stands (the base branch here, one file edited).
            (pathlib.Path(d) / K / "b" / "c.sh").write_text("echo\nkit_run\n")
            self.assertEqual(
                t.grep(None, ["kit_run"], [K]),
                {f"{K}/a.py": {1, 3}, f"{K}/b/c.sh": {2}},
            )
            self.assertEqual(
                gitops.grep_lines(d, None, ["kit_run"], [f"{K}/b"]),
                {f"{K}/b/c.sh": {2: "kit_run"}},
            )

    def test_values_resolve_the_watched_folder(self):
        self.assertEqual(
            registry.with_folder(
                {"a": ["<ROCKE_PATH>/x.py", 3], "b": {"c": "<ROCKE_PATH>"}}, "k/rk"
            ),
            {"a": ["k/rk/x.py", 3], "b": {"c": "k/rk"}},
        )
        self.assertEqual(registry.with_folder(None, "k"), None)

    def test_the_tool_runs_a_tree_check_on_the_merge_it_is_given(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out:
            repo = Repo(d, BASE, PR, LATER)
            items = pathlib.Path(out) / peer_carry.items_file("registration")
            one = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(TOOL),
                    "registration",
                    "--repo",
                    d,
                    "--head",
                    repo.head,
                    "--base",
                    "develop",
                    "--rocke-path",
                    K,
                    "--merged",
                    repo.merged,
                    "--values",
                    json.dumps(
                        {"pending_registries": ["<ROCKE_PATH>/tests/pending.py"]}
                    ),
                    "--items-json",
                    str(items),
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            self.assertEqual(one[-1].split(" ")[:3], ["REGISTRATION", "fail", "8"])
            self.assertIn("still records as run by no CI entry", one[-2])
            # Its items, for a later merge-only head's flags to be compared with: the eight flags, as printed; the
            # carry reads each one's place and text, its "more" left out.
            written = json.loads(items.read_text())["registration"]["items"]
            self.assertEqual(
                [f"FLAG {x['at']}: {shown(x)}" for x in written],
                [ln for ln in one if ln.startswith("FLAG ")],
            )
            self.assertTrue(any(x.get("more") for x in written))
            self.assertEqual(
                peer_carry.read(out)["registration"],
                [{"at": x["at"], "what": x["what"]} for x in written],
            )


class TestWiring(unittest.TestCase):
    CFG = {"rocke_path": "rk", "repo": "o/r", "paths": {"working_dir": "/w"}}
    PLAN = {
        "families": [],
        "tests": [],
        "build": False,
        "golden": False,
        "engine_wide": False,
        "outside_rocke": [],
        "libparity": False,
        "_dirs": {},
    }

    def test_each_check_is_its_own_section_on_the_merge_with_the_repositorys_values(
        self,
    ):
        cfg = dict(
            self.CFG, tree_checks={"pending_registries": ["<ROCKE_PATH>/t/p.py"]}
        )
        script = review.checks_script(cfg, 7, "a" * 40, "follow-up", self.PLAN, None)
        self.assertIn(
            "TM=" + "a" * 40 + '; [ "$MERGED" = 1 ] && TM=$(git -C $W rev-parse HEAD',
            script,
        )
        self.assertNotIn("tree_checks.py", script)
        for check, (tag, key, title, lead) in tree_checks.CHECKS.items():
            with self.subTest(check=check):
                self.assertNotIn("'", title)
                sec = script.split(f"sec '{title}'", 1)[1].split("\nsec ", 1)[0]
                values = (
                    " --values "
                    + shlex.quote(
                        json.dumps(
                            peer_checks.values(cfg, check), separators=(",", ":")
                        )
                    )
                    if check in tree_checks.KEYS
                    else ""
                )
                self.assertIn(
                    f"net nice -n 10 timeout 300 python -I -B $M/tools/peer_checks.py {check} --repo $R0 "
                    f"--head {'a' * 40} --base $BREF --rocke-path $K{values} "
                    f'--meta $WK/pr$N/pr/meta.md --merged $TM --items-json "$OUT/peer_{check}.json"',
                    sec,
                )
                self.assertIn(f"grep '^{tag} ' \"$OUT/peer_{check}.txt\"", sec)
                self.assertIn(f"st {key} ", sec)
                self.assertEqual(key in review.LEAD_SECTIONS, lead)
        self.assertIn(
            '"pending_registries":["<ROCKE_PATH>/t/p.py"]',
            review.peer_args(cfg, "registration"),
        )
        # Another peer check keeps its own time box, at normal priority.
        self.assertIn(
            f"\nnet timeout {review.PEER_BUDGET_S} python -I -B $M/tools/peer_checks.py trackers ",
            script,
        )
        gate = review.checks_script(
            self.CFG, 7, "a" * 40, "follow-up", self.PLAN, None, mode="gate"
        )
        self.assertNotIn("peer_checks.py registration", gate)


if __name__ == "__main__":
    unittest.main()
