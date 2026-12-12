# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/lint_checks.py: the lint packs on a PR's added lines, each a rule for a class of bug. Every case below is
invented: a line the rule must flag, and one beside it that it must leave alone. The home repository's rules
(peer_checks.project_rules in its repository defaults) are run on invented lines in its folders.
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rkmon_lib import lint_checks as lc, peer_checks as pc  # noqa: E402
import home_repository  # noqa: E402
from test_peer_checks import HOME, K, diff_of, run_on  # noqa: E402


def found(res: dict) -> list[str]:
    """The places a run's items name."""
    assert res["error"] is None, res["error"]
    return [x["at"] for x in res["items"]]


class TestRules(unittest.TestCase):
    RULE = {"paths": r"^app/", "added": r"\beval\(", "what": "eval of input"}

    def test_one_item_per_rule_and_file_counting_its_lines(self):
        res = run_on(
            "rules",
            {},
            {
                "app/x.py": '"""eval( in a docstring"""\nx = eval(a)\n# eval(b)\ny = eval(b)\n',
                "lib/y.py": "z = eval(c)\n",
            },
            values={"project_rules": [self.RULE]},
        )
        self.assertEqual(
            res["items"],
            [
                {
                    "at": "app/x.py:2",
                    "what": "eval of input: `x = eval(a)` (and 1 more line)",
                }
            ],
        )

    def test_near_patterns_and_a_file_that_is_spared(self):
        rule = {
            "paths": r"\.py$",
            "added": r"subprocess\.run\(",
            "near": [r"timeout="],
            "unless": r"def call_with_deadline",
            "what": "w",
        }
        res = run_on(
            "rules",
            {},
            {
                "a.py": "import subprocess\nsubprocess.run(cmd,\n    timeout=5)\n",
                "b.py": "import subprocess\nsubprocess.run(cmd)\n",
                "c.py": "def call_with_deadline():\n    subprocess.run(cmd, timeout=5)\n",
            },
            values={"project_rules": [rule]},
        )
        self.assertEqual(found(res), ["a.py:2"])

    def test_a_rule_without_what_does_not_run(self):
        res = run_on(
            "rules",
            {},
            {"a.py": "x\n"},
            values={"project_rules": [{"paths": "a", "added": "x"}]},
        )
        self.assertEqual(pc.verdict(res)[0], "skip")
        self.assertIn("not a project_rules rule", res["error"])
        res = run_on(
            "rules",
            {},
            {"a.py": "x\n"},
            values={
                "project_rules": [
                    {"paths": "a", "added": "x", "what": "w", "growth": "yes"}
                ]
            },
        )
        self.assertIn("growth is true or false", res["error"])

    def test_a_needed_file_and_a_list_that_grows(self):
        rules = [
            {
                "paths": r"^tests/",
                "added": r"\bassert_close\(",
                "needs": "lib/compare.py",
                "what": "compare through lib/compare.py",
            },
            {
                "paths": r"allow\.txt$",
                "added": r"^\w",
                "growth": True,
                "what": "an entry added to an allowlist",
            },
        ]
        base = {
            "a/allow.txt": "one\n",
            "b/allow.txt": "one\ntwo\n",
        }
        head = {
            "tests/test_x.py": "assert_close(a, b)\n",
            "a/allow.txt": "one\nthree\n",
            "b/allow.txt": "one\nthree\n",
            "c/allow.txt": "one\n",
        }
        # The helper is not at the head: its rule does not hold. A list that keeps its length does not grow, nor does
        # one the PR starts.
        res = run_on("rules", base, head, values={"project_rules": rules})
        self.assertEqual(found(res), ["a/allow.txt:2"])
        head["lib/compare.py"] = "def compare(a, b):\n    return a == b\n"
        res = run_on("rules", base, head, values={"project_rules": rules})
        self.assertEqual(found(res), ["a/allow.txt:2", "tests/test_x.py:1"])

    def test_the_home_repository_s_rules(self):
        F = home_repository.FOLDER
        P = F.rsplit("/", 1)[0]
        base = {
            f"{F}/library/no_torch_allowlist.txt": "# kept\nlibrary/kernels/a.py\n",
            f"{F}/platform/no_torch_allowlist.txt": "x/a.py\n",
        }
        head = {
            f"{F}/library/kernels/a.py": 'lib = os.path.join(root, "torch/lib")\n',
            f"{F}/library/kernels/b.py": "from rocke.runtime_coexistence import _load\n",
            f"{F}/platform/c.py": 'lib = os.path.join(root, "torch/lib")\n',
            f"{F}/library/no_torch_allowlist.txt": "# kept\nlibrary/kernels/a.py\nlibrary/kernels/z.py\n",
            f"{F}/platform/no_torch_allowlist.txt": "x/sub/a.py\n",
            f"{F}/tools/no_torch_allowlist.txt": "tools/t.py\n",
            f"{P}/CMakeLists.txt": "find_package(pybind11 CONFIG)\n",
            f"{P}/cmake/gated.cmake": 'option(HKP_BUILD_PYTHON "py" OFF)\nfind_package(pybind11 CONFIG)\n',
            f"{P}/cmake/found.cmake": "rocke_locate_pybind11(found)\nif(found)\n  set(HKP_BUILD_PYBIND ON)\nendif()\n",
            f"{F}/CMakeLists.txt": "pybind11_add_module(engine x.cpp)\n",
            f"{P}/src/engines/e/Engine.cpp": "hipMalloc(&p, n);\n",
            f"{F}/platform/python/rocke/numeric/compare.py": "def compare(a, b):\n    return a\n",
            f"{F}/library/tests/test_d.py": "np.testing.assert_allclose(a, b)\n",
            f"{F}/library/kernels/e.py": "ok = np.allclose(a, b)\n",
            f"{F}/library/tests/test_f.py": 'subprocess.run([sys.executable, "-c", code])\n',
            f"{F}/platform/tools/k.py": 'subprocess.run([sys.executable, "-c", code])\n',
            f"{F}/platform/tools/g.py": 'subprocess.run(["hipcc", src], timeout=60)\n',
            f"{F}/platform/tools/h.py": 'subprocess.run(["hipcc", src])\n',
            f"{F}/library/tests/test_tool.py": "from rocke.tests.llc import find_tool\n"
            "subprocess.run([find_tool('objdump'), '--version'], timeout=60)\n",
            f"{F}/library/tests/_gate.py": "arch = props.gcnArchName\n",
            f"{F}/library/tests/_gate2.py": "if torch.version.hip:\n    arch = props.gcnArchName\n",
            f"{F}/tools/env.py": "hipGetDeviceProperties(ctypes.byref(props), 0)\n"
            "arch = props.gcnArchName.decode()\n",
        }
        res = run_on("rules", base, head)
        self.assertEqual(
            sorted(found(res)),
            sorted(
                [
                    f"{F}/library/kernels/a.py:1",
                    f"{F}/library/kernels/b.py:1",
                    f"{F}/library/no_torch_allowlist.txt:3",
                    f"{P}/CMakeLists.txt:1",
                    f"{P}/cmake/found.cmake:1",
                    f"{P}/src/engines/e/Engine.cpp:1",
                    f"{F}/library/tests/test_d.py:1",
                    f"{F}/library/tests/test_f.py:1",
                    f"{F}/platform/tools/g.py:1",
                    f"{F}/library/tests/_gate.py:1",
                ]
            ),
        )
        # Without the compare helper at the head, a bare allclose has nothing to be sent to.
        res = run_on(
            "rules",
            {},
            {f"{F}/library/tests/test_d.py": "np.testing.assert_allclose(a, b)\n"},
        )
        self.assertEqual(found(res), [])


class TestLocalPaths(unittest.TestCase):
    def test_paths_of_one_machine_in_files_that_are_not_code(self):
        d = diff_of(
            {
                f"{K}/docs/run.md": "Data in /home/"
                "alice/runs/1.\nSee /home/<user>/runs and $HOME/runs.\n",
                f"{K}/notes.txt": "C:\\Users\\bob\\out.csv\n",
                f"{K}/data/runs.json": '{"log": "/tmp/run7/out.log", "rocm": "/opt/rocm/bin"}\n',
                f"{K}/docs/tmp.md": "Scratch space is /tmp/x.\n",
                f"{K}/tools/x.py": 'ROOT = "/home/' 'alice/runs"\n',
                f"{K}/.github/ci.yml": "path: /home/runner/work\n",
            }
        )
        self.assertEqual(
            [(x["at"], x["what"].split("`")[1]) for x in lc.localpaths(d, K)],
            [
                ("data/runs.json:1", "/tmp/run7"),
                ("docs/run.md:1", "/home/" "alice/"),
                ("notes.txt:1", "C:\\Users\\bob"),
            ],
        )


class TestPylint(unittest.TestCase):
    def lint(self, head: dict) -> list[str]:
        return found(run_on("pylint", {}, head))

    def test_the_machine_s_cpu_count_sizing_a_pool(self):
        self.assertEqual(
            self.lint(
                {
                    "pool.py": "import os\nfrom multiprocessing import Pool\npool = Pool(os.cpu_count())\n",
                    "aware.py": "import os\nn = len(os.sched_getaffinity(0))\nworkers = n or os.cpu_count()\n",
                }
            ),
            ["pool.py:3"],
        )

    def test_a_rule_reads_the_line_s_code_not_its_strings_or_comment(self):
        self.assertEqual(
            self.lint(
                {
                    "cli.py": "import os\n"
                    'HELP = "worker count (default: os.cpu_count() workers)"\n'
                    "jobs = 4  # was os.cpu_count() workers\n"
                    "NOTE = \"check getattr(t, 'is_valid', True) here\"\n"
                    "jobs = os.cpu_count()  # the pool's workers\n"
                }
            ),
            ["cli.py:5"],
        )

    def test_one_entry_of_an_unsorted_listing(self):
        self.assertEqual(
            self.lint(
                {
                    "g.py": 'import glob\nlog = glob.glob("out/*.log")[0]\n'
                    'first = sorted(glob.glob("out/*.log"))[0]\nlib = next(Path(d).glob("*.so"))\n'
                }
            ),
            ["g.py:2", "g.py:4"],
        )

    def test_a_safety_predicate_read_through_getattr_true(self):
        self.assertEqual(
            self.lint(
                {
                    "ga.py": 'if getattr(t, "is_contiguous", True):\n    pass\nname = getattr(t, "name", None)\n'
                }
            ),
            ["ga.py:1"],
        )

    def test_a_crash_told_by_a_negative_return_code(self):
        self.assertEqual(
            self.lint(
                {
                    "rc.py": "import subprocess\np = subprocess.run(cmd)\nif p.returncode < 0:\n    crashed = True\n",
                    "rc_win.py": "import subprocess, sys\np = subprocess.run(cmd)\n"
                    "if p.returncode < 0 or sys.platform == 'win32':\n    crashed = True\n",
                }
            ),
            ["rc.py:3"],
        )

    def test_a_query_of_device_0_outside_tests(self):
        line = "props = torch.cuda.get_device_properties(0)\n"
        self.assertEqual(
            self.lint({"lib/dev.py": line, "tests/test_dev.py": line}), ["lib/dev.py:1"]
        )

    def test_a_standard_library_name_newer_than_the_project_allows(self):
        res = run_on(
            "pylint",
            {},
            {
                "pyproject.toml": '[project]\nrequires-python = ">=3.9"\n',
                "pkg/new.py": "from itertools import batched\n",
                "pkg/guarded.py": "import sys\nif sys.version_info >= (3, 12):\n    from itertools import batched\n",
            },
        )
        self.assertEqual(
            res["items"],
            [
                {
                    "at": "pkg/new.py:1",
                    "what": "`itertools.batched` needs Python 3.12; the project allows 3.9",
                }
            ],
        )
        self.assertEqual(
            self.lint(
                {
                    "pyproject.toml": '[project]\nrequires-python = ">=3.12"\n',
                    "pkg/new.py": "from itertools import batched\n",
                }
            ),
            [],
        )

    def test_a_fixture_nothing_defines(self):
        res = run_on(
            "pylint",
            {},
            {
                "tests/conftest.py": "import pytest\npytest_plugins = ['fx.more']\n\n"
                "@pytest.fixture\n"
                "def gpu_arch():\n    return 'gfx'\n",
                "fx/more.py": "import pytest\n\n"
                "@pytest.fixture\ndef board():\n    return 1\n",
                "tests/test_fx.py": "import pytest\n\ndef test_a(gpu_arch, tmp_path, hipcc):\n    pass\n\n"
                "@pytest.mark.parametrize('n', [1, 2])\ndef test_b(n, gpu_arch, board):\n    pass\n\n"
                "def test_c(x=1):\n    pass\n",
                "other/test_star.py": "from helpers import *\n\ndef test_d(anything):\n    pass\n",
            },
        )
        self.assertEqual(found(res), ["tests/test_fx.py:3"])
        self.assertIn("fixture hipcc, which no conftest.py", res["items"][0]["what"])

    def test_marks_kept_under_a_name_and_the_project_s_fixture_decorators(self):
        res = run_on(
            "pylint",
            {},
            {
                "tests/conftest.py": "import pytest\n\n"
                "def _gpu_fixture(fn):\n    return pytest.fixture(scope='session')(fn)\n\n"
                "@_gpu_fixture\ndef any_gpu():\n    return 'gfx'\n",
                "tests/test_marks.py": "import pytest\nfrom helpers import with_spec\n\n"
                "BY_SPEC = pytest.mark.parametrize('spec', [1, 2])\n"
                "ON_GPU = pytest.mark.skipif(False, reason='no GPU')\n\n"
                "@BY_SPEC\ndef test_a(spec, any_gpu):\n    pass\n\n"
                "@ON_GPU\ndef test_b(spec):\n    pass\n\n"
                "@with_spec\ndef test_c(spec):\n    pass\n",
            },
        )
        # A mark kept under a name gives its parameters; a skip mark gives none; an imported decorator may give any.
        self.assertEqual(found(res), ["tests/test_marks.py:12"])

    def test_a_test_below_the_main_block(self):
        self.assertEqual(
            self.lint(
                {
                    "tests/test_main.py": "import unittest\n\nclass TestA(unittest.TestCase):\n"
                    "    def test_a(self):\n        pass\n\nif __name__ == '__main__':\n    unittest.main()\n\n"
                    "class TestB(unittest.TestCase):\n    def test_b(self):\n        pass\n"
                }
            ),
            ["tests/test_main.py:10"],
        )

    def test_two_options_with_one_default_compared(self):
        self.assertEqual(
            self.lint(
                {
                    "cli.py": "import argparse\nDEFAULT = pathlib.Path('out')\nap = argparse.ArgumentParser()\n"
                    "ap.add_argument('--src', default=DEFAULT)\nap.add_argument('--dst', default=DEFAULT)\n"
                    "a = ap.parse_args()\nif a.src == a.dst:\n    raise SystemExit('same')\n"
                }
            ),
            ["cli.py:5"],
        )

    def test_a_bool_field_without_its_siblings_type_check(self):
        self.assertEqual(
            self.lint(
                {
                    "cfg.py": "from dataclasses import dataclass\n\n@dataclass\nclass Cfg:\n    fast: bool = False\n"
                    "    safe: bool = True\n\n    def __post_init__(self):\n"
                    "        if not isinstance(self.fast, bool):\n            raise TypeError('fast must be a bool')\n"
                }
            ),
            ["cfg.py:6"],
        )

    def test_a_clamped_divisor(self):
        self.assertEqual(
            self.lint(
                {
                    "split.py": "def split(total, cfg):\n    n = max(1, cfg.workers)\n    return total // n\n",
                    "fine.py": "def width(cfg):\n    return max(1, cfg.workers)\n",
                }
            ),
            ["split.py:2"],
        )

    def test_a_device_address_kept_without_its_buffer(self):
        self.assertEqual(
            self.lint(
                {
                    "buf.py": "class View:\n    def __init__(self, buf):\n        self.ptr = buf.data_ptr()\n\n"
                    "class Kept:\n    def __init__(self, buf):\n        self.buf = buf\n"
                    "        self.ptr = buf.data_ptr()\n\n"
                    "class Raw:\n    def __init__(self, dev_buf, nbytes, seed):\n"
                    "        self.addr = int(dev_buf)\n        self.n = int(nbytes)\n        self.seed = int(seed)\n"
                }
            ),
            ["buf.py:3", "buf.py:12"],
        )


# C/C++ files that the flag cpplint and the lead lintleads both read: each finds its own lines.
CXX_HEAD = {
    "src/a.cpp": "void f() {\n"
    "  const Graph g = make();\n"
    "  auto& m = const_cast<Graph&>(g);\n"
    "  m.add(1);\n"
    "}\n"
    "bool g2() {\n"
    "  try {\n"
    "    run();\n"
    "  } catch (...) {\n"
    "    return false;\n"
    "  }\n"
    "  try {\n"
    "    run();\n"
    "  } catch (const std::exception& e) {\n"
    "    log(e.what());\n"
    "    return false;\n"
    "  }\n"
    "  return true;\n"
    "}\n"
    "int wrap(int a, int b, int n) {\n"
    "  int d = a - b;\n"
    "  return d % n;\n"
    "}\n"
    "int wrap2(int a, int b, int n) {\n"
    "  int d = a - b;\n"
    "  return ((d % n) + n) % n;\n"
    "}\n"
    "void q() { hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); }\n",
    "include/x/api.h": "struct S {\n  long bytes;\n  long long total_bytes;\n};\n",
    "src/tests/t.cpp": "void q() { hipDeviceProp_t p; hipGetDeviceProperties(&p, 0); }\n",
}


class TestCpplint(unittest.TestCase):
    def test_the_c_and_cpp_rules(self):
        res = run_on("cpplint", {}, CXX_HEAD)
        self.assertEqual(
            [(x["at"], x["what"].split(":")[0]) for x in res["items"]],
            [
                (
                    "src/a.cpp:2",
                    "`g` is declared const and its function then const_casts it",
                ),
                ("src/a.cpp:9", "`catch (...)` swallows every exception"),
                ("src/a.cpp:28", "`hipGetDeviceProperties(&p, 0)`"),
            ],
        )

    def test_comments_and_strings_hold_no_code(self):
        self.assertEqual(
            lc.blank_cxx("a = \"x{}\"; // }\nb = '{'; /* {\n} */ c;"),
            "a = \"   \";     \nb = ' ';     \n     c;",
        )


class TestLintLeads(unittest.TestCase):
    """Lines that often go wrong quietly and as often are meant: the lead lintleads names them, the flags do not."""

    def leads(self, head: dict) -> list[str]:
        self.assertEqual(found(run_on("pylint", {}, head)), [])
        return found(run_on("lintleads", {}, head))

    def test_a_type_told_by_identity_or_name(self):
        self.assertEqual(
            self.leads(
                {
                    "x.py": "def f(x):\n    if type(x) is Tensor:\n        return 1\n    if type(x) is int:\n"
                    "        return 2\n    if type(a) == type(b):\n        return 3\n"
                    "    if type(x).__name__ == 'Tensor':\n        return 4\n    if isinstance(x, Tensor):\n"
                    "        return 5\n"
                }
            ),
            ["x.py:2", "x.py:8"],
        )

    def test_a_map_keyed_by_id(self):
        self.assertEqual(
            self.leads(
                {
                    "ids.py": "cache = {}\ncache[id(obj)] = obj.value\nmemo[id(self)] = copy\n"
                }
            ),
            ["ids.py:2"],
        )

    def test_the_c_and_cpp_leads(self):
        res = run_on("lintleads", {}, CXX_HEAD)
        self.assertEqual(
            [(x["at"], x["what"].split(":")[0]) for x in res["items"]],
            [
                ("include/x/api.h:2", "`long bytes;`"),
                ("src/a.cpp:22", "`d % …` where d comes from a subtraction"),
            ],
        )


class TestSubprocs(unittest.TestCase):
    def test_a_leader_without_a_subreaper_and_an_environment_from_nothing(self):
        res = run_on(
            "subprocs",
            {},
            {
                "tools/lead.py": "import ctypes\nlibc.prctl(PR_SET_PDEATHSIG, 9)\n",
                "tools/lead_ok.py": "libc.prctl(PR_SET_PDEATHSIG, 9)\nlibc.prctl(PR_SET_CHILD_SUBREAPER, 1)\n",
                "tools/env.py": "import os, subprocess\n"
                "def a(cmd):\n"
                "    env = {'A': '1'}\n"
                "    subprocess.run(cmd, env=env)\n"
                "def b(cmd):\n"
                "    env = dict(os.environ, A='1')\n"
                "    subprocess.run(cmd, env=env)\n"
                "def c(cmd):\n"
                "    env = {'A': '1'}\n"
                "    env.update(os.environ)\n"
                "    subprocess.run(cmd, env=env)\n"
                "def d(cmd):\n"
                "    subprocess.Popen(cmd, env={})\n",
            },
        )
        self.assertEqual(
            found(res), ["tools/env.py:4", "tools/env.py:13", "tools/lead.py:2"]
        )

    def test_a_signal_named_in_a_string_and_mappings_built_from_others(self):
        res = run_on(
            "subprocs",
            {},
            {
                "tests/test_lead.py": "@unittest.skipUnless(LINUX, 'dies with its parent only on Linux "
                "(PR_SET_PDEATHSIG)')\ndef test_a():\n    pass\n",
                "tools/env2.py": "import subprocess\n"
                "def a(cmd, env):\n"
                "    env = {k: v for k, v in env.items() if k != 'SKIP'}\n"
                "    subprocess.run(cmd, env=env)\n"
                "def b(cmd, base):\n"
                "    env = dict(base)\n"
                "    subprocess.run(cmd, env=env)\n"
                "def c(cmd):\n"
                "    subprocess.run(cmd, env={**helper_env(), 'A': '1'})\n"
                "def d(cmd):\n"
                "    subprocess.run(cmd, env={**{'A': '1'}, 'B': '2'})\n",
            },
        )
        self.assertEqual(found(res), ["tools/env2.py:11"])


class TestRefusalTests(unittest.TestCase):
    def test_tests_that_accept_any_error_or_skip_the_cause(self):
        res = run_on(
            "refusaltests",
            {},
            {
                "tests/test_r.py": "import pytest\n"
                "def test_a():\n"
                "    with pytest.raises(Exception):\n"
                "        f()\n"
                "def test_b():\n"
                "    with pytest.raises(Exception, match='bad dtype'):\n"
                "        f()\n"
                "def test_c():\n"
                "    with pytest.raises(ValueError):\n"
                "        f()\n"
                "def test_d():\n"
                "    try:\n"
                "        f()\n"
                "    except Exception:\n"
                "        pass\n"
                "def test_e():\n"
                "    with pytest.raises(pytest.skip.Exception):\n"
                "        f()\n",
                "tests/TestMatch.cpp": "// Each decline test asserts the logged cause of the decline.\n"
                "TEST(Match, DeclinesFp32) {\n"
                "  EXPECT_FALSE(m.matches(p));\n"
                "}\n"
                "TEST(Match, DeclinesWide) {\n"
                "  EXPECT_FALSE(m.matches(p));\n"
                '  EXPECT_THAT(m.cause(), HasSubstr("wide"));\n'
                "}\n"
                "TEST(Match, DeclinesNarrow) {\n"
                '  EXPECT_EQ(declineCause(p), "narrow");\n'
                "}\n",
                "tests/TestOther.cpp": "TEST(Other, DeclinesFp32) {\n  EXPECT_FALSE(m.matches(p));\n}\n",
            },
        )
        self.assertEqual(
            sorted(found(res)),
            ["tests/TestMatch.cpp:2", "tests/test_r.py:14", "tests/test_r.py:3"],
        )

    def test_a_refusal_asserted_through_an_empty_optional_is_no_control(self):
        res = run_on(
            "refusaltests",
            {},
            {
                "tests/TestMatch.cpp": "// Each decline test asserts the logged cause or a control.\n"
                "TEST_P(Match, DeclinesAWideStride) {\n"
                "  EXPECT_FALSE(matchGraph(arch(), wide).has_value());\n"
                "}\n"
                "TEST_P(Match, DeclinesANarrowStride) {\n"
                "  EXPECT_TRUE(matchGraph(arch(), base).has_value());\n"
                "  EXPECT_FALSE(matchGraph(arch(), narrow).has_value());\n"
                "}\n",
            },
        )
        self.assertEqual(found(res), ["tests/TestMatch.cpp:2"])

    def test_the_body_makes_a_refusal_test_the_name_only_a_hint(self):
        case = "TEST(CodecLimits, {}) {{\n{}}}\n"
        cases = [
            # Refusals asserted with nothing about the cause, whatever the name says.
            (
                "FailsOnOversizedFrame",
                "  EXPECT_FALSE(decode(big_frame()).has_value());\n",
            ),
            (
                "DoesNotAcceptOversizedFrame",
                "  EXPECT_EQ(decode(big_frame()), std::nullopt);\n",
            ),
            ("OversizedFrame", "  EXPECT_ANY_THROW(decode_or_throw(big_frame()));\n"),
            ("TruncatedFrame", "  ASSERT_TRUE(!decode(cut_frame()));\n"),
            # A name that reads as a refusal: a refusal beside a setup check counts too.
            (
                "RefusesEmptyFrame",
                "  ASSERT_EQ(empty_frame().size(), 0u);\n"
                "  EXPECT_FALSE(decode(empty_frame()).has_value());\n",
            ),
            # Not refusal-only: the same body under a plain name, an accepted case, a control, a cause.
            (
                "EmptyFrameSize",
                "  ASSERT_EQ(empty_frame().size(), 0u);\n"
                "  EXPECT_FALSE(decode(empty_frame()).has_value());\n",
            ),
            # No refusal asserted in the body, whatever the name: a helper that checks the message, a named status,
            # an empty value passed to a call rather than compared.
            (
                "RejectsATruncatedHeader",
                '  expect_rejected_with([&] { decode(cut_header()); }, "truncated");\n',
            ),
            (
                "RejectsAnOldVersion",
                "  ASSERT_THROW_CODEC_STATUS(decode(old_frame()), CODEC_STATUS_BAD_VERSION);\n",
            ),
            (
                "CountsNoChecksumErrorsWithoutAChecksum",
                "  EXPECT_EQ(checksum_errors(frame(), std::nullopt), 0u);\n",
            ),
            (
                "SmallFrameDecodes",
                "  EXPECT_FALSE(decode(small_frame()).has_error());\n",
            ),
            (
                "FailsOnHugeFrame",
                "  EXPECT_TRUE(decode(small_frame()).has_value());\n"
                "  EXPECT_FALSE(decode(huge_frame()).has_value());\n",
            ),
            (
                "DoesNotAcceptBadMagic",
                "  EXPECT_FALSE(decode(bad_magic()).has_value());\n"
                '  EXPECT_THAT(last_log(), HasSubstr("magic"));\n',
            ),
        ]
        text = (
            "// Each refusal case checks the reason the codec logs, beside a control frame it accepts.\n"
            + "".join(case.format(name, body) for name, body in cases)
        )
        res = run_on("refusaltests", {}, {"tests/codec_limits_test.cpp": text})
        self.assertEqual(
            [x["what"].split("`")[1] for x in res["items"]],
            [
                "FailsOnOversizedFrame",
                "DoesNotAcceptOversizedFrame",
                "OversizedFrame",
                "TruncatedFrame",
                "RefusesEmptyFrame",
            ],
        )


class TestFallbacks(unittest.TestCase):
    def test_enumerated_values_as_fallbacks(self):
        res = run_on(
            "fallbacks",
            {},
            {
                "py/names.py": "def name(dt):\n"
                "    return 'fp16' if dt == F16 else 'bf16'\n"
                "def get(m, k):\n"
                "    return m.get(k, 'fp32')\n"
                "def arch(a):\n"
                "    if a == 'x':\n"
                "        return 'gfx1'\n"
                "    else:\n"
                "        return 'gfx942'\n"
                "def other(m, k):\n"
                "    return m.get(k, None)\n",
                "cpp/names.cpp": "const char* name(DataType d) {\n"
                '  return d == DataType::HALF ? "fp16" : "bf16";\n'
                "}\n"
                "DataType pick(int c) {\n"
                "  switch (c) {\n"
                "    case 1: return DataType::HALF;\n"
                "    default: return DataType::BFLOAT16;\n"
                "  }\n"
                "}\n"
                "bool matchProblem(const Problem& p) const {\n"
                "  return p.x.dataType() == p.w.dataType();\n"
                "}\n"
                "bool matchServed(const Problem& p) const {\n"
                "  return p.x.dataType() == p.w.dataType() && p.x.dataType() == DataType::HALF;\n"
                "}\n",
            },
            values={"enumerated_values": r"(?i:fp16|bf16|fp32|half|bfloat16)|gfx\d+"},
        )
        self.assertEqual(
            found(res),
            [
                "cpp/names.cpp:2",
                "cpp/names.cpp:7",
                "cpp/names.cpp:10",
                "py/names.py:2",
                "py/names.py:4",
                "py/names.py:9",
            ],
        )
        self.assertIn(
            "compares tensor types only with each other", res["items"][2]["what"]
        )

    def test_the_home_repository_s_values(self):
        enum = __import__("re").compile(HOME["enumerated_values"])
        for value in (
            "bf16",
            "FP32",
            "half",
            "BFLOAT16",
            "FLOAT",
            "gfx942",
            "gfx90a",
            "fp8_e4m3fnuz",
        ):
            self.assertTrue(lc._enumerated(enum, f'"{value}"'), value)
        for value in ("None", "auto", "float", "default", "0"):
            self.assertFalse(lc._enumerated(enum, value), value)


class TestRemovedGuards(unittest.TestCase):
    def test_removed_guards_table_entries_and_memory_skips(self):
        res = run_on(
            "removedguards",
            {
                f"{K}/py/limits.py": "LIMIT = 4\n"
                "KNOWN_BAD = frozenset({\n"
                "    'wide',\n"
                "    'narrow',\n"
                "})\n"
                "def check(x, mode):\n"
                "    if x > LIMIT:\n"
                "        raise ValueError('too big')\n"
                "    if mode in KNOWN_BAD:\n"
                "        return 'bad'\n"
                "    return None\n"
                "def use(mode):\n"
                "    return mode == 'narrow'\n",
                f"{K}/py/moved.py": "def f(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x\n",
                f"{K}/cpp/guard.cpp": "bool build(const Spec& spec, std::string& err) {\n"
                "  if (spec.bias && spec.wide) {\n"
                '    err = "bias needs narrow";\n'
                "    return false;\n"
                "  }\n"
                "  return emit(spec);\n"
                "}\n",
                f"{K}/tests/test_big.py": "import pytest\n"
                "def test_big():\n"
                "    if free_memory() < 64 << 30:\n"
                "        pytest.skip('needs 64 GiB of device memory')\n"
                "    run_big()\n",
            },
            {
                f"{K}/py/limits.py": "LIMIT = 4\n"
                "KNOWN_BAD = frozenset({\n"
                "    'wide',\n"
                "})\n"
                "def check(x, mode):\n"
                "    if mode in KNOWN_BAD:\n"
                "        return 'bad'\n"
                "    return None\n"
                "def use(mode):\n"
                "    return mode == 'narrow'\n",
                f"{K}/py/moved.py": "def g(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x\n\n"
                "def f(x):\n    return g(x)\n",
                f"{K}/cpp/guard.cpp": "bool build(const Spec& spec, std::string& err) {\n"
                "  return emit(spec);\n"
                "}\n",
                f"{K}/tests/test_big.py": "import pytest\ndef test_big():\n    run_big()\n",
            },
        )
        self.assertEqual(
            [(x["at"], x["what"].split(" `")[0]) for x in res["items"]],
            [
                ("cpp/guard.cpp:2 (merge base)", "removed guard"),
                ("py/limits.py:4 (merge base)", "removed"),
                ("py/limits.py:7 (merge base)", "removed guard"),
                ("tests/test_big.py:3 (merge base)", "removed memory skip"),
            ],
        )
        self.assertIn(
            "from KNOWN_BAD while its other entries stay", res["items"][1]["what"]
        )

    def test_a_guard_whose_condition_the_head_keeps_for_a_feature(self):
        res = run_on(
            "removedguards",
            {
                f"{K}/cpp/init.cpp": "bool init(Ctx* ctx, const Spec* spec)\n"
                "{\n"
                "    ctx->A = spec->a;\n"
                "    if(spec->bias)\n"
                "    {\n"
                "        ctx->status = ERR_VALUE;\n"
                "        return false;\n"
                "    }\n"
                "    ctx->B = spec->b;\n"
                "    ctx->C = spec->c;\n"
                "    return true;\n"
                "}\n",
            },
            {
                f"{K}/cpp/init.cpp": "bool init(Ctx* ctx, const Spec* spec)\n"
                "{\n"
                "    ctx->A = spec->a;\n"
                "    ctx->B = spec->b;\n"
                "    ctx->C = spec->c;\n"
                "    if (spec->bias)\n"
                "        ctx->bias = declare_bias(ctx);\n"
                "    return true;\n"
                "}\n",
            },
        )
        # The removed guard's braces stand on lines of their own; the head's if on that condition exits nowhere.
        self.assertEqual(found(res), ["cpp/init.cpp:4 (merge base)"])


if __name__ == "__main__":
    unittest.main()
