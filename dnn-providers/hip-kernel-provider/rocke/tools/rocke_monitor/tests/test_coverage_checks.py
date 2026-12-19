# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/coverage_checks.py: changes that let a test, or a CI run, pass without checking what it says it checks,
each a rule for a class of bug. Every case below is invented: a change the rule must flag, and one beside it that it
must leave alone. The home repository's values (peer_checks.strict_gates and peer_checks.ci_reuse in its repository
defaults) are run on invented files in its folders.
"""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rkmon_lib import peer_checks as pc  # noqa: E402
import home_repository  # noqa: E402
from test_peer_checks import HOME, lines, run_on  # noqa: E402


def found(res: dict) -> list[str]:
    """The places a run's items name, sorted."""
    assert res["error"] is None, res["error"]
    return sorted(x["at"] for x in res["items"])


class TestHiddenSkips(unittest.TestCase):
    def test_a_check_with_a_skip_of_its_own_after_an_import_or_skip(self):
        helpers = lines(
            "import pytest",
            "def check_native(x):",
            "    if not native_found():",
            "        pytest.skip('no native engine')",
            "    assert lower(x) == x",
            "def needs_fast():",
            "    return pytest.importorskip('fastlib')",
        )
        test = lines(
            "import pytest",
            "from helpers import check_native, needs_fast",
            "def test_gated():",
            "    pytest.importorskip('fastlib')",
            "    check_native(1)",
            "def test_gated_by_a_helper():",
            "    needs_fast()",
            "    check_native(2)",
            "def test_check_first():",
            "    check_native(3)",
            "    pytest.importorskip('fastlib')",
            "def test_uses_the_module():",
            "    fast = pytest.importorskip('fastlib')",
            "    check_native(fast)",
        )
        res = run_on(
            "hiddenskips",
            {},
            {"tests/helpers.py": helpers, "tests/test_gated.py": test},
            values={},
        )
        self.assertEqual(found(res), ["tests/test_gated.py:5", "tests/test_gated.py:8"])
        self.assertIn(
            "`check_native` has a skip of its own (check_native), but runs after an import-or-skip of fastlib "
            "(line 7: needs_fast)",
            res["items"][1]["what"],
        )

    def test_a_test_that_can_skip_where_it_could_not(self):
        base = {
            "tests/conftest.py": lines(
                "import pytest",
                "@pytest.fixture",
                "def big_device():",
                "    if memory() < 64:",
                "        pytest.skip('needs 64 GiB')",
            ),
            "tests/marks.py": lines(
                "import pytest",
                "slow_lane = pytest.mark.skipif(not fast(), reason='slow lane')",
            ),
            "tests/test_new.py": lines(
                "import pytest",
                "from marks import slow_lane",
                "needs_gpu = pytest.mark.skipif(not gpu(), reason='needs a GPU')",
                "def test_plain():",
                "    assert run(1)",
                "@needs_gpu",
                "def test_marked():",
                "    assert run(2)",
                "@slow_lane",
                "def test_marked_elsewhere():",
                "    assert run(3)",
                "@pytest.mark.gpu",
                "def test_resource():",
                "    assert run(4)",
                "def test_fixture(big_device):",
                "    assert run(5)",
                "def test_gains_a_fixture():",
                "    assert run(6)",
            ),
            "tests/gpu/conftest.py": lines(
                "import pytest",
                "@pytest.fixture(autouse=True)",
                "def _device():",
                "    if not gpu():",
                "        pytest.skip('needs a GPU')",
            ),
            "tests/gpu/test_g.py": lines("def test_g():", "    assert run(7)"),
        }
        skip = ("    if not gpu():", "        pytest.skip('needs a GPU')")
        head = {
            "tests/test_new.py": lines(
                "import pytest",
                "from marks import slow_lane",
                "needs_gpu = pytest.mark.skipif(not gpu(), reason='needs a GPU')",
                "def test_plain():",
                *skip,
                "    assert run(1)",
                "@needs_gpu",
                "def test_marked():",
                *skip,
                "    assert run(2)",
                "@slow_lane",
                "def test_marked_elsewhere():",
                *skip,
                "    assert run(3)",
                "@pytest.mark.gpu",
                "def test_resource():",
                *skip,
                "    assert run(4)",
                "def test_fixture(big_device):",
                *skip,
                "    assert run(5)",
                "def test_gains_a_fixture(big_device):",
                "    assert run(6)",
            ),
            "tests/gpu/test_g.py": lines("def test_g():", *skip, "    assert run(7)"),
        }
        res = run_on("hiddenskips", base, head, values={})
        self.assertEqual(found(res), ["tests/test_new.py:27", "tests/test_new.py:5"])
        whats = {x["at"]: x["what"] for x in res["items"]}
        self.assertIn(
            "`test_plain` can skip at the head (test_plain) and could not at the merge base",
            whats["tests/test_new.py:5"],
        )
        self.assertIn("(fixture big_device)", whats["tests/test_new.py:27"])

    def test_a_strict_gate_or_a_loop_over_what_is_offered_is_no_way_to_skip(self):
        head = {
            "tests/engines.py": lines(
                "import pytest",
                "def available_engines():",
                "    return ENGINES",
                "def lower_with(engine):",
                "    if engine == 'native':",
                "        pytest.importorskip('native_engine')",
                "    return lower(engine)",
                "def require_tools(name):",
                "    if not tool(name):",
                "        pytest.skip(name)",
            ),
            "tests/test_e.py": lines(
                "from engines import available_engines, lower_with, require_tools",
                "def test_each_engine():",
                "    for engine in available_engines():",
                "        assert lower_with(engine)",
                "def test_tools():",
                "    require_tools('clang')",
                "    assert run(8)",
            ),
        }
        base = {
            "tests/test_e.py": lines(
                "def test_each_engine():",
                "    assert run(7)",
                "def test_tools():",
                "    assert run(8)",
            )
        }
        res = run_on(
            "hiddenskips", base, head, values={"strict_gates": ["require_tools"]}
        )
        self.assertEqual(found(res), [])
        # Without strict gates, the gate's skip is a way to skip like any other.
        res = run_on("hiddenskips", base, head, values={})
        self.assertEqual(found(res), ["tests/test_e.py:6"])

    def test_a_skip_beside_a_strict_gate(self):
        head = {
            "tests/test_s.py": lines(
                "import pytest",
                "def test_gate():",
                "    require_tools('clang')",
                "    if not found():",
                "        pytest.skip('no clang')",
                "    assert run()",
                "def test_alone():",
                "    if not found():",
                "        pytest.skip('no clang')",
                "    assert run()",
            )
        }
        res = run_on(
            "hiddenskips", {}, head, values={"strict_gates": ["require_tools"]}
        )
        self.assertEqual(found(res), ["tests/test_s.py:5"])
        self.assertIn("beside `require_tools` (line 3)", res["items"][0]["what"])
        # Without strict gates that rule has nothing to check; the others still run.
        self.assertEqual(found(run_on("hiddenskips", {}, head, values={})), [])

    def test_a_loop_that_moves_past_a_case_whose_own_collection_is_empty(self):
        head = {
            "tests/test_l.py": lines(
                "def test_tables():",
                "    for name, rows in TABLES.items():",
                "        if not rows:",
                "            continue",
                "        assert check(rows)",
                "def test_modules():",
                "    for mod in MODULES:",
                "        table = getattr(mod, 'TABLE', None)",
                "        if not table:",
                "            continue",
                "        assert check(table)",
                "def test_flags():",
                "    for case in CASES:",
                "        if not case.enabled:",
                "            continue",
                "        assert check(case)",
                "def test_recorded():",
                "    for name, rows in TABLES.items():",
                "        if not rows:",
                "            skipped.append(name)",
                "            continue",
                "        assert check(rows)",
                "def test_known():",
                "    for name, rows in TABLES.items():",
                "        if len(rows) == 0:",
                "            note_known_empty(name)",
                "            continue",
                "        assert check(rows)",
                "def test_computed():",
                "    for name in NAMES:",
                "        rows = select(name)",
                "        if not rows:",
                "            continue",
                "        assert check(rows)",
            )
        }
        res = run_on("hiddenskips", {}, head, values={})
        self.assertEqual(found(res), ["tests/test_l.py:3", "tests/test_l.py:9"])
        self.assertIn(
            "moves past a case whose `rows` is empty without failing",
            res["items"][0]["what"],
        )


class TestCiWorkflow(unittest.TestCase):
    def test_retries_until_a_pass(self):
        head = {
            ".github/workflows/ci.yml": lines(
                "jobs:",
                "  test:",
                "    runs-on: ubuntu-latest",
                "    steps:",
                "      - name: Run tests",
                "        run: ctest --output-on-failure --repeat until-pass:3",
                "      - name: Retry the suite",
                "        uses: nick-fields/retry@v3",
                "        with:",
                "          command: pytest tests",
                "      - name: Retry the install",
                "        uses: nick-fields/retry@v3",
                "        with:",
                "          command: pip install -r requirements.txt",
            ),
            ".github/workflows/nightly.yml": lines(
                "# Each first-attempt failure fails the job.",
                "jobs:",
                "  t:",
                "    steps:",
                "      - run: pytest --reruns 2 tests",
            ),
        }
        res = run_on("ciworkflow", {}, head, values={})
        self.assertEqual(
            found(res), [".github/workflows/ci.yml:6", ".github/workflows/ci.yml:8"]
        )
        self.assertIn("(`--repeat until-pass:3`)", res["items"][0]["what"])

    def test_an_action_whose_input_asks_for_more_attempts(self):
        """Any action retries a test command when an input asks for more than one attempt; one attempt, a wait
        between tries or a command that runs no test is no retry."""
        head = {
            ".github/workflows/suite.yml": lines(
                "jobs:",
                "  test:",
                "    runs-on: ubuntu-latest",
                "    steps:",
                "      - name: Unit tests",
                "        uses: some-org/resilient-step@v2",
                "        with:",
                "          attempts: 3",
                "          command: ctest --output-on-failure",
                "      - name: Smoke tests",
                "        uses: other-org/run-suite@v1",
                "        with:",
                "          max-retries: 2",
                "          run: pytest smoke",
                "      - name: Once",
                "        uses: some-org/resilient-step@v2",
                "        with:",
                "          attempts: 1",
                "          retry_wait_seconds: 30",
                "          command: pytest unit",
                "      - name: Docs",
                "        uses: some-org/resilient-step@v2",
                "        with:",
                "          attempts: 3",
                "          command: make docs",
            ),
        }
        res = run_on("ciworkflow", {}, head, values={})
        self.assertEqual(
            [(x["at"], x["what"].split("`")[1]) for x in res["items"]],
            [
                (".github/workflows/suite.yml:8", "attempts: 3"),
                (".github/workflows/suite.yml:13", "max-retries: 2"),
            ],
        )

    def test_a_report_step_that_runs_only_when_every_step_before_it_succeeds(self):
        base = {
            ".github/workflows/r2.yml": lines(
                "jobs:",
                "  t:",
                "    steps:",
                "      - name: Upload logs",
                "        uses: actions/upload-artifact@v4",
            )
        }
        head = {
            ".github/workflows/r.yml": lines(
                "jobs:",
                "  t:",
                "    steps:",
                "      - uses: actions/checkout@v4",
                "      - name: Build and run tests",
                "        run: make check",
                "      - name: Upload test report",
                "        uses: actions/upload-artifact@v4",
                "      - name: Publish summary",
                "        if: ${{ !cancelled() }}",
                '        run: cat summary.md >> "$GITHUB_STEP_SUMMARY"',
            ),
            ".github/workflows/r2.yml": lines(
                "jobs:",
                "  t:",
                "    steps:",
                "      - name: Lint",
                "        run: ruff check .",
                "      - name: Upload logs",
                "        uses: actions/upload-artifact@v4",
            ),
        }
        res = run_on("ciworkflow", base, head, values={})
        self.assertEqual(
            found(res), [".github/workflows/r.yml:7", ".github/workflows/r2.yml:6"]
        )
        self.assertIn(
            "`Upload test report` runs only when every step before it succeeds: when `Build and run tests` (line 5) "
            "fails",
            res["items"][0]["what"],
        )

    RULE = {"file": "ci/reuse.yml", "pin": r"^\s*baseline:", "flags": r"FAST_\w+"}
    BASE = {
        "ci/reuse.yml": lines("env:", "  baseline:", "    run: 100"),
        "build/flags.cmake": lines("set(FAST_MATH OFF)"),
    }

    def test_a_flag_change_while_ci_reuses_results_of_a_pinned_run(self):
        head = {"build/flags.cmake": lines("set(FAST_MATH ON)")}
        res = run_on("ciworkflow", self.BASE, head, values={"ci_reuse": [self.RULE]})
        self.assertEqual(found(res), ["build/flags.cmake:1"])
        self.assertIn(
            "changes the build flag `FAST_MATH` (and 1 more line) while CI keeps reusing the results of the run "
            "ci/reuse.yml pins",
            res["items"][0]["what"],
        )
        moved = dict(
            head, **{"ci/reuse.yml": lines("env:", "  baseline:", "    run: 101")}
        )
        res = run_on("ciworkflow", self.BASE, moved, values={"ci_reuse": [self.RULE]})
        self.assertEqual(found(res), [])
        res = run_on("ciworkflow", self.BASE, head, values={})
        self.assertEqual(found(res), [])

    def test_a_reuse_rule_without_its_patterns_does_not_run(self):
        res = run_on(
            "ciworkflow",
            self.BASE,
            {"build/flags.cmake": lines("set(FAST_MATH ON)")},
            values={"ci_reuse": [{"file": "ci/reuse.yml"}]},
        )
        self.assertEqual(pc.verdict(res)[0], "skip")
        self.assertIn("not a ci_reuse rule", res["error"])


class TestToolBaselines(unittest.TestCase):
    def test_a_removed_skip_on_a_different_compiler(self):
        base = {
            "tools/compare.py": lines(
                "import sys",
                "def main():",
                "    golden = load('golden.json')",
                "    if compiler_identity() != golden['compiler']:",
                "        return 0",
                "    if not golden['rows']:",
                "        return 0",
                "    return compare(golden)",
            ),
            "tests/test_compare.py": lines(
                '"""Compares with the golden output."""',
                "def test_compare_skips_a_different_compiler():",
                "    assert main_on('other') == 0",
                "def test_compare_matches():",
                "    assert main_on('same') == 0",
            ),
        }
        head = {
            "tools/compare.py": lines(
                "import sys",
                "def main():",
                "    golden = load('golden.json')",
                "    return compare(golden)",
            ),
            "tests/test_compare.py": lines(
                '"""Compares with the golden output."""',
                "def test_compare_matches():",
                "    assert main_on('same') == 0",
            ),
        }
        res = run_on("toolbaselines", base, head, values={})
        self.assertEqual(
            found(res),
            ["tests/test_compare.py:2 (merge base)", "tools/compare.py:5 (merge base)"],
        )
        self.assertIn(
            "under a condition on the compiler's identity (`if compiler_identity() != golden['compiler']:`)",
            res["items"][1]["what"],
        )

    def test_an_exit_on_the_target_or_the_backend_is_no_compiler_identity(self):
        base = {
            "tools/compare.py": lines(
                "def main(identity, problem):",
                "    golden = load('golden.json')",
                "    if identity.arch != ARCH:",
                "        return 0",
                "    if problem.compile_backend in ('llvm', 'hipcc'):",
                "        return 0",
                "    if identity.build_hash != golden['build_hash']:",
                "        return 0",
                "    return compare(golden)",
            )
        }
        head = {
            "tools/compare.py": lines(
                "def main(identity, problem):",
                "    golden = load('golden.json')",
                "    return compare(golden)",
            )
        }
        res = run_on("toolbaselines", base, head, values={})
        self.assertEqual(found(res), ["tools/compare.py:8 (merge base)"])


class TestResultCounts(unittest.TestCase):
    ANALYZER = lines(
        "from dataclasses import dataclass",
        "@dataclass",
        "class Verdict:",
        "    violations: tuple",
        "    invalid_count: int",
        "    magnitude_count: int",
        "    worst: float",
        "def analyze(out, ref) -> Verdict:",
        "    return Verdict((), 0, 0, 0.0)",
        "def summary(v) -> str:",
        "    return ''",
        "@dataclass",
        "class TileConfig:",
        "    block: int",
        "    num_tiles: int",
        "def plan(n) -> TileConfig:",
        "    return TileConfig(n, 1)",
    )

    def test_a_result_asserted_on_with_counts_left_unasserted(self):
        test = lines(
            "from _checks import analyze, plan, summary",
            "from tests import _checks as checks",
            "def test_mutation_is_seen(run):",
            "    mutated = analyze(run(1), run(0))",
            "    print(mutated.worst)",
            "    assert mutated.violations, summary(mutated)",
            "def test_all_counts():",
            "    result = analyze(1, 1)",
            "    assert not result.violations",
            "    assert result.invalid_count == 0 and result.magnitude_count == 0",
            "def test_whole():",
            "    result = checks.analyze(1, 1)",
            "    assert result.violations == ()",
            "    check_verdict(result)",
            "def test_no_assert_on_it():",
            "    result = analyze(1, 1)",
            "    print(result.worst)",
            "def test_through_the_module():",
            "    got = checks.analyze(2, 2)",
            "    assert got.violations",
            "def test_a_config_s_counts_are_inputs():",
            "    cfg = plan(4)",
            "    assert cfg.block == 4",
        )
        res = run_on(
            "resultcounts",
            {"tests/_checks.py": self.ANALYZER},
            {"tests/test_kernel.py": test},
            values={},
        )
        self.assertEqual(
            found(res), ["tests/test_kernel.py:19", "tests/test_kernel.py:4"]
        )
        self.assertEqual(
            res["items"][0]["what"],
            "`mutated` (Verdict): the test asserts violations and never its counts invalid_count, magnitude_count",
        )
        self.assertTrue(pc.CHECKS["resultcounts"][3])

    def test_a_count_folded_into_a_field_the_test_reads(self):
        # compare() turns a nonzero invalid_count into a violation, its outcome; magnitude_count is a tally. A test that
        # requires no violation, or reads which ones, asserts the count; one that asserts some violation does not.
        maker = self.ANALYZER + lines(
            "def compare(out, ref) -> Verdict:",
            "    violations = []",
            "    invalid_count = int(out != ref)",
            "    if invalid_count:",
            "        violations.append(f'invalid={invalid_count}')",
            "    return Verdict(",
            "        violations=tuple(violations), invalid_count=invalid_count, magnitude_count=0, worst=0.0",
            "    )",
        )
        test = lines(
            "from _checks import Verdict, compare",
            "def _pair(a, b) -> Verdict:",
            "    return compare(a, b)",
            "def test_clean():",
            "    got = compare(1, 1)",
            "    assert not got.violations",
            "def test_kinds():",
            "    got = _pair(1, 2)",
            "    assert {v.split('=')[0] for v in got.violations} == {'invalid'}",
            "def test_broken():",
            "    got = _pair(1, 2)",
            "    assert len(got.violations) > 0",
        )
        res = run_on(
            "resultcounts",
            {"tests/_checks.py": maker},
            {"tests/test_compare.py": test},
            values={},
        )
        self.assertEqual(
            [(x["at"], x["what"]) for x in res["items"]],
            [
                (
                    "tests/test_compare.py:11",
                    "`got` (Verdict): the test asserts violations and never its count invalid_count",
                )
            ],
        )


class TestHomeRepository(unittest.TestCase):
    def test_the_home_repository_s_values(self):
        F = home_repository.FOLDER
        gate = HOME["strict_gates"][0]
        test = f"{F}/library/tests/test_h.py"
        res = run_on(
            "hiddenskips",
            {},
            {
                test: lines(
                    "import pytest",
                    "def test_h():",
                    f"    {gate}('tools')",
                    "    if not ready():",
                    "        pytest.skip('not ready')",
                )
            },
        )
        self.assertEqual(found(res), [f"{test}:5"])
        rule = HOME["ci_reuse"][0]
        res = run_on(
            "ciworkflow",
            {rule["file"]: lines("inputs:", "  baseline-run-id:", "    default: '1'")},
            {
                ".github/workflows/w.yml": lines(
                    "env:", "  extra_cmake_options: -DFAST=ON"
                )
            },
        )
        self.assertEqual(found(res), [".github/workflows/w.yml:2"])


if __name__ == "__main__":
    unittest.main()
