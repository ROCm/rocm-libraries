# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the CPU test script against a tiny checkout, without recursing into this suite."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .coverage_report import check_totals, inventory


def test_the_full_check_requires_more_than_95_percent_of_each_metric():
    counts = dict(num_statements=40, covered_lines=39, num_branches=20, covered_branches=20)
    check_totals(counts, "full")
    for metric, hits in (("lines", 38), ("branches", 19)):
        partial = {**counts, f"covered_{metric}": hits}
        check_totals(partial, "fast")
        with pytest.raises(SystemExit, match=f"exceed 95% for {metric}"):
            check_totals(partial, "full")


def test_the_coverage_total_leaves_out_tests_and_the_utility_s_own_docs(tmp_path):
    """A ``docs`` directory deeper in the utility, or anywhere in the generator's package,
    still counts."""
    utility, generator = tmp_path / "utility", tmp_path / "generator"
    counted = [
        utility / "module.py",
        utility / "advisor" / "docs" / "module.py",
        generator / "module.py",
        generator / "docs" / "module.py",
        generator / "space" / "docs" / "module.py",
    ]
    left_out = [
        utility / "docs" / "module.py",
        utility / "docs" / "reference" / "conf.py",
        utility / "tests" / "test_module.py",
        utility / "advisor" / "tests" / "test_module.py",
        generator / "tests" / "test_module.py",
    ]
    for path in counted + left_out:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    launcher = utility / "hipblaslt-kintsugi"
    assert sorted(inventory(utility, generator)) == sorted(map(str, [*counted, launcher]))


def test_workloads_are_disjoint_and_keep_pytest_failures(tmp_path):
    utility = tmp_path / "utilities/kintsugi"
    scripts = utility / "scripts"
    scripts.mkdir(parents=True)
    for script in ("run-tests.sh", "test-env.sh"):
        shutil.copy(Path(__file__).parents[1] / "scripts" / script, scripts)
    tests = utility / "tests"
    tests.mkdir()
    (utility / "pytest.ini").write_text("[pytest]\nmarkers =\n    slow\n    timing\n    resource\n")
    (tests / "test_example.py").write_text(
        """import os
import pytest

@pytest.mark.parametrize("name", [
    "quick",
    pytest.param("slow", marks=pytest.mark.slow),
    pytest.param("clock", marks=pytest.mark.timing),
    pytest.param("memory", marks=[pytest.mark.slow, pytest.mark.resource]),
])
def test_work(name):
    for runtime in ("HIP", "ROCR", "CUDA"):
        assert os.environ[runtime + "_VISIBLE_DEVICES"] == "-1"
    for library in ("OMP", "OPENBLAS", "MKL"):
        assert os.environ[library + "_NUM_THREADS"] == "1"
    with open("ran", "a") as log:
        print(name, file=log)
    assert name != os.environ.get("FAIL_CASE"), "deliberate failure"
"""
    )
    env = dict(os.environ, KINTSUGI_TEST_WORKERS="1", PYTEST_ADDOPTS="", PYTHONPATH="")
    for name in (
        "KINTSUGI_TEST_REQUIRE",
        "KINTSUGI_TEST_NO_SKIP",
        "KINTSUGI_TEST_TIMEOUT",
        "FAIL_CASE",
    ):
        env.pop(name, None)

    def run(*arguments):
        return subprocess.run(
            [scripts / "run-tests.sh", "utility", *arguments],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )

    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    log = utility.parent / "ran"
    assert log.read_text().splitlines() == ["clock", "memory", "slow", "quick"]
    timed = run("--timing", "--coverage")
    assert timed.returncode == 2 and "without coverage" in timed.stderr
    duplicate = run("utility")
    assert duplicate.returncode == 2 and "duplicate suite" in duplicate.stderr
    empty = run("--fast", "--", "-m", "slow")
    assert empty.returncode != 0
    env["FAIL_CASE"] = "quick"
    failed = run("--", "-k", "quick")
    assert failed.returncode != 0 and "deliberate failure" in failed.stdout
    assert log.read_text().splitlines() == ["clock", "memory", "slow", "quick", "quick"]

    # Simulate pytest-cov's successful exit even when it discards a worker's data.
    env.pop("FAIL_CASE")
    env.pop("PYTHONSAFEPATH", None)
    (utility.parent / "pytest.py").write_text(
        'import os\nprint(os.environ["NOTICE"])\nprint("1 passed")\n'
    )
    (tests / "coverage_report.py").write_text("print('coverage totals')\n")
    env["NOTICE"] = "CoverageWarning: No data was collected."
    healthy = run("--fast", "--coverage")
    assert healthy.returncode == 0, healthy.stdout + healthy.stderr
    assert "coverage totals" in healthy.stdout
    for warning in (
        "Data file 'worker' isn't a coverage data file",
        "Couldn't use data file 'worker'",
    ):
        env["NOTICE"] = f"CoverageWarning: {warning}"
        broken = run("--fast", "--coverage")
        assert broken.returncode != 0, warning
        assert warning in broken.stdout + broken.stderr
        assert "coverage totals" not in broken.stdout

    # Failed tests fail the run and still leave a report. Any other exit of pytest leaves none.
    for code, reported in ((1, True), (2, False)):
        (utility.parent / "pytest.py").write_text(f"import sys\nsys.exit({code})\n")
        failed = run("--fast", "--coverage")
        assert failed.returncode != 0, code
        assert ("coverage totals" in failed.stdout) is reported, code
