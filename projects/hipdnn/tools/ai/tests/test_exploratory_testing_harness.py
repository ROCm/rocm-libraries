# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for the hipdnn-exploratory-testing harness: build-lane.sh, run-tests.sh and the lane files.

No GPU and no hipDNN install is needed: `cmake` is a stub and the test executables are shell stubs.
"""

import importlib.util
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parent.parent / "skills" / "hipdnn-exploratory-testing"
HARNESS = SKILL / "harness"
COMMON = HARNESS / "common"
BUILD_LANE = COMMON / "build-lane.sh"
RUN_TESTS = COMMON / "run-tests.sh"
LOCAL_GPU_RUNNER = SKILL / "runners" / "local-gpu-runner.sh"

HEAD = "0123456789abcdef0123456789abcdef01234567"


def _load_xt_ledger():
    spec = importlib.util.spec_from_file_location(
        "xt_ledger_harness", SKILL / "scripts" / "xt_ledger.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


XT_LEDGER = _load_xt_ledger()
VALID_OUTCOMES = XT_LEDGER.VALID_OUTCOMES


def harness_files():
    return sorted(p for p in HARNESS.rglob("*") if p.is_file())


def run(argv, env=None, **kw):
    full = dict(os.environ)
    full.update(env or {})
    return subprocess.run(
        [str(a) for a in argv],
        capture_output=True,
        text=True,
        env=full,
        timeout=120,
        **kw,
    )


# Static checks


@pytest.mark.parametrize(
    "script", [BUILD_LANE, RUN_TESTS, LOCAL_GPU_RUNNER], ids=lambda p: p.name
)
def test_shell_scripts_parse(script):
    assert script.stat().st_mode & stat.S_IXUSR
    r = run(["bash", "-n", script])
    assert r.returncode == 0, r.stderr


def test_every_file_has_spdx_header():
    files = harness_files()
    assert len(files) >= 14
    missing = [
        str(p.relative_to(HARNESS))
        for p in files
        if "SPDX-License-Identifier: MIT" not in p.read_text(encoding="utf-8")[:400]
    ]
    assert missing == []


def test_common_files_exist():
    for name in (
        "DeviceBuffer",
        "Fill",
        "Skip",
        "Compare",
        "Handle",
        "DeviceHealth",
        "ProbeTally",
    ):
        assert (COMMON / "include" / "harness" / f"{name}.hpp").is_file()
    assert (COMMON / "HarnessCommon.cmake").is_file()
    assert not (COMMON / "run-gpu.sh").exists()


def test_device_health_check_is_declared():
    headers = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((COMMON / "include" / "harness").glob("*.hpp"))
    )
    assert re.search(r"\bbool\s+deviceHealthy\s*\(\s*\)", headers)
    for call in (
        "hipDeviceSynchronize",
        "hipGetLastError",
        "hipMalloc",
        "hipMemcpy",
        "hipFree",
    ):
        assert call in headers


def test_probe_tally_is_used_by_the_template():
    header = (COMMON / "include" / "harness" / "ProbeTally.hpp").read_text(
        encoding="utf-8"
    )
    for needle in (
        "class ProbeTally",
        "noEngine",
        "notRun",
        "GTEST_SKIP",
        "HARNESS_REPORT_PROBE_TALLY",
    ):
        assert needle in header
    template = (HARNESS / "_TEMPLATE" / "ProbesTest.cpp").read_text(encoding="utf-8")
    assert "harness/ProbeTally.hpp" in template
    assert "HARNESS_REPORT_PROBE_TALLY(tally)" in template


def test_cmake_takes_paths_from_arguments_and_fetches_nothing():
    text = (COMMON / "HarnessCommon.cmake").read_text(encoding="utf-8")
    assert "FetchContent" not in text
    assert not re.search(r"/(home|var|opt/(?!rocm))", text)
    assert 'set(HIPDNN_INSTALL ""' in text


def test_template_coverage_is_freeform_checklist():
    text = (HARNESS / "_TEMPLATE" / "COVERAGE.md").read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: MIT" in text[:400]
    assert "## Focus" in text
    assert "## Checklist" in text
    assert "enumeration:" not in text
    assert not re.search(r"gfx\d", text)


def test_issue_template_has_report_sections():
    text = (HARNESS / "issues" / "TEMPLATE.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (.+)$", text, re.M)
    assert heads == [
        "Summary",
        "Entry point",
        "Reproduction",
        "Expected vs observed",
        "Severity reason",
        "Test",
        "Evidence",
        "Dedup check",
        "Introduced",
        "Critical review",
    ]
    assert "# XT-NNN" in text


def test_smoke_lane_covers_host_device_and_python():
    smoke = HARNESS / "SMOKE"
    cpp = (smoke / "SmokeConvTest.cpp").read_text(encoding="utf-8")
    assert "HostConvGraphBuildsAndPlans" in cpp
    assert "DeviceConvFpropMatchesCpuReference" in cpp
    assert "CpuFpReferenceConvolution" in cpp
    assert "TEST(Smoke, DeviceListLoadedEngines)" in cpp
    engine_test = cpp.split("TEST(Smoke, DeviceListLoadedEngines)", 1)[1]
    assert "SMOKE_ENGINES:" in engine_test
    assert "*handle" in engine_test
    assert "hipdnnGetEngineInfo_ext" in engine_test
    for buf in (
        "engineName.data()",
        "pluginName.data()",
        "version.data()",
        "type.data()",
    ):
        assert buf in engine_test
    py = (smoke / "test_smoke_python.py").read_text(encoding="utf-8")
    assert "def test_python_import" in py


# build-lane.sh


STUB_CMAKE = """#!/usr/bin/env bash
{
    echo "ARGS: $*"
    echo "CXXFLAGS=${CXXFLAGS-<unset>} LDFLAGS=${LDFLAGS-<unset>}"
} >> "$STUB_CMAKE_LOG"
"""


@pytest.fixture
def stub_bin(tmp_path):
    bindir = tmp_path / "stubbin"
    bindir.mkdir()
    cmake = bindir / "cmake"
    cmake.write_text(STUB_CMAKE, encoding="utf-8")
    cmake.chmod(0o755)
    return bindir


def build_env(stub_bin, tmp_path, **extra):
    env = {
        "PATH": f"{stub_bin}{os.pathsep}{os.environ['PATH']}",
        "STUB_CMAKE_LOG": str(tmp_path / "cmake.log"),
        "ROCM_PATH": "/rocm-prefix",
    }
    env.update(extra)
    return env


def test_build_lane_python_only_stages_and_exits_zero(tmp_path, stub_bin):
    lane = tmp_path / "lanes" / "A5"
    lane.mkdir(parents=True)
    (lane / "test_one.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    (lane / "a5common.py").write_text("X = 1\n", encoding="utf-8")
    (lane / "notes.txt").write_text("not staged\n", encoding="utf-8")
    build = tmp_path / "build"
    install = tmp_path / "install"
    install.mkdir()
    r = run([BUILD_LANE, lane, install, build], env=build_env(stub_bin, tmp_path))
    assert r.returncode == 0, r.stderr
    staged = build / "A5"
    assert (staged / "test_one.py").is_file()
    assert (staged / "a5common.py").is_file()
    assert not (staged / "notes.txt").exists()
    assert not (tmp_path / "cmake.log").exists()  # nothing was built


def test_build_lane_cmake_lane_uses_arguments_and_leaves_flags_alone(
    tmp_path, stub_bin
):
    lane = tmp_path / "lanes" / "O1"
    lane.mkdir(parents=True)
    (lane / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    (lane / "test_extra.py").write_text("", encoding="utf-8")
    build = tmp_path / "build"
    install = tmp_path / "install"
    install.mkdir()
    env = build_env(
        stub_bin, tmp_path, CXXFLAGS="-fsanitize=address", LDFLAGS="-fsanitize=address"
    )
    r = run([BUILD_LANE, lane, install, build], env=env)
    assert r.returncode == 0, r.stderr
    configure, building = (tmp_path / "cmake.log").read_text().split("ARGS: ")[1:]
    assert f"-S {lane}" in configure
    assert f"-B {build / 'O1'}" in configure
    assert f"-DHIPDNN_INSTALL={install}" in configure
    assert f"-DHARNESS_COMMON={COMMON}" in configure
    assert "-DCMAKE_CXX_COMPILER=/rocm-prefix/llvm/bin/clang++" in configure
    assert "CMAKE_CXX_FLAGS" not in configure
    assert "LINKER_FLAGS" not in configure
    assert "CXXFLAGS=-fsanitize=address LDFLAGS=-fsanitize=address" in configure
    assert f"--build {build / 'O1'}" in building
    assert (build / "O1" / "test_extra.py").is_file()


def test_build_lane_id_is_basename_of_lane_dir(tmp_path, stub_bin):
    lane = tmp_path / "deep" / "path" / "Z9"
    lane.mkdir(parents=True)
    (lane / "test_z.py").write_text("", encoding="utf-8")
    r = run(
        [BUILD_LANE, f"{lane}/", tmp_path, tmp_path / "b"],
        env=build_env(stub_bin, tmp_path),
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "b" / "Z9" / "test_z.py").is_file()


def test_build_lane_bad_usage_and_failure(tmp_path, stub_bin):
    env = build_env(stub_bin, tmp_path)
    r = run([BUILD_LANE, "only-one"], env=env)
    assert r.returncode == 2 and "usage" in r.stderr
    empty = tmp_path / "Empty"
    empty.mkdir()
    r = run([BUILD_LANE, empty, tmp_path, tmp_path / "b"], env=env)
    assert r.returncode == 1 and r.stderr.startswith("build-lane.sh: ")
    # a failing cmake surfaces its status and the log tail
    lane = tmp_path / "Bad"
    lane.mkdir()
    (lane / "CMakeLists.txt").write_text("", encoding="utf-8")
    (stub_bin / "cmake").write_text("#!/bin/sh\necho boom\nexit 7\n", encoding="utf-8")
    r = run([BUILD_LANE, lane, tmp_path, tmp_path / "b"], env=env)
    assert r.returncode == 7
    assert "boom" in r.stderr


def test_build_lane_incremental_rebuild_cleans_stale_drafts_and_preserves_probes(
    tmp_path, stub_bin
):
    lane = tmp_path / "lanes" / "O1"
    (lane / "drafts").mkdir(parents=True)
    (lane / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    (lane / "test_keep.py").write_text("def test_keep():\n    pass\n", encoding="utf-8")
    stale_py = lane / "drafts" / "test_stale.py"
    stale_py.write_text("def test_stale():\n    pass\n", encoding="utf-8")
    build = tmp_path / "build"
    install = tmp_path / "install"
    install.mkdir()
    env = build_env(stub_bin, tmp_path)

    r = run([BUILD_LANE, lane, install, build], env=env)
    assert r.returncode == 0, r.stderr
    staged = build / "O1"
    assert (staged / "test_keep.py").is_file()
    assert (staged / "test_stale.py").is_file()

    bindir = staged / "bin"
    bindir.mkdir()
    (bindir / "lane_probes").write_text("probes\n", encoding="utf-8")
    (bindir / "draft_old").write_text("stale draft\n", encoding="utf-8")
    (staged / "CMakeCache.txt").write_text("cache\n", encoding="utf-8")
    (staged / "build.ninja").write_text("ninja\n", encoding="utf-8")

    stale_py.unlink()
    r = run([BUILD_LANE, lane, install, build], env=env)
    assert r.returncode == 0, r.stderr
    assert not (staged / "test_stale.py").exists()
    assert not (bindir / "draft_old").exists()
    assert (staged / "test_keep.py").is_file()
    assert (bindir / "lane_probes").is_file()
    assert (staged / "CMakeCache.txt").is_file()
    assert (staged / "build.ninja").is_file()


# run-tests.sh

STUB_TEST = """#!/usr/bin/env bash
# stub gtest executable; tests are listed in $0.tests, one `Suite.Name` per line
listing() {
    local suite=
    while read -r t; do
        [ "${t%%.*}." = "$suite" ] || { suite=${t%%.*}.; echo "$suite"; }
        echo "  ${t#*.}"
    done < "$0.tests"
}
filter=
for a in "$@"; do
    case $a in
        --gtest_list_tests) listing; exit 0 ;;
        --gtest_filter=*) filter=${a#--gtest_filter=} ;;
    esac
done
echo "HIPDNN_CACHE_DIR=$HIPDNN_CACHE_DIR"
echo "MIOPEN_USER_DB_PATH=$MIOPEN_USER_DB_PATH"
echo "MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_CUSTOM_CACHE_DIR"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "PYTHONPATH=$PYTHONPATH"
echo "FOO=${FOO-}"
echo "REQUIRE=${HARNESS_REQUIRE_DEVICE-}"
echo "FILTER=$filter"
test -d "$HIPDNN_CACHE_DIR" || { echo "cache dir missing"; exit 3; }
case $filter in
    *Hang*) sleep 30 ;;
    *Skip*) echo "[  SKIPPED ] $filter"; echo "[  PASSED  ] 0 tests."; exit 0 ;;
    *Fail*) echo "[  FAILED  ] $filter"; exit 1 ;;
    *NoDevice*) echo "Hip error: 'no ROCm-capable device is detected'"; exit 1 ;;
esac
echo "[  PASSED  ] 1 test."
"""


def make_gtest_lane(build, lane, exe, tests):
    bindir = build / lane / "bin"
    bindir.mkdir(parents=True, exist_ok=True)
    path = bindir / exe
    path.write_text(STUB_TEST, encoding="utf-8")
    path.chmod(0o755)
    (bindir / f"{exe}.tests").write_text("\n".join(tests) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def fake_build(tmp_path):
    build = tmp_path / "build"
    make_gtest_lane(build, "L1", "probe", ["Alpha.One", "Alpha.Two", "Beta.DeviceOne"])
    make_gtest_lane(
        build, "L2", "other", ["Gamma.One", "Gamma.Two", "Gamma.Skip", "Gamma.Fail"]
    )
    (tmp_path / "install").mkdir()
    return build


def build_argv(
    build, out, install, *extra, head=HEAD, arch="gfx942", variant="default"
):
    return [
        RUN_TESTS,
        build,
        out,
        "--install",
        install,
        "--arch",
        arch,
        "--variant",
        variant,
        "--head",
        head,
        *extra,
    ]


def outcome_rows(out):
    return XT_LEDGER.parse_outcomes((out / "outcomes.tsv").read_text(encoding="utf-8"))


def log_value(out, row, key):
    text = (out / row["log"]).read_text(encoding="utf-8")
    return re.search(rf"^{key}=(.*)$", text, re.M).group(1)


def test_run_tests_two_lanes_one_outcomes_file(tmp_path, fake_build):
    out = tmp_path / "out"
    install = tmp_path / "install"
    r = run(build_argv(fake_build, out, install, "--env", "FOO=bar"))
    assert r.returncode == 0, r.stderr
    lines = (out / "outcomes.tsv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 7 and all(len(ln.split("\t")) == 7 for ln in lines)
    rows = outcome_rows(out)
    by_test = {r["test"]: r for r in rows}
    assert {
        "L1/Alpha.One": "PASS",
        "L1/Alpha.Two": "PASS",
        "L1/Beta.DeviceOne": "PASS",
        "L2/Gamma.One": "PASS",
        "L2/Gamma.Two": "PASS",
        "L2/Gamma.Skip": "SKIP",
        "L2/Gamma.Fail": "FAIL",
    } == {t: r["outcome"] for t, r in by_test.items()}
    for row in rows:
        assert (row["head"], row["arch"], row["variant"]) == (HEAD, "gfx942", "default")
        assert float(row["seconds"]) >= 0
        assert (out / row["log"]).is_file()
        assert XT_LEDGER.split_test(row["test"])[0] in ("L1", "L2")
        assert log_value(out, row, "FOO") == "bar"
        assert log_value(out, row, "REQUIRE") == "1"
        assert log_value(out, row, "LD_LIBRARY_PATH").startswith(f"{install}/lib")
        assert log_value(out, row, "PYTHONPATH").startswith(f"{install}/python")


def test_run_tests_filter_applies_only_to_its_lane(tmp_path, fake_build):
    out = tmp_path / "out"
    r = run(
        build_argv(fake_build, out, tmp_path / "install", "--filter", "L1/Alpha.*-*Two")
    )
    assert r.returncode == 0, r.stderr
    tests = [row["test"] for row in outcome_rows(out)]
    assert "L1/Alpha.One" in tests
    assert "L1/Alpha.Two" not in tests and "L1/Beta.DeviceOne" not in tests
    assert sorted(t for t in tests if t.startswith("L2/")) == [
        "L2/Gamma.Fail",
        "L2/Gamma.One",
        "L2/Gamma.Skip",
        "L2/Gamma.Two",
    ]
    # multiple filters on one lane are a union; a filter on an absent lane only warns
    out2 = tmp_path / "out2"
    r = run(
        build_argv(
            fake_build,
            out2,
            tmp_path / "install",
            "--filter",
            "L1/Alpha.One",
            "--filter",
            "L1/Beta.*",
            "--filter",
            "L2/Gamma.Two",
            "--filter",
            "NOPE/x",
        )
    )
    assert r.returncode == 0 and "NOPE" in r.stderr
    tests = sorted(row["test"] for row in outcome_rows(out2))
    assert tests == ["L1/Alpha.One", "L1/Beta.DeviceOne", "L2/Gamma.Two"]


def test_run_tests_appends_across_invocations(tmp_path, fake_build):
    out = tmp_path / "out"
    install = tmp_path / "install"
    for head in ("a" * 40, "b" * 40):
        r = run(
            build_argv(
                fake_build,
                out,
                install,
                "--filter",
                "L1/Alpha.One",
                "--filter",
                "L2/Gamma.One",
                head=head,
            )
        )
        assert r.returncode == 0, r.stderr
    rows = outcome_rows(out)
    assert len(rows) == 4
    assert [r["head"] for r in rows] == ["a" * 40] * 2 + ["b" * 40] * 2
    logs = [row["log"] for row in rows]
    assert len(set(logs)) == len(
        logs
    )  # the second run did not overwrite the first logs


def test_run_tests_gives_each_test_its_own_cache_dirs(tmp_path, fake_build):
    out = tmp_path / "out"
    r = run(build_argv(fake_build, out, tmp_path / "install"))
    assert r.returncode == 0, r.stderr
    rows = outcome_rows(out)
    for key in ("HIPDNN_CACHE_DIR", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
        values = [log_value(out, row, key) for row in rows]
        assert all(values)
        assert len(set(values)) == len(values), key
    # the per-test directories are removed afterwards
    assert not any(
        Path(log_value(out, row, "HIPDNN_CACHE_DIR")).exists() for row in rows
    )


def test_run_tests_maps_hang_to_error_timeout(tmp_path):
    build = tmp_path / "build"
    make_gtest_lane(build, "L3", "hang", ["Slow.Hang", "Slow.Quick"])
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    t0 = time.monotonic()
    r = run(build_argv(build, out, tmp_path / "install", "--timeout", "1"))
    assert r.returncode == 0, r.stderr
    assert time.monotonic() - t0 < 25
    by = {row["test"]: row for row in outcome_rows(out)}
    assert by["L3/Slow.Hang"]["outcome"] == "ERROR"
    assert "timeout after 1s" in (out / by["L3/Slow.Hang"]["log"]).read_text()
    assert by["L3/Slow.Quick"]["outcome"] == "PASS"


def test_run_tests_no_device_is_error_and_host_arch_does_not_require_one(tmp_path):
    build = tmp_path / "build"
    make_gtest_lane(build, "L4", "dev", ["Dev.NoDevice"])
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(build_argv(build, out, tmp_path / "install", arch="host"))
    assert r.returncode == 0, r.stderr
    (row,) = outcome_rows(out)
    assert row["outcome"] == "ERROR" and row["arch"] == "host"
    assert log_value(out, row, "REQUIRE") == ""


def test_run_tests_runs_pytest_lane(tmp_path):
    build = tmp_path / "build"
    lane = build / "P1"
    lane.mkdir(parents=True)
    (lane / "test_probe.py").write_text(
        "import pytest\n\n\ndef test_ok():\n    pass\n\n\n"
        "def test_skipped():\n    pytest.skip('no engine')\n\n\n"
        "def test_bad():\n    assert False\n",
        encoding="utf-8",
    )
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(
        build_argv(build, out, tmp_path / "install", "--filter", "P1/test_[osb]*"),
        env={"HARNESS_PYTHON": sys.executable},
    )
    assert r.returncode == 0, r.stderr
    got = {row["test"]: row["outcome"] for row in outcome_rows(out)}
    assert got == {
        "P1/test_ok": "PASS",
        "P1/test_skipped": "SKIP",
        "P1/test_bad": "FAIL",
    }


def test_run_tests_usage_errors(tmp_path, fake_build):
    out = tmp_path / "out"
    install = tmp_path / "install"
    r = run([RUN_TESTS, fake_build, out])
    assert r.returncode == 2 and "usage" in r.stderr
    r = run(build_argv(fake_build, out, install, "--filter", "no-slash"))
    assert r.returncode == 2 and "--filter" in r.stderr
    r = run(build_argv(fake_build, out, install, "--env", "novalue"))
    assert r.returncode == 2
    r = run(build_argv(fake_build, out, install, "--bogus", "x"))
    assert r.returncode == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    r = run(build_argv(empty, out, install))
    assert r.returncode == 1 and "no test selected" in r.stderr


# Draft tests under drafts/


def test_build_lane_stages_drafts_python_only(tmp_path, stub_bin):
    lane = tmp_path / "lanes" / "A5"
    (lane / "drafts").mkdir(parents=True)
    (lane / "drafts" / "test_Issue_A5_01_x.py").write_text("", encoding="utf-8")
    (lane / "drafts" / "helper.py").write_text("X = 1\n", encoding="utf-8")
    (lane / "drafts" / "Issue_A5_01_x.md").write_text("# draft\n", encoding="utf-8")
    build, install = tmp_path / "build", tmp_path / "install"
    install.mkdir()
    r = run([BUILD_LANE, lane, install, build], env=build_env(stub_bin, tmp_path))
    assert r.returncode == 0, r.stderr
    staged = build / "A5"
    assert (staged / "test_Issue_A5_01_x.py").is_file()
    assert (staged / "helper.py").is_file()
    assert not (staged / "Issue_A5_01_x.md").exists()
    assert not (tmp_path / "cmake.log").exists()


def test_build_lane_stages_drafts_for_cmake_lane(tmp_path, stub_bin):
    lane = tmp_path / "lanes" / "O1"
    (lane / "drafts").mkdir(parents=True)
    (lane / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    (lane / "test_top.py").write_text("", encoding="utf-8")
    (lane / "drafts" / "test_Issue_O1_01_x.py").write_text("", encoding="utf-8")
    build, install = tmp_path / "build", tmp_path / "install"
    install.mkdir()
    r = run([BUILD_LANE, lane, install, build], env=build_env(stub_bin, tmp_path))
    assert r.returncode == 0, r.stderr
    assert (build / "O1" / "test_top.py").is_file()
    assert (build / "O1" / "test_Issue_O1_01_x.py").is_file()
    assert (tmp_path / "cmake.log").is_file()


def test_template_cmake_builds_every_draft_cpp_without_edits():
    tmpl = (HARNESS / "_TEMPLATE" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'harness_add_drafts("${CMAKE_CURRENT_LIST_DIR}/drafts")' in tmpl
    common = (COMMON / "HarnessCommon.cmake").read_text(encoding="utf-8")
    body = common.split("function(harness_add_drafts", 1)[1]
    assert 'file(GLOB draft_sources CONFIGURE_DEPENDS "${drafts_dir}/*.cpp")' in body
    assert "harness_add_test(draft_${draft_name}" in body


def test_run_tests_gtest_draft_suite_names_match_the_draft(tmp_path):
    build = tmp_path / "build"
    make_gtest_lane(
        build,
        "L1",
        "draft_Issue_L1_01_x",
        ["Issue_L1_01_x.Engine_a", "Issue_L1_01_x.Engine_b", "Issue_L1_02_y.Only"],
    )
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(build_argv(build, out, tmp_path / "install"))
    assert r.returncode == 0, r.stderr
    names = [XT_LEDGER.split_test(row["test"])[1] for row in outcome_rows(out)]
    assert [n for n in names if XT_LEDGER.draft_matches("Issue_L1_01_x", n)] == [
        "Issue_L1_01_x.Engine_a",
        "Issue_L1_01_x.Engine_b",
    ]
    assert [n for n in names if XT_LEDGER.draft_matches("Issue_L1_02_y", n)] == [
        "Issue_L1_02_y.Only"
    ]


def test_staged_pytest_draft_runs_with_names_the_matcher_accepts(tmp_path, stub_bin):
    lane = tmp_path / "lanes" / "P1"
    (lane / "drafts").mkdir(parents=True)
    (lane / "drafts" / "test_Issue_P1_01_x.py").write_text(
        "import pytest\n\n\n@pytest.mark.parametrize('e', ['a', 'b'])\n"
        "def test_Issue_P1_01_x(e):\n    assert e == 'a'\n\n\n"
        "def test_Issue_P1_010_other():\n    pass\n",
        encoding="utf-8",
    )
    build, install = tmp_path / "build", tmp_path / "install"
    install.mkdir()
    r = run([BUILD_LANE, lane, install, build], env=build_env(stub_bin, tmp_path))
    assert r.returncode == 0, r.stderr
    out = tmp_path / "out"
    r = run(build_argv(build, out, install), env={"HARNESS_PYTHON": sys.executable})
    assert r.returncode == 0, r.stderr
    got = {
        XT_LEDGER.split_test(row["test"])[1]: row["outcome"]
        for row in outcome_rows(out)
    }
    assert got == {
        "test_Issue_P1_01_x[a]": "PASS",
        "test_Issue_P1_01_x[b]": "FAIL",
        "test_Issue_P1_010_other": "PASS",
    }
    mine = [n for n in got if XT_LEDGER.draft_matches("Issue_P1_01_x", n)]
    assert mine == ["test_Issue_P1_01_x[a]", "test_Issue_P1_01_x[b]"]


def test_run_tests_default_timeout_is_60s():
    text = RUN_TESTS.read_text(encoding="utf-8")
    assert "timeout_s=60\n" in text and "(default 60)" in text


def test_run_tests_pytest_harness_faults_are_error_not_fail(tmp_path):
    build = tmp_path / "build"
    lane = build / "P2"
    lane.mkdir(parents=True)
    (lane / "test_faults.py").write_text(
        "import pytest\n\n\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('setup')\n\n\n"
        "@pytest.fixture\ndef bad_teardown():\n    yield\n    raise RuntimeError('teardown')\n\n\n"
        "def test_setup_error(broken):\n    pass\n\n\n"
        "def test_teardown_error(bad_teardown):\n    pass\n\n\n"
        "def test_assertion():\n    assert False\n\n\n"
        "def test_usage():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(
        build_argv(build, out, tmp_path / "install"),
        env={"HARNESS_PYTHON": sys.executable},
    )
    assert r.returncode == 0, r.stderr
    got = {row["test"]: row["outcome"] for row in outcome_rows(out)}
    assert got == {
        "P2/test_setup_error": "ERROR",
        "P2/test_teardown_error": "ERROR",
        "P2/test_assertion": "FAIL",
        "P2/test_usage": "PASS",
    }


def test_run_tests_listing_and_collection_failures_use_joinable_names(tmp_path):
    build = tmp_path / "build"
    for lane, exe in (("L5", "draft_Issue_L5_01_x"), ("L5", "probes")):
        bindir = build / lane / "bin"
        bindir.mkdir(parents=True, exist_ok=True)
        path = bindir / exe
        path.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        path.chmod(0o755)
    (build / "L5" / "test_Issue_L5_02_y.py").write_text(
        "def test_Issue_L5_02_y(:\n", encoding="utf-8"
    )
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(
        build_argv(build, out, tmp_path / "install"),
        env={"HARNESS_PYTHON": sys.executable},
    )
    assert r.returncode == 0, r.stderr
    got = {row["test"]: row["outcome"] for row in outcome_rows(out)}
    assert got == {
        "L5/Issue_L5_01_x.listing": "ERROR",
        "L5/probes.listing": "ERROR",
        "L5/test_Issue_L5_02_y.collect": "ERROR",
    }


@pytest.mark.parametrize(
    "extra, jobs",
    [
        ({}, "--parallel 4"),
        ({"HARNESS_JOBS": "7"}, "--parallel 7"),
        ({"CMAKE_BUILD_PARALLEL_LEVEL": "9"}, None),
    ],
    ids=["default", "harness-jobs", "cmake-env"],
)
def test_build_lane_caps_jobs(tmp_path, stub_bin, extra, jobs):
    lane = tmp_path / "lanes" / "O2"
    lane.mkdir(parents=True)
    (lane / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    install = tmp_path / "install"
    install.mkdir()
    env = build_env(stub_bin, tmp_path, **extra)
    for key in ("HARNESS_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"):
        if key not in extra:
            env[key] = ""
    r = run([BUILD_LANE, lane, install, tmp_path / "build"], env=env)
    assert r.returncode == 0, r.stderr
    building = (tmp_path / "cmake.log").read_text().split("ARGS: ")[2]
    if jobs:
        assert jobs in building
    else:
        assert "--parallel" not in building


@pytest.mark.parametrize("rc", [2, 3, 4, 5])
def test_run_tests_pytest_exit_codes_2_to_5_are_error(tmp_path, rc):
    build = tmp_path / "build"
    lane = build / "P3"
    lane.mkdir(parents=True)
    (lane / "test_stub.py").write_text("def test_one():\n    pass\n", encoding="utf-8")
    stub_py = tmp_path / "stub_python"
    stub_py.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ " $* " == *" --collect-only "* ]]; then\n'
        '    echo "test_stub.py::test_one"\n'
        "    exit 0\n"
        "fi\n"
        f"exit {rc}\n",
        encoding="utf-8",
    )
    stub_py.chmod(0o755)
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(
        build_argv(build, out, tmp_path / "install"),
        env={"HARNESS_PYTHON": str(stub_py)},
    )
    assert r.returncode == 0, r.stderr
    assert outcome_rows(out)[0]["outcome"] == "ERROR"


def test_run_tests_pytest_no_rocm_device_is_error(tmp_path):
    build = tmp_path / "build"
    lane = build / "P4"
    lane.mkdir(parents=True)
    (lane / "test_nodev.py").write_text(
        "def test_no_rocm():\n"
        '    raise RuntimeError("no ROCm-capable device is detected")\n',
        encoding="utf-8",
    )
    (tmp_path / "install").mkdir()
    out = tmp_path / "out"
    r = run(
        build_argv(build, out, tmp_path / "install"),
        env={"HARNESS_PYTHON": sys.executable},
    )
    assert r.returncode == 0, r.stderr
    assert outcome_rows(out)[0]["outcome"] == "ERROR"


def test_run_tests_negation_only_filter_and_invalid_timeout(tmp_path):
    build = tmp_path / "build"
    make_gtest_lane(build, "L1", "probe", ["Alpha.One", "Alpha.Two", "Beta.DeviceOne"])
    install = tmp_path / "install"
    install.mkdir()

    out1 = tmp_path / "out1"
    r1 = run(build_argv(build, out1, install, "--filter", "L1/-Alpha.*"))
    assert r1.returncode == 0, r1.stderr
    assert [row["test"] for row in outcome_rows(out1)] == ["L1/Beta.DeviceOne"]

    out2 = tmp_path / "out2"
    r2 = run(build_argv(build, out2, install, "--filter", "L1/-*"))
    assert r2.returncode == 1
    assert "no test selected" in r2.stderr

    out3 = tmp_path / "out3"
    r3 = run(build_argv(build, out3, install, "--timeout", "abc"))
    assert r3.returncode == 2
    assert "--timeout wants whole seconds" in r3.stderr


def test_build_lane_missing_lane_and_missing_install(tmp_path, stub_bin):
    build = tmp_path / "build"
    install = tmp_path / "install"
    install.mkdir()

    r1 = run(
        [BUILD_LANE, tmp_path / "no-such-lane", install, build],
        env=build_env(stub_bin, tmp_path),
    )
    assert r1.returncode == 1
    assert "lane directory not found" in r1.stderr

    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    r2 = run(
        [BUILD_LANE, lane, tmp_path / "no-such-install", build],
        env=build_env(stub_bin, tmp_path),
    )
    assert r2.returncode == 1
    assert "install prefix not found" in r2.stderr


# run-tests.sh device-access error classification


@pytest.mark.parametrize(
    ("msg", "expected_outcome"),
    [
        ("hipGetDeviceCount failed: initialization error", "ERROR"),
        ("failed to open /dev/kfd: Permission denied", "ERROR"),
        ("HIP driver version is insufficient for ROCm runtime", "ERROR"),
        ("Expected hipSuccess, got hipErrorNoDevice in mock unit test", "FAIL"),
    ],
)
def test_run_tests_device_access_error_classification(tmp_path, msg, expected_outcome):
    build = tmp_path / "build"
    bindir = build / "L1" / "bin"
    bindir.mkdir(parents=True)
    exe = bindir / "probe"
    exe.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "--gtest_list_tests" ]; then\n'
        '    echo "Dev."\n'
        '    echo "  Check"\n'
        "    exit 0\n"
        "fi\n"
        f'echo "{msg}"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    exe.chmod(0o755)
    install = tmp_path / "install"
    install.mkdir()
    out = tmp_path / "out"
    r = run(build_argv(build, out, install))
    assert r.returncode == 0, r.stderr
    assert outcome_rows(out)[0]["outcome"] == expected_outcome


# local-gpu-runner.sh


def _make_valid_install(prefix: Path, with_python: bool = True) -> Path:
    (prefix / "lib" / "cmake" / "hipdnn_frontend").mkdir(parents=True, exist_ok=True)
    (
        prefix / "lib" / "cmake" / "hipdnn_frontend" / "hipdnn_frontendConfig.cmake"
    ).write_text("# stub\n", encoding="utf-8")
    (prefix / "lib" / "cmake" / "hipdnn_test_sdk").mkdir(parents=True, exist_ok=True)
    (
        prefix / "lib" / "cmake" / "hipdnn_test_sdk" / "hipdnn_test_sdkConfig.cmake"
    ).write_text("# stub\n", encoding="utf-8")
    (prefix / "lib" / "hipdnn_plugins" / "engines").mkdir(parents=True, exist_ok=True)
    if with_python:
        (prefix / "python" / "hipdnn_frontend").mkdir(parents=True, exist_ok=True)
    return prefix


def _make_stub_harness_common(
    common_dir: Path,
    *,
    build_script: str | None = None,
    run_script: str | None = None,
) -> Path:
    common_dir.mkdir(parents=True, exist_ok=True)
    b = common_dir / "build-lane.sh"
    b.write_text(
        build_script
        or (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "lane_dir=$1; prefix=$2; build_dir=$3\n"
            'lane_id=$(basename "$lane_dir")\n'
            'mkdir -p "$build_dir/$lane_id"\n'
            'cp -a "$lane_dir/." "$build_dir/$lane_id/"\n'
        ),
        encoding="utf-8",
    )
    b.chmod(0o755)
    r = common_dir / "run-tests.sh"
    r.write_text(
        run_script
        or (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "build_dir=$1; out_dir=$2; shift 2\n"
            "arch=host; variant=default; head=0000\n"
            "while [[ $# -gt 0 ]]; do\n"
            '  case "$1" in\n'
            "    --arch) arch=$2; shift 2 ;;\n"
            "    --variant) variant=$2; shift 2 ;;\n"
            "    --head) head=$2; shift 2 ;;\n"
            "    --install|--filter|--env|--timeout) shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            'mkdir -p "$out_dir/logs/L1"\n'
            'echo "ran" > "$out_dir/logs/L1/test_ok.log"\n'
            'printf "L1/test_ok\\t%s\\t%s\\t%s\\tPASS\\t0.010\\tlogs/L1/test_ok.log\\n" '
            '"$head" "$arch" "$variant" >> "$out_dir/outcomes.tsv"\n'
        ),
        encoding="utf-8",
    )
    r.chmod(0o755)
    return common_dir


def _runner_cmd(
    name: str,
    state_dir: Path,
    *args: str,
    arch: str = "host",
    device: int = 0,
    install: Path | None = None,
    prepare_cmd: Path | None = None,
    harness_common: Path | None = None,
    variants: str = "default",
) -> list[str]:
    cmd = [
        str(LOCAL_GPU_RUNNER),
        "--name",
        name,
        "--state-dir",
        str(state_dir),
        "--device",
        str(device),
        "--variants",
        variants,
    ]
    if arch:
        cmd += ["--arch", arch]
    if install is not None:
        cmd += ["--install", str(install)]
    if prepare_cmd is not None:
        cmd += ["--prepare-cmd", str(prepare_cmd)]
    if harness_common is not None:
        cmd += ["--harness-common", str(harness_common)]
    cmd.extend(args)
    return cmd


def _poll_until_terminal(
    name: str,
    state_dir: Path,
    job_id: str,
    *,
    arch: str = "host",
    timeout_s: float = 15.0,
) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = run(_runner_cmd(name, state_dir, "status", job_id, arch=arch))
        assert r.returncode == 0, r.stderr
        state = r.stdout.strip()
        if state in {"done", "failed"}:
            return state
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {timeout_s}s")


def test_local_gpu_runner_describe_does_not_require_install(tmp_path):
    state_dir = tmp_path / "state"
    r = run(
        _runner_cmd(
            "local-host",
            state_dir,
            "describe",
            arch="host",
            install=tmp_path / "does-not-exist",
            variants="default,asan",
        )
    )
    assert r.returncode == 0, r.stderr
    kv = dict(line.split(": ", 1) for line in r.stdout.strip().splitlines())
    assert kv["arch"] == "host"
    assert kv["variants"] == "default,asan"
    assert kv["approval"] == "none"
    assert "jobs-at-once=1" in kv["limits"]
    assert kv["latency"] == "async"
    assert kv["gpu-sharing"] == "exclusive"
    assert kv["resources"] == "host CPU only (no GPU)"


def test_local_gpu_runner_describe_rocminfo_detection_and_failure(tmp_path):
    state_dir = tmp_path / "state"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    rocminfo = bindir / "rocminfo"
    rocminfo.write_text(
        "#!/usr/bin/env bash\n"
        'echo "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES-<unset>}"\n'
        'echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-<unset>}"\n'
        "cat <<'EOF'\n"
        "Agent 1\n"
        "  Name:                    AMD EPYC\n"
        "  Device Type:             CPU\n"
        "Agent 2\n"
        "  Name:                    gfx942:sramecc+:xnack-\n"
        "  Device Type:             GPU\n"
        "EOF\n",
        encoding="utf-8",
    )
    rocminfo.chmod(0o755)
    r = run(
        _runner_cmd("gpu0", state_dir, "describe", arch="", device=2),
        env={
            "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            "HIP_VISIBLE_DEVICES": "99",
        },
    )
    assert r.returncode == 0, r.stderr
    kv = dict(line.split(": ", 1) for line in r.stdout.strip().splitlines())
    assert kv["arch"] == "gfx942"
    assert kv["resources"] == "1 local GPU (device 2), exclusive"

    # CPU-only rocminfo must fail non-zero and never silently fall back to host.
    rocminfo.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "Agent 1\n"
        "  Name:                    AMD EPYC\n"
        "  Device Type:             CPU\n"
        "EOF\n",
        encoding="utf-8",
    )
    r_fail = run(
        _runner_cmd("gpu0", state_dir, "describe", arch=""),
        env={"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"},
    )
    assert r_fail.returncode != 0
    assert "no GPU detected" in r_fail.stderr


def test_local_gpu_runner_prepare_install_and_prepare_cmd(tmp_path):
    state_dir = tmp_path / "state"
    good_install = _make_valid_install(tmp_path / "good-install", with_python=True)
    r = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=good_install)
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"{HEAD[:12]}-default"

    # Missing python/hipdnn_frontend warns to stderr but succeeds.
    no_py_install = _make_valid_install(tmp_path / "nopy-install", with_python=False)
    r_nopy = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=no_py_install)
    )
    assert r_nopy.returncode == 0, r_nopy.stderr
    assert "warning:" in r_nopy.stderr

    # Missing required cmake config fails.
    bad_install = tmp_path / "bad-install"
    bad_install.mkdir()
    r_bad = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=bad_install)
    )
    assert r_bad.returncode != 0

    # Variant not in --variants fails.
    r_var = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "asan", install=good_install)
    )
    assert r_var.returncode != 0

    # --prepare-cmd builds once and caches via ready marker.
    calls_log = tmp_path / "prep_calls.log"
    prep_exe = tmp_path / "prep.sh"
    prep_exe.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'echo "$1 $2" >> "{calls_log}"\n'
        'mkdir -p "$3/lib"\n'
        'echo "stdout noise from prepare-cmd"\n',
        encoding="utf-8",
    )
    prep_exe.chmod(0o755)
    r_pc1 = run(
        _runner_cmd(
            "r2",
            state_dir,
            "prepare",
            HEAD,
            "asan",
            prepare_cmd=prep_exe,
            variants="default,asan",
        )
    )
    assert r_pc1.returncode == 0, r_pc1.stderr
    assert r_pc1.stdout.strip() == f"{HEAD[:12]}-asan"
    r_pc2 = run(
        _runner_cmd(
            "r2",
            state_dir,
            "prepare",
            HEAD,
            "asan",
            prepare_cmd=prep_exe,
            variants="default,asan",
        )
    )
    assert r_pc2.returncode == 0
    assert len(calls_log.read_text(encoding="utf-8").splitlines()) == 1


def test_local_gpu_runner_submit_async_early_fetch_and_snapshot(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    started = tmp_path / "worker.started"
    release = tmp_path / "worker.release"
    common = _make_stub_harness_common(
        tmp_path / "common",
        run_script=(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "build_dir=$1; out_dir=$2; shift 2\n"
            f'touch "{started}"\n'
            f'while [[ ! -f "{release}" ]]; do sleep 0.05; done\n'
            'marker=$(cat "$build_dir/L1/marker.txt")\n'
            'mkdir -p "$out_dir/logs/L1"\n'
            'echo "marker=$marker" > "$out_dir/logs/L1/test_ok.log"\n'
            'printf "L1/test_ok\\t0123456789ab\\thost\\tdefault\\tPASS\\t0.100\\tlogs/L1/test_ok.log\\n" >> "$out_dir/outcomes.tsv"\n'
        ),
    )
    r_prep = run(
        _runner_cmd(
            "r1",
            state_dir,
            "prepare",
            HEAD,
            "default",
            install=install,
            harness_common=common,
        )
    )
    install_id = r_prep.stdout.strip()

    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "marker.txt").write_text("before-submit", encoding="utf-8")

    out_dir = tmp_path / "out"
    # If submit leaked stdout/stderr FDs, subprocess.run would hang until release exists.
    r_sub = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            install_id,
            str(out_dir),
            str(lane),
            harness_common=common,
        )
    )
    assert r_sub.returncode == 0, r_sub.stderr
    job_id = r_sub.stdout.strip()

    try:
        # Wait deterministically until worker is actively running.
        deadline = time.monotonic() + 10.0
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert started.exists(), "worker did not start"

        # Mutate lane after submit: snapshot must preserve "before-submit".
        (lane / "marker.txt").write_text("after-submit", encoding="utf-8")

        # Early fetch while running must fail and write nothing to out_dir.
        r_early = run(_runner_cmd("r1", state_dir, "fetch", job_id))
        assert r_early.returncode != 0
        assert not out_dir.exists()
    finally:
        release.write_text("go\n", encoding="utf-8")
    assert _poll_until_terminal("r1", state_dir, job_id) == "done"
    r_fetch = run(_runner_cmd("r1", state_dir, "fetch", job_id))
    assert r_fetch.returncode == 0, r_fetch.stderr
    rows = outcome_rows(out_dir)
    assert len(rows) == 1
    assert rows[0]["outcome"] == "PASS"
    assert (out_dir / rows[0]["log"]).read_text(
        encoding="utf-8"
    ).strip() == "marker=before-submit"


def test_local_gpu_runner_filter_splitting_and_lane_dedup(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    args_log = tmp_path / "run_args.log"
    common = _make_stub_harness_common(
        tmp_path / "common",
        run_script=(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f'printf "%s\\n" "$@" > "{args_log}"\n'
            "out_dir=$2\n"
            'mkdir -p "$out_dir/logs/L1"\n'
            'echo "ok" > "$out_dir/logs/L1/test_ok.log"\n'
            'printf "L1/test_ok\\t0123456789ab\\thost\\tdefault\\tPASS\\t0.010\\tlogs/L1/test_ok.log\\n" >> "$out_dir/outcomes.tsv"\n'
        ),
    )
    install_id = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()

    lane1 = tmp_path / "a" / "L1"
    lane1.mkdir(parents=True)
    (lane1 / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")

    # Duplicate lane1 with two multi-colon filters should deduplicate building and forward both filters.
    out_dir = tmp_path / "out"
    r_sub = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            install_id,
            str(out_dir),
            f"{lane1}:A*:B*",
            f"{lane1}:C*",
            "--env",
            "FOO=bar",
            "--timeout",
            "45",
            harness_common=common,
        )
    )
    assert r_sub.returncode == 0, r_sub.stderr
    assert _poll_until_terminal("r1", state_dir, r_sub.stdout.strip()) == "done"
    argv_lines = args_log.read_text(encoding="utf-8").splitlines()
    assert "L1/A*:B*" in argv_lines
    assert "L1/C*" in argv_lines
    assert "FOO=bar" in argv_lines
    assert "45" in argv_lines

    # Two distinct paths with the same basename must be rejected.
    lane1_dup = tmp_path / "b" / "L1"
    lane1_dup.mkdir(parents=True)
    r_dup = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            install_id,
            str(tmp_path / "out2"),
            str(lane1),
            str(lane1_dup),
            harness_common=common,
        )
    )
    assert r_dup.returncode != 0
    assert "duplicate lane basename" in r_dup.stderr


def test_local_gpu_runner_build_failure_and_zero_test_run_tests_error(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    common_build_fail = _make_stub_harness_common(
        tmp_path / "common_bf",
        build_script=(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "lane_dir=$1; build_dir=$3\n"
            'lane_id=$(basename "$lane_dir")\n'
            'mkdir -p "$build_dir/$lane_id"\n'
            'echo "def test_stale(): pass" > "$build_dir/$lane_id/test_stale.py"\n'
            'echo "compile error" > "$build_dir/$lane_id/build.log"\n'
            "exit 2\n"
        ),
        run_script=(
            "#!/usr/bin/env bash\n"
            "echo 'run-tests should not have run!' >&2\n"
            "exit 99\n"
        ),
    )
    install_id = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()
    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "test_stale.py").write_text("def test_stale(): pass\n", encoding="utf-8")

    out1 = tmp_path / "out1"
    r1 = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            install_id,
            str(out1),
            str(lane),
            harness_common=common_build_fail,
        )
    )
    assert r1.returncode == 0, r1.stderr
    job1 = r1.stdout.strip()
    assert _poll_until_terminal("r1", state_dir, job1) == "failed"
    assert run(_runner_cmd("r1", state_dir, "fetch", job1)).returncode == 0
    rows1 = outcome_rows(out1)
    assert len(rows1) == 1
    assert rows1[0]["test"] == "L1/build"
    assert rows1[0]["outcome"] == "ERROR"
    assert "compile error" in (out1 / rows1[0]["log"]).read_text(encoding="utf-8")

    # run-tests.sh exiting non-zero with 0 rows synthesizes <first_lane>/run-tests ERROR.
    common_rt_fail = _make_stub_harness_common(
        tmp_path / "common_rf",
        run_script=("#!/usr/bin/env bash\n" 'echo "no test selected" >&2\n' "exit 1\n"),
    )
    out2 = tmp_path / "out2"
    r2 = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            install_id,
            str(out2),
            str(lane),
            harness_common=common_rt_fail,
        )
    )
    assert r2.returncode == 0, r2.stderr
    job2 = r2.stdout.strip()
    assert _poll_until_terminal("r1", state_dir, job2) == "failed"
    assert run(_runner_cmd("r1", state_dir, "fetch", job2)).returncode == 0
    rows2 = outcome_rows(out2)
    assert len(rows2) == 1
    assert rows2[0]["test"] == "L1/run-tests"
    assert rows2[0]["outcome"] == "ERROR"


def test_local_gpu_runner_list_isolation_and_device_lock_serialization(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    common = _make_stub_harness_common(
        tmp_path / "common",
        run_script=(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "out_dir=$2\n"
            't0=$(python3 -c "import time; print(time.monotonic())")\n'
            "sleep 0.25\n"
            't1=$(python3 -c "import time; print(time.monotonic())")\n'
            'mkdir -p "$out_dir/logs/L1"\n'
            'printf "%s %s\\n" "$t0" "$t1" > "$out_dir/logs/L1/test_ok.log"\n'
            'printf "L1/test_ok\\t0123456789ab\\thost\\tdefault\\tPASS\\t0.250\\tlogs/L1/test_ok.log\\n" >> "$out_dir/outcomes.tsv"\n'
        ),
    )
    id1 = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()
    id2 = run(
        _runner_cmd("r2", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()

    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    # Submit two jobs to r1 (same device/host lock) and one to r2 under different XT_RUN_ID.
    j1 = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            id1,
            str(tmp_path / "o1"),
            str(lane),
            harness_common=common,
        ),
        env={"XT_RUN_ID": "runA"},
    ).stdout.strip()
    j2 = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            id1,
            str(tmp_path / "o2"),
            str(lane),
            harness_common=common,
        ),
        env={"XT_RUN_ID": "runA"},
    ).stdout.strip()
    j3 = run(
        _runner_cmd(
            "r2",
            state_dir,
            "submit",
            id2,
            str(tmp_path / "o3"),
            str(lane),
            harness_common=common,
        ),
        env={"XT_RUN_ID": "runB"},
    ).stdout.strip()

    assert _poll_until_terminal("r1", state_dir, j1) == "done"
    assert _poll_until_terminal("r1", state_dir, j2) == "done"
    assert _poll_until_terminal("r2", state_dir, j3) == "done"

    # List isolation per runner name and XT_RUN_ID.
    l_r1 = run(
        _runner_cmd("r1", state_dir, "list"), env={"XT_RUN_ID": "runA"}
    ).stdout.splitlines()
    l_r2 = run(
        _runner_cmd("r2", state_dir, "list"), env={"XT_RUN_ID": "runB"}
    ).stdout.splitlines()
    l_r1_other = run(
        _runner_cmd("r1", state_dir, "list"), env={"XT_RUN_ID": "runB"}
    ).stdout.splitlines()
    assert set(l_r1) == {j1, j2}
    assert l_r2 == [j3]
    assert l_r1_other == []

    # Verify r1 jobs serialized via flock (non-overlapping [t0, t1]).
    run(_runner_cmd("r1", state_dir, "fetch", j1))
    run(_runner_cmd("r1", state_dir, "fetch", j2))
    s1, e1 = [
        float(x)
        for x in (tmp_path / "o1" / "logs" / "L1" / "test_ok.log").read_text().split()
    ]
    s2, e2 = [
        float(x)
        for x in (tmp_path / "o2" / "logs" / "L1" / "test_ok.log").read_text().split()
    ]
    assert max(s1, s2) >= min(e1, e2), f"jobs overlapped: ({s1},{e1}) vs ({s2},{e2})"


def test_local_gpu_runner_rejects_overlapping_out_dir_and_hides_host_gpus(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    env_capture = tmp_path / "host_gpu_env.txt"
    common = _make_stub_harness_common(
        tmp_path / "common",
        run_script=(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "build_dir=$1; out_dir=$2; shift 2\n"
            f'printf "ROCR=%s\\nHIP=%s\\n" "${{ROCR_VISIBLE_DEVICES-UNSET}}" "${{HIP_VISIBLE_DEVICES-UNSET}}" > "{env_capture}"\n'
            'mkdir -p "$out_dir/logs/L1"\n'
            'echo "ok" > "$out_dir/logs/L1/t.log"\n'
            'printf "L1/test_ok\\t0123456789ab\\thost\\tdefault\\tPASS\\t0.010\\tlogs/L1/t.log\\n" >> "$out_dir/outcomes.tsv"\n'
        ),
    )
    inst_id = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()
    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    # out-dir inside lane-dir and out-dir enclosing lane-dir must both fail.
    for bad_out in (lane / "nested", lane, lane.parent):
        r_bad = run(
            _runner_cmd(
                "r1",
                state_dir,
                "submit",
                inst_id,
                str(bad_out),
                str(lane),
                harness_common=common,
            )
        )
        assert r_bad.returncode != 0
        assert "must not overlap lane-dir" in r_bad.stderr

    # Valid submit under --arch host must explicitly mask ROCR/HIP GPUs.
    out_dir = tmp_path / "out-ok"
    r_ok = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            inst_id,
            str(out_dir),
            str(lane),
            harness_common=common,
        ),
        env={"ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"},
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert _poll_until_terminal("r1", state_dir, r_ok.stdout.strip()) == "done"
    assert env_capture.read_text(encoding="utf-8") == "ROCR=\nHIP=-1\n"


def test_smoke_python_runtime_error_skips_or_fails(tmp_path):
    stub_pkg = tmp_path / "stub_pkg"
    stub_pkg.mkdir()
    (stub_pkg / "hipdnn_frontend.py").write_text(
        "def hip_get_device_count():\n"
        "    raise RuntimeError('hipGetDeviceCount failed: initialization error')\n",
        encoding="utf-8",
    )
    smoke_py = HARNESS / "SMOKE" / "test_smoke_python.py"

    # Host-only (HARNESS_REQUIRE_DEVICE unset): main() returns 77 and pytest skips.
    env_host = dict(os.environ, PYTHONPATH=str(stub_pkg), PYTHONDONTWRITEBYTECODE="1")
    env_host.pop("HARNESS_REQUIRE_DEVICE", None)
    r_host = subprocess.run(
        [sys.executable, str(smoke_py)],
        env=env_host,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert r_host.returncode == 77
    assert "SKIP: no HIP device visible" in r_host.stdout

    r_pytest = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            str(smoke_py),
            "-k",
            "test_device_conv_fprop_matches_numpy",
        ],
        env=env_host,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert r_pytest.returncode == 0
    assert "1 skipped" in r_pytest.stdout

    # Device required (HARNESS_REQUIRE_DEVICE=1): main() returns 1 with diagnostic text.
    env_dev = dict(env_host, HARNESS_REQUIRE_DEVICE="1")
    r_dev = subprocess.run(
        [sys.executable, str(smoke_py)],
        env=env_dev,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert r_dev.returncode == 1
    assert "FAIL: no HIP device visible" in r_dev.stdout
    assert "HARNESS_REQUIRE_DEVICE=1" in r_dev.stdout


def test_smoke_python_numerical_failure_is_fail_not_error(tmp_path):
    """A numerical mismatch in test_smoke_python.py must record FAIL, never ERROR."""
    build = tmp_path / "build"
    smoke_build = build / "SMOKE"
    smoke_build.mkdir(parents=True)
    shutil.copy2(HARNESS / "SMOKE" / "test_smoke_python.py", smoke_build)

    # Stub hipdnn_frontend + install/python so run-tests.sh runs real pytest on test_smoke_python.py
    # and hits a numerical mismatch (not a device-access error).
    install = tmp_path / "install"
    py_dir = install / "python"
    py_dir.mkdir(parents=True)
    (py_dir / "hipdnn_frontend.py").write_text(
        "class DataType:\n"
        "    FLOAT = 0\n"
        "class _Err:\n"
        "    def is_good(self): return True\n"
        "class Tensor:\n"
        "    _next = 1\n"
        "    def __init__(self): self._uid = Tensor._next; Tensor._next += 1\n"
        "    @classmethod\n"
        "    def create(cls, *_): return cls()\n"
        "    def get_uid(self): return self._uid\n"
        "    def set_output(self, _): pass\n"
        "class ConvFpropAttributes:\n"
        "    def set_padding(self, _): pass\n"
        "    def set_stride(self, _): pass\n"
        "    def set_dilation(self, _): pass\n"
        "class Graph:\n"
        "    def set_name(self, _): pass\n"
        "    def set_io_data_type(self, _): pass\n"
        "    def set_compute_data_type(self, _): pass\n"
        "    def set_intermediate_data_type(self, _): pass\n"
        "    def conv_fprop(self, x, w, attrs): return Tensor()\n"
        "    def validate(self): return _Err()\n"
        "    def build_operation_graph(self, _): return _Err()\n"
        "    def create_execution_plans(self): return _Err()\n"
        "    def check_support(self): return _Err()\n"
        "    def build_plans(self): return _Err()\n"
        "    def get_workspace_size(self): return 0\n"
        "    def execute(self, *_): return _Err()\n"
        "class _Buf:\n"
        "    def __init__(self, n): self._n = n\n"
        "    def copy_from_host(self, _): pass\n"
        "    def ptr(self): return 1\n"
        "    def copy_to_host(self): return bytes(self._n)\n"
        "def hip_get_device_count(): return 1\n"
        "def create_handle(): return object()\n"
        "def DeviceBuffer(n): return _Buf(n)\n"
        "def hip_device_synchronize(): pass\n",
        encoding="utf-8",
    )

    out = tmp_path / "out"
    res = run(
        [
            "bash",
            str(RUN_TESTS),
            str(build),
            str(out),
            "--install",
            str(install),
            "--head",
            HEAD,
            "--arch",
            "gfx942",
            "--variant",
            "default",
            "--filter",
            "SMOKE/test_device_conv_fprop_matches_numpy",
        ],
        env={"HARNESS_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert res.returncode == 0, res.stderr
    rows = outcome_rows(out)
    assert len(rows) == 1
    log_text = (out / rows[0]["log"]).read_text(encoding="utf-8")
    assert rows[0]["test"] == "SMOKE/test_device_conv_fprop_matches_numpy"
    assert "FAIL: max abs error" in log_text, log_text
    assert rows[0]["outcome"] == "FAIL", log_text


def test_local_gpu_runner_rejects_traversal_bad_run_id_and_missing_outcomes(tmp_path):
    state_dir = tmp_path / "state"
    install = _make_valid_install(tmp_path / "install")
    common = _make_stub_harness_common(tmp_path / "common")
    inst_id = run(
        _runner_cmd("r1", state_dir, "prepare", HEAD, "default", install=install)
    ).stdout.strip()
    lane = tmp_path / "lanes" / "L1"
    lane.mkdir(parents=True)
    (lane / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    # Path traversal in install-id must be rejected before sourcing.
    evil = tmp_path / "evil.env"
    evil.write_text("echo PWNED >&2\n", encoding="utf-8")
    r_trav = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            "../../../evil",
            str(tmp_path / "out-trav"),
            str(lane),
            harness_common=common,
        )
    )
    assert r_trav.returncode == 2
    assert "invalid install-id" in r_trav.stderr
    assert "PWNED" not in r_trav.stderr

    # Empty out-dir and root out-dir must be rejected.
    r_empty = run(
        _runner_cmd(
            "r1", state_dir, "submit", inst_id, "", str(lane), harness_common=common
        )
    )
    assert r_empty.returncode == 2
    assert "must not be empty" in r_empty.stderr

    r_root = run(
        _runner_cmd(
            "r1", state_dir, "submit", inst_id, "/", str(lane), harness_common=common
        )
    )
    assert r_root.returncode != 0
    assert "must not overlap lane-dir" in r_root.stderr

    # XT_RUN_ID containing '/' must fail immediately instead of spinning forever.
    r_bad_run = run(
        _runner_cmd(
            "r1",
            state_dir,
            "submit",
            inst_id,
            str(tmp_path / "out-bad-run"),
            str(lane),
            harness_common=common,
        ),
        env={"XT_RUN_ID": "bad/run"},
    )
    assert r_bad_run.returncode == 2
    assert "invalid XT_RUN_ID" in r_bad_run.stderr

    # Path traversal in status/fetch job-id must be rejected.
    for cmd in ("status", "fetch"):
        r_bad_job = run(_runner_cmd("r1", state_dir, cmd, "../escape"))
        assert r_bad_job.returncode == 2
        assert "invalid job-id" in r_bad_job.stderr

    # Terminal job missing staged-out/outcomes.tsv must cause fetch to exit non-zero
    # without creating out-dir.
    fake_job = state_dir / "r1" / "jobs" / "run.r1.missing"
    fake_job.mkdir(parents=True)
    (fake_job / "state").write_text("failed\n", encoding="utf-8")
    missing_out = tmp_path / "missing-out"
    (fake_job / "out_dir").write_text(f"{missing_out}\n", encoding="utf-8")
    r_missing = run(_runner_cmd("r1", state_dir, "fetch", "run.r1.missing"))
    assert r_missing.returncode != 0
    assert "no staged outcomes.tsv" in r_missing.stderr
    assert not missing_out.exists()
