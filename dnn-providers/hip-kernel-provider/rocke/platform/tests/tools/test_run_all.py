# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The standard runner must supply native fixture coverage to both pytest passes.

Each test drives ``main()`` against a fake ``subprocess.run`` and isolates the
native pytest/ctest plumbing by opting out of every other step, so a new
default-on step needs its ``--no-...`` flag added to the argv lists below.
"""

import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import shutil
import sys

import pytest
from rocke.tests import ctest_listing
from rocke.tests.ctest_listing import list_ctest_entries

from rocke.tests.engines import IR_LOWER_CLI_ENV
from rocke.tests.lanes import BUILD_VARIANT, SOURCE_TREE, skip_until
from rocke.tests.platform_build import cmake_cache_entries


@pytest.fixture
def runner(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "run_all.py"
    spec = importlib.util.spec_from_file_location("rocke_run_all", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Every native parity var: run_all.py exports them into its own pytest pass,
    # and a leaked value would let these tests pass without exercising CTest.
    for var, _, _ in module.NATIVE_PARITY_TESTS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(IR_LOWER_CLI_ENV, raising=False)
    monkeypatch.delenv("ROCKE_BACKEND", raising=False)
    monkeypatch.delenv("ROCKE_TEST_ENGINE_ARCHIVE", raising=False)
    monkeypatch.delenv("ROCKE_ONLINE_LIB", raising=False)
    monkeypatch.delenv("ROCKE_REPLAY_CLI", raising=False)
    monkeypatch.delenv("ROCKE_PROVENANCE_MANIFEST", raising=False)
    return module


@pytest.mark.parametrize(
    "filename", ["rocke_storage", "provider_rocke_storage_test.exe"]
)
@pytest.mark.parametrize("override", [False, True])
def test_runner_passes_registered_fixture_to_both_backends(
    runner, monkeypatch, tmp_path, filename, override
):
    (tmp_path / "CMakeCache.txt").touch()
    (tmp_path / "CTestTestfile.cmake").touch()
    executable = tmp_path / "Debug" / filename
    executable.parent.mkdir()
    executable.touch()
    ir_types = tmp_path / "Debug" / "rocke_ir_types"
    ir_types.touch()
    float_format = tmp_path / "Debug" / "rocke_float_format"
    float_format.touch()
    nontemporal = tmp_path / "Debug" / "rocke_nontemporal_hip"
    nontemporal.touch()
    unsigned_int_ops = tmp_path / "Debug" / "rocke_unsigned_int_ops"
    unsigned_int_ops.touch()
    intexpr = tmp_path / "Debug" / "rocke_intexpr"
    intexpr.touch()
    param_facts = tmp_path / "Debug" / "rocke_param_facts"
    param_facts.touch()
    gpu_checked_value = tmp_path / "Debug" / "rocke_gpu_checked_value"
    gpu_checked_value.touch()
    target_identity = tmp_path / "Debug" / "rocke_arch_target_identity"
    target_identity.touch()
    shared = tmp_path / "librocke.so"
    replay = tmp_path / "tests" / "rocke_portable_ir_replay_cli"
    replay.parent.mkdir(exist_ok=True)
    shared.touch()
    replay.touch()
    buffer_rsrc = tmp_path / "Debug" / "rocke_buffer_rsrc_hip"
    buffer_rsrc.touch()
    selected = tmp_path / "override" if override else executable
    if override:
        selected.touch()
        monkeypatch.setenv("ROCKE_STORAGE_TEST", str(selected))
    archive = tmp_path / "Debug" / "librocke_core.a"
    archive.touch()
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        listing = {
            "tests": [
                {"name": "rocke_storage", "command": [str(executable)]},
                {"name": "rocke_ir_types", "command": [str(ir_types)]},
                {"name": "rocke_float_format", "command": [str(float_format)]},
                {"name": "rocke_nontemporal_hip", "command": [str(nontemporal)]},
                {
                    "name": "rocke_unsigned_int_ops",
                    "command": [str(unsigned_int_ops)],
                },
                {"name": "rocke_intexpr", "command": [str(intexpr)]},
                {"name": "rocke_param_facts", "command": [str(param_facts)]},
                {
                    "name": "rocke_gpu_checked_value",
                    "command": [str(gpu_checked_value)],
                },
                {
                    "name": "rocke_arch_target_identity",
                    "command": [str(target_identity)],
                },
                {"name": "rocke_buffer_rsrc_hip", "command": [str(buffer_rsrc)]},
            ]
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(listing))

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "available_cpus", lambda: 3)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--build-root",
            str(tmp_path),
            "--config",
            "Debug",
        ],
    )
    assert runner.main() == 0
    children = [
        (cmd, kw["env"]) for cmd, kw in calls if cmd[0] == runner.sys.executable
    ]
    assert len(children) == 3  # default pytest, extension import probe, both pytest
    assert all(env["ROCKE_STORAGE_TEST"] == str(selected) for _, env in children)
    assert all(env["ROCKE_IR_TYPES_TEST"] == str(ir_types) for _, env in children)
    assert all(
        env["ROCKE_FLOAT_FORMAT_TEST"] == str(float_format) for _, env in children
    )
    assert all(
        env["ROCKE_NONTEMPORAL_HIP_TEST"] == str(nontemporal) for _, env in children
    )
    assert all(env["ROCKE_TEST_ENGINE_ARCHIVE"] == str(archive) for _, env in children)
    assert all(
        env["ROCKE_UNSIGNED_INT_OPS_CLI"] == str(unsigned_int_ops)
        for _, env in children
    )
    assert all(env["ROCKE_INTEXPR_CLI"] == str(intexpr) for _, env in children)
    assert all(env["ROCKE_PARAM_FACTS_CLI"] == str(param_facts) for _, env in children)
    assert all(
        env["ROCKE_GPU_CHECKED_VALUE_CLI"] == str(gpu_checked_value)
        for _, env in children
    )
    assert all(
        env["ROCKE_ARCH_TARGET_TEST_EXE"] == str(target_identity) for _, env in children
    )
    assert all(env["ROCKE_ONLINE_LIB"] == str(shared) for _, env in children)
    assert all(env["ROCKE_REPLAY_CLI"] == str(replay) for _, env in children)
    assert all(
        env["ROCKE_BUFFER_RSRC_HIP_TEST"] == str(buffer_rsrc) for _, env in children
    )
    assert "ROCKE_BACKEND" not in children[0][1]
    assert children[-1][1]["ROCKE_BACKEND"] == "both"
    assert calls[0][0] == [
        "cmake",
        "--build",
        str(tmp_path),
        "--config",
        "Debug",
        "--parallel",
        "3",
    ]
    ctest_listings = [cmd for cmd, _ in calls if "--show-only=json-v1" in cmd]
    # Native discovery uses one complete listing; ctest_ready obtains the other.
    assert len(ctest_listings) == 2
    assert all("-R" not in cmd for cmd in ctest_listings)


@pytest.mark.parametrize("built", ["none", "partial", "all"])
@pytest.mark.parametrize("ctest_rc", [0, 8])
def test_ctest_readiness_and_failure_propagation(
    runner, monkeypatch, tmp_path, capsys, built, ctest_rc
):
    (tmp_path / "CTestTestfile.cmake").touch()
    executable = tmp_path / "Debug" / "renamed.exe"
    executable.parent.mkdir()
    if built != "none":
        executable.touch()
    commands = [[str(executable)], [] if built != "all" else [str(executable)]]
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        listing = {
            "tests": [
                {"name": str(i), "command": cmd} for i, cmd in enumerate(commands)
            ]
        }
        return subprocess.CompletedProcess(
            command,
            0 if "--show-only=json-v1" in command else ctest_rc,
            stdout=json.dumps(listing),
        )

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--no-pytest",
            "--build-root",
            str(tmp_path),
            "--config",
            "Debug",
        ],
    )
    assert runner.main() == (0 if built == "none" else ctest_rc)
    executions = [cmd for cmd in calls if cmd[:3] == ["ctest", "-C", "Debug"]]
    assert len(executions) == (0 if built == "none" else 1)
    if built == "none":
        assert "ctest: SKIPPED" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("gate_rc", "only_ir", "expect_complete"),
    [(0, "", True), (0, "gemm/gfx950/base", False), (1, "", False)],
)
def test_only_a_successful_unfiltered_arch_domain_gate_suppresses_pytest_delegation(
    runner, monkeypatch, tmp_path, gate_rc, only_ir, expect_complete
):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        rc = gate_rc if Path(command[1]).name == "check_arch_domain.py" else 0
        return subprocess.CompletedProcess(command, rc)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "configure_pytest_build", lambda *_args: None)
    monkeypatch.setattr(
        runner,
        "native_pytest_env",
        lambda *_args: {},
    )
    monkeypatch.setattr(runner, "ctest_ready", lambda *_args: False)
    argv = [
        "run_all.py",
        "--no-guard",
        "--no-gate",
        "--no-ir-validity",
        "--no-both",
        "--no-backend-width",
        "--build-root",
        str(tmp_path),
    ]
    if only_ir:
        argv += ["--only-ir", only_ir]
    monkeypatch.setattr(runner.sys, "argv", argv)

    assert runner.main() == gate_rc
    pytest_env = next(
        kwargs["env"]
        for command, kwargs in calls
        if command[:3] == [runner.sys.executable, "-m", "pytest"]
    )
    if expect_complete:
        assert pytest_env[runner._ARCH_DOMAIN_COMPLETE_ENV] == "1"
    else:
        assert runner._ARCH_DOMAIN_COMPLETE_ENV not in pytest_env


def test_native_pytest_env_discards_ambient_arch_domain_completion(
    runner, monkeypatch, tmp_path
):
    monkeypatch.setenv(runner._ARCH_DOMAIN_COMPLETE_ENV, "1")
    assert runner._ARCH_DOMAIN_COMPLETE_ENV not in runner.native_pytest_env(
        tmp_path, "Release"
    )


def test_pytest_targets_accept_paths_and_node_ids_but_reject_escapes(runner, tmp_path):
    module = runner.TESTS / "tools" / "test_run_all.py"
    selected = runner.pytest_targets(
        [
            "tools/test_run_all.py",
            "tests/tools/test_run_all.py::test_ctest_discovery_failure_is_an_error",
            str(module),
        ]
    )
    assert selected == [
        str(module),
        f"{module}::test_ctest_discovery_failure_is_an_error",
    ]
    assert runner.pytest_targets([]) == [str(runner.TESTS)]

    with pytest.raises(ValueError, match="escapes"):
        runner.pytest_targets(["../run_all.py"])
    with pytest.raises(ValueError, match="does not exist"):
        runner.pytest_targets(["tools/not_a_test.py"])


def test_focused_pytest_selection_changes_both_passes_and_labels_the_result(
    runner, monkeypatch, tmp_path, capsys
):
    selected = "tools/test_run_all.py::test_ctest_discovery_failure_is_an_error"
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        # Make the extension probe succeed so both pytest passes execute.
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "configure_pytest_build", lambda *_args: None)
    monkeypatch.setattr(runner, "native_pytest_env", lambda *_args: {})
    monkeypatch.setattr(runner, "ctest_ready", lambda *_args: False)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--pytest-target",
            selected,
            "--build-root",
            str(tmp_path),
        ],
    )

    assert runner.main() == 0
    expected = (
        str(runner.TESTS / selected.split("::", 1)[0])
        + "::"
        + selected.split("::", 1)[1]
    )
    pytest_calls = [command for command in calls if command[1:3] == ["-m", "pytest"]]
    assert len(pytest_calls) == 2
    assert all(expected in command for command in pytest_calls)
    assert "RESULT: FOCUSED GREEN" in capsys.readouterr().out


@pytest.mark.parametrize("gate_rc", [0, 1])
def test_backend_width_gate_runs_its_named_check_with_the_entrys_pytest_timeout(
    runner, monkeypatch, tmp_path, gate_rc
):
    """The check is outside pytest discovery, so the runner names its file as a stage of its own
    and keeps its installed CTest entry's per-test bound; a failing check fails the run.
    """
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, gate_rc)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "ctest_ready", lambda *_args: False)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-pytest",
            "--build-root",
            str(tmp_path),
        ],
    )

    assert runner.main() == gate_rc
    [command] = calls
    check = Path(command[-3])
    assert check.name == "check_backend_access_width.py" and check.is_file()
    assert command[-7:] == [
        "-m",
        "pytest",
        "-c",
        str(runner.TESTS / "pytest.ini"),
        str(check),
        "-rs",
        f"--timeout={runner.BACKEND_WIDTH_TEST_TIMEOUT_S}",
    ]


@pytest.mark.parametrize("keep_going", [False, True])
def test_backend_width_gate_waits_for_the_fast_stages_unless_asked_to_keep_going(
    runner, monkeypatch, tmp_path, capsys, keep_going
):
    """The gate compiles kernels, so a failed earlier stage stops the run before it
    (TESTING.md, section 5.0.1); --keep-going runs it anyway, and the run stays red."""
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        failed_gate = Path(command[1]).name == "check_byte_identity.py"
        return subprocess.CompletedProcess(command, 1 if failed_gate else 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner, "ctest_ready", lambda *_args: False)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-pytest",
            "--build-root",
            str(tmp_path),
            *(["--keep-going"] if keep_going else []),
        ],
    )

    assert runner.main() == 1
    width_checks = [
        command
        for command in calls
        if any(Path(part).name == "check_backend_access_width.py" for part in command)
    ]
    assert len(width_checks) == (1 if keep_going else 0)
    not_run = "backend access-width gate: NOT RUN" in capsys.readouterr().out
    assert not_run == (not keep_going)


@pytest.mark.parametrize(
    "selector",
    [
        ["--only", "gemm"],
        ["--only-ir", "gemm/gfx950/base"],
    ],
)
def test_corpus_selectors_label_the_overall_result_focused(
    runner, monkeypatch, tmp_path, capsys, selector
):
    monkeypatch.setattr(runner, "ctest_ready", lambda *_args: False)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--no-pytest",
            "--build-root",
            str(tmp_path),
            *selector,
        ],
    )

    assert runner.main() == 0
    assert "RESULT: FOCUSED GREEN" in capsys.readouterr().out


def test_ctest_command_index_rejects_duplicate_names(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(
        ctest_listing,
        "list_ctest_entries",
        lambda *_args, **_kwargs: [
            {"name": "rocke_storage", "command": ["first"]},
            {"name": "rocke_storage", "command": ["second"]},
        ],
    )

    with pytest.raises(ValueError, match="rocke_storage more than once"):
        runner._ctest_command_index(tmp_path, "Release", {"rocke_storage"})


def test_ctest_command_index_ignores_unrequested_duplicate_names(
    runner, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        ctest_listing,
        "list_ctest_entries",
        lambda *_args, **_kwargs: [
            {"name": "other", "command": ["first"]},
            {"name": "rocke_storage", "command": ["storage"]},
            {"name": "other", "command": ["second"]},
        ],
    )

    assert runner._ctest_command_index(tmp_path, "Release", {"rocke_storage"}) == {
        "rocke_storage": ["storage"]
    }


@pytest.mark.parametrize("commands", [{}, {"rocke_storage": []}])
def test_native_executable_rejects_missing_or_commandless_registration(
    runner, commands
):
    with pytest.raises(ValueError, match="did not resolve the built rocke_storage"):
        runner._native_executable({}, commands, "ROCKE_STORAGE_TEST", "rocke_storage")


def test_source_script_alone_does_not_claim_the_native_suite_is_ready(
    runner, monkeypatch, tmp_path, capsys
):
    (tmp_path / "CTestTestfile.cmake").touch()

    def run(command, **kwargs):
        listing = {
            "tests": [
                {
                    "name": "rocke_arch_domain_reproducibility",
                    "command": [runner.sys.executable, "generator.py", "--check"],
                }
            ]
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(listing))

    monkeypatch.setattr(runner.subprocess, "run", run)
    assert not runner.ctest_ready(tmp_path, "Release")
    assert "no built registered tests" in capsys.readouterr().out


def test_ctest_discovery_failure_is_an_error(runner, monkeypatch, tmp_path):
    (tmp_path / "CTestTestfile.cmake").touch()

    def run(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--no-pytest",
            "--build-root",
            str(tmp_path),
        ],
    )
    assert runner.main() == 1


def test_explicit_fixture_override_is_resolved_before_pytest_changes_directory(
    runner, monkeypatch, tmp_path
):
    executable = tmp_path / "fixture"
    executable.touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROCKE_STORAGE_TEST", "fixture")
    env = runner.native_pytest_env(tmp_path, "Release")
    assert env["ROCKE_STORAGE_TEST"] == str(executable)


def test_installed_runner_imports_the_package_beside_its_tests(runner, tmp_path):
    """An installed provider tree holds the rocke package beside tests/, not
    under python/; the runner finds it there in an isolated interpreter."""
    installed = tmp_path / "installed"
    installed_tests = installed / "tests"
    installed_tests.mkdir(parents=True)
    shutil.copy2(runner.TESTS / "run_all.py", installed_tests / "run_all.py")
    package = Path(inspect.getfile(runner.available_cpus)).parents[1]
    shutil.copytree(
        package, installed / "rocke", ignore=shutil.ignore_patterns("__pycache__")
    )

    proc = subprocess.run(
        [sys.executable, "-I", str(installed_tests / "run_all.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "rocKE test/validation runner" in proc.stdout


def test_pytest_build_configuration_owns_shared_engine(runner, monkeypatch, tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run)
    runner.configure_pytest_build(tmp_path, "Debug")

    assert calls == [
        [
            "cmake",
            "-S",
            str(runner.ROCKE),
            "-B",
            str(tmp_path),
            "-DCMAKE_BUILD_TYPE=Debug",
            f"-DPython3_EXECUTABLE={runner.sys.executable}",
            "-DROCKE_BUILD_SHARED_ENGINE=ON",
            "-DBUILD_TESTING=ON",
        ]
    ]


def test_arch_domain_ctest_registration_contract(runner, tmp_path):
    if not (runner.ROCKE / "CMakeLists.txt").is_file():
        skip_until(
            SOURCE_TREE,
            reason="source CMake project is absent from the installed test artifact",
        )
    if not all(shutil.which(tool) for tool in ("cmake", "ctest")):
        pytest.skip("CMake and CTest required for registration regression")

    build = tmp_path / "build"
    runner.configure_pytest_build(build, "Release")
    tests = list_ctest_entries(
        build, config="Release", name_pattern="^rocke_arch_domain_reproducibility$"
    )
    assert len(tests) == 1
    test = tests[0]
    assert test["name"] == "rocke_arch_domain_reproducibility"
    assert test["command"][:2] == [runner.sys.executable, "-u"]
    assert (
        Path(test["command"][2]).resolve()
        == (runner.ROCKE / "tools" / "gen_arch_domain.py").resolve()
    )
    assert test["command"][3:] == [
        "--check",
        "--unvalidated-exit-code",
        "77",
        "--rocke-shard-from-gtest-env",
    ]
    properties = {item["name"]: item["value"] for item in test["properties"]}
    assert properties["SKIP_RETURN_CODE"] == 77
    assert properties["RUN_SERIAL"] is True
    # test_engine_linkage.py and test_quick_tier.py judge the limit itself;
    # here the two registrations must agree on it.
    timeout = properties["TIMEOUT"]
    assert timeout > 0
    assert "integration" in properties["LABELS"]
    assert "standard" in properties["LABELS"]

    # Provider CI runs the generated installed manifest, not this build-tree
    # registration. Pin both halves of the contract so a local run cannot be
    # green while packaging silently drops the gate.
    installed_manifest = (build / "CTestTestfile.cmake.install").read_text()
    assert "add_test(rocke_arch_domain_reproducibility" in installed_manifest
    assert "tests/arch_domain/gen_arch_domain.py" in installed_manifest
    assert (
        "--check --unvalidated-exit-code 77 --rocke-shard-from-gtest-env"
        in installed_manifest
    )
    assert "SKIP_RETURN_CODE 77" in installed_manifest
    assert "RUN_SERIAL TRUE" in installed_manifest
    assert f"TIMEOUT {timeout:g}" in installed_manifest
    assert (
        'LABELS "ckc;python;host;integration;toolchain;generated-artifact;standard"'
        in installed_manifest
    )


def test_missing_build_reports_native_coverage_skip(runner, tmp_path, capsys):
    assert "ROCKE_STORAGE_TEST" not in runner.native_pytest_env(tmp_path, "Release")
    assert "native storage parity: SKIPPED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "record", ["rocke_ir_lower_cli.path", "Release/rocke_ir_lower_cli.path"]
)
@pytest.mark.parametrize(
    "relative",
    ["tests/rocke_ir_lower_cli", "bin/hip_kernel_provider_rocke_ir_lower_cli_test.exe"],
    ids=["standalone", "provider"],
)
def test_recorded_hip_lowering_program_is_passed_to_pytest(
    runner, tmp_path, record, relative
):
    """The configure records the program's path (one record per configuration in a
    multi-config build), so a provider build's renamed program in bin/ is found."""
    program = tmp_path / relative
    program.parent.mkdir(parents=True)
    program.touch()
    (tmp_path / record).parent.mkdir(exist_ok=True)
    (tmp_path / record).write_text(f"{program}\n")
    env = runner.native_pytest_env(tmp_path, "Release")
    assert env[IR_LOWER_CLI_ENV] == str(program.resolve())


def test_a_built_hip_lowering_program_without_a_record_is_not_guessed(
    runner, tmp_path, capsys
):
    program = tmp_path / "tests" / "rocke_ir_lower_cli"
    program.parent.mkdir()
    program.touch()
    assert IR_LOWER_CLI_ENV not in runner.native_pytest_env(tmp_path, "Release")
    assert "native HIP lowering program: SKIPPED" in capsys.readouterr().out


def test_missing_hip_lowering_program_reports_the_skip(runner, tmp_path, capsys):
    assert IR_LOWER_CLI_ENV not in runner.native_pytest_env(tmp_path, "Release")
    assert "native HIP lowering program: SKIPPED" in capsys.readouterr().out


@pytest.mark.parametrize("subdir", ["", "Release"])
def test_existing_engine_archive_is_reused_by_pytest(runner, tmp_path, subdir):
    archive = tmp_path / subdir / "librocke_core.a"
    archive.parent.mkdir(exist_ok=True)
    archive.touch()
    env = runner.native_pytest_env(tmp_path, "Release")
    assert env["ROCKE_TEST_ENGINE_ARCHIVE"] == str(archive.resolve())


def test_configured_archive_wins_over_another_root_archive(runner, tmp_path):
    (tmp_path / "librocke_core.a").touch()
    archive = tmp_path / "Debug" / "librocke_core.a"
    archive.parent.mkdir()
    archive.touch()
    assert runner.native_pytest_env(tmp_path, "Debug")[
        "ROCKE_TEST_ENGINE_ARCHIVE"
    ] == str(archive)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_invalid_engine_archive_override_is_an_error(
    runner, monkeypatch, tmp_path, kind
):
    archive = tmp_path / "invalid.a"
    if kind == "directory":
        archive.mkdir()
    monkeypatch.setenv("ROCKE_TEST_ENGINE_ARCHIVE", str(archive))
    with pytest.raises(ValueError, match="native detector archive does not exist"):
        runner.native_pytest_env(tmp_path, "Release")


def test_configured_portable_ir_artifacts_replace_external_cache(
    runner, monkeypatch, tmp_path
):
    shared = tmp_path / "librocke.so"
    replay = tmp_path / "tests" / "rocke_portable_ir_replay_cli"
    replay.parent.mkdir()
    shared.touch()
    replay.touch()
    monkeypatch.setenv("ROCKE_ONLINE_LIB", str(tmp_path / "stale.so"))
    monkeypatch.setenv("ROCKE_REPLAY_CLI", str(tmp_path / "stale-cli"))

    env = runner.native_pytest_env(tmp_path, "Release")

    assert env["ROCKE_ONLINE_LIB"] == str(shared.resolve())
    assert env["ROCKE_REPLAY_CLI"] == str(replay.resolve())


def test_missing_owned_portable_artifacts_clear_external_values(
    runner, monkeypatch, tmp_path
):
    monkeypatch.setenv("ROCKE_ONLINE_LIB", str(tmp_path / "stale.so"))
    monkeypatch.setenv("ROCKE_REPLAY_CLI", str(tmp_path / "stale-cli"))
    monkeypatch.setenv("ROCKE_PROVENANCE_MANIFEST", str(tmp_path / "stale-manifest"))

    env = runner.native_pytest_env(tmp_path, "Release")

    assert "ROCKE_ONLINE_LIB" not in env
    assert "ROCKE_REPLAY_CLI" not in env
    assert "ROCKE_PROVENANCE_MANIFEST" not in env


def test_explicit_engine_archive_override_wins(runner, monkeypatch, tmp_path):
    built = tmp_path / "librocke_core.a"
    built.touch()
    override = tmp_path / "override.a"
    override.touch()
    monkeypatch.setenv("ROCKE_TEST_ENGINE_ARCHIVE", str(override))
    env = runner.native_pytest_env(tmp_path, "Release")
    assert env["ROCKE_TEST_ENGINE_ARCHIVE"] == str(override.resolve())


def test_invalid_override_is_an_error(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("ROCKE_STORAGE_TEST", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="does not exist"):
        runner.native_pytest_env(tmp_path, "Release")


@pytest.mark.parametrize(
    "failure", ["build", "build_override", "registration", "executable"]
)
def test_native_setup_failure_prevents_silently_skipped_pytest(
    runner, monkeypatch, tmp_path, failure
):
    (tmp_path / "CMakeCache.txt").touch()
    if failure == "build_override":
        executable = tmp_path / "override"
        executable.touch()
        monkeypatch.setenv("ROCKE_STORAGE_TEST", str(executable))
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "cmake" and failure.startswith("build"):
            raise subprocess.CalledProcessError(1, command)
        command_path = [str(tmp_path / "missing")] if failure == "executable" else []
        listing = {"tests": [{"name": "rocke_storage", "command": command_path}]}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(listing))

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [
            "run_all.py",
            "--no-guard",
            "--no-gate",
            "--no-ir-validity",
            "--no-arch-domain",
            "--no-backend-width",
            "--build-root",
            str(tmp_path),
        ],
    )
    assert runner.main() == 1
    assert all(command[0] != runner.sys.executable for command in calls)


@pytest.mark.parametrize("override", [False, True])
def test_fresh_build_prepares_entire_ctest_suite(
    runner, monkeypatch, tmp_path, override
):
    if not all(shutil.which(tool) for tool in ("cmake", "ctest", "ninja")):
        skip_until(
            BUILD_VARIANT,
            reason="CMake, CTest, and Ninja required for fresh-build regression",
        )
    source = tmp_path / "source"
    source.mkdir()
    # One parity name proves real CTest discovery, using the existing CMake
    # executable so the fixture does not create a new program. Its target stamp
    # proves the parity target built; an unrelated ALL stamp proves setup also
    # completes the rest of the configured suite after an earlier partial build.
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(runner_fixture LANGUAGES NONE)\n"
        "enable_testing()\n"
        'add_custom_target(rocke_core COMMAND "${CMAKE_COMMAND}" -E touch core.ready)\n'
        'set(storage "${CMAKE_CURRENT_BINARY_DIR}/rocke_storage.ready")\n'
        'add_custom_command(OUTPUT "${storage}"\n'
        '  COMMAND "${CMAKE_COMMAND}" -E touch "${storage}" VERBATIM)\n'
        'add_custom_target(rocke_storage ALL DEPENDS "${storage}")\n'
        'add_test(NAME rocke_storage COMMAND "${CMAKE_COMMAND}" -E true)\n'
        'set(sentinel "${CMAKE_CURRENT_BINARY_DIR}/whole_suite.ready")\n'
        'add_custom_command(OUTPUT "${sentinel}"\n'
        '  COMMAND "${CMAKE_COMMAND}" -E touch "${sentinel}" VERBATIM)\n'
        'add_custom_target(whole_suite_sentinel ALL DEPENDS "${sentinel}")\n'
    )
    build = tmp_path / "build"
    subprocess.run(
        ["cmake", "-G", "Ninja", "-S", str(source), "-B", str(build)], check=True
    )
    # Reproduce the byte-identity gate's partial build before pytest setup.
    subprocess.run(
        ["cmake", "--build", str(build), "--target", "rocke_core"], check=True
    )
    monkeypatch.setattr(
        runner,
        "NATIVE_PARITY_TESTS",
        (("ROCKE_STORAGE_TEST", "rocke_storage", "native storage parity"),),
    )
    executable = tmp_path / "override"
    if override:
        # An external fixture must not suppress the configured suite's build.
        executable.touch()
        monkeypatch.setenv("ROCKE_STORAGE_TEST", str(executable))
    env = runner.native_pytest_env(build, "Release")
    # The parity entry runs the CMake program that configured the tree, which
    # need not be the `cmake` on PATH (a launcher script, for one).
    configured_cmake = Path(cmake_cache_entries(build)["CMAKE_COMMAND"])
    expected = executable if override else configured_cmake
    assert env["ROCKE_STORAGE_TEST"] == str(expected.resolve())
    assert (build / "rocke_storage.ready").is_file()
    assert (build / "whole_suite.ready").is_file()


def test_multi_config_build_supplies_its_archive(runner, monkeypatch, tmp_path):
    if runner.sys.platform != "linux" or not all(
        shutil.which(tool) for tool in ("cmake", "ninja", "c++")
    ):
        skip_until(
            BUILD_VARIANT, reason="Linux, CMake, Ninja, and C++ compiler required"
        )
    source = tmp_path / "source"
    source.mkdir()
    (source / "core.cpp").write_text("int fixture() { return 0; }\n")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(archive_fixture LANGUAGES CXX)\n"
        "add_library(rocke_core STATIC core.cpp)\n"
    )
    build = tmp_path / "build"
    subprocess.run(
        ["cmake", "-G", "Ninja Multi-Config", "-S", str(source), "-B", str(build)],
        check=True,
    )
    # Native executable discovery is independent of the archive being tested.
    monkeypatch.setattr(runner, "NATIVE_PARITY_TESTS", ())
    env = runner.native_pytest_env(build, "Release")
    archive = build / "Release" / "librocke_core.a"
    assert archive.is_file()
    assert env["ROCKE_TEST_ENGINE_ARCHIVE"] == str(archive.resolve())
