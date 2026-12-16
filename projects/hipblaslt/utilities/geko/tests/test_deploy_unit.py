# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for geko.deploy and its registration worker.

No GPU or hipBLASLt build is used: TensileCreateLibrary's output is written
by hand, and the worker is either replaced by a script or driven through a
stand-in for libhipblaslt.so.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from geko import _deploy_worker as worker
from geko import deploy, pipeline
from geko.library import operations

ARCH = "gfx950"

# hipBLASLt's local kernel store is POSIX-only: prepare_deploy_dir() relies on
# os.geteuid() and 0o755 mode bits, and preflight()/deploy() refuse to run off
# Linux. The tests that exercise those paths cannot pass on Windows.
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="local kernel deployment is Linux only"
)


@pytest.fixture(autouse=True)
def tensile_bound(monkeypatch) -> list:
    """Keep _build_single() from changing this process's PYTHONPATH and sys.path.

    Returns the hipBLASLt paths it asked to bind TensileCreateLibrary to.
    """
    bound: list = []
    monkeypatch.setattr(deploy, "ensure_tensile_importable", bound.append)
    return bound


def _write_logic(
    path: Path,
    sizes: list,
    solution_indices: tuple = (0,),
    library_type: str = "Equality",
    arch: str = ARCH,
    grouped: bool = False,
) -> Path:
    data = {
        "ArchitectureName": arch,
        "ProblemType": {"TransposeA": 1, "TransposeB": 0, "DataType": 7, "GroupedGemm": grouped},
        "DefaultSolution": {},
        "Solutions": [{"SolutionIndex": index} for index in solution_indices],
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": sizes,
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": library_type,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def _write_build_output(
    build_dir: Path, name: str, match_table: dict, compressed: bool = True
) -> None:
    """Write the .dat[.zlib], .co, and MatchTable for a single-YAML build."""
    arch_dir = build_dir / "library" / ARCH
    arch_dir.mkdir(parents=True, exist_ok=True)
    dat = arch_dir / f"{name}.dat"
    if compressed:
        Path(str(dat) + ".zlib").write_bytes(b"shard data")
    else:
        dat.write_bytes(b"shard data")
    (arch_dir / f"{name}.co").write_bytes(b"code object")
    (build_dir / "MatchTable.yaml").write_text(yaml.safe_dump(match_table))


def _make_hipblaslt(tmp_path: Path, local_kernels: bool = True) -> Path:
    hip = tmp_path / "hipblaslt"
    lib = hip / "build/release/library/libhipblaslt.so"
    lib.parent.mkdir(parents=True)
    symbol = b"hipblasLtLocalKernelRegister" if local_kernels else b"hipblasLtMatmul"
    lib.write_bytes(b"\x7fELF" + b"\0" * 64 + symbol + b"\0" * 64)
    return hip


# ---------------------------------------------------------------------------
# Platform check
# ---------------------------------------------------------------------------


def test_deploy_rejects_windows(tmp_path: Path, monkeypatch) -> None:
    """preflight() and deploy() must fail on Windows."""
    monkeypatch.setattr(deploy.sys, "platform", "win32")
    with pytest.raises(deploy.DeployError, match="Linux only"):
        deploy.preflight(tmp_path, tmp_path / "deploy")
    with pytest.raises(deploy.DeployError, match="Linux only"):
        deploy.deploy(tmp_path, tmp_path, tmp_path / "deploy")


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------


def test_check_local_kernel_support_requires_built_library(tmp_path: Path) -> None:
    with pytest.raises(deploy.DeployError, match="Build hipBLASLt"):
        deploy.check_local_kernel_support(tmp_path)


def test_check_local_kernel_support_rejects_build_without_feature(tmp_path: Path) -> None:
    hip = _make_hipblaslt(tmp_path, local_kernels=False)
    with pytest.raises(deploy.DeployError, match="HIPBLASLT_ENABLE_LOCAL_KERNELS=ON"):
        deploy.check_local_kernel_support(hip)


def test_check_local_kernel_support_returns_library(tmp_path: Path) -> None:
    hip = _make_hipblaslt(tmp_path)
    assert deploy.check_local_kernel_support(hip) == hip / "build/release/library/libhipblaslt.so"


@posix_only
@pytest.mark.parametrize("umask", [0o002, 0o000, 0o077])
def test_prepare_deploy_dir_creates_private_directory(tmp_path: Path, umask: int) -> None:
    """hipBLASLt refuses a group-writable directory, which umask 0002 would create."""
    previous = os.umask(umask)
    try:
        path = deploy.prepare_deploy_dir(tmp_path / "nested" / "deploy")
    finally:
        os.umask(previous)
    assert path.is_absolute()
    assert stat.S_IMODE(path.stat().st_mode) == 0o755


@posix_only
def test_prepare_deploy_dir_returns_absolute_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert deploy.prepare_deploy_dir("deploy") == tmp_path / "deploy"


@posix_only
@pytest.mark.parametrize("subdir", ["", "objects"])
def test_prepare_deploy_dir_rejects_group_writable(tmp_path: Path, subdir: str) -> None:
    root = tmp_path / "deploy"
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    bad = root / subdir
    bad.mkdir(exist_ok=True)
    bad.chmod(0o775)
    with pytest.raises(deploy.DeployError, match="chmod go-w"):
        deploy.prepare_deploy_dir(root)
    # An existing directory is reported, not changed.
    assert stat.S_IMODE(bad.stat().st_mode) == 0o775


@posix_only
def test_prepare_deploy_dir_rejects_other_owner(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "deploy"
    root.mkdir(mode=0o755)
    monkeypatch.setattr(deploy.os, "geteuid", lambda: root.stat().st_uid + 1)
    with pytest.raises(deploy.DeployError, match="owned by another user"):
        deploy.prepare_deploy_dir(root)


@posix_only
def test_prepare_deploy_dir_rejects_file(tmp_path: Path) -> None:
    path = tmp_path / "deploy"
    path.write_text("")
    with pytest.raises(deploy.DeployError, match="not a directory"):
        deploy.prepare_deploy_dir(path)


@posix_only
def test_preflight_creates_nothing(tmp_path: Path) -> None:
    """It runs before a tuning run that may end with nothing to deploy."""
    hip = _make_hipblaslt(tmp_path)
    deploy.preflight(hip, tmp_path / "run" / "deploy")
    assert not (tmp_path / "run").exists()


@posix_only
def test_preflight_rejects_unsupported_build_and_unusable_directory(tmp_path: Path) -> None:
    unsupported = _make_hipblaslt(tmp_path / "off", local_kernels=False)
    with pytest.raises(deploy.DeployError, match="HIPBLASLT_ENABLE_LOCAL_KERNELS"):
        deploy.preflight(unsupported, tmp_path / "deploy")

    hip = _make_hipblaslt(tmp_path / "on")
    root = tmp_path / "deploy"
    root.mkdir()
    root.chmod(0o775)
    with pytest.raises(deploy.DeployError, match="group- or world-writable"):
        deploy.preflight(hip, root)


# ---------------------------------------------------------------------------
# Library logic
# ---------------------------------------------------------------------------


def test_load_logic_rejects_missing_and_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(deploy.DeployError, match="not found"):
        deploy.load_logic(tmp_path / "missing")
    with pytest.raises(deploy.DeployError, match="No library logic"):
        deploy.load_logic(tmp_path)


def test_load_logic_rejects_non_equality(tmp_path: Path) -> None:
    _write_logic(tmp_path / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]], library_type="GridBased")
    with pytest.raises(deploy.DeployError, match="only Equality"):
        deploy.load_logic(tmp_path)


def test_load_logic_rejects_logic_without_sizes(tmp_path: Path) -> None:
    _write_logic(tmp_path / "a.yaml", [])
    with pytest.raises(deploy.DeployError, match="no ExactLogic sizes"):
        deploy.load_logic(tmp_path)


def test_load_logic_rejects_mixed_architectures(tmp_path: Path) -> None:
    _write_logic(tmp_path / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]])
    _write_logic(tmp_path / "b.yaml", [[[8, 8, 1, 8], [0, 1.0]]], arch="gfx942")
    with pytest.raises(deploy.DeployError, match="several architectures"):
        deploy.load_logic(tmp_path)


def test_load_logic_rejects_file_that_is_not_logic(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("just: text\n")
    with pytest.raises(deploy.DeployError, match="not a library logic file"):
        deploy.load_logic(tmp_path)


def test_load_logic_finds_nested_files_and_warns_on_grouped(tmp_path: Path, caplog) -> None:
    """The search is recursive, as TensileCreateLibrary's is."""
    _write_logic(tmp_path / "b.yaml", [[[8, 8, 1, 8], [0, 1.0]]])
    _write_logic(tmp_path / "sub" / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]], grouped=True)
    with caplog.at_level("WARNING", logger="GEKO"):
        logic = deploy.load_logic(tmp_path)
    assert [path.name for path, _ in logic] == ["b.yaml", "a.yaml"]
    assert "grouped GEMM" in caplog.text


# ---------------------------------------------------------------------------
# Per-YAML build and mapping
# ---------------------------------------------------------------------------


def test_find_payload_finds_dat_co_pair(tmp_path: Path) -> None:
    _write_build_output(tmp_path, "TensileLibrary_A_gfx950", {0: ["a.yaml", 0]})
    dat, co = deploy._find_payload(tmp_path)
    assert co.name == "TensileLibrary_A_gfx950.co"


def test_find_payload_requires_a_pair(tmp_path: Path) -> None:
    with pytest.raises(deploy.DeployError, match="no .dat \\+ .co payload"):
        deploy._find_payload(tmp_path)


def test_read_match_table_requires_file(tmp_path: Path) -> None:
    with pytest.raises(deploy.DeployError, match="MatchTable.yaml"):
        deploy._read_match_table(tmp_path)


def test_build_mappings_traces_sizes_through_match_table(tmp_path: Path) -> None:
    """SolutionIndex from the YAML → MatchTable → shard position."""
    path = _write_logic(
        tmp_path / "a.yaml",
        [
            [[16, 16, 1, 16], [0, 1.0]],
            [[32, 32, 1, 32], [1, 1.0]],
            [[64, 64, 1, 64], [0, 1.0]],
        ],
        solution_indices=(7, 3),
    )
    lib = operations.load_library(path)
    # TCL assigned: global 0 → SolutionIndex 3, global 1 → SolutionIndex 7
    # So SolutionIndex 7 (YAML position 0) → shard position 1
    #    SolutionIndex 3 (YAML position 1) → shard position 0
    match_table = {0: ["a.yaml", 3], 1: ["a.yaml", 7]}
    mappings = deploy._build_mappings(path, lib, match_table)
    assert mappings == [(1, (16, 16, 1, 16)), (0, (32, 32, 1, 32)), (1, (64, 64, 1, 64))]


def test_build_mappings_deduplicates(tmp_path: Path) -> None:
    """Two sizes mapping to the same (position, shape) produce one entry."""
    path = _write_logic(
        tmp_path / "a.yaml",
        [[[16, 16, 1, 16], [0, 1.0]], [[16, 16, 1, 16], [0, 2.0]]],
    )
    lib = operations.load_library(path)
    match_table = {0: ["a.yaml", 0]}
    mappings = deploy._build_mappings(path, lib, match_table)
    assert mappings == [(0, (16, 16, 1, 16))]


def test_build_mappings_rejects_duplicate_solution_index(tmp_path: Path) -> None:
    """Two solutions with the same SolutionIndex would map one to the wrong kernel."""
    path = _write_logic(
        tmp_path / "a.yaml",
        [[[16, 16, 1, 16], [0, 1.0]]],
        solution_indices=(5, 5, 7),
    )
    lib = operations.load_library(path)
    # TCL built all three; indices 5, 5, 7 → global 0, 1, 2
    match_table = {0: ["a.yaml", 5], 1: ["a.yaml", 5], 2: ["a.yaml", 7]}
    with pytest.raises(deploy.DeployError, match="duplicate SolutionIndex"):
        deploy._build_mappings(path, lib, match_table)


def test_build_mappings_rejects_solution_not_in_build(tmp_path: Path) -> None:
    path = _write_logic(
        tmp_path / "a.yaml",
        [[[16, 16, 1, 16], [1, 1.0]]],
        solution_indices=(0, 5),
    )
    lib = operations.load_library(path)
    # Only SolutionIndex 0 was built, not 5
    match_table = {0: ["a.yaml", 0]}
    with pytest.raises(deploy.DeployError, match="solution 5.*not in the built library"):
        deploy._build_mappings(path, lib, match_table)


@pytest.mark.parametrize(
    "size",
    [
        [[8, 8, 1, 8], [5, 1.0]],  # no such solution
        [[8, 8, 1], [0, 1.0]],  # too few dimensions
        [[8, 8, 1, "k"], [0, 1.0]],  # not a number
    ],
)
def test_build_mappings_rejects_malformed_sizes(tmp_path: Path, size: list) -> None:
    path = _write_logic(tmp_path / "a.yaml", [size])
    lib = operations.load_library(path)
    match_table = {0: ["a.yaml", 0]}
    with pytest.raises(deploy.DeployError):
        deploy._build_mappings(path, lib, match_table)


def test_build_mappings_uses_first_four_dims(tmp_path: Path) -> None:
    """Extra dimensions beyond [M, N, batch, K] are ignored."""
    path = _write_logic(
        tmp_path / "a.yaml",
        [[[16, 32, 1, 64, 16, 16, 64, 64], [0, 5.0]]],
        solution_indices=(7,),
    )
    lib = operations.load_library(path)
    match_table = {0: ["a.yaml", 7]}
    mappings = deploy._build_mappings(path, lib, match_table)
    assert mappings == [(0, (16, 32, 1, 64))]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def test_prepare_build_root_replaces_earlier_build(tmp_path: Path) -> None:
    deploy_dir = tmp_path / "deploy"
    deploy_dir.mkdir()
    build_root = deploy._prepare_build_root(deploy_dir)
    (build_root / "stale.txt").touch()
    build_root2 = deploy._prepare_build_root(deploy_dir)
    assert build_root2 == build_root
    assert sorted(p.name for p in build_root2.iterdir()) == [deploy._BUILD_MARKER]


def test_prepare_build_root_refuses_foreign_directory(tmp_path: Path) -> None:
    deploy_dir = tmp_path / "deploy"
    deploy_dir.mkdir()
    foreign = deploy_dir / deploy.BUILD_DIR_NAME
    foreign.mkdir()
    (foreign / "keep.txt").write_text("user data")
    with pytest.raises(deploy.DeployError, match="not created by geko"):
        deploy._prepare_build_root(deploy_dir)
    assert (foreign / "keep.txt").read_text() == "user data"


def test_build_single_copies_yaml_and_calls_create(
    tmp_path: Path, monkeypatch, tensile_bound: list
) -> None:
    calls = []

    def _create(hip, logic, out, cwd=None):
        assert tensile_bound == ["hip"]
        calls.append((hip, logic, out, cwd))
        # Simulate TCL output
        arch_dir = Path(out) / ARCH
        arch_dir.mkdir(parents=True)
        (arch_dir / "shard.co").write_bytes(b"co")

    monkeypatch.setattr(deploy.operations, "create", _create)

    build_dir = tmp_path / "build_a"
    build_dir.mkdir()
    yaml_path = _write_logic(tmp_path / "libs" / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]])

    deploy._build_single("hip", yaml_path, build_dir)

    assert len(calls) == 1
    assert calls[0][3] == build_dir  # cwd
    # Input YAML was copied
    assert (build_dir / "input" / "a.yaml").is_file()


def test_build_single_reports_tcl_failure(tmp_path: Path, monkeypatch) -> None:
    def _create(*_args, **_kwargs):
        raise ValueError("assembler error")

    monkeypatch.setattr(deploy.operations, "create", _create)
    build_dir = tmp_path / "build_a"
    build_dir.mkdir()
    yaml_path = _write_logic(tmp_path / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]])
    with pytest.raises(deploy.DeployError, match="assembler error"):
        deploy._build_single("hip", yaml_path, build_dir)


# ---------------------------------------------------------------------------
# Registration: the parent side
# ---------------------------------------------------------------------------

# Stands in for _deploy_worker.py: records what it was run with and writes the
# result named by FAKE_WORKER_RESULT.
_FAKE_WORKER = textwrap.dedent(
    """
    import json, os, sys
    plan = json.load(open(sys.argv[1]))
    record = {"plan": plan, "env": os.environ.get("HIPBLASLT_LOCAL_KERNEL_LIBRARY")}
    json.dump(record, open(os.environ["FAKE_WORKER_RECORD"], "w"))
    mode = os.environ.get("FAKE_WORKER_MODE", "ok")
    if mode == "crash":
        sys.stderr.write("segfault\\n")
        sys.exit(139)
    if mode == "error":
        json.dump({"error": "no local kernel API"}, open(sys.argv[2], "w"))
        sys.exit(1)
    payloads = []
    for p in plan["payloads"]:
        out = {"name": p["name"], "status": "SUCCESS", "registered": p["n_solutions"],
               "mapped": len(p["mappings"]), "failures": []}
        if mode == "register-fails":
            out.update(status="INVALID_VALUE", registered=0, mapped=0)
        if mode == "count-mismatch":
            out.update(status="COUNT_MISMATCH", registered=p["n_solutions"] + 1, mapped=0)
        if mode == "map-fails":
            out["mapped"] -= 1
            out["failures"].append({"size": p["mappings"][0][1:], "status": "INTERNAL_ERROR"})
        payloads.append(out)
    if mode != "no-journal":
        scope = os.path.join(os.environ["HIPBLASLT_LOCAL_KERNEL_LIBRARY"], "gfx950_CU256")
        os.makedirs(scope, exist_ok=True)
        open(os.path.join(scope, "journal-1.5.0-abc"), "w").write("V 1 1.5.0-abc id\\n")
    sys.stderr.write("\\nrocblaslt warning: something to know\\n")
    json.dump({"payloads": payloads, "registered": 3, "selectable": 2}, open(sys.argv[2], "w"))
    """
)


@pytest.fixture
def fake_worker(tmp_path: Path, monkeypatch) -> Path:
    """Replace the registration worker; returns where it records its inputs."""
    script = tmp_path / "fake_worker.py"
    script.write_text(_FAKE_WORKER)
    record = tmp_path / "worker_record.json"
    monkeypatch.setattr(deploy, "_WORKER", script)
    monkeypatch.setenv("FAKE_WORKER_RECORD", str(record))
    monkeypatch.delenv("FAKE_WORKER_MODE", raising=False)
    return record


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch, fake_worker: Path) -> dict:
    """A hipBLASLt checkout and logic whose per-YAML build is faked."""
    hip = _make_hipblaslt(tmp_path)
    logic_dir = tmp_path / "final_libs"
    _write_logic(
        logic_dir / "a.yaml",
        [[[16, 16, 1, 16], [0, 1.0]], [[32, 32, 1, 32], [1, 1.0]]],
        solution_indices=(0, 1),
    )

    def _create(_hip, _logic, out, cwd=None):
        # Simulate per-YAML TCL output
        _write_build_output(
            Path(cwd),
            "TensileLibrary_A_gfx950",
            {0: [str(logic_dir / "a.yaml"), 0], 1: [str(logic_dir / "a.yaml"), 1]},
        )

    monkeypatch.setattr(deploy.operations, "create", _create)
    return {"hip": hip, "logic": logic_dir, "deploy_dir": tmp_path / "deploy", "record": fake_worker}


@posix_only
def test_deploy_builds_registers_and_maps(deployment: dict, caplog) -> None:
    with caplog.at_level("INFO", logger="GEKO"):
        result = deploy.deploy(
            deployment["hip"], deployment["logic"], deployment["deploy_dir"], device=2
        )

    deploy_dir = deployment["deploy_dir"]
    assert result == deploy.DeployResult(deploy_dir, payloads=1, kernels=2, mappings=2)

    record = json.loads(deployment["record"].read_text())
    # The worker must see the directory, or hipBLASLt saves nothing.
    assert record["env"] == str(deploy_dir)
    build_root = deploy_dir / deploy.BUILD_DIR_NAME
    build_a = build_root / "0_a"
    arch_dir = build_a / "library" / ARCH
    assert record["plan"] == {
        "library": str(deployment["hip"] / "build/release/library/libhipblaslt.so"),
        "device": 2,
        "payloads": [
            {
                "name": "TensileLibrary_A_gfx950",
                "dat": str(arch_dir / "TensileLibrary_A_gfx950.dat"),
                "co": str(arch_dir / "TensileLibrary_A_gfx950.co"),
                "n_solutions": 2,
                "mappings": [[0, 16, 16, 1, 16], [1, 32, 32, 1, 32]],
            }
        ],
    }
    assert (build_root / "plan.json").is_file() and (build_root / "result.json").is_file()
    # hipBLASLt's own warnings are passed on.
    assert "hipBLASLt: rocblaslt warning: something to know" in caplog.text


@posix_only
def test_deploy_can_be_repeated(deployment: dict) -> None:
    first = deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])
    second = deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])
    assert first == second


@posix_only
@pytest.mark.parametrize(
    "mode, message",
    [
        ("register-fails", "registration failed with INVALID_VALUE"),
        ("count-mismatch", "registered 3 kernels"),
        ("map-fails", "size \\[16, 16, 1, 16\\]: INTERNAL_ERROR"),
        ("error", "no local kernel API"),
        ("crash", "exit status 139.*segfault"),
        ("no-journal", "did not save the kernels"),
    ],
)
def test_deploy_reports_failures(deployment: dict, monkeypatch, mode: str, message: str) -> None:
    monkeypatch.setenv("FAKE_WORKER_MODE", mode)
    with pytest.raises(deploy.DeployError, match=message):
        deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])


@posix_only
def test_deploy_ignores_result_of_an_earlier_run(deployment: dict, monkeypatch) -> None:
    """A worker that dies must not be mistaken for the previous, successful one."""
    deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])
    monkeypatch.setenv("FAKE_WORKER_MODE", "crash")
    with pytest.raises(deploy.DeployError, match="exit status 139"):
        deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])


@posix_only
def test_deploy_checks_before_building(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(deploy.operations, "create", lambda *a, **k: pytest.fail("built"))
    with pytest.raises(deploy.DeployError, match="hipBLASLt path not found"):
        deploy.deploy(tmp_path / "missing", tmp_path, tmp_path / "deploy")
    hip = _make_hipblaslt(tmp_path, local_kernels=False)
    with pytest.raises(deploy.DeployError, match="HIPBLASLT_ENABLE_LOCAL_KERNELS"):
        deploy.deploy(hip, tmp_path, tmp_path / "deploy")


@posix_only
def test_deploy_handles_multiple_yamls(tmp_path: Path, monkeypatch, fake_worker: Path) -> None:
    """Two YAMLs produce two payloads, each built and mapped independently."""
    hip = _make_hipblaslt(tmp_path)
    logic_dir = tmp_path / "final_libs"
    _write_logic(
        logic_dir / "tn.yaml",
        [[[16, 16, 1, 16], [0, 1.0]]],
        solution_indices=(0,),
    )
    _write_logic(
        logic_dir / "nt.yaml",
        [[[32, 32, 1, 32], [0, 1.0]], [[64, 64, 1, 64], [1, 1.0]]],
        solution_indices=(0, 1),
    )

    build_count = [0]

    def _create(_hip, _logic, out, cwd=None):
        # load_logic sorts: nt.yaml (index 0) before tn.yaml (index 1)
        name = Path(cwd).name
        if name == "0_nt":
            _write_build_output(
                Path(cwd), "TensileLibrary_NT",
                {0: ["nt.yaml", 0], 1: ["nt.yaml", 1]},
            )
        else:
            _write_build_output(Path(cwd), "TensileLibrary_TN", {0: ["tn.yaml", 0]})
        build_count[0] += 1

    monkeypatch.setattr(deploy.operations, "create", _create)
    result = deploy.deploy(hip, logic_dir, tmp_path / "deploy", device=0)

    assert build_count[0] == 2
    assert result.payloads == 2
    assert result.kernels == 3  # 2 + 1
    assert result.mappings == 3  # 2 + 1

    record = json.loads(fake_worker.read_text())
    assert len(record["plan"]["payloads"]) == 2
    assert record["plan"]["payloads"][0]["n_solutions"] == 2  # nt
    assert record["plan"]["payloads"][1]["n_solutions"] == 1  # tn


@posix_only
def test_deploy_handles_corrupt_result_json(deployment: dict, monkeypatch) -> None:
    """A worker killed mid-write produces truncated JSON; deploy must not crash."""
    # Use a fake worker that writes truncated JSON
    script = deployment["record"].parent / "corrupt_worker.py"
    script.write_text(textwrap.dedent("""
    import os, sys
    scope = os.path.join(os.environ["HIPBLASLT_LOCAL_KERNEL_LIBRARY"], "gfx950_CU256")
    os.makedirs(scope, exist_ok=True)
    open(os.path.join(scope, "journal-1.5.0-abc"), "w").write("V 1 1.5.0-abc id\\n")
    open(sys.argv[2], "w").write('{"payloads": [{"name": "A", "sta')
    """))
    monkeypatch.setattr(deploy, "_WORKER", script)
    with pytest.raises(deploy.DeployError, match="Registration failed"):
        deploy.deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])


def test_create_with_cwd_passes_absolute_paths(tmp_path: Path, monkeypatch) -> None:
    """With a working directory set, a relative path would resolve against it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hip/tensilelite/tensilelite/bin").mkdir(parents=True)
    _write_logic(tmp_path / "libs" / "a.yaml", [[[8, 8, 1, 8], [0, 1.0]]])
    called = {}

    def _run(cmd, cwd=None):
        called.update(cmd=cmd, cwd=cwd)

    monkeypatch.setattr(operations, "run_silent_command", _run)
    operations.create("hip", "libs", "out", cwd=tmp_path / "work")

    assert called["cwd"] == tmp_path / "work"
    assert called["cmd"][0] == str(tmp_path / "hip/tensilelite/tensilelite/bin/TensileCreateLibrary")
    assert called["cmd"][-3:] == [tmp_path / "libs", tmp_path / "out", "HIP"]


# ---------------------------------------------------------------------------
# pipeline.run_deploy
# ---------------------------------------------------------------------------


@posix_only
def test_run_deploy_prints_the_environment_setting(deployment: dict, capsys) -> None:
    rc = pipeline.run_deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])
    assert rc == 0
    expected = f"export HIPBLASLT_LOCAL_KERNEL_LIBRARY={deployment['deploy_dir']}"
    assert expected in capsys.readouterr().out


@posix_only
def test_run_deploy_returns_one_on_failure(deployment: dict, monkeypatch, capsys, caplog) -> None:
    monkeypatch.setenv("FAKE_WORKER_MODE", "register-fails")
    with caplog.at_level("ERROR", logger="GEKO"):
        rc = pipeline.run_deploy(deployment["hip"], deployment["logic"], deployment["deploy_dir"])
    assert rc == 1
    assert "Deploy failed" in caplog.text
    assert "export" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Registration: the worker
# ---------------------------------------------------------------------------


class _FakeHipblaslt:
    """Stands in for libhipblaslt.so as ctypes presents it."""

    def __init__(self, register_status=0, registered=None, failing_sizes=()):
        self.register_status = register_status
        self.registered = registered
        self.failing_sizes = set(failing_sizes)
        self.device = None
        self.calls = []
        self.next_index = 0x60000000

    def hipSetDevice(self, device):
        self.device = device
        return 0

    def hipblasLtCreate(self, handle_ref):
        handle_ref._obj.value = 0x1234
        return 0

    def hipblasLtDestroy(self, handle):
        self.calls.append(("destroy",))
        return 0

    def hipblasLtLocalKernelRegister(self, handle, dat, co, indices, capacity, count_ref):
        self.calls.append(("register", dat, co, capacity))
        if self.register_status:
            return self.register_status
        count = capacity if self.registered is None else self.registered
        for i in range(min(count, capacity)):
            indices[i] = self.next_index
            self.next_index += 1
        count_ref._obj.value = count
        return 0

    def hipblasLtLocalKernelSetExactMatch(self, handle, index, m, n, batch, k):
        self.calls.append(("map", index, m, n, batch, k))
        return 6 if (m, n, batch, k) in self.failing_sizes else 0

    def hipblasLtLocalKernelGetCounts(self, handle, registered_ref, selectable_ref):
        registered_ref._obj.value = 5
        selectable_ref._obj.value = 4
        return 0


_PLAN = {
    "library": "libhipblaslt.so",
    "device": 3,
    "payloads": [
        {"name": "A", "dat": "/b/A.dat", "co": "/b/A.co", "n_solutions": 2,
         "mappings": [[1, 16, 16, 1, 16], [0, 32, 32, 1, 32]]},
        {"name": "B", "dat": "/b/B.dat", "co": "/b/B.co", "n_solutions": 1,
         "mappings": [[0, 8, 8, 2, 8]]},
    ],
}  # fmt: skip


def _run_worker(monkeypatch, lib: _FakeHipblaslt) -> dict:
    monkeypatch.setattr(worker, "load_library", lambda _path: lib)
    return worker.run(_PLAN)


def test_worker_maps_each_size_to_the_index_at_its_position(monkeypatch) -> None:
    lib = _FakeHipblaslt()
    result = _run_worker(monkeypatch, lib)

    assert lib.device == 3
    base = 0x60000000
    assert lib.calls == [
        ("register", b"/b/A.dat", b"/b/A.co", 2),
        ("map", base + 1, 16, 16, 1, 16),
        ("map", base + 0, 32, 32, 1, 32),
        ("register", b"/b/B.dat", b"/b/B.co", 1),
        ("map", base + 2, 8, 8, 2, 8),
        ("destroy",),
    ]
    assert result == {
        "payloads": [
            {"name": "A", "status": "SUCCESS", "registered": 2, "mapped": 2, "failures": []},
            {"name": "B", "status": "SUCCESS", "registered": 1, "mapped": 1, "failures": []},
        ],
        "registered": 5,
        "selectable": 4,
    }


def test_worker_reports_failed_registration_and_continues(monkeypatch) -> None:
    lib = _FakeHipblaslt(register_status=3)
    result = _run_worker(monkeypatch, lib)
    assert [p["status"] for p in result["payloads"]] == ["INVALID_VALUE", "INVALID_VALUE"]
    assert not any(call[0] == "map" for call in lib.calls)


def test_worker_does_not_map_when_solution_count_differs(monkeypatch) -> None:
    """Positions mean nothing if hipBLASLt registered other solutions than planned."""
    lib = _FakeHipblaslt(registered=3)
    result = _run_worker(monkeypatch, lib)
    assert result["payloads"][0]["status"] == "COUNT_MISMATCH"
    assert result["payloads"][0]["registered"] == 3
    assert not any(call[0] == "map" for call in lib.calls)


def test_worker_reports_failed_mappings(monkeypatch) -> None:
    lib = _FakeHipblaslt(failing_sizes=[(32, 32, 1, 32)])
    result = _run_worker(monkeypatch, lib)
    assert result["payloads"][0]["mapped"] == 1
    assert result["payloads"][0]["failures"] == [
        {"size": [32, 32, 1, 32], "status": "INTERNAL_ERROR"}
    ]
    assert result["payloads"][1]["mapped"] == 1


def test_worker_raises_on_hip_set_device_failure(monkeypatch) -> None:
    """hipSetDevice failure (e.g. invalid device) must be reported cleanly."""
    lib = _FakeHipblaslt()
    lib.hipSetDevice = lambda device: 101  # hipErrorInvalidDevice
    with pytest.raises(worker.WorkerError, match="hipSetDevice.*failed"):
        _run_worker(monkeypatch, lib)


def test_worker_raises_on_handle_creation_failure(monkeypatch) -> None:
    """hipblasLtCreate failure must be reported cleanly."""
    lib = _FakeHipblaslt()
    lib.hipblasLtCreate = lambda handle_ref: 3  # INVALID_VALUE
    with pytest.raises(worker.WorkerError, match="hipblasLtCreate failed"):
        _run_worker(monkeypatch, lib)


def test_worker_catches_unexpected_exceptions(tmp_path: Path) -> None:
    """Exceptions beyond WorkerError must still write result.json."""
    plan_path, result_path = tmp_path / "plan.json", tmp_path / "result.json"
    # Malformed plan: missing "library" key will cause KeyError in run()
    plan_path.write_text(json.dumps({"device": 0, "payloads": []}))
    rc = worker.main(["worker", str(plan_path), str(result_path)])
    assert rc == 1
    result = json.loads(result_path.read_text())
    assert "unexpected error" in result["error"]


def test_worker_main_reports_library_that_cannot_be_loaded(tmp_path: Path) -> None:
    plan_path, result_path = tmp_path / "plan.json", tmp_path / "result.json"
    plan_path.write_text(json.dumps({**_PLAN, "library": str(tmp_path / "missing.so")}))
    assert worker.main(["worker", str(plan_path), str(result_path)]) == 1
    assert "cannot load" in json.loads(result_path.read_text())["error"]


def test_worker_rejects_library_without_local_kernel_api() -> None:
    """Any shared library will do: libc has no hipblasLtLocalKernel* functions."""
    libc = ctypes.util.find_library("c")
    if libc is None:
        pytest.skip("no C library to load")
    with pytest.raises(worker.WorkerError, match="HIPBLASLT_ENABLE_LOCAL_KERNELS=ON"):
        worker.load_library(libc)


def test_worker_main_requires_two_arguments(capsys) -> None:
    assert worker.main(["worker"]) == 2
    assert "usage" in capsys.readouterr().err


def test_worker_runs_as_a_script_without_geko(tmp_path: Path) -> None:
    """deploy runs the worker by path, with no geko on its import path."""
    import subprocess

    plan_path, result_path = tmp_path / "plan.json", tmp_path / "result.json"
    plan_path.write_text(json.dumps({**_PLAN, "library": str(tmp_path / "missing.so")}))
    proc = subprocess.run(
        [sys.executable, "-I", str(deploy._WORKER), str(plan_path), str(result_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, proc.stderr
    assert "cannot load" in json.loads(result_path.read_text())["error"]
