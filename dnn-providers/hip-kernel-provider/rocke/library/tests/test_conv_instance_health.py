# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""L1: every shipped conv instance builds, compiles and fits its static budgets.

One item per record of the grouped-convolution instance catalogs
(``dispatch/grouped_convolution_instances/<arch>_<direction>.json``), for
every arch, on the host: the instance is built at its catalog's LLVM flavor,
compiled with the loaded COMGR and held to the rules of
:mod:`benchmarks.common.conv_health.rules` -- LDS within the arch's capacity,
no spill and no scratch unless ``conv_instance_health_budgets.json`` allows
the instance that much on the loaded compiler, and at least one workgroup
resident per compute unit. An instance the loaded compiler is recorded as
unable to build (IR for a newer LLVM than its own) skips as waiting for that
compiler; an unrecorded one fails. A compiler the budgets file does not know
gets the strict rule, and the failure names the ``bless`` command that
records its measurements.

``ROCKE_CONV_HEALTH_IDS=<file>`` (one instance id per line, as
``conv_health changed`` writes them) selects the instances a change touched.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

import pytest
from rocke.tests.comgr import require_comgr_target
from rocke.tests.compiler_tools import require_tools_or_skip
from rocke.tests.lanes import BUILD_VARIANT, skip_until

from benchmarks.common.conv_health import cli, collect, diff, rules

#: A file of instance ids: only those are checked.
IDS_ENV = "ROCKE_CONV_HEALTH_IDS"


def _selected() -> list[collect.InstanceRef]:
    refs = collect.all_instances()
    path = os.environ.get(IDS_ENV)
    if path:
        return collect.select(refs, ids=collect.read_ids(Path(path)))
    return refs


_SELECTED = _selected()


def _require_llvm_tools() -> None:
    """Skip unless the LLVM tools a static record reads code objects with are
    found: on PATH or where the CLI looks (beside the loaded COMGR, in
    ROCm), so a bare ``pytest`` run skips only when the CLI could not run."""
    try:
        collect.ensure_llvm_tools()
    except collect.MissingToolsError as error:
        require_tools_or_skip(str(error))


@pytest.fixture(scope="module")
def budgets() -> rules.CompilerBudgets:
    _require_llvm_tools()
    compiler = collect.compiler_identity()
    if compiler is None:
        require_tools_or_skip("no COMGR loads, so no instance can be compiled")
    return rules.budgets_for(rules.load_budgets(), compiler)


@pytest.mark.parametrize("ref", _SELECTED, ids=[r.id for r in _SELECTED])
def test_instance_fits_its_budgets(ref: collect.InstanceRef, budgets):
    require_comgr_target(ref.arch)
    record = collect.analyse(ref.id)
    verdict = rules.check(ref.id, record, budgets)
    if verdict.known_cannot_build is not None:
        skip_until(
            BUILD_VARIANT,
            reason=f"the loaded compiler ({budgets.key}) cannot build {ref.id}, as "
            f"recorded in conv_instance_health_budgets.json: {verdict.known_cannot_build}",
        )
    assert (
        not verdict.violations
    ), f"{ref.id} ({ref.label}): {rules.explain(verdict, budgets)}"


# ---------------------------------------------------------------------------
# The gate itself
# ---------------------------------------------------------------------------

_STRICT = rules.CompilerBudgets("llvm99-000000000000", known=False)


def _clean_record() -> dict:
    """A record that passes the strict rule (gfx950, no spill)."""
    return {
        "status": collect.OK,
        "arch": "gfx950",
        "llvm_flavor": "llvm22",
        "resources": {
            "vgpr": 128,
            "agpr": 0,
            "sgpr": 40,
            "vgpr_spill": 0,
            "sgpr_spill": 0,
            "scratch_bytes": 0,
            "lds_bytes": 32768,
        },
        "occupancy": {
            "model": "multi-limiter",
            "waves_per_simd": 4,
            "waves_per_cu": 16,
            "limited_by": "VGPR",
            "waves_per_workgroup": 4,
        },
        "isa": {"ds_read": 8, "ds_write": 4, "s_barrier": 2, "s_waitcnt": 10},
        "code": {
            "matrix_ops": {"v_mfma_f32_32x32x16_f16": 16},
            "code_sha256": "a",
            "instructions": 100,
        },
        "ir_sha256": "x",
    }


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (
            lambda r: r["resources"].update(vgpr_spill=4),
            "4 vgpr spills, over its allowance of 0",
        ),
        (
            lambda r: r["resources"].update(sgpr_spill=2),
            "2 sgpr spills, over its allowance of 0",
        ),
        (lambda r: r["resources"].update(scratch_bytes=256), "256 scratch bytes"),
        (lambda r: r["resources"].update(lds_bytes=163841), "over the gfx950 capacity"),
        (lambda r: r["occupancy"].update(waves_per_cu=2), "less than one workgroup"),
        (
            lambda r: r["occupancy"].update(waves_per_workgroup=None),
            "workgroup size unknown",
        ),
        (
            lambda r: r.update(status=collect.FAILED, stage="compile", error="boom"),
            "does not build",
        ),
        (
            lambda r: r.update(status=collect.COMPILER_CANNOT_BUILD, error="x"),
            "the loaded compiler cannot build it",
        ),
    ],
)
def test_gate_fails_a_mutated_record(mutate, expected):
    """Mutation-level proof that each rule can fail."""
    record = _clean_record()
    assert rules.check("i", record, _STRICT).violations == ()
    mutate(record)
    verdict = rules.check("i", record, _STRICT)
    assert any(expected in v for v in verdict.violations), verdict
    message = rules.explain(verdict, _STRICT)
    assert message.index("setup_dev_env.py") < message.index("bless")


def test_an_unknown_workgroup_size_is_not_taken_for_one_wave():
    """With no workgroup size (the label matched no registered spec) a
    kernel at 1 wave/CU passed as if its workgroup were one wave; it is a
    finding of its own, and the VGPR-file model, which has no use for the
    size, is not asked for it."""
    record = _clean_record()
    record["occupancy"].update(waves_per_cu=1, waves_per_workgroup=None)
    assert any(
        "workgroup size unknown" in v
        for v in rules.check("i", record, _STRICT).violations
    )
    record["occupancy"].update(model="vgpr-file", waves_per_cu=None, waves_per_simd=1)
    assert rules.check("i", record, _STRICT).violations == ()


def test_every_catalog_instance_has_a_workgroup_size():
    """The guard above is idle: dispatch registers a workgroup size for the
    label of every catalog instance."""
    unknown = [
        r.id
        for r in collect.all_instances()
        if not collect._identity_and_block(r.id)[2]
    ]
    assert (
        not unknown
    ), f"{len(unknown)} instance(s) with no workgroup size: {unknown[:3]}"


def test_llvm_tools_found_off_path_do_not_skip_the_file(monkeypatch):
    monkeypatch.setattr(collect, "ensure_llvm_tools", lambda *a: "/some/folder")
    _require_llvm_tools()


def test_llvm_tools_found_nowhere_still_skip_the_file(monkeypatch):
    def nowhere(*_):
        raise collect.MissingToolsError("no llvm-objdump anywhere")

    monkeypatch.setattr(collect, "ensure_llvm_tools", nowhere)
    monkeypatch.delenv("ROCKE_REQUIRE_COMPILER_TOOLS", raising=False)
    with pytest.raises(unittest.SkipTest, match="no llvm-objdump anywhere"):
        _require_llvm_tools()
    monkeypatch.setenv("ROCKE_REQUIRE_COMPILER_TOOLS", "1")
    with pytest.raises(AssertionError, match="no llvm-objdump anywhere"):
        _require_llvm_tools()


def test_gate_fails_a_compiled_instance_with_a_planted_spill():
    """A real code object's record, with a spill planted, fails the gate; the
    same record with a matching allowance passes."""
    # Any gfx950 instance will do, whatever ROCKE_CONV_HEALTH_IDS selects.
    ref = next(r for r in collect.all_instances() if r.arch == "gfx950")
    _require_llvm_tools()
    require_comgr_target(ref.arch)
    record = collect.analyse(ref.id)
    assert record["status"] == collect.OK, record
    planted = copy.deepcopy(record)
    planted["resources"]["vgpr_spill"] = (planted["resources"]["vgpr_spill"] or 0) + 3
    planted["resources"]["scratch_bytes"] = (
        planted["resources"]["scratch_bytes"] or 0
    ) + 64
    assert rules.check(ref.id, planted, _STRICT).violations
    allowed = rules.CompilerBudgets(
        "k",
        known=True,
        allowances={
            ref.id: {
                n: planted["resources"][n] or 0
                for n in ("vgpr_spill", "sgpr_spill", "scratch_bytes")
            }
        },
    )
    assert not [
        v
        for v in rules.check(ref.id, planted, allowed).violations
        if "spill" in v or "scratch" in v
    ]


def test_known_cannot_build_is_its_own_outcome():
    record = _clean_record()
    record.update(status=collect.COMPILER_CANNOT_BUILD, error="x")
    known = rules.CompilerBudgets(
        "k", known=True, cannot_build={"i": "lowered for llvm24"}
    )
    verdict = rules.check("i", record, known)
    assert (
        verdict.violations == () and verdict.known_cannot_build == "lowered for llvm24"
    )


def test_ids_match_the_instance_harness():
    """The ids made without ``builders.common.conv_instances`` (an older tree
    under ``conv_health changed``) are the harness's, byte for byte."""
    with_harness = [(r.id, r.label) for r in collect.all_instances()]
    with collect._no_harness():
        without = [(r.id, r.label) for r in collect.all_instances()]
    assert without == with_harness
    assert len({i for i, _ in with_harness}) == len(with_harness)


def test_budgets_name_catalog_instances():
    """Every instance the budgets file names is a catalog instance, so an
    entry cannot outlive its kernel."""
    doc = rules.load_budgets()
    known = {r.id for r in collect.all_instances()}
    for key, entry in doc.get("compilers", {}).items():
        for section in ("allowances", "cannot_build"):
            stale = sorted(set(entry.get(section, {})) - known)
            assert (
                not stale
            ), f"{key} {section} names {len(stale)} unknown instance(s): {stale[:3]}"


def test_bless_refuses_to_add_without_a_reason(tmp_path, capsys):
    record = _clean_record()
    record["resources"].update(vgpr_spill=4, scratch_bytes=64)
    report = {
        "schema": collect.SCHEMA,
        "mode": "full",
        "compiler": {
            "llvm_major": 99,
            "llvm_version": "99.0.0",
            "llvm_commit": "ab" * 20,
        },
        "instances": {"gfx950/fwd/a/fp16/0123456789": record},
    }
    report_path = tmp_path / "r.json"
    report_path.write_text(json.dumps(report))
    budgets_path = tmp_path / "b.json"
    argv = ["bless", "--report", str(report_path), "--budgets", str(budgets_path)]
    assert cli.main(argv) == 2
    assert not budgets_path.exists()
    assert "add" in capsys.readouterr().out
    assert cli.main([*argv, "--reason", "measured"]) == 0
    entry = rules.load_budgets(budgets_path)["compilers"]["llvm99-abababababab"]
    assert entry["allowances"]["gfx950/fwd/a/fp16/0123456789"] == {
        "vgpr_spill": 4,
        "scratch_bytes": 64,
        "reason": "measured",
    }
    assert budgets_path.read_text().count("measured") == 1  # each reason once
    assert cli.main(argv) == 0  # nothing left to change


def test_diff_names_the_findings():
    base = {"instances": {"a": _clean_record(), "gone": _clean_record()}}
    head_rec = _clean_record()
    head_rec["resources"].update(vgpr_spill=2, lds_bytes=40000, vgpr=160)
    head_rec["occupancy"].update(waves_per_cu=12, waves_per_simd=3)
    head_rec["code"].update(matrix_ops={"v_mfma_f32_32x32x16_f16": 20}, code_sha256="b")
    head_rec["isa"] = {"ds_read": 12, "ds_write": 4, "s_barrier": 3, "s_waitcnt": 10}
    head = {"instances": {"a": head_rec, "new": _clean_record()}}
    found_all = diff.compare(base, head)
    found = [(f.id, f.finding) for f in found_all]
    assert found[:2] == [("a", "new spill"), ("a", "occupancy down")]
    for expected in (
        ("gone", "instance removed"),
        ("new", "instance added"),
        ("a", "LDS bytes up"),
        ("a", "registers up"),
        ("a", "MFMA count changed"),
        ("a", "LDS round-trips changed"),
        ("a", "barriers/waits changed"),
        ("a", "code changed"),
    ):
        assert expected in found
    assert diff.failing(diff.compare(base, head), diff.fail_set("regression"))
    compiler = {"llvm_version": "24.0.0", "llvm_commit": "22f991168c27" + "0" * 28}
    text = diff.to_markdown(
        {**base, "compiler": compiler}, {**head, "compiler": compiler}, found_all
    )
    assert text.splitlines()[0].endswith("(LLVM 24.0.0 (22f991168c27))")
    sgpr_only = _clean_record()
    sgpr_only["resources"].update(sgpr_spill=5)
    vgpr_too = copy.deepcopy(sgpr_only)
    vgpr_too["resources"].update(vgpr_spill=8)
    spilled = diff.compare(
        {"instances": {"a": sgpr_only}}, {"instances": {"a": vgpr_too}}
    )
    assert spilled[0].finding == "new spill"
    same = {"instances": {"a": _clean_record()}}
    ir_only = copy.deepcopy(same)
    ir_only["instances"]["a"]["ir_sha256"] = "y"
    assert [f.finding for f in diff.compare(same, ir_only)] == [
        "IR changed, code identical"
    ]


@pytest.mark.parametrize(
    "before, after, expected",
    [
        # +4 VGPR spills, -4 SGPR spills: the sum is unchanged, the code is not.
        ((4, 4), (8, 0), "spills grew"),
        ((4, 4), (0, 8), "spills grew"),
        ((4, 4), (2, 2), "spills shrank"),
        ((4, 4), (4, 4), None),
        ((4, 4), (6, 1), "spills grew"),
    ],
)
def test_diff_compares_vgpr_and_sgpr_spills_apart(before, after, expected):
    base_rec, head_rec = _clean_record(), _clean_record()
    base_rec["resources"].update(vgpr_spill=before[0], sgpr_spill=before[1])
    head_rec["resources"].update(vgpr_spill=after[0], sgpr_spill=after[1])
    found = [
        f.finding
        for f in diff.compare(
            {"instances": {"a": base_rec}}, {"instances": {"a": head_rec}}
        )
        if "spill" in f.finding
    ]
    assert found == ([expected] if expected else [])
    # The scratch rule is its own finding, whatever the spills do.
    head_rec["resources"].update(scratch_bytes=64)
    names = [
        f.finding
        for f in diff.compare(
            {"instances": {"a": base_rec}}, {"instances": {"a": head_rec}}
        )
    ]
    assert "scratch grew" in names


def test_changed_names_an_instance_whose_compile_options_moved():
    """The same IR compiled with other COMGR options is other code: an
    option the kernel implies (or the platform passes) changing is a change
    of the instance, as an IR change is."""
    from benchmarks.common.conv_health import changed

    base = {"instances": {"a": _clean_record(), "b": _clean_record()}}
    head = copy.deepcopy(base)
    base["instances"]["a"]["comgr_options"] = ["-O3"]
    head["instances"]["a"]["comgr_options"] = [
        "-O3",
        "-mllvm",
        "-amdgpu-mfma-vgpr-form",
    ]
    moved = changed.compare_ir(base, head)
    assert moved.changed == ("a",) and moved.unchanged == 1


def _processes_naming(text: str) -> list[int]:
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if text in cmdline:
            found.append(int(proc.name))
    return found


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_terminated_changed_leaves_no_tree_and_no_collector(tmp_path):
    """SIGTERM during ``changed`` removes the exported tree and the work
    folder and stops the collector it started (and that one's workers)."""
    library = Path(__file__).resolve().parents[1]
    if subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=library, check=False
    ).returncode:
        pytest.skip("not a git checkout")
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    cmd = [sys.executable, "-m", "benchmarks.common.conv_health", "changed"]
    cmd += ["--base", "HEAD", "-j", "2", "-o", str(tmp_path / "ids.txt")]
    run = subprocess.Popen(cmd, cwd=library, env=env)
    try:
        deadline = time.monotonic() + 120
        while not _processes_naming(f"{tmp_path}/conv_health_tree_"):
            assert run.poll() is None, "changed ended before its collector started"
            assert time.monotonic() < deadline, "no collector started"
            time.sleep(0.2)
        time.sleep(2)  # the collector's workers are up
        run.send_signal(signal.SIGTERM)
        run.wait(timeout=180)
    finally:
        if run.poll() is None:
            run.kill()
    assert run.returncode != 0
    assert sorted(p.name for p in tmp_path.glob("conv_health_*")) == []
    assert _processes_naming(str(tmp_path)) == []


def test_diff_changed_only_writes_findings_and_touched_ids(tmp_path, monkeypatch):
    """``diff --changed-only --json F --touched T``: one run gives the
    markdown, the JSON findings and the ids ``changed`` would print."""
    from benchmarks.common.conv_health import changed as changed_mod

    ir = {"instances": {i: {"status": collect.OK, "ir_sha256": i} for i in "abc"}}
    head_ir = copy.deepcopy(ir)
    head_ir["instances"]["b"]["ir_sha256"] = "moved"
    head_ir["instances"]["d"] = {"status": collect.OK, "ir_sha256": "d"}
    spilled = _clean_record()
    spilled["resources"].update(vgpr_spill=2)
    monkeypatch.setattr(collect, "ensure_llvm_tools", lambda *a: None)
    monkeypatch.setattr(changed_mod, "ir_reports", lambda *a, **k: (ir, head_ir))
    monkeypatch.setattr(
        changed_mod,
        "full_reports",
        lambda *a, **k: (
            {"instances": {"b": _clean_record()}},
            {"instances": {"b": spilled, "d": _clean_record()}},
        ),
    )
    argv = ["diff", "--base", "HEAD", "--changed-only", "--fail-on", "none"]
    outputs = ["-o", str(tmp_path / "d.md"), "--json", str(tmp_path / "d.json")]
    touched = ["--touched", str(tmp_path / "ids.txt")]
    assert cli.main([*argv, *outputs, *touched]) == 0
    assert (tmp_path / "ids.txt").read_text().split() == ["b", "d"]
    assert "| new spill | regression | 1 |" in (tmp_path / "d.md").read_text()
    found = json.loads((tmp_path / "d.json").read_text())
    assert found["summary"] == {"instance added": 1, "new spill": 1}
    assert cli.main(["diff", "--base", "HEAD", *touched]) == 2


def _executables(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / (name + (".exe" if os.name == "nt" else ""))
        path.write_text("")
        path.chmod(0o755)


def test_llvm_tools_off_path_are_found_beside_the_loaded_comgr(tmp_path, monkeypatch):
    # The CI-matched venv has its ROCm's LLVM tools in <rocm>/lib/llvm/bin,
    # off PATH: a static record is made with those.
    rocm = tmp_path / "_rocm_sdk_core"
    _executables(rocm / "lib" / "llvm" / "bin", *collect.LLVM_TOOLS)
    _executables(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "no_rocm"))
    comgr = rocm / "lib" / "libamd_comgr.so.3"
    monkeypatch.setattr(collect, "_loaded_comgr", lambda: str(comgr))
    said = []
    folder = collect.ensure_llvm_tools(said.append)
    assert folder == str((rocm / "lib" / "llvm" / "bin").resolve())
    assert os.environ["PATH"].split(os.pathsep)[-1] == folder
    assert said == [
        f"conv_health: llvm-objdump, llvm-readelf not on PATH; using {folder} "
        "(the ROCm of the loaded COMGR)"
    ]
    assert collect.ensure_llvm_tools(said.append) is None  # on PATH now


def test_without_llvm_tools_a_compiling_command_stops_before_any_work(
    tmp_path, monkeypatch, capsys
):
    _executables(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "no_rocm"))
    monkeypatch.setattr(collect, "_loaded_comgr", lambda: "")
    monkeypatch.setattr(collect, "llvm_tool_folders", lambda *_: [(tmp_path, "x")])

    def work(*_, **__):
        raise AssertionError("worked without the tools")

    monkeypatch.setattr(collect, "run", work)
    from benchmarks.common.conv_health import changed as changed_mod

    monkeypatch.setattr(changed_mod, "ir_reports", work)
    for argv in (["collect"], ["diff", "--base", "HEAD", "--changed-only"]):
        assert cli.main(argv) == 2
        shown = capsys.readouterr().err
        assert "needs llvm-objdump and llvm-readelf" in shown
        assert f"in none of: PATH, {tmp_path}" in shown
        assert "export PATH=<rocm>/lib/llvm/bin:$PATH" in shown
    with pytest.raises(collect.MissingToolsError):
        collect.collect(ids=[])
    # The IR alone needs no tools.
    monkeypatch.setattr(collect, "run", lambda ids, **_: {})
    assert collect.collect(ids=[], ir_only=True)["counts"]["instances"] == 0


def test_progress_lines_only_on_a_terminal_or_when_asked(monkeypatch, capsys):
    monkeypatch.delenv(collect.PROGRESS_ENV, raising=False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False)
    collect._progress(200, 400)
    assert capsys.readouterr().err == ""
    monkeypatch.setenv(collect.PROGRESS_ENV, "1")
    collect._progress(200, 400)
    assert capsys.readouterr().err == "conv_health: 200/400\n"
    monkeypatch.delenv(collect.PROGRESS_ENV)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    collect._progress(400, 400)
    assert capsys.readouterr().err == "conv_health: 400/400\n"


def test_the_base_tree_export_refuses_a_member_outside_its_folder(tmp_path):
    import io
    import tarfile

    from benchmarks.common.conv_health import changed

    def archive(*members):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as tar:
            for name, kind in members:
                info = tarfile.TarInfo(name)
                if kind == "link":
                    info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                    tar.addfile(info)
                else:
                    info.size = 2
                    tar.addfile(info, io.BytesIO(b"ok"))
        data.seek(0)
        return tarfile.open(fileobj=data)

    inside = tmp_path / "inside"
    inside.mkdir()
    with archive(("rocke/a.py", "file"), ("rocke/link", "link")) as tar:
        changed._extract_tree(tar, inside)
    assert (inside / "rocke" / "a.py").read_bytes() == b"ok"
    assert not (inside / "rocke" / "link").exists()
    with archive(("../outside.py", "file")) as tar, pytest.raises(ValueError):
        changed._extract_tree(tar, inside)
    assert not (tmp_path / "outside.py").exists()
