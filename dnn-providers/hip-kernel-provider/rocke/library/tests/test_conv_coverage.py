# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The conv coverage map: its ratchet over the committed declarations, and
unit tests of the tool (``tests/conv_coverage.py``) and of the kernel recorder
(``tests/_conv_kernel_records.py``) on synthetic data. Host only."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests import conv_coverage as cov
from tests._conv_kernel_records import KERNEL_RECORDS_SUBDIR, describe_build
from tests.conv_coverage_declarations import (
    DECLARATIONS,
    HOLE_FLOOR,
    HOLES,
    Covers,
    Hole,
)

# ---------------------------------------------------------------------------
# The ratchet
# ---------------------------------------------------------------------------


def test_the_committed_map_holds():
    """Every conv test file is declared, every catalog family has numeric
    evidence declared on its arch or a hole, and the holes number exactly
    HOLE_FLOOR. ``python tests/conv_coverage.py check`` prints the same."""
    problems = cov.ratchet_problems(
        cov.all_rows(), cov.conv_test_files(), DECLARATIONS, HOLES, HOLE_FLOOR
    )
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# The ratchet's rules, on synthetic rows and files
# ---------------------------------------------------------------------------

_ROWS = [
    cov.Row("gfx950", "fwd", "implicit_gemm", "fp16", 3, "gfx950_fwd"),
    cov.Row("gfx950", "fwd", "direct_nongrouped", "fp16", 2, "gfx950_fwd"),
    cov.Row("", "fwd", "direct_fwd_pp_mfma", ""),
]
_FILES = ["test_a.py", "test_b.py"]
_DECLARED = (
    Covers("test_a.py", 2, "fwd", "implicit_gemm", "gfx950", "numpy"),
    Covers("test_b.py", 0, "*", "direct_*", "*", "refusal"),
)
_HOLE = Hole("gfx950", "fwd", "direct_nongrouped", "no test launches it")


def _problems(rows=_ROWS, files=_FILES, declared=_DECLARED, holes=(_HOLE,), floor=1):
    return cov.ratchet_problems(rows, files, declared, holes, floor)


def test_a_consistent_synthetic_map_holds():
    assert _problems() == []


def test_a_new_instance_of_a_declared_family_needs_no_edit():
    more = [*_ROWS, cov.Row("gfx950", "fwd", "implicit_gemm", "bf16", 7, "gfx950_fwd")]
    assert _problems(rows=more) == []


def test_an_undeclared_test_file_fails():
    [problem] = _problems(files=[*_FILES, "test_new.py"])
    assert "test_new.py is a conv test file with no declaration" in problem


def test_a_new_catalog_family_without_declaration_fails():
    new = cov.Row("gfx950", "fwd", "direct_grouped_halo", "fp16", 1, "gfx950_fwd")
    [problem] = _problems(rows=[*_ROWS, new])
    assert problem.startswith("gfx950/fwd/direct_grouped_halo ships in a catalog")


def test_a_closed_hole_must_go_and_lower_the_floor():
    closing = (
        *_DECLARED,
        Covers("test_b.py", 2, "fwd", "direct_nongrouped", "gfx950", "numpy"),
    )
    problems = _problems(declared=closing)
    assert any("hole gfx950/fwd/direct_nongrouped is closed" in p for p in problems)
    assert _problems(declared=closing, holes=(), floor=0) == []


def test_the_floor_matches_the_holes_exactly():
    assert any("lower HOLE_FLOOR to 1" in p for p in _problems(floor=2))
    assert any("raise HOLE_FLOOR to 1" in p for p in _problems(floor=0))


def test_evidence_on_another_arch_or_dtype_does_not_cover_a_row():
    elsewhere = (
        Covers("test_a.py", 2, "fwd", "implicit_gemm", "gfx942", "numpy"),
        _DECLARED[1],
    )
    assert any(
        "gfx950/fwd/implicit_gemm ships" in p for p in _problems(declared=elsewhere)
    )
    tf32_only = (
        Covers("test_a.py", 2, "fwd", "implicit_gemm", "gfx950", "numpy", "tf32"),
        _DECLARED[1],
    )
    assert any(
        "gfx950/fwd/implicit_gemm ships" in p for p in _problems(declared=tf32_only)
    )


def test_unknown_families_levels_and_oracles_fail():
    bad = (
        *_DECLARED,
        Covers("test_b.py", 5, "sideways", "no_such_family", "*", "magic"),
    )
    text = "\n".join(_problems(declared=bad))
    for expected in (
        "level 5",
        "oracle 'magic'",
        "directions 'sideways'",
        "'no_such_family'",
    ):
        assert expected in text


def test_a_declaration_matching_no_file_fails():
    stale = (*_DECLARED, Covers("test_gone.py", 0, "*", "*", "*", "host-contract"))
    assert any(
        "'test_gone.py' matches no conv test file" in p
        for p in _problems(declared=stale)
    )


def test_the_catalog_keyword_covers_shipped_families_only():
    [claim] = cov.resolve_claims(
        [Covers("test_a.py", 1, "fwd", "catalog", "gfx950", "compile")], _FILES
    )
    assert claim.covers_row(_ROWS[0])
    assert not claim.covers_row(_ROWS[2])


# ---------------------------------------------------------------------------
# What exists
# ---------------------------------------------------------------------------


def test_catalog_rows_count_instances_per_family_and_dtype(tmp_path):
    catalog = {
        "arch": "gfx950",
        "direction": "fwd",
        "instances": [
            {"algorithm": "implicit_gemm", "dtype": "fp16"},
            {"algorithm": "implicit_gemm", "dtype": "fp16"},
            {"algorithm": "implicit_gemm", "dtype": ["bf16", "bf16", "bf16"]},
        ],
    }
    (tmp_path / "gfx950_fwd.json").write_text(json.dumps(catalog))
    assert cov.catalog_rows(tmp_path) == [
        cov.Row("gfx950", "fwd", "implicit_gemm", "bf16", 1, "gfx950_fwd"),
        cov.Row("gfx950", "fwd", "implicit_gemm", "fp16", 2, "gfx950_fwd"),
    ]


def test_direct_vocabulary_reads_the_builder_table(tmp_path):
    source = tmp_path / "direct_variants.py"
    source.write_text(
        'DIRECT_X = "direct_x"\n'
        "def select_direct_kernel_builder(variant, spec, arch):\n"
        "    from kernels.common import conv_a as a\n"
        "    from kernels.common.conv_b import build_b\n"
        '    builders = {DIRECT_X: a.build_x, "direct_y": a.build_x, "direct_z": build_b}\n'
        "    return builders[variant](spec, arch=arch)\n"
    )
    variants, builders = cov.direct_vocabulary(source)
    assert variants == {"direct_x", "direct_y", "direct_z"}
    assert builders == {
        "conv_a:build_x": ("direct_x", "direct_y"),
        "conv_b:build_b": ("direct_z",),
    }


def test_conv_test_files_are_found_by_name_or_by_import(tmp_path):
    sources = {
        "test_conv_x.py": "",
        "test_attention_bias_convert.py": "",
        "test_uses.py": "    from kernels.common import conv_abi\n",
        "test_bench.py": "from benchmarks.common import benchmark_implicit_gemm_conv as B\n",
        "test_gdn.py": "from kernels.common.gdn_short_conv import build\n",
        # A conv token deeper in a benchmark module's path, a conv helper of
        # tests/, and the direct sweep.
        "test_blocks.py": "import benchmarks.common.conv_blocks.stats as stats\n",
        "test_helper.py": "from tests._direct_conv_numeric import check\n",
        "test_nchw.py": "from tests._direct_nchw_numeric import run\n",
        "test_sweep.py": "from benchmarks.common.direct_kernel_sweep import tol\n",
    }
    for name, text in sources.items():
        (tmp_path / name).write_text(text)
    assert cov.conv_test_files(tmp_path) == [
        "test_bench.py",
        "test_blocks.py",
        "test_conv_x.py",
        "test_helper.py",
        "test_nchw.py",
        "test_sweep.py",
        "test_uses.py",
    ]


def test_family_directions_come_from_their_names():
    assert cov.algorithm_direction("direct_depthwise_dgrad_win") == "dgrad"
    assert cov.algorithm_direction("direct_nchw_dw_wgrad") == "wgrad"
    assert cov.algorithm_direction("direct_depthwise_win") == "fwd"


# ---------------------------------------------------------------------------
# Registration: which entries run a claim, and whether CI does
# ---------------------------------------------------------------------------


def _ref(name, os_name="linux", tier="standard", gpu=True, markers="not exhaustive"):
    ci = tier in ("quick", "standard")
    return cov.EntryRef(name, os_name, "installed", tier, ci, gpu, markers)


def _state(level, arches, row, refs):
    [claim] = cov.resolve_claims(
        [Covers("test_a.py", level, "fwd", "implicit_gemm", arches, "numpy")], _FILES
    )
    return cov._cell_state(claim, row, {"library/tests/test_a.py": refs})[0]


def test_numeric_evidence_runs_in_ci_only_on_a_runner_arch():
    gfx942 = cov.Row("gfx942", "fwd", "implicit_gemm", "fp16", 1, "gfx942_fwd")
    gfx950 = _ROWS[0]
    refs = [_ref("gpu"), _ref("gpu", "windows")]
    assert _state(2, "gfx942 gfx950", gfx942, refs) == "C"
    assert _state(2, "gfx942 gfx950", gfx950, refs) == "S"
    assert _state(2, "gfx950", gfx950, [_ref("wip", tier="comprehensive")]) == "X"
    assert _state(2, "gfx950", gfx950, []) == "U"
    assert _state(0, "*", gfx950, [_ref("host", gpu=False)]) == "C"


def test_only_an_exhaustive_entry_gives_l4():
    row = cov.Row("gfx942", "fwd", "implicit_gemm", "fp16", 1, "gfx942_fwd")
    assert _state(4, "gfx942", row, [_ref("gpu")]) == "U"
    sweep = _ref("sweep", tier="comprehensive", markers="exhaustive")
    assert _state(4, "gfx942", row, [sweep]) == "X"
    assert _state(2, "gfx942", row, [sweep]) == "U"
    # An entry that selects exhaustive tests and something else runs only
    # exhaustive tests too; one that also takes the others ("or") runs both.
    for markers in ("gpu and exhaustive", "exhaustive and not gpu"):
        only = _ref("only", tier="comprehensive", markers=markers)
        assert _state(4, "gfx942", row, [only]) == "X", markers
        assert _state(2, "gfx942", row, [only]) == "U", markers
    either = _ref("either", tier="comprehensive", markers="exhaustive or gpu")
    assert _state(2, "gfx942", row, [either]) == "X"
    unmarked = _ref("unmarked", tier="comprehensive", markers="not exhaustive")
    assert _state(2, "gfx942", row, [unmarked]) == "X"
    assert _state(4, "gfx942", row, [unmarked]) == "U"


# ---------------------------------------------------------------------------
# Observed: records, placement, folding, disagreements
# ---------------------------------------------------------------------------

_BUILDERS = {
    "conv_direct_grouped:build_direct_conv": (
        "direct_grouped",
        "direct_grouped_dgrad_mfma",
    )
}
_FAMILIES = frozenset({"implicit_gemm", "direct_grouped", "direct_grouped_dgrad_mfma"})


def test_a_kernel_is_placed_by_identity_variant_or_builder():
    place = lambda info: cov.classify_kernel(info, _BUILDERS, _FAMILIES)
    by_identity = {"algorithm": "direct_grouped", "direction": "direct_fwd"}
    assert place(by_identity) == (("fwd", "direct_grouped"),)
    assert place({"variant": "direct_grouped_dgrad_mfma"}) == (
        ("dgrad", "direct_grouped_dgrad_mfma"),
    )
    assert place({"variant": "fp16", "builder": "conv_implicit_gemm_wgrad:build"}) == (
        ("wgrad", "implicit_gemm"),
    )
    assert len(place({"builder": "conv_direct_grouped:build_direct_conv"})) == 2
    assert place({"builder": "attention:build_attention"}) == ()


def _write_records(directory: Path, lines: list[dict]) -> Path:
    kernels = directory / KERNEL_RECORDS_SUBDIR
    kernels.mkdir(parents=True)
    head = {"e": "process", "pid": 1, "os": "linux", "host": "h", "commit": "c"}
    text = "".join(json.dumps(line) + "\n" for line in [head, *lines])
    (kernels / "1-a.jsonl").write_text(text)
    return directory


def _test_id(name: str) -> str:
    return f"/tree/rocke/library/tests/{name}::test_x"


def test_records_fold_into_launches_and_disagreements(tmp_path):
    a, b = _test_id("test_a.py"), _test_id("test_b.py")
    built = {"e": "built", "t": a, "k": "k1", "algorithm": "implicit_gemm"}
    lines = [
        {
            **built,
            "direction": "fwd",
            "dtype": "fp16",
            "arch": "gfx950",
            "identity": "fwd-x-llvm22",
        },
        {"e": "launched", "t": a, "k": "k1", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "passed"},
        {
            "e": "built",
            "t": b,
            "k": "k2",
            "algorithm": "direct_grouped",
            "direction": "direct_fwd",
        },
        {"e": "launched", "t": b, "k": "k2", "arch": "gfx950"},
        {"e": "outcome", "t": b, "r": "passed"},
    ]
    [seen] = cov.read_records([_write_records(tmp_path, lines)], _BUILDERS, _FAMILIES)
    assert seen.arch == "gfx950"
    assert seen.launched["library/tests/test_a.py"] == {
        ("fwd", "implicit_gemm", "fp16", "gfx950")
    }
    assert set(seen.instances) == {"fwd-x"}
    declared = (
        Covers("test_a.py", 2, "fwd", "implicit_gemm", "gfx950", "numpy"),
        Covers("test_b.py", 2, "fwd", "direct_nongrouped", "gfx950", "numpy"),
    )
    found = cov.contradictions(seen, cov.resolve_claims(declared, _FILES))
    assert len(found) == 2
    assert "test_b.py: declares L2 direct_nongrouped on gfx950" in found[0]
    assert "test_b.py: launched fwd/direct_grouped on gfx950" in found[1]
    table = cov.matrix(_ROWS[:2], cov.resolve_claims(declared, _FILES), None, [seen])
    assert table[_ROWS[0]][2].text() == "?1+"
    assert table[_ROWS[1]][2].text() == "?1!"


def test_a_record_cut_off_mid_line_is_left_out(tmp_path):
    a = _test_id("test_a.py")
    lines = [
        {"e": "built", "t": a, "k": "k1", "algorithm": "implicit_gemm"},
        {"e": "launched", "t": a, "k": "k1", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "passed"},
    ]
    directory = _write_records(tmp_path, lines)
    [records] = (directory / KERNEL_RECORDS_SUBDIR).glob("*.jsonl")
    with records.open("a", encoding="utf-8") as text:
        text.write('{"e": "launched", "t": "' + a[:9])  # a process killed here
    [seen] = cov.read_records([directory], _BUILDERS, _FAMILIES)
    assert seen.outcomes["library/tests/test_a.py"] == {"passed": 1}


def test_a_launch_no_record_built_is_not_read_as_no_launch(tmp_path):
    # A kernel compiled in a spawned pool has no build record: its launch
    # cannot be placed, which is not evidence that the family was not launched.
    a = _test_id("test_a.py")
    lines = [
        {"e": "launched", "t": a, "k": "built_elsewhere", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "passed"},
    ]
    [seen] = cov.read_records([_write_records(tmp_path, lines)], _BUILDERS, _FAMILIES)
    assert seen.unknown_launches == {"library/tests/test_a.py": 1}
    declared = (Covers("test_a.py", 2, "fwd", "implicit_gemm", "gfx950", "numpy"),)
    claims = cov.resolve_claims(declared, _FILES)
    [found] = cov.contradictions(seen, claims)
    assert "declares L2 implicit_gemm on gfx950, but cannot tell whether" in found
    assert "did not launch" not in found
    table = cov.matrix(_ROWS[:1], claims, None, [seen])
    assert table[_ROWS[0]][2].observed == ""


def test_a_catalog_claim_covers_the_shipped_families_a_run_launched(tmp_path):
    a = _test_id("test_a.py")
    lines = [
        {
            "e": "built",
            "t": a,
            "k": "k1",
            "algorithm": "implicit_gemm",
            "direction": "fwd",
            "dtype": "fp16",
            "arch": "gfx950",
        },
        {"e": "launched", "t": a, "k": "k1", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "passed"},
    ]
    [seen] = cov.read_records([_write_records(tmp_path, lines)], _BUILDERS, _FAMILIES)
    claims = cov.resolve_claims(
        (Covers("test_a.py", 3, "*", "catalog", "gfx950", "numpy"),), _FILES
    )
    shipped = {("gfx950", "fwd", "implicit_gemm")}
    families = [("fwd", "implicit_gemm")]
    assert cov.contradictions(seen, claims, families, shipped) == []
    # Without knowing what ships, a catalog claim names no family.
    assert len(cov.contradictions(seen, claims, families)) == 2


def test_a_runner_folder_counts_the_instances_launched_individually(tmp_path):
    labels = cov.catalog_instance_labels()
    row = next(r for r in labels if r.arch == "gfx950" and r.direction == "wgrad")
    label = sorted(labels[row])[0]
    a = _test_id("test_conv_instance_numeric.py")
    lines = [
        {
            "e": "built",
            "t": a,
            "k": "k1",
            "algorithm": row.algorithm,
            "direction": "wgrad",
            "dtype": row.dtype,
            "arch": "gfx950",
            "identity": f"{label}-llvm22",
        },
        {"e": "launched", "t": a, "k": "k1", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "passed"},
    ]
    _write_records(tmp_path / "run" / "records", lines)
    assert cov.records_dir(tmp_path / "run") == tmp_path / "run" / "records"
    found = cov.instances_launched([tmp_path / "run"])
    shipped = {
        d: sum(r.instances for r in labels if r.arch == "gfx950" and r.direction == d)
        for d in ("fwd", "dgrad", "wgrad")
    }
    assert found == {
        "gfx950": {
            "fwd": [0, shipped["fwd"]],
            "dgrad": [0, shipped["dgrad"]],
            "wgrad": [1, shipped["wgrad"]],
        }
    }


def test_a_launch_is_placed_by_what_its_own_test_built(tmp_path):
    """One kernel name built for two arches in two processes (a host compile
    check and a device test): the launch names the device test's instance."""
    device, host = _test_id("test_a.py"), _test_id("test_b.py")

    def built(test: str, arch: str) -> dict:
        return {
            "e": "built",
            "t": test,
            "k": "k1",
            "algorithm": "implicit_gemm",
            "direction": "fwd",
            "dtype": "fp16",
            "arch": arch,
            "identity": f"{arch}-x-llvm22",
        }

    directory = _write_records(
        tmp_path,
        [
            built(device, "gfx950"),
            {"e": "launched", "t": device, "k": "k1", "arch": "gfx950"},
            {"e": "outcome", "t": device, "r": "passed"},
        ],
    )
    head = {"e": "process", "pid": 2, "os": "linux", "host": "h", "commit": "c"}
    later = [head, built(host, "gfx942"), {"e": "outcome", "t": host, "r": "passed"}]
    (directory / KERNEL_RECORDS_SUBDIR / "2-b.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in later)
    )
    [seen] = cov.read_records([directory], _BUILDERS, _FAMILIES)
    assert set(seen.instances) == {"gfx950-x"}


def test_a_failing_test_proves_nothing(tmp_path):
    a = _test_id("test_a.py")
    lines = [
        {
            "e": "built",
            "t": a,
            "k": "k1",
            "algorithm": "implicit_gemm",
            "direction": "fwd",
        },
        {"e": "launched", "t": a, "k": "k1", "arch": "gfx950"},
        {"e": "outcome", "t": a, "r": "failed"},
    ]
    [seen] = cov.read_records([_write_records(tmp_path, lines)], _BUILDERS, _FAMILIES)
    assert not seen.launched


# ---------------------------------------------------------------------------
# The recorder
# ---------------------------------------------------------------------------


def build_probe(spec, arch):
    """Stands in for a library builder: the frame describe_build reads."""
    from kernels.conv.kernel_identity import KernelIdentity

    identity = KernelIdentity.from_label(
        "fwd-implicit_gemm-fp16-2d-t64x64x16-w1x1-a32x32x16-v1x1x1-mem-default"
        "-wave64-gfx950-llvm22"
    )
    assert identity
    import sys

    return describe_build(sys._getframe())


def test_describe_build_reads_an_identity_from_the_frames():
    described = build_probe(spec=None, arch="gfx950")
    assert described["algorithm"] == "implicit_gemm"
    assert described["direction"] == "fwd"
    assert described["identity"].endswith("-gfx950-llvm22")


def test_the_recorder_restores_what_it_patches_and_keeps_the_ir(tmp_path):
    from rocke.core import ir
    from rocke.core.ir_print import print_ir
    from rocke.runtime import hip_module

    from tests._conv_kernel_records import KernelRecorder

    def kernel_text() -> str:
        return print_ir(ir.IRBuilder("coverage_probe").kernel)

    before = (ir.IRBuilder.__init__, hip_module.Module.get_function)
    plain = kernel_text()
    recorder = KernelRecorder(tmp_path)
    try:
        recorded = kernel_text()
    finally:
        recorder.close()
    assert recorded == plain
    assert (ir.IRBuilder.__init__, hip_module.Module.get_function) == before
    [records] = tmp_path.glob("*.jsonl")
    events = [json.loads(line)["e"] for line in records.read_text().splitlines()]
    assert events == ["process", "built"]


def test_the_recorder_is_off_without_the_variable(monkeypatch):
    from tests._conv_kernel_records import register

    class _Plugins:
        def __init__(self):
            self.registered = []

        def has_plugin(self, name):
            return False

        def register(self, plugin, name):
            self.registered.append(name)

    class _Config:
        pluginmanager = _Plugins()

    config = _Config()
    monkeypatch.delenv("ROCKE_RUN_RECORDS_DIR", raising=False)
    register(config)
    assert config.pluginmanager.registered == []


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("fwd-a-b-wave64-gfx950-llvm22", "fwd-a-b-wave64-gfx950"),
        ("fwd-a-gfx950", "fwd-a-gfx950"),
    ],
)
def test_instance_labels_compare_without_their_llvm_flavor(label, expected):
    assert cov.normalized_label(label) == expected


def test_the_recorder_refuses_a_records_folder_it_cannot_write(monkeypatch, tmp_path):
    from tests._conv_kernel_records import register

    class _Plugins:
        def has_plugin(self, name):
            return False

        def register(self, plugin, name):
            raise AssertionError("registered on an unwritable folder")

    class _Config:
        pluginmanager = _Plugins()

    blocked = tmp_path / "a file, not a folder"
    blocked.write_text("")
    monkeypatch.setenv("ROCKE_RUN_RECORDS_DIR", str(blocked))
    with pytest.raises(pytest.UsageError, match="cannot write the kernel records"):
        register(_Config())


def test_the_report_prints_its_legend_under_the_table():
    cells = [cov.Cell(["t.py"], state="C"), *(cov.Cell() for _ in range(4))]
    text = cov._render_md({_ROWS[0]: cells}, {}, "Conv coverage")
    lines = text.splitlines()
    assert "| C1 | . |" in text
    assert lines[-2:] == list(cov.LEGEND)
    assert "C a CI job runs it" in lines[-2] and "L3 device numeric" in lines[-1]
    assert cov.RECORDS_LEGEND not in text
    cells[0] = cov.Cell(["t.py"], state="C", observed="+")
    observed = cov._render_md({_ROWS[0]: cells}, {}, "Conv coverage")
    assert observed.splitlines()[-1] == cov.RECORDS_LEGEND


def test_check_says_what_it_checked_when_the_map_holds(capsys, declared_files):
    assert cov.main(["check", "--no-ctest"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("conv coverage check: OK: ")
    assert f"{len(DECLARATIONS)} declarations valid" in line
    assert f"(floor {HOLE_FLOOR})" in line
    assert line.endswith("; not compared: ctest: names, holes and floor with a base")


@pytest.fixture
def declared_files(monkeypatch):
    """``check`` over the committed declarations and only the conv test files
    they declare, so these tests do not depend on a file still to be declared."""
    files = cov.conv_test_files()
    declared = {f for c in cov.resolve_claims(DECLARATIONS, files) for f in c.files}
    monkeypatch.setattr(
        cov, "conv_test_files", lambda: [f for f in files if f in declared]
    )


def test_a_ctest_declaration_must_name_a_registered_entry():
    declared = (
        *_DECLARED,
        Covers("ctest:rocke_conv_host", 0, "fwd", "-", "*", "refusal"),
    )
    registered = {"ctest:rocke_conv_host", "ctest:rocke_other"}
    assert _problems(declared=declared) == []  # no registration: not checked
    assert cov.ratchet_problems(_ROWS, _FILES, declared, (_HOLE,), 1, registered) == []
    typo = (*_DECLARED, Covers("ctest:rocke_conv_hots", 0, "fwd", "-", "*", "refusal"))
    [problem] = cov.ratchet_problems(_ROWS, _FILES, typo, (_HOLE,), 1, registered)
    assert "names no registered CTest entry" in problem
    assert "did you mean 'ctest:rocke_conv_host'" in problem


def test_check_validates_ctest_names_against_a_listing(
    tmp_path, capsys, declared_files
):
    names = [d.tests for d in DECLARATIONS if d.tests.startswith("ctest:")]
    assert names, "the committed map declares at least one ctest: entry"
    listing = tmp_path / "listing.json"

    def listed(entries):
        listing.write_text(
            json.dumps({"tests": [{"name": n[len("ctest:") :]} for n in entries]}),
            encoding="utf-8",
        )
        return cov.main(["check", "--listing", str(listing)])

    assert listed(names) == 0
    capsys.readouterr()
    assert listed(names[1:]) == 1
    assert f"declaration {names[0]!r} names no registered CTest entry" in (
        capsys.readouterr().out
    )


_BASE = "HOLES = (Hole('a', 'fwd', 'x', 'why'), Hole('a', 'dgrad', 'x', 'why'))\nHOLE_FLOOR = 2\n"


def test_the_holes_and_the_floor_may_not_exceed_the_base():
    assert cov.declared_ratchet(_BASE) == (2, 2)
    assert cov.declared_ratchet("HOLES = ()\nHOLE_FLOOR = 0\n") == (0, 0)
    assert cov.declared_ratchet("X = 1\n") is None
    assert cov.base_problems(2, 2, _BASE, "base") == []
    assert cov.base_problems(1, 1, _BASE, "base") == []  # closing is fine
    # one edit adds a hole and raises the floor with it: each is caught
    [floor, holes] = cov.base_problems(3, 3, _BASE, "base")
    assert "HOLE_FLOOR is 3, above 2 at base" in floor
    assert "3 holes, more than the 2 at base" in holes
    assert cov.base_problems(3, 2, _BASE, "base")  # a hole over an unchanged floor
    assert cov.base_problems(3, 3, "X = 1\n", "base") == []  # nothing to compare


def test_the_base_declarations_are_read_from_git(tmp_path, monkeypatch):
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    run = lambda *a: subprocess.run(  # noqa: E731
        [git, "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
        check=True,
        capture_output=True,
    )
    run("init", "-q")
    declarations = tmp_path / cov.DECLARATIONS_FILE
    declarations.write_text(_BASE, encoding="utf-8")
    run("add", ".")
    run("commit", "-qm", "base")
    monkeypatch.setattr(cov, "TESTS", tmp_path)
    assert cov.declarations_at("HEAD") == _BASE
    assert cov.declarations_at("no-such-ref") is None
    monkeypatch.setattr(cov, "TESTS", tmp_path / "elsewhere")
    assert cov.declarations_at("HEAD") is None  # not a directory: nothing compared


def test_check_against_a_base_it_cannot_read_says_so(capsys, declared_files):
    assert cov.main(["check", "--no-ctest", "--base", "no-such-ref"]) == 0
    captured = capsys.readouterr()
    assert "not compared with no-such-ref" in captured.err
    assert "holes and floor with a base" in captured.out


def test_check_fails_when_the_working_tree_adds_holes_over_the_base(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        cov, "declarations_at", lambda base: "HOLES = ()\nHOLE_FLOOR = 0\n"
    )
    monkeypatch.setattr(cov, "HOLES", (_HOLE,))
    monkeypatch.setattr(cov, "HOLE_FLOOR", 1)
    monkeypatch.setattr(cov, "ratchet_problems", lambda *a, **k: [])
    assert cov.main(["check", "--no-ctest", "--base", "origin/develop"]) == 1
    out = capsys.readouterr().out
    assert "HOLE_FLOOR is 1, above 0 at origin/develop" in out
    assert "1 holes, more than the 0" in out
