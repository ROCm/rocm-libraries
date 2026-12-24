# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from geko.bench.log import ADAPTIVE_ROW_KEYS
from geko.library import Library, LibraryCollection
from geko.library.library import SUPPORTED_INITIALIZATIONS


@pytest.fixture(autouse=True)
def _tensilelite_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the parameter-based trim key even if an earlier test imported TensileLite."""
    for mod in (
        "tensilelite.Common.GlobalParameters",
        "tensilelite.ExecutionPolicy",
        "tensilelite.SolutionStructs.Naming",
    ):
        monkeypatch.setitem(sys.modules, mod, None)


def _mk_lib(problem_overrides=None, sizes=None, solutions=None, name="lib.yaml") -> Library:
    problem = {
        "TransposeA": 0,
        "TransposeB": 1,
        "DataType": 4,
        "DestDataType": 4,
        "ComputeDataType": 0,
        "UseScaleAB": "Scalar",
        "HighPrecisionAccumulate": 1,
    }
    if problem_overrides:
        problem.update(problem_overrides)

    if solutions is None:
        solutions = [
            {
                "SolutionIndex": 0,
                "StaggerU": 0,
                "BaseName": "foo_UserArgs",
                "KernelNameMin": "bar_UserArgs",
                "SolutionNameMin": "baz_UserArgs",
            }
        ]
    if sizes is None:
        sizes = [[[16, 32, 1, 64], [0, 200.0]]]

    data = [
        None,
        None,
        "gfx950",
        None,
        problem,
        solutions,
        [2, 3, 0, 1],
        sizes,
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    return Library(data, name)


def test_create_bench_input_rejects_invalid_initialization(tmp_path: Path) -> None:
    lib = _mk_lib()
    with pytest.raises(ValueError, match="Must be on of"):
        lib.create_bench_input(tmp_path, initialization="not_valid")


def test_create_bench_input_generates_bench_and_verify(tmp_path: Path) -> None:
    lib = _mk_lib()
    bench_file, verify_file = lib.create_bench_input(
        tmp_path,
        verify=True,
        initialization=SUPPORTED_INITIALIZATIONS[0],
        duration=0.01,
    )
    assert Path(bench_file).is_file()
    assert verify_file is not None
    assert Path(verify_file).is_file()


def test_create_bench_input_adaptive_by_default_and_verify_has_no_adaptive_keys(tmp_path: Path) -> None:
    lib = _mk_lib()
    bench_file, verify_file = lib.create_bench_input(tmp_path, verify=True, duration=0.5)
    bench_rows = yaml.safe_load(Path(bench_file).read_text())
    assert bench_rows[0]["adaptive"] is True
    assert bench_rows[0]["measure_time"] == pytest.approx(500.0)
    assert "iters" in bench_rows[0]

    verify_rows = yaml.safe_load(Path(verify_file).read_text())
    assert verify_rows[0]["iters"] == 1
    assert verify_rows[0]["cold_iters"] == 0
    for key in ADAPTIVE_ROW_KEYS:
        assert key not in verify_rows[0]


def test_create_bench_input_non_adaptive_has_no_adaptive_keys(tmp_path: Path) -> None:
    lib = _mk_lib()
    bench_file, _ = lib.create_bench_input(tmp_path, verify=False, duration=0.5, adaptive=False)
    rows = yaml.safe_load(Path(bench_file).read_text())
    for key in ADAPTIVE_ROW_KEYS:
        assert key not in rows[0]
    assert "iters" in rows[0]


def test_create_bench_input_no_compute_dtype_path(tmp_path: Path) -> None:
    lib = _mk_lib(problem_overrides={"DataType": 5, "DestDataType": 5})
    # Remove ComputeDataType to exercise fallback path.
    del lib.problem["ComputeDataType"]
    bench_file, verify_file = lib.create_bench_input(tmp_path, verify=False, initialization="rand_int")
    assert Path(bench_file).is_file()
    assert verify_file is None


def test_create_bench_input_mx_block_uses_arch_mx_scale(tmp_path: Path) -> None:
    lib = _mk_lib(problem_overrides={"MXBlockA": 32, "MXBlockB": 32})
    bench_file, _ = lib.create_bench_input(tmp_path, verify=False)
    gemms = yaml.safe_load(Path(bench_file).read_text())
    assert gemms[0]["scaleA"] == 1001  # gfx950 mx_scale
    assert gemms[0]["scaleB"] == 1001


def test_create_bench_input_mx_block_unknown_arch_uses_canonical_scale(tmp_path: Path) -> None:
    lib = _mk_lib(problem_overrides={"MXBlockA": 32, "MXBlockB": 32})
    lib.data[2] = "gfx_unknown"
    bench_file, _ = lib.create_bench_input(tmp_path, verify=False)
    gemms = yaml.safe_load(Path(bench_file).read_text())
    assert gemms[0]["scaleA"] == 3
    assert gemms[0]["scaleB"] == 3


def test_add_epilogues_updates_solution_names() -> None:
    lib = _mk_lib(problem_overrides={"DataType": 11, "DestDataType": 11, "UseScaleAB": "Vector"})
    lib.add_epilogues()
    assert lib.problem["Activation"] is True
    assert "BiasDataTypeList" in lib.problem
    assert "Bias" in lib.solutions[0]["BaseName"]


def _mk_i8_lib(compute=0, base="Cijk_Ailk_Bljk_I8II_BH_UserArgs_MT64x64") -> Library:
    # Shipped int8 libraries carry an empty (off) UseScaleAB.
    overrides = {"DataType": 8, "DestDataType": 8, "ComputeDataType": compute, "UseScaleAB": ""}
    solutions = [{"SolutionIndex": 0, "StaggerU": 0, "BaseName": base}]
    lib = _mk_lib(problem_overrides=overrides, solutions=solutions)
    if compute is None:
        del lib.problem["ComputeDataType"]
    return lib


def test_add_epilogues_i8_float_compute_has_bias() -> None:
    lib = _mk_i8_lib(compute=0)
    lib.add_epilogues()
    assert lib.problem["UseBias"] == 1
    assert lib.problem["BiasDataTypeList"] == [0]
    assert lib.solutions[0]["BaseName"] == "Cijk_Ailk_Bljk_I8II_BH_BiasS_HAS_SAV_UserArgs_MT64x64"
    assert lib.problem["UseScaleAB"] == ""


@pytest.mark.parametrize("compute", [6, None])
def test_add_epilogues_i8_int_or_missing_compute_has_no_bias(compute) -> None:
    lib = _mk_i8_lib(compute=compute)
    lib.add_epilogues()
    assert lib.problem["UseBias"] == 0
    assert lib.problem["BiasDataTypeList"] == []
    # TensileLite tags the activation with the compute type: int32 -> HAI.
    assert lib.solutions[0]["BaseName"] == "Cijk_Ailk_Bljk_I8II_BH_HAI_SAV_UserArgs_MT64x64"


def test_add_epilogues_replaces_stale_has_tag_with_hai() -> None:
    lib = _mk_i8_lib(compute=6, base="Cijk_I8II_BH_HAS_SAV_UserArgs_MT64x64")
    lib.add_epilogues()
    assert lib.solutions[0]["BaseName"] == "Cijk_I8II_BH_HAI_SAV_UserArgs_MT64x64"


def test_add_epilogues_strips_stale_int_bias_tag() -> None:
    lib = _mk_i8_lib(compute=0, base="Cijk_I8II_BH_BiasI_UserArgs_MT64x64")
    lib.add_epilogues()
    assert lib.solutions[0]["BaseName"] == "Cijk_I8II_BH_BiasS_HAS_SAV_UserArgs_MT64x64"


def test_add_epilogues_i8_name_update_is_idempotent() -> None:
    lib = _mk_i8_lib(compute=0)
    lib.add_epilogues()
    once = lib.solutions[0]["BaseName"]
    lib.add_epilogues()
    assert lib.solutions[0]["BaseName"] == once


def test_add_epilogues_switches_activation_func_call_off() -> None:
    names = {
        key: f"Cijk_BBS_BH_UserArgs_MT64x64_LDSB0_AFC1_AG0_{key}"
        for key in ("BaseName", "KernelNameMin", "SolutionNameMin")
    }
    solutions = [{"SolutionIndex": 0, "StaggerU": 0, "ActivationFuncCall": True, **names}]
    lib = _mk_lib(problem_overrides={"DataType": 7, "DestDataType": 7}, solutions=solutions)
    lib.add_epilogues()
    sol = lib.solutions[0]
    assert sol["ActivationFuncCall"] is False
    for key in names:
        assert "_AFC0_" in sol[key] and "_AFC1_" not in sol[key]


# BBS ProblemType as TensileLite writes it when tuned with the epilogues geko adds.
_BBS_WITH_EPILOGUES = {
    "DataType": 7,
    "DestDataType": 7,
    "Activation": True,
    "ActivationType": "hipblaslt_all",
    "UseBias": 1,
    "BiasDataTypeList": [0, 7],
    "UseScaleAlphaVec": 1,
}


@pytest.mark.parametrize(
    "problem",
    [
        pytest.param({"DataType": 7, "DestDataType": 7}, id="tuned-without-epilogues"),
        pytest.param({**_BBS_WITH_EPILOGUES, "BiasDataTypeList": [7]}, id="different-bias-list"),
        pytest.param({**_BBS_WITH_EPILOGUES, "UseScaleAlphaVec": 0}, id="no-scale-alpha-vec"),
    ],
)
def test_add_epilogues_blanks_generated_custom_kernel_name_when_problem_changes(problem) -> None:
    generated = {"name": "Cijk_BBS_BH_UserArgs_MT64x64_LDSB0_AFC1_AG0_", "generated": True, "args": []}
    handwritten = {"name": "Cijk_HandwrittenKernel"}
    solutions = [
        {"SolutionIndex": 0, "StaggerU": 0, "BaseName": "a_UserArgs", "CustomKernel": deepcopy(generated)},
        {"SolutionIndex": 1, "StaggerU": 0, "BaseName": "b_UserArgs", "CustomKernel": deepcopy(handwritten)},
    ]
    lib = _mk_lib(problem_overrides=problem, solutions=solutions)
    lib.add_epilogues()
    assert lib.solutions[0]["CustomKernel"] == {**generated, "name": ""}
    assert lib.solutions[1]["CustomKernel"] == handwritten


def test_add_epilogues_keeps_generated_custom_kernel_when_problem_unchanged() -> None:
    generated = {
        "name": "Cijk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64_LDSB0_AFC1_AG0_",
        "generated": True,
        "args": [],
        "grid": "PersistentWithBatch",
    }
    handwritten = {"name": "Cijk_HandwrittenKernel_AFC1_"}
    solutions = [
        {"SolutionIndex": 0, "StaggerU": 0, "BaseName": "a_UserArgs", "CustomKernel": deepcopy(generated)},
        {"SolutionIndex": 1, "StaggerU": 0, "BaseName": "b_UserArgs", "CustomKernel": deepcopy(handwritten)},
    ]
    lib = _mk_lib(problem_overrides=_BBS_WITH_EPILOGUES, solutions=solutions)
    lib.add_epilogues()
    assert lib.solutions[0]["CustomKernel"] == {
        **generated,
        "name": "Cijk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x64_LDSB0_AFC0_AG0_",
    }
    assert lib.solutions[1]["CustomKernel"] == handwritten


@pytest.mark.parametrize("placeholder", [-1, None])
def test_add_epilogues_keeps_non_dict_custom_kernel(placeholder) -> None:
    solutions = [{"SolutionIndex": 0, "StaggerU": 0, "BaseName": "a_UserArgs", "CustomKernel": placeholder}]
    lib = _mk_lib(problem_overrides={"DataType": 7, "DestDataType": 7}, solutions=solutions)
    lib.add_epilogues()
    assert lib.solutions[0]["CustomKernel"] == placeholder


def test_create_bench_input_i8_forces_rand_int(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lib = _mk_i8_lib(compute=0)
    with caplog.at_level("WARNING"):
        bench_file, _ = lib.create_bench_input(tmp_path, verify=False, initialization="trig_float")
    assert any("rand_int" in rec.getMessage() for rec in caplog.records)
    gemms = yaml.safe_load(Path(bench_file).read_text())
    assert gemms[0]["initialization"] == "rand_int"
    assert gemms[0]["a_type"] == "i8_r"
    assert gemms[0]["compute_type"] == "c_f32_r"


def test_trim_removes_duplicate_size_entries() -> None:
    sols = [
        {"SolutionIndex": 0, "StaggerU": 0},
        {"SolutionIndex": 1, "StaggerU": 0},
    ]
    sizes = [
        [[16, 16, 1, 16], [0, 50.0]],
        [[16, 16, 1, 16], [1, 100.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert len(lib.sizes) == 1
    assert len(lib.solutions) == 1
    assert lib.sizes[0][1][0] == 0


def test_trim_merges_identical_solutions() -> None:
    """Solutions with the same parameters (ignoring SolutionIndex) are merged."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64, "MacroTile0": 128, "MacroTile1": 128},
        {"SolutionIndex": 1, "DepthU": 64, "MacroTile0": 128, "MacroTile1": 128},
        {"SolutionIndex": 2, "DepthU": 128, "MacroTile0": 256, "MacroTile1": 256},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 100.0]],
        [[32, 32, 1, 64], [1, 200.0]],
        [[64, 64, 1, 128], [2, 300.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert len(lib.solutions) == 2
    assert [s[1][0] for s in lib.sizes] == [0, 0, 1]
    assert [s["SolutionIndex"] for s in lib.solutions] == [0, 1]


def test_trim_keeps_unique_solutions() -> None:
    """When all solutions are unique, nothing is removed."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64},
        {"SolutionIndex": 1, "DepthU": 128},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 100.0]],
        [[32, 32, 1, 64], [1, 200.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert len(lib.solutions) == 2
    assert [s[1][0] for s in lib.sizes] == [0, 1]


def test_trim_merge_ignores_bookkeeping_keys() -> None:
    """SolutionNameMin, KernelNameMin, BaseName differences don't prevent dedup."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64, "SolutionNameMin": "name_a", "KernelNameMin": "kern_a"},
        {"SolutionIndex": 1, "DepthU": 64, "SolutionNameMin": "name_b", "KernelNameMin": "kern_b"},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 100.0]],
        [[32, 32, 1, 64], [1, 200.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert len(lib.solutions) == 1
    assert [s[1][0] for s in lib.sizes] == [0, 0]


def test_trim_merge_fills_library_defaults() -> None:
    """A solution that spells out a library default equals one that omits it."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64},
        {"SolutionIndex": 1, "DepthU": 64, "WorkGroupMapping": 8},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 100.0]],
        [[32, 32, 1, 64], [1, 200.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.default_solution = {"WorkGroupMapping": 8}
    lib.trim()
    assert len(lib.solutions) == 1


def test_trim_merge_uses_tensile_name_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """With TensileLite the key is the solution name, whatever else differs."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64},
        {"SolutionIndex": 1, "DepthU": 128},
        {"SolutionIndex": 2, "DepthU": 256},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 100.0]],
        [[32, 32, 1, 64], [1, 200.0]],
        [[64, 64, 1, 64], [2, 300.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    monkeypatch.setattr(Library, "_solution_keyer", lambda self: lambda sol: sol["DepthU"] < 200)
    lib.trim()
    assert len(lib.solutions) == 2
    assert [s[1][0] for s in lib.sizes] == [0, 0, 1]


def test_trim_drops_unused_solutions_and_merges_duplicates() -> None:
    """Unused solutions are dropped before duplicates are merged."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 32},
        {"SolutionIndex": 1, "DepthU": 64},
        {"SolutionIndex": 2, "DepthU": 64},
    ]
    sizes = [
        [[16, 16, 1, 64], [1, 100.0]],
        [[32, 32, 1, 64], [2, 200.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert [s["DepthU"] for s in lib.solutions] == [64]
    assert [s[1][0] for s in lib.sizes] == [0, 0]


def test_trim_deduplicates_solutions_after_size_dedup() -> None:
    """Duplicate sizes pointing at duplicate solutions collapse to one size and one solution."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64},
        {"SolutionIndex": 1, "DepthU": 64},
        {"SolutionIndex": 2, "DepthU": 128},
    ]
    sizes = [
        [[16, 16, 1, 64], [0, 50.0]],
        [[16, 16, 1, 64], [1, 100.0]],
        [[32, 32, 1, 128], [2, 300.0]],
    ]
    lib = _mk_lib(solutions=sols, sizes=sizes)
    lib.trim()
    assert len(lib.solutions) == 2
    assert len(lib.sizes) == 2


def test_trim_without_sizes_only_deduplicates_solutions() -> None:
    """With sizes None nothing is dropped as unused; duplicate solutions are merged."""
    sols = [
        {"SolutionIndex": 0, "DepthU": 64},
        {"SolutionIndex": 1, "DepthU": 64},
        {"SolutionIndex": 2, "DepthU": 128},
    ]
    lib = _mk_lib(solutions=sols)
    lib.data[7] = None
    lib.trim()
    assert [s["DepthU"] for s in lib.solutions] == [64, 128]
    assert [s["SolutionIndex"] for s in lib.solutions] == [0, 1]
    assert lib.sizes is None


def test_library_setters_validate_types() -> None:

    lib = _mk_lib()
    with pytest.raises(TypeError, match="Must be a list"):
        lib.solutions = "bad"
    with pytest.raises(TypeError, match="Must be a list"):
        lib.order = "bad"
    with pytest.raises(TypeError, match="Must be a list"):
        lib.sizes = "bad"
    with pytest.raises(TypeError, match="Must be a string"):
        lib.metric = 1
    with pytest.raises(TypeError, match="Must be a string"):
        lib.type = 1


def test_library_collection_validation_and_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _mk_lib()

    with pytest.raises(TypeError, match="type 'list'"):
        LibraryCollection(libs="bad")
    with pytest.raises(TypeError, match="type 'Library'"):
        LibraryCollection(libs=["bad"])

    c = LibraryCollection([lib])
    assert len(c) == 1
    assert c[0] is lib
    assert list(iter(c))[0] is lib

    with pytest.raises(ValueError, match="type 'Library'"):
        c.append("bad")

    called = {"add": 0, "bench": 0, "trim": 0, "dump": 0}

    monkeypatch.setattr(lib, "add_epilogues", lambda: called.__setitem__("add", called["add"] + 1))
    monkeypatch.setattr(
        lib,
        "create_bench_input",
        lambda *_a, **_k: called.__setitem__("bench", called["bench"] + 1),
    )
    monkeypatch.setattr(lib, "trim", lambda: called.__setitem__("trim", called["trim"] + 1))

    def _fake_parallel(fn, seq):
        for item in seq:
            fn(item)
        return []

    monkeypatch.setattr("geko.library.library.parallel_for", _fake_parallel)
    monkeypatch.setattr(lib, "dump", lambda _out: called.__setitem__("dump", called["dump"] + 1))

    c.add_epilogues()
    c.create_bench_input(tmp_path)
    c.trim()
    c.dump(tmp_path)

    assert called == {"add": 1, "bench": 1, "trim": 1, "dump": 1}


def test_dict_library_supports_property_access_and_dump(tmp_path: Path) -> None:
    data = {
        "ArchitectureName": "gfx950",
        "ProblemType": {"TransposeA": 0, "TransposeB": 1, "DataType": 4, "DestDataType": 4},
        "DefaultSolution": {"StaggerU": 0},
        "Solutions": [{"SolutionIndex": 0, "StaggerU": 0}],
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[16, 32, 1, 64], [0, 200.0]]],
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": "Equality",
    }

    lib = Library(data, "dict_lib.yaml")
    assert lib.format == "dict"
    assert lib.arch == "gfx950"
    assert lib.problem["DataType"] == 4
    assert lib.solutions[0]["SolutionIndex"] == 0
    assert lib.order == [2, 3, 0, 1]
    assert lib.sizes == [[[16, 32, 1, 64], [0, 200.0]]]
    assert lib.metric == "DeviceEfficiency"
    assert lib.type == "Equality"

    lib.solutions = [{"SolutionIndex": 1, "StaggerU": 1}]
    lib.order = [1, 0, 2, 3]
    lib.sizes = [[[8, 8, 1, 8], [1, 100.0]]]
    lib.metric = "OtherMetric"
    lib.type = "GridBased"

    out_dir = tmp_path / "out"
    lib.dump(out_dir)
    dumped = yaml.safe_load((out_dir / "dict_lib.yaml").read_text())
    assert dumped["Solutions"][0]["SolutionIndex"] == 1
    assert dumped["IndexOrder"] == [1, 0, 2, 3]
    assert dumped["ExactLogic"] == [[[8, 8, 1, 8], [1, 100.0]]]
    assert dumped["PerfMetric"] == "OtherMetric"
    assert dumped["LibraryType"] == "GridBased"


@pytest.mark.parametrize("version", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("with_uid", [False, True])
@pytest.mark.parametrize("logic_format", ["dict", "list"])
def test_dump_orders_only_dict_format_without_mutating_input(
    tmp_path: Path, version, with_uid, logic_format
) -> None:
    """Writing changes only dict-format key order, preserving all solution values."""
    solution = {
        "tailLoopOptB": 1,
        "SolutionNameMin": "solution",
        "InternalSupportParams": {"UseUniversalArgs": True, "PersistentLoopArgsVersion": 0},
        "KernelNameMin": "kernel",
        "SolutionIndex": 0,
        "ActivationFuncCall": False,
    }
    if version is not None:
        solution["InternalSupportParams"]["KernArgsVersion"] = version
    if with_uid:
        solution["SolutionUID"] = "uid"
    if logic_format == "list":
        lib = _mk_lib(solutions=[solution])
    else:
        lib = Library({
            "ArchitectureName": "gfx950", "ProblemType": {}, "DefaultSolution": {},
            "Solutions": [solution], "LibraryType": "Equality",
        }, "lib.yaml")
    before = deepcopy(lib.data)
    solutions = lib.solutions
    original_keys = list(solution)
    original_support_keys = list(solution["InternalSupportParams"])

    lib.dump(tmp_path)

    dumped = yaml.safe_load((tmp_path / "lib.yaml").read_text())
    assert dumped == before
    assert lib.data == before
    assert lib.solutions is solutions
    assert lib.solutions[0] is solution
    assert list(solution) == original_keys
    assert list(solution["InternalSupportParams"]) == original_support_keys
    written = dumped[5][0] if logic_format == "list" else dumped["Solutions"][0]
    if logic_format == "list":
        assert list(written) == original_keys
        assert list(written["InternalSupportParams"]) == original_support_keys
    else:
        lead = ["SolutionIndex"] + (["SolutionUID"] if with_uid else [])
        lead += ["KernelNameMin", "SolutionNameMin"]
        assert list(written) == lead + sorted(set(written) - set(lead))
        assert list(written["InternalSupportParams"]) == sorted(original_support_keys)


@pytest.mark.parametrize(
    "schedule_name,arch,expected",
    [
        ("gfx1250-strict", "gfx1250-strict", "gfx1250-strict"),
        ("gfx1250", "gfx1250", "gfx1250"),
        ("aquavanjaram", "gfx942", "gfx942"),
        (None, "gfx950", "gfx950"),
    ],
)
def test_schedule_is_an_architecture_create_library_accepts(schedule_name, arch, expected) -> None:
    lib = _mk_lib()
    lib.data[1] = schedule_name
    lib.data[2] = arch
    assert lib.schedule == expected


def test_schedule_rejects_retired_gfx1250v0_logic() -> None:
    """Old A0 logic would otherwise be built into the gfx1250 (B0) library."""
    lib = _mk_lib()
    lib.data[1] = "gfx1250v0"
    lib.data[2] = "gfx1250"
    with pytest.raises(ValueError, match="gfx1250-strict"):
        lib.schedule
