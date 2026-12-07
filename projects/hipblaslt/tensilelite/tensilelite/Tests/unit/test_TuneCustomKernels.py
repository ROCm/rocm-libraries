# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the custom kernel tuning runner, python -m tensilelite.TuneCustomKernels."""

import copy
from pathlib import Path

import pytest
import yaml

from tensilelite import LibraryIO, TuneCustomKernels
from tensilelite.Common.GlobalParameters import defaultAnalysisParameters, libraryLogicTypeOverrides


pytestmark = pytest.mark.unit

_CUSTOM_DIR = Path(__file__).resolve().parents[1] / "custom"

_PROBLEM_TYPE = {"OperationType": "GEMM", "DataType": "h", "TransposeA": True, "TransposeB": False}


def _group(kernel, sizes=([64, 64, 1, 64],)):
    return {
        "ForkParameters": [{"CustomKernel": [{"name": kernel}]}],
        "BenchmarkFinalParameters": [
            {"ProblemSizes": [{"Exact": list(size)} for size in sizes]},
            {"BiasTypeArgs": ["h"]},
        ],
    }


def _config(*groups):
    return {
        "TestParameters": {"marks": ["skip-gfx942"]},
        "GlobalParameters": {"SyncsPerBenchmark": 0, "NumElementsToValidate": -1, "Device": 0},
        "BenchmarkProblems": [[copy.deepcopy(_PROBLEM_TYPE), *groups]],
    }


def _sizes(group):
    return next(e["ProblemSizes"] for e in group["BenchmarkFinalParameters"] if "ProblemSizes" in e)


_LOGIC = {"ScheduleName": "gfx950", "ArchitectureName": "gfx950", "LibraryType": "GridBased"}


def test_tuning_config_times_every_kernel_of_every_config_and_runs_library_logic():
    configs = [("a.yaml", _config(_group("kernel_a"))), ("b.yaml", _config(_group("kernel_b")))]
    before = copy.deepcopy(configs)

    tuning = TuneCustomKernels.tuningConfig(configs, _LOGIC)

    assert list(tuning) == ["GlobalParameters", "BenchmarkProblems", "LibraryLogic"]
    assert tuning["GlobalParameters"] == {
        "NumElementsToValidate": -1,
        "Device": 0,
        "SyncsPerBenchmark": 1,
        "NumWarmups": 20,
        "EnqueuesPerSync": 20,
        "RotatingBufferSize": 512,
        "CSVExportWinner": True,
        "CSVMergeSameProblemID": True,
        "UseEffLike": False,
    }
    assert tuning["BenchmarkProblems"] == [
        configs[0][1]["BenchmarkProblems"][0],
        configs[1][1]["BenchmarkProblems"][0],
    ]
    assert tuning["LibraryLogic"] == _LOGIC
    assert configs == before


def test_tuning_config_replaces_the_sizes_of_every_group():
    configs = [
        ("a.yaml", _config(_group("kernel_a"), _group("kernel_a2"))),
        ("b.yaml", _config(_group("kernel_b"))),
    ]
    before = copy.deepcopy(configs)
    sizes = [{"Exact": [51200, 2, 1, 5120]}, {"Exact": [2, 51200, 1, 5120]}]

    tuning = TuneCustomKernels.tuningConfig(configs, _LOGIC, sizes)

    groups = [group for problem in tuning["BenchmarkProblems"] for group in problem[1:]]
    assert [_sizes(group) for group in groups] == [sizes] * 3
    assert all(group["BenchmarkFinalParameters"][1] == {"BiasTypeArgs": ["h"]} for group in groups)
    assert configs == before


def test_tuning_config_refuses_configs_with_different_global_parameters():
    other = _config(_group("kernel_b"))
    other["GlobalParameters"]["NumElementsToValidate"] = 128
    other["GlobalParameters"]["DataInitTypeA"] = 3

    with pytest.raises(ValueError, match=r"b.yaml and a.yaml .*\(DataInitTypeA, NumElementsToValidate\)"):
        TuneCustomKernels.tuningConfig([("a.yaml", _config(_group("kernel_a"))), ("b.yaml", other)], _LOGIC)


def test_tuning_config_refuses_a_group_without_sizes_to_replace():
    group = _group("kernel_a")
    group["BenchmarkFinalParameters"] = [{"BiasTypeArgs": ["h"]}]

    with pytest.raises(ValueError, match="a.yaml: a problem size group has no ProblemSizes"):
        TuneCustomKernels.tuningConfig([("a.yaml", _config(group))], _LOGIC, [{"Exact": [1, 1, 1, 1]}])


@pytest.mark.parametrize(
    "config",
    [{"GlobalParameters": {}}, [{"MinimumRequiredVersion": "5.0.0"}, "gfx950"]],
    ids=["no-benchmark-problems", "logic-file"],
)
def test_tuning_config_refuses_anything_but_a_config(config):
    with pytest.raises(ValueError, match="b.yaml is not a TensileLite config with BenchmarkProblems"):
        TuneCustomKernels.tuningConfig([("a.yaml", _config(_group("kernel_a"))), ("b.yaml", config)], _LOGIC)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        pytest.param(
            {"architecture": "gfx942"},
            {"ScheduleName": "aquavanjaram", "ArchitectureName": "gfx942", "LibraryType": "GridBased"},
            id="schedule-named-after-logic-directory",
        ),
        pytest.param(
            {"architecture": "gfx950", "deviceNames": ["Device 75a0"], "libraryType": "Equality"},
            {
                "ScheduleName": "gfx950",
                "ArchitectureName": "gfx950",
                "LibraryType": "Equality",
                "DeviceNames": ["Device 75a0"],
            },
            id="device-names-and-type",
        ),
        pytest.param(
            {"architecture": "gfx1201", "scheduleName": "custom_schedule"},
            {"ScheduleName": "custom_schedule", "ArchitectureName": "gfx1201", "LibraryType": "GridBased"},
            id="explicit-schedule",
        ),
    ],
)
def test_library_logic_section(arguments, expected):
    section = TuneCustomKernels.libraryLogicSection(**arguments)

    assert section == expected
    # LibraryLogic.main rejects unknown keys and values of another type.
    for key, value in section.items():
        assert key in defaultAnalysisParameters
        assert type(value) in libraryLogicTypeOverrides.get(key, {type(defaultAnalysisParameters[key])})


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        pytest.param({"architecture": "gfx9500"}, "unknown architecture 'gfx9500'", id="typo"),
        pytest.param({"architecture": "gfx950:xnack-"}, "unknown architecture", id="target-id"),
        pytest.param({"architecture": "all"}, "unknown architecture", id="all"),
        pytest.param({"architecture": "gfx950", "libraryType": "Exact"}, "unknown library type", id="type"),
    ],
)
def test_library_logic_section_refuses_unknown_names(arguments, message):
    with pytest.raises(ValueError, match=message):
        TuneCustomKernels.libraryLogicSection(**arguments)


_EXACT_LOGIC = [
    [[51200, 2, 1, 5120, 51200, 51200, 5120, 5120], [0, 22893.5]],
    [[28672, 1, 1, 4096, 28672, 28672, 4096, 4096], [2, 10837.9]],
]
_EXACT_SIZES = [{"Exact": size} for size, _ in _EXACT_LOGIC]


def test_problem_sizes_from_dict_format_logic(tmp_path):
    logic = tmp_path / "logic.yaml"
    logic.write_text(yaml.safe_dump({"ScheduleName": "gfx950", "ExactLogic": _EXACT_LOGIC}))

    assert TuneCustomKernels.problemSizesFromLogic(logic) == _EXACT_SIZES


def test_problem_sizes_from_list_format_logic(tmp_path):
    logic = tmp_path / "logic.yaml"
    entries = [{"MinimumRequiredVersion": "5.0.0"}, "gfx950", "gfx950", ["Device 75a0"], {}, [], [0, 1]]
    logic.write_text(yaml.safe_dump([*entries, _EXACT_LOGIC, None, None, "DeviceEfficiency", "Equality"]))

    assert TuneCustomKernels.problemSizesFromLogic(logic) == _EXACT_SIZES


@pytest.mark.parametrize(
    "content",
    [
        pytest.param({"ScheduleName": "gfx950", "LibraryType": "Prediction"}, id="no-exact-logic"),
        pytest.param([{"Exact": [1, 1, 1, 1]}], id="sizes-file"),
    ],
)
def test_problem_sizes_from_logic_refuses_other_files(tmp_path, content):
    path = tmp_path / "not_logic.yaml"
    path.write_text(yaml.safe_dump(content))

    with pytest.raises(ValueError, match="is not a library logic file with ExactLogic sizes"):
        TuneCustomKernels.problemSizesFromLogic(path)


def test_read_problem_sizes(tmp_path):
    path = tmp_path / "sizes.yaml"
    path.write_text("- Exact: [51200, 2, 1, 5120]\n- Range: [[64, 64, 256], 0, [1], [256]]\n")

    assert TuneCustomKernels.readProblemSizes(path) == [
        {"Exact": [51200, 2, 1, 5120]},
        {"Range": [[64, 64, 256], 0, [1], [256]]},
    ]


@pytest.mark.parametrize("content", ["[]\n", "ProblemSizes: []\n"], ids=["empty", "mapping"])
def test_read_problem_sizes_refuses_anything_but_a_list(tmp_path, content):
    path = tmp_path / "sizes.yaml"
    path.write_text(content)

    with pytest.raises(ValueError, match="must hold a list of ProblemSizes entries"):
        TuneCustomKernels.readProblemSizes(path)


def _write_configs(tmp_path, *configs):
    paths = []
    for index, config in enumerate(configs):
        path = tmp_path / f"custom_{index}.yaml"
        path.write_text(yaml.safe_dump(config))
        paths.append(str(path))
    return paths


def test_main_writes_the_tuning_config_and_passes_the_rest_to_tensile(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(TuneCustomKernels.run, "main", lambda argv: calls.append(argv) or 0)
    configs = _write_configs(tmp_path, _config(_group("kernel_a")), _config(_group("kernel_b")))
    sizes = tmp_path / "sizes.yaml"
    sizes.write_text("- Exact: [51200, 2, 1, 5120]\n")
    output = tmp_path / "tune"

    status = TuneCustomKernels.main([
        *configs, str(output), "--architecture", "gfx950", "--device-names", "Device 75a0",
        "--problem-sizes", str(sizes), "--", "--global-parameters", "SyncsPerBenchmark=10",
    ])

    configPath = str(output / TuneCustomKernels.TUNING_CONFIG_NAME)
    assert status == 0
    assert calls == [[configPath, str(output), "--global-parameters", "SyncsPerBenchmark=10"]]
    written = LibraryIO.readYAML(configPath)
    assert written["GlobalParameters"]["SyncsPerBenchmark"] == 1
    assert written["LibraryLogic"] == {
        "ScheduleName": "gfx950",
        "ArchitectureName": "gfx950",
        "LibraryType": "GridBased",
        "DeviceNames": ["Device 75a0"],
    }
    groups = [problem[1] for problem in written["BenchmarkProblems"]]
    assert [group["ForkParameters"][0]["CustomKernel"][0]["name"] for group in groups] == ["kernel_a", "kernel_b"]
    assert [_sizes(group) for group in groups] == [[{"Exact": [51200, 2, 1, 5120]}]] * 2


def test_main_config_only_does_not_run_tensile(tmp_path, monkeypatch):
    monkeypatch.setattr(TuneCustomKernels.run, "main", lambda argv: pytest.fail("ran Tensile"))
    output = tmp_path / "tune"

    status = TuneCustomKernels.main([
        *_write_configs(tmp_path, _config(_group("kernel_a"))), str(output),
        "--architecture", "gfx942", "--config-only",
    ])

    assert status == 0
    written = LibraryIO.readYAML(output / TuneCustomKernels.TUNING_CONFIG_NAME)
    assert written["LibraryLogic"]["ScheduleName"] == "aquavanjaram"


def test_main_reports_a_config_problem_as_a_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(TuneCustomKernels.run, "main", lambda argv: pytest.fail("ran Tensile"))
    other = _config(_group("kernel_b"))
    other["GlobalParameters"]["Device"] = 1
    configs = _write_configs(tmp_path, _config(_group("kernel_a")), other)

    with pytest.raises(SystemExit) as excinfo:
        TuneCustomKernels.main([*configs, str(tmp_path / "tune"), "--architecture", "gfx950"])

    assert excinfo.value.code == 2
    assert "set different GlobalParameters (Device); tune them separately" in capsys.readouterr().err
    assert not (tmp_path / "tune").exists()


def test_skinny_mxfp8_forks_make_one_tuning_config(tmp_path):
    forks = sorted(_CUSTOM_DIR.glob("custom_skinny_mxfp8_tn_sel*.yaml"))
    logic = tmp_path / "logic.yaml"
    logic.write_text(yaml.safe_dump({"ExactLogic": _EXACT_LOGIC}))

    status = TuneCustomKernels.main([
        *map(str, forks), str(tmp_path / "tune"), "--architecture", "gfx950",
        "--device-names", "Device 75a0", "--library-type", "Equality",
        "--problem-sizes-from-logic", str(logic), "--config-only",
    ])

    assert status == 0
    written = LibraryIO.readYAML(tmp_path / "tune" / TuneCustomKernels.TUNING_CONFIG_NAME)
    kernels = [
        fork["CustomKernel"][0]["name"]
        for problem in written["BenchmarkProblems"]
        for fork in problem[1]["ForkParameters"]
        if "CustomKernel" in fork
    ]
    assert len(forks) == 5
    assert len(set(kernels)) == 5
    assert all(_sizes(problem[1]) == _EXACT_SIZES for problem in written["BenchmarkProblems"])
