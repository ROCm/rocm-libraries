# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DIRECT_STORE_EPILOGUE adds a DirectStoreEpilogue twin of every eligible gfx950 MXFP8 subtile MI group."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import yaml

from geko.config_generator.output_writer import TuningConfigWriter
from tests.config_generator.test_subtile_shipped_space import _subtile_space
from tests.config_generator.test_swizzle_depthu_prune import _design

SIZE = (1152, 32, 1, 5120)
KEY = "DirectStoreEpilogue"

# Name, input-config keys and swizzled-A flag of the scale layouts the twins must cover.
CASES = {
    "1001": ({}, False),
    "1020": ({"MX_A_2D": True}, False),
    "1001_swizzle_a": ({}, True),
}


def _space(tmp_path: Path, name: str, extra_config: Optional[Dict[str, Any]] = None, swizzle_a: bool = False):
    """Fork parameters of the subtile space of SIZE with the given extra input-config keys."""
    workdir = tmp_path / name
    workdir.mkdir()
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _subtile_space(workdir, SIZE, monkeypatch, swizzle_a=swizzle_a, extra_config=extra_config)


def _mi_groups(fork_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    return fork_params["Groups"].values[0]


def _signature(group: Dict[str, Any]) -> tuple:
    """Everything about an MI group but its DirectStoreEpilogue key and metadata flag."""
    items = []
    for name, param in group.items():
        metadata = {k: v for k, v in param.metadata.items() if k != KEY}
        items.append((name, str(param.values), param.active, str(sorted(metadata.items()))))
    return tuple(sorted(item for item in items if item[0] != KEY))


def _is_twin(group: Dict[str, Any]) -> bool:
    return KEY in group


def _without_twins(groups: List[Dict[str, Any]]) -> List[tuple]:
    return [_signature(group) for group in groups if not _is_twin(group)]


def _lsu(group: Dict[str, Any]) -> int:
    return group["MatrixInstruction"].metadata["LSU"]


def _others(fork_params: Dict[str, Any]) -> Dict[str, Any]:
    """Every fork parameter but the MI group dimension, as comparable values."""
    out = {name: (str(fp.values), fp.active) for name, fp in fork_params.items() if name != "Groups"}
    out["Groups[1:]"] = str(
        [[{k: (str(v.values), v.active) for k, v in entry.items()} for entry in dim] for dim in fork_params["Groups"].values[1:]]
    )
    return out


@pytest.fixture(scope="module", params=list(CASES), ids=list(CASES))
def spaces(request, tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    """The space of one scale layout with the knob off and on."""
    extra, swizzle_a = CASES[request.param]
    tmp_path = tmp_path_factory.mktemp(f"dse_{request.param}")
    return {
        "off": _space(tmp_path, "off", {**extra, "DIRECT_STORE_EPILOGUE": False}, swizzle_a),
        "on": _space(tmp_path, "on", {**extra, "DIRECT_STORE_EPILOGUE": True}, swizzle_a),
    }


@pytest.fixture(scope="module")
def default_space(tmp_path_factory) -> Dict[str, Any]:
    """The plain 1001 space with the key absent."""
    return _space(tmp_path_factory.mktemp("dse_default"), "default")


@pytest.mark.cg_components
def test_knob_off_has_no_twin_and_equals_the_knob_on_groups_without_twins(spaces) -> None:
    off, on = _mi_groups(spaces["off"]), _mi_groups(spaces["on"])
    assert not any(_is_twin(group) for group in off)
    assert any(_is_twin(group) for group in on)
    assert [_signature(group) for group in off] == _without_twins(on)


@pytest.mark.cg_components
def test_knob_off_and_on_have_the_same_other_fork_params(spaces) -> None:
    assert _others(spaces["off"]) == _others(spaces["on"])


@pytest.mark.cg_components
def test_absent_key_equals_explicit_false(default_space, tmp_path_factory) -> None:
    explicit = _space(tmp_path_factory.mktemp("dse_explicit"), "off", {"DIRECT_STORE_EPILOGUE": False})
    assert [_signature(g) for g in _mi_groups(default_space)] == [_signature(g) for g in _mi_groups(explicit)]
    assert _others(default_space) == _others(explicit)


@pytest.mark.cg_components
def test_the_key_is_never_a_flat_fork_param(spaces) -> None:
    assert KEY not in spaces["on"]
    assert KEY not in spaces["off"]


@pytest.mark.cg_components
def test_every_lsu_1_group_has_exactly_one_twin_right_after_it(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    for index, group in enumerate(groups):
        following = groups[index + 1] if index + 1 < len(groups) else None
        if _is_twin(group):
            assert _lsu(group) == 1
            assert not _is_twin(groups[index - 1])
            continue
        has_twin = following is not None and _is_twin(following)
        assert has_twin == (_lsu(group) == 1)
        if not has_twin:
            continue
        assert _signature(following) == _signature(group)
        assert following[KEY].values == [True]
        assert following["MatrixInstruction"].metadata[KEY] is True
        assert KEY not in group["MatrixInstruction"].metadata


@pytest.mark.cg_components
def test_twins_keep_the_cost_inputs_of_their_base_group(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    twins = [(groups[i - 1], g) for i, g in enumerate(groups) if _is_twin(g)]
    assert twins
    for base, twin in twins:
        base_meta, twin_meta = base["MatrixInstruction"].metadata, twin["MatrixInstruction"].metadata
        assert all(base_meta[k] == twin_meta[k] for k in ("MT", "LSU", "GSU", "wave"))


@pytest.mark.cg_components
def test_the_space_has_lsu_groups_that_get_no_twin(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    lsu_groups = [group for group in groups if _lsu(group) > 1]
    assert lsu_groups
    assert not any(_is_twin(group) for group in lsu_groups)
    assert "WorkGroup" in lsu_groups[0]


@pytest.mark.cg_components
def test_twins_cover_global_read_3_and_pinned_local_read_groups(spaces) -> None:
    twins = [group for group in _mi_groups(spaces["on"]) if _is_twin(group)]
    assert any("PrefetchGlobalRead" in g and g["PrefetchGlobalRead"].values == [3] for g in twins)
    assert any("PrefetchLocalRead" in g for g in twins)


@pytest.mark.cg_components
def test_a_fp16_destination_gets_no_twin_from_the_generator(tmp_path: Path) -> None:
    groups = _mi_groups(_space(tmp_path, "fp16_d", {"DIRECT_STORE_EPILOGUE": True, "DestDataType": "H"}))
    assert groups
    assert not any(_is_twin(group) for group in groups)


@pytest.mark.cg_components
def test_groups_with_a_global_split_u_get_no_twin_under_gsu_per_mi(tmp_path: Path) -> None:
    groups = _mi_groups(_space(tmp_path, "gsu", {"DIRECT_STORE_EPILOGUE": True, "GSU_PER_MI": True}))
    assert any("GlobalSplitU" in g for g in groups)
    assert any(_is_twin(g) for g in groups)
    assert not any(_is_twin(g) and "GlobalSplitU" in g for g in groups)


# ---------------------------------------------------------------------------
# Eligibility, checked on the designer
# ---------------------------------------------------------------------------

GOOD_TYPE = {"data_type": "F8", "dest_data_type": "B", "compute_data_type": "S"}


@pytest.fixture
def design(tmp_path: Path):
    return _design(tmp_path / "design", False, direct_store_epilogue=True)


def _candidate(lsu: int = 1, gsu: int = 1) -> SimpleNamespace:
    return SimpleNamespace(LSU=lsu, GSU=gsu)


def test_an_eligible_candidate_gets_a_twin(design) -> None:
    assert design._has_direct_store_group(_candidate())


@pytest.mark.parametrize("arch", ["gfx950", "gfx950_128cu"])
def test_every_gfx950_variant_is_accepted(design, arch: str) -> None:
    design.config["ARCH"] = arch
    assert design._has_direct_store_group(_candidate())


def _fp8_with(**changes: str) -> SimpleNamespace:
    return SimpleNamespace(**{**GOOD_TYPE, **changes})


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("_subtile_enabled", False),
        ("_mx_enabled", False),
        ("_gt", _fp8_with(data_type="H")),
        ("_gt", _fp8_with(data_type="F4")),
        ("_gt", _fp8_with(dest_data_type="H")),
        ("_gt", _fp8_with(dest_data_type="S")),
        ("_gt", _fp8_with(compute_data_type="H")),
    ],
    ids=lambda value: str(value) if isinstance(value, str) else None,
)
def test_ineligible_problems_get_no_twin(design, attribute: str, value: Any) -> None:
    setattr(design, attribute, value)
    assert not design._has_direct_store_group(_candidate())


@pytest.mark.parametrize("config_key,value", [("ARCH", "gfx942"), ("ARCH", "gfx1250"), ("DIRECT_STORE_EPILOGUE", False)])
def test_other_archs_and_the_knob_off_get_no_twin(design, config_key: str, value: Any) -> None:
    design.config[config_key] = value
    assert not design._has_direct_store_group(_candidate())


@pytest.mark.parametrize("data_type", ["F8", "F8N", "F8B8", "B8F8"])
def test_every_f8_input_type_is_accepted(design, data_type: str) -> None:
    design._gt = _fp8_with(data_type=data_type)
    assert design._has_direct_store_group(_candidate())


def test_local_split_u_candidates_get_no_twin(design) -> None:
    assert not design._has_direct_store_group(_candidate(lsu=2))


@pytest.mark.parametrize(
    "streamk,gsu_per_mi,gsu,expected",
    [
        (False, False, 4, False),
        (True, True, 4, False),
        (True, False, 4, True),  # StreamK without GSU_PER_MI emits no GSU into the group.
        (False, False, 1, True),
        (True, True, 1, True),
    ],
)
def test_global_split_u_is_only_refused_when_the_group_carries_it(
    design, streamk: bool, gsu_per_mi: bool, gsu: int, expected: bool
) -> None:
    design.config.update(StreamK=streamk, GSU_PER_MI=gsu_per_mi)
    assert design._has_direct_store_group(_candidate(gsu=gsu)) is expected


def test_the_default_config_has_no_twin_even_for_an_eligible_candidate(tmp_path: Path) -> None:
    assert not _design(tmp_path / "default", False)._has_direct_store_group(_candidate())


# ---------------------------------------------------------------------------
# MT_DU
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
@pytest.mark.parametrize("mt_du", [[16, 16, 1024], [32, 32, 1024]], ids=["16x16", "32x32"])
def test_mt_du_keeps_the_twins_of_the_matching_macro_tile_and_depthu(tmp_path: Path, mt_du: List[int]) -> None:
    on = {"DIRECT_STORE_EPILOGUE": True, "MACROTILE_OPT": True, "MT_DU": mt_du}
    groups = _mi_groups(_space(tmp_path, "mt_du", on))
    pinned = [(tuple(mt_du[:2]), mt_du[2])]
    assert {(g["MatrixInstruction"].metadata["MT"], g["DepthU"].values[0]) for g in groups} == set(pinned)
    twins = [g for g in groups if _is_twin(g)]
    assert twins
    # The twins of the pinned tile survive next to their bases, and so do its PrefetchGlobalRead 3 groups.
    assert {_lsu(g) for g in twins} == {1}
    assert sum(1 for g in groups if _lsu(g) == 1) == 2 * len(twins)

    off = _mi_groups(_space(tmp_path, "mt_du_off", {**on, "DIRECT_STORE_EPILOGUE": False}))
    assert [_signature(g) for g in off] == _without_twins(groups)


# ---------------------------------------------------------------------------
# Written YAML
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_written_yaml_has_the_twin_as_a_boolean_in_the_mi_group_dimension(spaces, tmp_path: Path) -> None:
    space = spaces["on"]
    groups = _mi_groups(space)
    base_index = next(i for i, g in enumerate(groups) if _is_twin(g)) - 1
    fork_params = dict(space)
    fork_params["Groups"] = type(space["Groups"])(
        name="Groups", values=[groups[base_index : base_index + 2]], active=True
    )
    config = {
        "GlobalParameters": {"A": 1},
        "BenchmarkProblems": [[
            {"OperationType": "GEMM"},
            {
                "InitialSolutionParameters": "",
                "BenchmarkCommonParameters": [{"KernelLanguage": "[Assembly]"}],
                "ForkParameters": fork_params,
                "BenchmarkJoinParameters": "",
                "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": "[ 16, 16, 1, 16 ]"}]}],
            },
        ]],
        "LibraryLogic": {"ScheduleName": '"gfx950"'},
        "#LibraryClient": "",
        "Backend": {"Name": "Ductile", "Config": {"soo": True}},
    }
    out = tmp_path / "job.yaml"
    TuningConfigWriter().write(config, "# header\n", out)
    forks = yaml.safe_load(out.read_text())["BenchmarkProblems"][0][1]["ForkParameters"]
    written = next(item["Groups"] for item in forks if "Groups" in item)
    assert len(written) == 1
    base, twin = written[0]
    assert KEY not in base
    assert twin[KEY] is True
    assert {k: v for k, v in twin.items() if k != KEY} == base


def test_a_false_group_value_is_still_written_as_the_python_literal() -> None:
    """MI groups of other arches carry booleans (e.g. MIArchVgpr), whose text must not change."""
    from geko.config_generator.shared_utils import ForkParameter

    param = ForkParameter(name="MIArchVgpr", values=[False], active=True)
    assert TuningConfigWriter._format_group_entry_value(param) == "False"
