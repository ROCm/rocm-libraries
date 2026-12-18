# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DIRECT_TO_VGPR_A adds a DirectToVgprA twin of every eligible gfx950 swizzled-A MXFP8 subtile MI group."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import yaml

from geko.config_generator.mi_designer import MFMA
from geko.config_generator.output_writer import TuningConfigWriter
from tests.config_generator.test_subtile_shipped_space import _subtile_space
from tests.config_generator.test_swizzle_depthu_prune import _design

SIZE = (1152, 32, 1, 5120)
KEY = "DirectToVgprA"
STORE_KEY = "DirectStoreEpilogue"

# Input-config keys of the scale layouts the twins must cover; the A operand is swizzled in both.
CASES = {"1001": {}, "1020": {"MX_A_2D": True}}


def _space(tmp_path: Path, name: str, extra_config: Optional[Dict[str, Any]] = None, swizzle_a: bool = True):
    """Fork parameters of the subtile space of SIZE with the given extra input-config keys."""
    workdir = tmp_path / name
    workdir.mkdir()
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _subtile_space(workdir, SIZE, monkeypatch, swizzle_a=swizzle_a, extra_config=extra_config)


def _mi_groups(fork_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    return fork_params["Groups"].values[0]


def _signature(group: Dict[str, Any], dropped: tuple = (KEY,)) -> tuple:
    """Everything about an MI group but the given keys and their metadata flags."""
    items = []
    for name, param in group.items():
        if name in dropped:
            continue
        metadata = {k: v for k, v in param.metadata.items() if k not in dropped}
        items.append((name, str(param.values), param.active, str(sorted(metadata.items()))))
    return tuple(sorted(items))


def _is_twin(group: Dict[str, Any]) -> bool:
    return KEY in group


def _without_twins(groups: List[Dict[str, Any]]) -> List[tuple]:
    return [_signature(group) for group in groups if not _is_twin(group)]


def _meta(group: Dict[str, Any]) -> Dict[str, Any]:
    return group["MatrixInstruction"].metadata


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
    extra = CASES[request.param]
    tmp_path = tmp_path_factory.mktemp(f"dtva_{request.param}")
    return {
        "off": _space(tmp_path, "off", {**extra, "DIRECT_TO_VGPR_A": False}),
        "on": _space(tmp_path, "on", {**extra, "DIRECT_TO_VGPR_A": True}),
    }


@pytest.fixture(scope="module")
def default_space(tmp_path_factory) -> Dict[str, Any]:
    """The swizzled-A space with the key absent."""
    return _space(tmp_path_factory.mktemp("dtva_default"), "default")


@pytest.mark.cg_components
def test_knob_off_has_no_twin_and_equals_the_knob_on_groups_without_twins(spaces) -> None:
    off, on = _mi_groups(spaces["off"]), _mi_groups(spaces["on"])
    assert not any(_is_twin(group) for group in off)
    assert any(_is_twin(group) for group in on)
    assert [_signature(group) for group in off] == _without_twins(on)


@pytest.mark.cg_components
def test_knob_on_only_differs_by_the_twins_and_the_flat_param_being_active(spaces) -> None:
    off, on = _others(spaces["off"]), _others(spaces["on"])
    assert off.pop(KEY) == ("[False]", False)
    assert on.pop(KEY) == ("[False]", True)
    assert off == on


@pytest.mark.cg_components
def test_absent_key_equals_explicit_false(default_space, tmp_path_factory) -> None:
    explicit = _space(tmp_path_factory.mktemp("dtva_explicit"), "off", {"DIRECT_TO_VGPR_A": False})
    assert [_signature(g) for g in _mi_groups(default_space)] == [_signature(g) for g in _mi_groups(explicit)]
    assert _others(default_space) == _others(explicit)
    assert not default_space[KEY].active


@pytest.mark.cg_components
def test_twins_follow_their_base_group_with_the_same_cost_inputs(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    twins = [(groups[i - 1], g) for i, g in enumerate(groups) if _is_twin(g)]
    assert twins
    for base, twin in twins:
        assert not _is_twin(base)
        assert _signature(base) == _signature(twin)
        assert twin[KEY].values == [True]
        assert _meta(twin)[KEY] is True
        assert KEY not in _meta(base)
        assert all(_meta(base)[k] == _meta(twin)[k] for k in ("MT", "LSU", "GSU", "wave"))


@pytest.mark.cg_components
def test_twins_only_cover_eligible_groups(spaces) -> None:
    groups = _mi_groups(spaces["on"])
    twins = [g for g in groups if _is_twin(g)]
    for group in twins:
        mi = group["MatrixInstruction"].values
        assert mi[:3] == [16, 16, 128]
        assert mi[7] & (mi[7] - 1) == 0, "M waves are a power of two"
        assert _meta(group)["LSU"] == 1
        assert group["DepthU"].values[0] in (256, 512, 1024)
    # Dual-period DepthU 128 groups and LocalSplitU groups exist next to them and get no twin.
    assert any(g["DepthU"].values[0] == 128 for g in groups)
    assert any(_meta(g)["LSU"] > 1 for g in groups)
    assert not any(_is_twin(g) and g["DepthU"].values[0] == 128 for g in groups)


@pytest.mark.cg_components
def test_twins_cover_global_read_3_and_pinned_local_read_groups(spaces) -> None:
    twins = [group for group in _mi_groups(spaces["on"]) if _is_twin(group)]
    assert any("PrefetchGlobalRead" in g and g["PrefetchGlobalRead"].values == [3] for g in twins)
    assert any("PrefetchLocalRead" in g for g in twins)


@pytest.mark.cg_components
def test_the_flat_param_is_active_only_with_a_twin(spaces, tmp_path: Path) -> None:
    assert spaces["on"][KEY].active
    assert not spaces["off"][KEY].active
    # Without a swizzled A no group is eligible, so the knob leaves the parameter commented out.
    unswizzled = _space(tmp_path, "unswizzled", {"DIRECT_TO_VGPR_A": True}, swizzle_a=False)
    assert not any(_is_twin(g) for g in _mi_groups(unswizzled))
    assert not unswizzled[KEY].active


@pytest.mark.cg_components
def test_unswizzled_space_is_the_same_with_the_knob_on(tmp_path: Path) -> None:
    off = _space(tmp_path, "off", swizzle_a=False)
    on = _space(tmp_path, "on", {"DIRECT_TO_VGPR_A": True}, swizzle_a=False)
    assert [_signature(g) for g in _mi_groups(off)] == [_signature(g) for g in _mi_groups(on)]
    assert _others(off) == _others(on)


@pytest.mark.cg_components
def test_a_fp16_destination_still_gets_twins(tmp_path: Path) -> None:
    """The refusal does not look at the destination type, unlike DirectStoreEpilogue."""
    groups = _mi_groups(_space(tmp_path, "fp16_d", {"DIRECT_TO_VGPR_A": True, "DestDataType": "H"}))
    assert any(_is_twin(group) for group in groups)


# ---------------------------------------------------------------------------
# Interaction with DIRECT_STORE_EPILOGUE
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def both_spaces(tmp_path_factory) -> Dict[str, Dict[str, Any]]:
    tmp_path = tmp_path_factory.mktemp("dtva_dse")
    return {
        "dtva": _space(tmp_path, "dtva", {"DIRECT_TO_VGPR_A": True}),
        "dse": _space(tmp_path, "dse", {"DIRECT_STORE_EPILOGUE": True}),
        "both": _space(tmp_path, "both", {"DIRECT_TO_VGPR_A": True, "DIRECT_STORE_EPILOGUE": True}),
    }


@pytest.mark.cg_components
def test_the_two_twins_are_independent_and_never_set_together(both_spaces) -> None:
    both = _mi_groups(both_spaces["both"])
    assert not any(_is_twin(g) and STORE_KEY in g for g in both)
    dtva_twins = [g for g in both if _is_twin(g)]
    store_twins = [g for g in both if STORE_KEY in g]
    assert dtva_twins and store_twins
    assert len(dtva_twins) == sum(1 for g in _mi_groups(both_spaces["dtva"]) if _is_twin(g))
    assert len(store_twins) == sum(1 for g in _mi_groups(both_spaces["dse"]) if STORE_KEY in g)


@pytest.mark.cg_components
def test_dropping_either_twin_leaves_the_other_knob_space(both_spaces) -> None:
    both = _mi_groups(both_spaces["both"])
    only_dtva = [_signature(g, (KEY, STORE_KEY)) for g in both if STORE_KEY not in g]
    assert only_dtva == [_signature(g, (KEY, STORE_KEY)) for g in _mi_groups(both_spaces["dtva"])]
    only_dse = [_signature(g, (KEY, STORE_KEY)) for g in both if not _is_twin(g)]
    assert only_dse == [_signature(g, (KEY, STORE_KEY)) for g in _mi_groups(both_spaces["dse"])]


# ---------------------------------------------------------------------------
# Eligibility, checked on the designer
# ---------------------------------------------------------------------------


def _candidate(m_waves: int = 1, lsu: int = 1, mfma_k: int = 128, mfma_m: int = 16) -> SimpleNamespace:
    mfma = MFMA(M=mfma_m, N=mfma_m, K=mfma_k, B=1, MIBlockM=1, waveTileM=1, waveTileN=1, waveM=m_waves, waveN=1)
    return SimpleNamespace(LSU=lsu, GSU=1, MT0=16 * m_waves, MT1=16, mfma=mfma)


@pytest.fixture
def design(tmp_path: Path):
    return _design(tmp_path / "design", False, swizzle_a=True, direct_to_vgpr_a=True)


def _eligible(design, candidate=None, depthu: int = 256, dual_period: bool = False) -> bool:
    return design._has_direct_to_vgpr_a_group(candidate or _candidate(), depthu, dual_period)


def test_an_eligible_candidate_gets_a_twin(design) -> None:
    assert _eligible(design)


@pytest.mark.parametrize("arch", ["gfx950", "gfx950_128cu"])
def test_every_gfx950_variant_is_accepted(design, arch: str) -> None:
    design.config["ARCH"] = arch
    assert _eligible(design)


@pytest.mark.parametrize("depthu", [256, 512, 1024])
def test_the_dtva_depthu_values_are_accepted(design, depthu: int) -> None:
    assert _eligible(design, depthu=depthu)


@pytest.mark.parametrize("depthu", [64, 128, 2048])
def test_other_depthu_values_get_no_twin(design, depthu: int) -> None:
    assert not _eligible(design, depthu=depthu)


def test_a_dual_period_group_gets_no_twin(design) -> None:
    assert not _eligible(design, dual_period=True)


def test_a_multi_du_group_gets_no_twin(design) -> None:
    # A macro tile wider than the data DepthU (half of 256) is split into several DepthU by TL.
    wide = _candidate(m_waves=16)
    assert wide.MT0 > 128
    assert not _eligible(design, wide, depthu=256)
    assert _eligible(design, wide, depthu=512)


@pytest.mark.parametrize("m_waves,expected", [(1, True), (2, True), (3, False), (4, True), (6, False), (8, True)])
def test_only_a_power_of_two_number_of_m_waves_is_accepted(design, m_waves: int, expected: bool) -> None:
    assert _eligible(design, _candidate(m_waves=m_waves)) is expected


def test_local_split_u_candidates_get_no_twin(design) -> None:
    assert not _eligible(design, _candidate(lsu=2))


@pytest.mark.parametrize("candidate", [_candidate(mfma_k=64), _candidate(mfma_m=32)], ids=["k64", "m32"])
def test_other_matrix_instructions_get_no_twin(design, candidate) -> None:
    assert not _eligible(design, candidate)


def _fp8_with(**changes: str) -> SimpleNamespace:
    base = {"data_type": "F8", "transA": "T", "transB": "N", "swizzle_a": True}
    return SimpleNamespace(**{**base, **changes})


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("_subtile_enabled", False),
        ("_mx_enabled", False),
        ("_gt", _fp8_with(swizzle_a=False)),
        ("_gt", _fp8_with(data_type="H")),
        ("_gt", _fp8_with(data_type="F4")),
        ("_gt", _fp8_with(transA="N")),
        ("_gt", _fp8_with(transB="T")),
    ],
    ids=lambda value: str(value) if isinstance(value, str) else None,
)
def test_ineligible_problems_get_no_twin(design, attribute: str, value: Any) -> None:
    setattr(design, attribute, value)
    assert not _eligible(design)


@pytest.mark.parametrize("config_key,value", [("ARCH", "gfx942"), ("ARCH", "gfx1250"), ("DIRECT_TO_VGPR_A", False)])
def test_other_archs_and_the_knob_off_get_no_twin(design, config_key: str, value: Any) -> None:
    design.config[config_key] = value
    assert not _eligible(design)


@pytest.mark.parametrize("data_type", ["F8", "F8N", "F8B8", "B8F8"])
def test_every_f8_input_type_is_accepted(design, data_type: str) -> None:
    design._gt = _fp8_with(data_type=data_type)
    assert _eligible(design)


def test_the_default_config_has_no_twin_even_for_an_eligible_candidate(tmp_path: Path) -> None:
    assert not _eligible(_design(tmp_path / "default", False, swizzle_a=True))


# ---------------------------------------------------------------------------
# MT_DU
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
@pytest.mark.parametrize("mt_du", [[16, 16, 1024], [32, 32, 256]], ids=["16x16x1024", "32x32x256"])
def test_mt_du_keeps_the_twins_of_the_matching_macro_tile_and_depthu(tmp_path: Path, mt_du: List[int]) -> None:
    on = {"DIRECT_TO_VGPR_A": True, "MACROTILE_OPT": True, "MT_DU": mt_du}
    groups = _mi_groups(_space(tmp_path, "mt_du", on))
    assert {(_meta(g)["MT"], g["DepthU"].values[0]) for g in groups} == {(tuple(mt_du[:2]), mt_du[2])}
    twins = [g for g in groups if _is_twin(g)]
    assert twins
    # The twins of the pinned tile survive next to their bases, and so do their PrefetchGlobalRead 3 groups.
    assert len(groups) == len(_without_twins(groups)) + len(twins)

    off = _mi_groups(_space(tmp_path, "mt_du_off", {**on, "DIRECT_TO_VGPR_A": False}))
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
    text = out.read_text()
    assert "    - DirectToVgprA: [False]" in text
    forks = yaml.safe_load(text)["BenchmarkProblems"][0][1]["ForkParameters"]
    written = next(item["Groups"] for item in forks if "Groups" in item)
    assert len(written) == 1
    base, twin = written[0]
    assert KEY not in base
    assert twin[KEY] is True
    assert {k: v for k, v in twin.items() if k != KEY} == base


@pytest.mark.cg_components
def test_the_flat_param_is_written_commented_out_without_the_knob(spaces, tmp_path: Path) -> None:
    fork_params = {"DirectToVgprA": spaces["off"][KEY]}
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
    assert "#     - DirectToVgprA: [False]" in out.read_text()
