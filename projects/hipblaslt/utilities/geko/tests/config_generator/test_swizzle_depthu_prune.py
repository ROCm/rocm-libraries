# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MIDesign drops the swizzled A/B MI groups whose global load count for that operand does not split over the threads (reject6)."""

from pathlib import Path
from typing import Any, Dict, List

import pytest

from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)
from geko.config_generator.mi_designer import SWIZZLE_LANE_ELEMENTS, MIDesign

SIZE = (1152, 32, 1, 5120)
DEPTHU_VALUES = [64, 128, 256]


def _design(tmp_path: Path, mx_a_2d: bool, **swizzle: bool) -> MIDesign:
    cfg: Dict[str, Any] = {
        "TRANSA": "T",
        "TRANSB": "N",
        "DataType": "F8",
        "DestDataType": "B",
        "ComputeDataType": "S",
        "ARCH": "gfx950",
        "StreamK": True,
        "backend": "ductile",
        "search_space": "subtile",
        "MACROTILE_OPT": False,
        "SIZE_OPTION": 0,
        "ONE_SIZE_PER_CONFIG": True,
        "CLUSTER": 0,
        "MI_FILTER": 0,
        "Sizes": [list(SIZE)],
        "MX": True,
        "MX_A_2D": mx_a_2d,
        **{k.upper(): v for k, v in swizzle.items()},
    }
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    tmp_path.mkdir(parents=True)
    return MIDesign(
        str(tmp_path), cfg, mx_block_values=(32, 32), subtile_enabled=True, mx_a_2d=mx_a_2d
    )


def _groups(design: MIDesign) -> List[Dict[str, Any]]:
    return design.generate_for_size(SIZE, depthu_values=DEPTHU_VALUES)


def _shape(group: Dict[str, Any]) -> Dict[str, int]:
    """Macro tile, thread count and data DepthU of a group, mirroring TL's load count inputs."""
    mi = group["MatrixInstruction"].values
    mfma_m, mfma_n, mfma_k, wave_tile_m, wave_tile_n, wave_m, wave_n = (
        mi[0],
        mi[1],
        mi[2],
        mi[5],
        mi[6],
        mi[7],
        mi[8],
    )
    depthu = group["DepthU"].values[0]
    mt0, mt1 = mfma_m * wave_tile_m * wave_m, mfma_n * wave_tile_n * wave_n
    dual = (
        mfma_m == 16
        and mfma_n == 16
        and max(wave_tile_m, wave_tile_n) >= 3
        and 256 % depthu == 0
        and 256 // depthu >= 2
    )
    data = depthu * mfma_k // 256
    multi = not dual and data < depthu and max(mt0, mt1) > data
    return {
        "mt0": mt0,
        "mt1": mt1,
        "wave_tile_m": wave_tile_m,
        "wave_group": (wave_m, wave_n),
        "depthu": depthu,
        "data_depthu": data if multi else depthu,
        "threads": 64 * wave_m * wave_n,
    }


def _violates(group: Dict[str, Any], operand: str = "a") -> bool:
    s = _shape(group)
    mt = s["mt0"] if operand == "a" else s["mt1"]
    return (mt * s["data_depthu"] // SWIZZLE_LANE_ELEMENTS) % s["threads"] != 0


@pytest.fixture(scope="module", params=[False, True], ids=["mx1001", "mx1020"])
def designs(request, tmp_path_factory) -> Dict[str, List[Dict[str, Any]]]:
    mx_a_2d = request.param
    with pytest.MonkeyPatch.context() as monkeypatch:
        from geko.config_generator.fork_params import optimization_param

        monkeypatch.setattr(optimization_param, "load_tensile_metadata", lambda: {})
        root = tmp_path_factory.mktemp("swz")
        return {
            "plain": _groups(_design(root / "plain", mx_a_2d)),
            "swizzle_a": _groups(_design(root / "a", mx_a_2d, swizzle_a=True)),
            "swizzle_b": _groups(_design(root / "b", mx_a_2d, swizzle_b=True)),
            "swizzle_ab": _groups(_design(root / "ab", mx_a_2d, swizzle_a=True, swizzle_b=True)),
        }


def _keys(groups: List[Dict[str, Any]]) -> set:
    return {
        (
            tuple(g["MatrixInstruction"].values),
            g["DepthU"].values[0],
            tuple(g["PrefetchGlobalRead"].values) if "PrefetchGlobalRead" in g else None,
        )
        for g in groups
    }


def _dropped(designs: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    kept = _keys(designs["swizzle_a"])
    return [g for g in designs["plain"] if not _keys([g]) <= kept]


def test_swizzled_a_groups_satisfy_the_tl_load_count_rule(designs) -> None:
    assert designs["swizzle_a"]
    assert not [g for g in designs["swizzle_a"] if _violates(g)]


def test_swizzled_a_drops_wave_group_1x4_odd_wave_tile_at_data_depthu_128(designs) -> None:
    dropped = _dropped(designs)
    assert dropped
    assert all(_violates(g) for g in dropped)
    # The 16x16x128 instruction halves a multi-DU DepthU 256 to the data DepthU 128 that the rule rejects.
    mi_16x16x128 = [
        _shape(g) for g in dropped if g["MatrixInstruction"].values[:3] == [16, 16, 128]
    ]
    assert any(s["depthu"] == 128 for s in mi_16x16x128)
    assert all(
        s["wave_group"] == (1, 4) and s["wave_tile_m"] % 2 == 1 and s["data_depthu"] == 128
        for s in mi_16x16x128
    )


def test_swizzled_a_drops_the_hand_computed_16x16x128_1x4_group(designs) -> None:
    # Wave tile M 1 on a 1x4 wave group gives MT0 = 16 and 256 threads; at DepthU 128 (dual period or not, the data
    # DepthU stays 128) 16 * 128 / 16 = 128 A vectors is not a multiple of 256 threads.
    def anchor(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            g
            for g in groups
            if g["MatrixInstruction"].values[:6] == [16, 16, 128, 1, 1, 1]
            and g["MatrixInstruction"].values[7:] == [1, 4]
            and g["DepthU"].values[0] == 128
        ]

    assert anchor(designs["plain"])
    assert not anchor(designs["swizzle_a"])


def test_swizzled_a_keeps_every_group_that_satisfies_the_rule(designs) -> None:
    assert _keys(designs["swizzle_a"]) == {
        k for g in designs["plain"] if not _violates(g) for k in _keys([g])
    }


def test_unswizzled_design_keeps_the_groups_violating_a_or_b(designs) -> None:
    plain = designs["plain"]
    assert any(_violates(g, "a") for g in plain)
    assert any(_violates(g, "b") for g in plain)


def test_swizzled_b_drops_exactly_the_groups_violating_b(designs) -> None:
    plain, swizzled = designs["plain"], designs["swizzle_b"]
    assert swizzled
    assert not [g for g in swizzled if _violates(g, "b")]
    assert _keys(swizzled) == {k for g in plain if not _violates(g, "b") for k in _keys([g])}
    dropped = [g for g in plain if not _keys([g]) <= _keys(swizzled)]
    assert dropped
    assert all(_violates(g, "b") for g in dropped)


def test_swizzled_a_keeps_the_groups_violating_only_b(designs) -> None:
    only_b = [g for g in designs["plain"] if _violates(g, "b") and not _violates(g, "a")]
    assert only_b
    assert all(_keys([g]) <= _keys(designs["swizzle_a"]) for g in only_b)


def test_swizzled_b_drops_the_hand_computed_16x16x128_4x1_group(designs) -> None:
    # Wave tile N 1 on a 4x1 wave group gives MT1 = 16 and 256 threads; at DepthU 128 (any wave tile M) the
    # 16 * 128 / 16 = 128 B vectors are not a multiple of 256 threads.
    def anchor(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            g
            for g in groups
            if g["MatrixInstruction"].values[:5] == [16, 16, 128, 1, 1]
            and g["MatrixInstruction"].values[6] == 1
            and g["MatrixInstruction"].values[7:] == [4, 1]
            and g["DepthU"].values[0] == 128
        ]

    assert anchor(designs["plain"])
    assert not anchor(designs["swizzle_b"])


def test_swizzled_a_and_b_keeps_the_groups_violating_neither(designs) -> None:
    expected = {
        k
        for g in designs["plain"]
        if not _violates(g, "a") and not _violates(g, "b")
        for k in _keys([g])
    }
    assert expected
    assert _keys(designs["swizzle_ab"]) == expected


def _mi_depthu(group: Dict[str, Any]) -> tuple:
    return tuple(group["MatrixInstruction"].values), group["DepthU"].values[0]


def test_depthu_256_data_depthu_depends_on_the_macro_tile(designs) -> None:
    # A 1x4 odd wave tile at DepthU 256 fires when the tile is wide enough to split into 128 K data DepthU, not otherwise.
    def odd_1x4_256(group: Dict[str, Any]) -> bool:
        s = _shape(group)
        return (
            group["MatrixInstruction"].values[:3] == [16, 16, 128]
            and s["depthu"] == 256
            and s["wave_group"] == (1, 4)
            and s["wave_tile_m"] % 2 == 1
        )

    plain = [g for g in designs["plain"] if odd_1x4_256(g)]
    kept = {_mi_depthu(g) for g in designs["swizzle_a"]}
    split = [g for g in plain if _shape(g)["data_depthu"] == 128]
    whole = [g for g in plain if _shape(g)["data_depthu"] == 256]
    assert split and whole
    assert all(max(_shape(g)["mt0"], _shape(g)["mt1"]) > 128 for g in split)
    assert all(max(_shape(g)["mt0"], _shape(g)["mt1"]) <= 128 for g in whole)
    assert not any(_mi_depthu(g) in kept for g in split)
    assert all(_mi_depthu(g) in kept for g in whole)
