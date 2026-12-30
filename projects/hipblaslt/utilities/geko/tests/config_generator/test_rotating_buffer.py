# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The ROTATING_BUFFER input-config key and the automatic RotatingBufferSize."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pytest

from geko.config_generator.config_sections_generator import ConfigSectionGenerator
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)
from geko.config_generator.shared_utils import ConfigEntry

SMALL = (1152, 16, 1, 5120)
OVERSIZED = (65536, 65536, 1, 65536)


def _config(search_space: str = "subtile", sizes=(SMALL,), **keys) -> Dict[str, Any]:
    cfg = {
        "TRANSA": "T", "TRANSB": "N", "DataType": "F8", "DestDataType": "B",
        "ComputeDataType": "S", "ARCH": "gfx950", "StreamK": True, "backend": "ductile",
        "search_space": search_space, "MACROTILE_OPT": False, "SIZE_OPTION": 0,
        "ONE_SIZE_PER_CONFIG": True, "CLUSTER": 0, "MI_FILTER": 0,
        "Sizes": [list(s) for s in sizes], "MX": True, **keys,
    }
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    return cfg


def _rotating_buffer(cfg: Dict[str, Any], sizes) -> int:
    entry = ConfigEntry([list(s) for s in sizes], {}, 0, {})
    return ConfigSectionGenerator(cfg).build_config(entry)["GlobalParameters"]["RotatingBufferSize"]


@pytest.mark.cg_components
@pytest.mark.parametrize(
    "sizes, keys, expected",
    [
        ([SMALL, OVERSIZED], {}, 0),
        ([SMALL], {"ROTATING_BUFFER": 512}, 512),
        ([SMALL], {"ROTATING_BUFFER": 0}, 0),
        ([OVERSIZED], {"ROTATING_BUFFER": 512}, 512),
    ],
)
def test_subtile_rotating_buffer(sizes, keys, expected: int) -> None:
    assert _rotating_buffer(_config(sizes=sizes, **keys), sizes) == expected


@pytest.mark.cg_components
def test_non_subtile_rotating_buffer_ignores_the_fit() -> None:
    cfg = _config(search_space="heuristic", sizes=(OVERSIZED,))
    assert _rotating_buffer(cfg, [OVERSIZED]) == 1024


@pytest.mark.cg_components
@pytest.mark.parametrize("value", [-1, True, "512", 2048])
def test_invalid_rotating_buffer_is_rejected(value: Optional[Any]) -> None:
    with pytest.raises(ValueError, match="ROTATING_BUFFER must be an integer"):
        _config(ROTATING_BUFFER=value)


# M=N=8192, batch 1: the tensor set is 1 GiB - 180224 B at K=47648 and 1 GiB + 360448 B one K step
# (32) later; the larger one only exceeds the limit because the MX scales are counted.
JUST_UNDER_LIMIT = (8192, 8192, 1, 47648)
JUST_OVER_LIMIT = (8192, 8192, 1, 47680)


@pytest.mark.cg_components
@pytest.mark.parametrize("size, expected", [(JUST_UNDER_LIMIT, 1024), (JUST_OVER_LIMIT, 0)])
def test_subtile_rotating_buffer_at_the_fit_limit(size, expected: int) -> None:
    assert _rotating_buffer(_config(sizes=(size,)), [size]) == expected
