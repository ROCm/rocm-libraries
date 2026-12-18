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
        "Sizes": [list(s) for s in sizes], "MX": True, "MX_A_2D": False, **keys,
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
        ([SMALL], {}, 1024),
        ([OVERSIZED], {}, 0),
        ([SMALL, OVERSIZED], {}, 0),
        ([SMALL], {"ROTATING_BUFFER": 512}, 512),
        ([SMALL], {"ROTATING_BUFFER": 0}, 0),
        ([OVERSIZED], {"ROTATING_BUFFER": 512}, 512),
    ],
)
def test_subtile_rotating_buffer(sizes, keys, expected: int) -> None:
    assert _rotating_buffer(_config(sizes=sizes, **keys), sizes) == expected


@pytest.mark.cg_components
@pytest.mark.parametrize(
    "keys, expected",
    [({}, 1024), ({"ROTATING_BUFFER": 256}, 256), ({"ROTATING_BUFFER": 0}, 0)],
)
def test_non_subtile_rotating_buffer(keys: Dict[str, Any], expected: int) -> None:
    cfg = _config(search_space="heuristic", sizes=(OVERSIZED,), **keys)
    assert _rotating_buffer(cfg, [OVERSIZED]) == expected


@pytest.mark.cg_components
@pytest.mark.parametrize("value", [-1, True, "512", 2048, 1.5])
def test_invalid_rotating_buffer_is_rejected(value: Optional[Any]) -> None:
    with pytest.raises(ValueError, match="ROTATING_BUFFER must be an integer"):
        _config(ROTATING_BUFFER=value)


@pytest.mark.cg_components
def test_tensor_set_bytes_counts_every_tensor() -> None:
    m, n, batch, k = SMALL
    expected = m * k + n * k + 2 * m * n * 2 + (m + n) * (k // 32) + m * 8
    assert ConfigSectionGenerator(_config())._tensor_set_bytes(SMALL) == expected
