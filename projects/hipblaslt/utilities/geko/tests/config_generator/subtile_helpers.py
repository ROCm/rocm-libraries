# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared builder of the gfx950 MXFP8 subtile fork-parameter space for the space tests."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

from geko.config_generator.fork_param_generator import generate_fork_params
from geko.config_generator.fork_params import (
    get_optimization_params,
    get_post_processor,
)
from geko.config_generator.fork_params import (
    optimization_param as base_optimization_param,
)
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)
from geko.config_generator.mi_designer import MIDesign


def subtile_space(
    tmp_path: Path,
    size: Tuple[int, int, int, int],
    swizzle_a: bool = False,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fork parameters (with their Groups) of an MXFP8 TN gfx950 subtile config.

    extra_config overrides or adds input-config keys, e.g. DIRECT_STORE_EPILOGUE, DIRECT_TO_VGPR_A or MX_A_2D.
    """
    cfg = {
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
        "Sizes": [list(size)],
        "MX_A_2D": False,
    }
    if swizzle_a:
        cfg.update(SWIZZLE_A=True, MX=True, MX_BLOCK=32)
    cfg.update(extra_config or {})
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    designer = MIDesign(
        str(tmp_path), cfg, mx_block_values=(32, 32), subtile_enabled=True, mx_a_2d=cfg["MX_A_2D"]
    )
    # The Tensile metadata lookup needs a built TensileLite, which the space does not depend on.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(base_optimization_param, "load_tensile_metadata", lambda: {})
        fork_params, _, _ = generate_fork_params(
            designer, get_optimization_params(cfg), cfg, size, get_post_processor(cfg)
        )
    return fork_params
