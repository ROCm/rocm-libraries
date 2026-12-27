# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Synchronization contracts for generated multi-wave extension kernels.

The AMax and LayerNorm reductions are generated for gfx90a. The Softmax kernel
is generated for gfx90a and gfx1201 to cover 64- and 32-lane waves.
"""

import os
import re
import sys

import pytest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TENSILE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
if TENSILE_ROOT not in sys.path:
    sys.path.insert(0, TENSILE_ROOT)

from codegen_harness import run_where_backend_matches_isa  # noqa: E402
from gpu_test_helpers import init_rocisa  # noqa: E402

from tensilelite.Common.Architectures import gfxToIsa  # noqa: E402
from tensilelite.Common.DataType import DataType  # noqa: E402

from tensilelite._extops import (  # noqa: E402
    amax_generator,
    layer_norm_generator,
    softmax_generator,
)


def _amax_generator():
    target = "gfx90a"
    isa = gfxToIsa(target)
    init_rocisa(target=target, wavesize=64)
    half = DataType("H")
    return amax_generator.AMaxKernelGenerator(
        i_type=half,
        o_type=half,
        scale_type=DataType("S"),
        num_workitems=256,
        num_load_count=4,
        num_load_size=4,
        wavefront_size=64,
        arch=target,
        isa=isa,
        is_scale=False,
    )


def _layer_norm_generator():
    target = "gfx90a"
    isa = gfxToIsa(target)
    init_rocisa(target=target, wavesize=64)
    return layer_norm_generator.LayerNormKernelGenerator(
        io_type=DataType("S"),
        num_workitems=256,
        num_load_count=4,
        num_load_size=4,
        sweep_once=0,
        wavefront_size=64,
        arch=target,
        isa=isa,
    )


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def _inter_wave_reduction_text(make_generator):
    return str(make_generator().inter_wave_reduction())


def _softmax_kernel_text(target, wavefront_size):
    isa = gfxToIsa(target)
    init_rocisa(target=target, wavesize=wavefront_size)
    generator = softmax_generator.SoftmaxKernelGenerator(
        io_type=DataType("S"),
        num_cols=256,
        num_rows=1,
        num_workitems=256,
        wavefront_size=wavefront_size,
        arch=target,
        isa=isa,
    )
    return str(generator.softmax_kernel_body())


@pytest.mark.unit
@pytest.mark.parametrize("make_generator", [_amax_generator, _layer_norm_generator])
def test_inter_wave_reduction_synchronizes_before_lds_reuse(make_generator):
    # Both generators hardcode gfx90a, so the worker split follows that ISA.
    text = run_where_backend_matches_isa(
        gfxToIsa("gfx90a"), _inter_wave_reduction_text, make_generator
    )

    upper = _between(text, "label_upper:", "label_lower:")
    lower = _between(text, "label_lower:", "label_empty:")
    empty = _between(text, "label_empty:", "label_inter_sync:")
    sync = _between(text, "label_inter_sync:", "label_end:")

    assert upper.count("s_barrier") == 1
    assert lower.count("s_barrier") == 1
    assert empty.count("s_barrier") == 1
    assert sync.count("s_barrier") == 1

    assert "ds_write" in upper
    assert "s_branch label_inter_sync" in upper

    assert lower.index("s_barrier") < lower.index("ds_read")
    assert "s_branch label_inter_sync" in lower

    assert "s_branch label_inter" in sync


@pytest.mark.unit
@pytest.mark.parametrize("target, wavefront_size", [("gfx90a", 64), ("gfx1201", 32)])
def test_softmax_reads_row_max_before_lds_reuse(target, wavefront_size):
    # A 256-column row spans several waves. Each wave reads the row maximum from the
    # row's first LDS element, which the wave holding column 0 then overwrites.
    text = run_where_backend_matches_isa(
        gfxToIsa(target), _softmax_kernel_text, target, wavefront_size
    )

    read_max = text.split("label_get_row_head_", 1)[1].split("label_local_write_", 1)[0]
    loads = [m.start() for m in re.finditer(r"\bds_(?:read|load)_b32\b", read_max)]
    # gfx12 splits a barrier into s_barrier_signal and s_barrier_wait.
    barriers = [m.start() for m in re.finditer(r"\bs_barrier(?:_signal)?\b", read_max)]

    assert len(loads) == 1
    assert len(barriers) == 1
    assert loads[0] < barriers[0]
