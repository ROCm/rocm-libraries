# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""AICK-2733 spike (branch only): the gfx950 dense persistent dual wave-group prototype.

CPU-only: the envelope gate, kernel-name identity and the zero-spill compile check. Kept out of
library/tests (no CI lane for a branch-only prototype); run it with the rocKE PYTHONPATH:
``python -m pytest -q spikes/aick-2733/test_dual_wave_groups_spike.py``.
"""

from dataclasses import replace

import pytest

from dispatch.attention import (
    AttentionMaskType,
    AttentionRequest,
    attention_tuning_spec,
)
from kernels.common.attention_dense_spec import attention_dense_cache_key


def _base():
    req = AttentionRequest(
        batch=1,
        nhead_q=128,
        nhead_k=8,
        seqlen_q=8192,
        seqlen_k=8192,
        hdim_q=128,
        hdim_v=128,
        arch="gfx950",
        dtype="bf16",
        num_cus=256,
        layout="dense",
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
    )
    return attention_tuning_spec(req, "gfx950_dense_persist").kernel_spec


@pytest.mark.parametrize(
    "change",
    [
        {"dual_wave_groups": True, "wide_lds_dma": True},
        {"dual_wave_groups": True, "persistent": False},
        {"dual_wave_groups": True, "block_m": 128},
        {"dual_wave_groups": True, "iglp_mode": 1},
        {"dual_wave_group_offset2": True},
    ],
)
def test_refuses_outside_supported_envelope(change):
    with pytest.raises(ValueError):
        replace(_base(), **change)


def test_kernel_name_distinguishes_dual_and_offset():
    base = _base()
    dual = replace(base, dual_wave_groups=True)
    dual2 = replace(dual, dual_wave_group_offset2=True)
    assert len({base.kernel_name(), dual.kernel_name(), dual2.kernel_name()}) == 3
    assert (
        len({attention_dense_cache_key(s, arch="gfx950") for s in (base, dual, dual2)})
        == 3
    )


def test_dual_static_resources():
    """The zero-spill go criterion, checked at compile time."""
    import os
    import sys
    from pathlib import Path

    if os.environ.get("ROCKE_LLVM_FLAVOR") != "llvm22":
        pytest.skip("zero-spill result was measured with the llvm22 flavor only")

    from kernels.gfx950.attention_dense import build_attention_dense
    from rocke.helpers.compile import compile_kernel

    probes = (
        Path(__file__).resolve().parents[2]
        / "dnn-providers/hip-kernel-provider/rocke"
        / "platform/dsl_docs/optimization/utilities/tools/dsl_probes"
    )
    sys.path.insert(0, str(probes))
    from probe_occupancy import parse_hsaco_notes

    for offset2 in (False, True):
        spec = replace(_base(), dual_wave_groups=True, dual_wave_group_offset2=offset2)
        try:
            art = compile_kernel(build_attention_dense(spec), arch="gfx950")
        except (OSError, RuntimeError) as e:  # no COMGR on this host
            pytest.skip(f"compile unavailable: {e}")
        notes = parse_hsaco_notes(art.hsaco)
        assert notes.get("vgpr_spill_count") == 0
        assert not notes.get("sgpr_spill_count")
        assert notes.get("lds_size") <= 163840
