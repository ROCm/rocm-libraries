# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check the LDS byte offsets emitted for the two WMMA V3 LocalRead paths."""

from pathlib import Path
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from toolchain_test_helpers import shared_isa_info_map_or_skip


_CONFIGS = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_LDS_READ = re.compile(
    r"^[ \t]*ds_load_b128\s+[^,\n]+,\s*v\[[^]\n]+\](?:\s+offset:(\d+))?", re.M
)

# First eight A/B loads of the unswapped main-loop read, emitted on gfx1251
# by develop (7b0b719b835). The values distinguish the WMMA V3 layout from
# the generic BF16 / XF32 fallback offsets; they are not computed by LocalRead.
_BF16_OFFSETS = (0, 32, 128, 160, 256, 288, 384, 416)


@pytest.mark.parametrize(
    "config,use_f32x,expected_a,expected_b",
    [
        pytest.param("bf16_tn_sia3_f1cov.yaml", False, _BF16_OFFSETS, _BF16_OFFSETS, id="bf16"),
        pytest.param(
            "xfp32_inf_support_gfx1250.yaml",
            True,
            (0, 1024, 2048, 3072, 8192, 9216, 10240, 11264),
            (0, 512, 1024, 1536, 4096, 4608, 5120, 5632),
            id="xf32-emulation",
        ),
    ],
)
def test_gfx1251_wmma_v3_lds_offsets(config, use_f32x, expected_a, expected_b, monkeypatch):
    from tensilelite.Components.LocalRead import LocalReadMFMA

    arch = "gfx1251"
    shared_isa_info_map_or_skip(arch)
    original_read = LocalReadMFMA.__call__
    observed = {}

    def local_read(self, writer, kernel, buffer_idx, iui, epsi, tp, iterIdx=0):
        result = original_read(self, writer, kernel, buffer_idx, iui, epsi, tp, iterIdx)
        tc = tp["tensorChar"]
        if (tc in ("A", "B") and tc not in observed and not writer.states.inTailLoop
            and tp["localReadOffset"] == 0 and tp["localReadSwapByteOffset"] == 0):
            assert tuple(kernel["ISA"]) == (12, 5, 1)
            assert kernel["WavefrontSize"] == 32
            assert bool(kernel["UseF32XEmulation"]) == use_f32x
            # Inspect the real loads before backend scheduling can reorder or
            # rename them. rocISA omits the offset modifier when it is zero.
            observed[tc] = tuple(int(offset or "0") for offset in _LDS_READ.findall(str(result[0])))
        return result

    monkeypatch.setattr(LocalReadMFMA, "__call__", local_read)
    (name, source, error), = emit_kernels_from_config(
        _CONFIGS / config, arch=arch, canonical=False, expected_fork_count=1
    )
    assert error == 0, name
    assert '.amdgcn_target "amdgcn-amd-amdhsa--gfx1251' in source
    assert {tc: offsets[:8] for tc, offsets in observed.items()} == {"A": expected_a, "B": expected_b}
    assert_assembles(source, name)
