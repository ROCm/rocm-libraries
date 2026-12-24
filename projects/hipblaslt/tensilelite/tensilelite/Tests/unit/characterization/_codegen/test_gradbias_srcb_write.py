# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check bias-gradient writes for partial tiles and LocalSplitU LDS reuse."""

import os
import re

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx942",
    "grad_biassrc_b_tile_lsu.yaml",
)


def test_bias_gradient_write_covers_tile_and_local_split_u():
    results = emit_kernels_from_config(_CONFIG, limit=3, arch="gfx942", canonical=False,
                                       expected_fork_count=3)
    assert len(results) == 3, [base for base, _, _ in results]
    kernels = {}
    for base, src, err in results:
        assert err == 0, f"Kernel {base!r} emitted with err={err}"
        tile = re.search(r"_MT(\d+x\d+)x", src).group(1)
        kernels[tile] = src
        assert_assembles(src, base)

    # The second pass starts at lane 256 and enables lanes through 319
    # before any LDS load. Each enabled lane writes two FP32 values.
    tail = kernels["48x640"].split("/* Write Bias to Global", 2)[1]
    second_pass = re.search(r"v_add_u32 (v\d+), 0x100, v\[vgprSerial\]", tail)
    assert second_pass is not None
    remaining = tail[second_pass.end():]
    mask = re.search(r"s_mov_b32 (s\d+), 0x140\b[^\n]*\n"
                     rf"v_cmpx_gt_u32 exec, \1, {second_pass[1]}\b", remaining)
    assert mask is not None
    assert mask.end() < remaining.index("ds_read")
    assert re.search(r"s_waitcnt lgkmcnt\(0\)[^\n]*\ns_barrier\b", tail)

    # The partial-pass mask must stay active through the ShiftPtr reads and
    # both bias stores, including when the branch skips the shift.
    masked_pass, restore, _ = remaining[mask.end():].partition("s_mov_b64 exec, -1")
    assert restore
    assert len(re.findall(r"^buffer_store_dword .*// global store bias$", masked_pass, re.MULTILINE)) == 2
    assert not re.search(r"^(?:\w+ exec(?:_lo|_hi)?,|\w*saveexec\w* |v_cmpx_)", masked_pass, re.MULTILINE)

    shifted = re.search(
        r"^s_cbranch_scc1 (label_ShiftPtrSkip_\d+)\n(.*?)^\1:",
        masked_pass,
        re.MULTILINE | re.DOTALL,
    )
    assert shifted is not None
    shifted_reads = list(re.finditer(r"^ds_read_b64 v\[\d+:\d+\], (v\d+)\b", shifted[2], re.MULTILINE))
    assert len({read[1] for read in shifted_reads}) == 2
    for read in shifted_reads:
        # Four K groups per element. The last element starts at (640 - 1) * 4.
        assert re.search(rf"^v_min_i32 {read[1]}, 0x9fc, {read[1]}\b", shifted[2][:read.start()], re.MULTILINE)

    bias_loads = re.findall(r"ds_read_b64 v\[(\d+):(\d+)\], v(\d+)", tail)
    assert bias_loads
    for first, last, address in bias_loads:
        assert not int(first) <= int(address) <= int(last)

    # The small reduction fits alongside the bias sums. The large one
    # occupies all of LDS, so the bias sums must stay in registers until it reads LDS.
    for tile, offset in (("16x16", 4096), ("64x64", 0)):
        src = kernels[tile]
        store = re.search(r"ds_write_b32 v\d+, v\[vgprValuSum\+0\] offset:(\d+)", src)
        assert store is not None
        assert int(store[1]) == offset
        reduction = src.index("label_localSplitULocalWriteAndRead:")
        assert (store.start() < reduction) == (offset > 0)
