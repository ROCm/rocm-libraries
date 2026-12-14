# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from pathlib import Path
import re

import pytest

from config_harness import emit_kernels_from_config


@pytest.mark.unit
@pytest.mark.parametrize("problem, expected", [(0, {"A", "B"}), (1, {"Metadata"}), (2, {"A", "B"})])
def test_ldstr_bool_selects_gfx950_8bit_reads(problem, expected):
    config = Path(__file__).parent / "data/test_data/_designed/gfx950/ldstr_8bit.yaml"
    kernels = emit_kernels_from_config(config, limit=4, arch=(9, 5, 0),
                                       canonical=False, problem_index=problem)
    operands = {}
    for _, source, error in kernels:
        assert error == 0
        mode = int(re.search(r"^\.globl .*?_LDSTI([01])_", source, re.M)[1])
        mi = int(re.search(r"^\.globl .*?_MI(16|32)x", source, re.M)[1])
        reads = [line for line in source.splitlines() if line.startswith("ds_read_b64_tr_b8 ")]
        operands[mi, mode] = {re.search(r"vgprLocalReadAddr(A|B|Metadata)\b", line)[1] for line in reads}
        if problem == 2:
            # Both operands must really load through DirectToLds, which permutes their K rows.
            for operand in ("A", "B"):
                assert re.search(rf"^buffer_load\w* .*sgprSrd{operand}:.* lds\b", source, re.M)
        if problem == 0 and mi == 32 and mode:
            # MT32 has a 32-byte K stride here. Each full operand needs K = 0, 8, 32, 40.
            for operand in ("A", "B"):
                offsets = [int(re.search(r"offset:(\d+)", line)[1]) for line in reads
                           if f"vgprLocalReadAddr{operand}+" in line]
                assert offsets[:4] == [0, 256, 1024, 1280]
    assert operands == {(16, 0): set(), (16, 1): expected, (32, 0): set(), (32, 1): expected}
