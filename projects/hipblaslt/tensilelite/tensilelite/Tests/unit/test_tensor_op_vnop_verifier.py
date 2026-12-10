# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The final-text check that every tensor op is immediately followed by a 32-bit v_nop."""

import pytest

from tensilelite.TensorOpVNop import checkVNopAfterTensorOps

pytestmark = pytest.mark.unit

TL = "tensor_load_to_lds s[20:23], s[24:31]"
TS = "tensor_store_from_lds s[0:3], s[4:11]"


def _asm(*lines):
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("asm, violations", [
    # accepted
    (_asm(TL, "v_nop", TS + " nv", "v_nop", "s_endpgm"), 0),
    (_asm(TL + " th:TH_LOAD_NT scope:SCOPE_SE", "label_Next:  // comment", "/* block */", "v_nop"), 0),
    (_asm("// " + TL, "s_nop 0", "s_endpgm"), 0),
    # rejected
    (_asm(TL, "s_wait_tensorcnt 0x0", "v_nop"), 1),
    (_asm(TL, TS, "v_nop", ".p2align 4"), 1),
    (_asm(TL, "v_nop_e64", "s_nop 0", TS), 2),
])
def test_vnop_after_tensor_ops(asm, violations):
    assert len(checkVNopAfterTensorOps(asm).violations) == violations
