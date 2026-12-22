# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math
import struct

import pytest

from gpu_test_helpers import init_rocisa
from rocisa.instruction import SMovB32, VFmaF16, VFmaPKF16, VMulF16, VMulPKF16
from tensilelite.Activation import ActivationModule
from tensilelite.Common.DataType import DataType

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("packed", [False, True], ids=["scalar", "packed"])
def test_half_gelu_operands(packed):
    init_rocisa("gfx1250", 32)
    activation = ActivationModule()
    activation.setUsePK(packed)
    instructions = activation.getModule(DataType("H"), "gelu", 0, 1).flatitems()

    k0 = struct.unpack("<H", struct.pack("<e", math.sqrt(2 / math.pi)))[0]
    if packed:
        k0 |= k0 << 16
    assert hex(k0) in [inst.srcs[0] for inst in instructions if isinstance(inst, SMovB32)]

    mul_type = VMulPKF16 if packed else VMulF16
    double_x = next(inst for inst in instructions
                    if isinstance(inst, mul_type) and inst.srcs[0] == 2.0)
    # Inline integer 2 and floating-point 2.0 have different ISA encodings.
    assert isinstance(double_x.srcs[0], float)

    fma_type = VFmaPKF16 if packed else VFmaF16
    tanh_fma = next(inst for inst in instructions
                    if isinstance(inst, fma_type) and inst.srcs[0] == -2.0)
    assert tanh_fma.srcs[2] == 2.0  # GELU's extra +1 was folded into the FMA.
    if packed:
        assert double_x.vop3.op_sel_hi[:2] == [0, 1]
        assert tanh_fma.vop3.op_sel_hi[:3] == [0, 1, 0]
