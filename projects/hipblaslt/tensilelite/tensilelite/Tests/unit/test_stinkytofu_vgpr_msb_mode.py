# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The s_set_vgpr_msb encoding reaches StinkyTofu from rocisa's asm caps.

rocisa probes the assembler once for the build. Left unset in the module options, StinkyTofu
probes comgr again in every generator worker. No GPU required.
"""

import pytest

import test_segment_interleave_policy as policy

pytestmark = pytest.mark.unit

# Expose the shared fixtures for pytest discovery in this module.
derive = policy.derive
_gp_gfx1250 = policy._gp_gfx1250

_BF16 = {"DataType": "B", "DestDataType": "B", "ComputeDataType": "s"}


def test_gfx1250_kernel_passes_the_rocisa_vgpr_msb_mode(derive, assembler, monkeypatch):
    import rocisa
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = derive(0, mi=[16, 16, 32, 1, 1, 8, 4, 1, 2], WorkGroup=[16, 16, 2],
                      VectorWidthA=4, VectorWidthB=4, DepthU=128, HalfPLR=0,
                      ProblemType=_BF16)
    assert sol["Valid"], out

    sent = []
    convert = rocisa.toStinkyTofuModule

    def record(*args, **kwargs):
        sent.append(dict(kwargs["options"]))
        return convert(*args, **kwargs)
    monkeypatch.setattr(rocisa, "toStinkyTofuModule", record)

    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    emitted, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, emitted

    caps = rocisa.rocIsa.getInstance().getAsmCaps()
    expected = 2 if caps["HasVgprMSB16"] else 1 if caps["HasVgprMSB"] else 0
    assert expected != 0, "the assembler lacks s_set_vgpr_msb for gfx1250"
    assert len(sent) == 1
    assert sent[0].get("VgprMsbMode") == expected
