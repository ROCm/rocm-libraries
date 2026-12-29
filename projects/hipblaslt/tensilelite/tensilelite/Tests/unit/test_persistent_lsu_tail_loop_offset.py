# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LSUTailLoopOffset in LocalSplitU kernels: held only by a kernel that emits the K tail loop.

A persistent kernel that folds its K tail into the main loop has no reader for it. The
register would stay allocated for the whole kernel, and the MXFP8 StreamK kernels with
LocalSplitU 2 do not fit the SGPR limit of gfx1250 with it.
"""

import importlib
import re

import pytest

from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401
from test_segment_interleave_lsu import _BF16, _LSU_CONFIGS
from test_segment_interleave_policy import derive  # noqa: F401

pytestmark = pytest.mark.unit

_MODES = {
    "NonPersistent": {},
    "DataParallel": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=1),
    "StreamK": dict(StreamK=3, GlobalSplitU=0, StreamKForceDPOnly=0),
}
_CONFIGS = ("1x2_lsu2", "2x1_lsu2", "1x1_lsu4", "mx_1x2_lsu2", "mx_2x1_lsu2")


def _emit(derive, assembler, mode, name):
    from codegen_harness import emit_one_kernel
    from config_harness import assert_assembles
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    params = dict(_LSU_CONFIGS[name], HalfPLR=0, **_MODES[mode])
    sol, out = derive(0, **{"ProblemType": _BF16, **params})
    assert sol["Valid"], out
    assert sol["LocalSplitU"] > 1
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    base, source, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0 and writer.states.overflowedResources == 0, base
    assert writer.sgprPool.size() <= writer.states.regCaps["MaxSgpr"], base
    assert_assembles(source, base)
    return sol, source


def _allocated(source):
    return re.search(r"^\.set sgprLSUTailLoopOffset, \d+", source, re.MULTILINE) is not None


@pytest.mark.parametrize("name", _CONFIGS)
@pytest.mark.parametrize("mode", ["DataParallel", "StreamK"])
def test_kernel_without_a_tail_loop_does_not_hold_the_offset(derive, assembler, mode, name):
    sol, source = _emit(derive, assembler, mode, name)
    assert sol["TileProcessingStrategy"] == mode and sol["NoTailLoop"]
    assert "label_TailLoopBeginL:" not in source
    assert not _allocated(source)
    assert "s[sgprLSUTailLoopOffset]" not in source


@pytest.mark.parametrize("mode,name", [("NonPersistent", "1x2_lsu2"), ("NonPersistent", "mx_2x1_lsu2"),
                                       ("DataParallel", "1x2_lsu2"), ("StreamK", "1x2_lsu2")])
def test_kernel_with_a_tail_loop_keeps_the_offset(derive, assembler, monkeypatch, mode, name):
    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                        "tailFoldable", lambda state: False)
    sol, source = _emit(derive, assembler, mode, name)
    assert not sol["NoTailLoop"]
    assert _allocated(source)
    before, tail = source.split("label_TailLoopBeginL:", 1)
    assert re.search(r"^s_\w+ s\[sgprLSUTailLoopOffset\],", before, re.MULTILINE), "written ahead of the tail"
    assert "s[sgprLSUTailLoopOffset]" in source
