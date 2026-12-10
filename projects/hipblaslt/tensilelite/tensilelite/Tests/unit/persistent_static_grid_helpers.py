# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared helpers for unit tests of persistent StaticGrid kernels (DataParallel, StreamK) on gfx1250.

`target` sets up the process globals for gfx1250 or the gfx1250-strict stepping. The other helpers derive a
solution from overrides, emit and assemble its kernel, and reduce the emitted source to comparable
instruction lines.
"""

import copy
import re

import pytest

from test_halfplr_streamk_rejects import _PRISTINE_DEFAULT_SOLUTION, _make_params
from toolchain_test_helpers import copy_isa_info_map


_ARCHS = ("gfx1250", "gfx1250-strict")
_MODES = {
    "DataParallel": dict(StreamK=3, StreamKForceDPOnly=1),
    "StreamK": dict(StreamK=3, StreamKForceDPOnly=0),
}
_NON_PERSISTENT = dict(StreamK=0, GlobalSplitU=1)
_PROBLEMS = {
    "f8": {},
    "mxf8": dict(
        ProblemType={"DestDataType": "s", "MXBlockA": 32, "MXBlockB": 32, "SupportUserArgs": True,
                     "Activation": True},
        MXLoadInst="TDM", MXScaleFormat="InMemorySwizzle", UseSgprForGRO=0, ForceDisableShadowInit=True),
}


@pytest.fixture(params=_ARCHS)
def target(request, gfx1250_iim):
    """(arch, capability map) with the process globals set up the way a build for that
    architecture has them; restored afterwards."""
    import rocisa
    from tensilelite.Common.Capabilities import applyArchCapOverrides
    from tensilelite.Common.GlobalParameters import (
        assignGlobalParameters, defaultSolution, globalParameters)
    from tensilelite.Common.ValidParameters import validParameters

    arch = request.param
    isaInfoMap = copy_isa_info_map(gfx1250_iim)
    applyArchCapOverrides(isaInfoMap, [arch])
    saved = [(params, copy.deepcopy(dict(params)))
             for params in (globalParameters, validParameters, defaultSolution)]
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, isaInfoMap)
    # A stepping shares its ISA with the base architecture; the name is how a build tells them apart.
    globalParameters["StinkyTofuArchName"] = arch if arch != "gfx1250" else ""
    try:
        yield arch, isaInfoMap
    finally:
        for params, values in saved:
            params.clear()
            params.update(values)
        rocisa.rocIsa.getInstance().setForceScaledWMMA(False)


def _derive(target, assembler, capsys, **overrides):
    from tensilelite.SolutionStructs.Solution import Solution

    _, isaInfoMap = target
    solution = Solution(_make_params(isaInfoMap, **overrides), False, True, False, assembler, isaInfoMap)
    return solution, capsys.readouterr().out


def _emit(solution, assembler):
    from codegen_harness import emit_one_kernel
    from config_harness import with_symbol_names
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    kernel, = generateKernelObjectsFromSolutions([solution])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    _, source, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, writer.sourceErrorReason if hasattr(writer, "sourceErrorReason") else error
    return writer, source, with_symbol_names(source)


def _assemble(tmp_path, source, arch):
    from config_harness import _assembler_or_reason

    assembler, reason = _assembler_or_reason()
    if assembler is None:
        pytest.skip(reason)
    path = tmp_path / ("kernel-%s.s" % arch)
    path.write_text(source)
    try:
        assembler(arch, 32, str(path), str(path.with_suffix(".o")))
    except RuntimeError as exc:
        pytest.fail("the kernel does not assemble for %s: %s" % (arch, exc))


def _instructions(named):
    """Instruction and label lines, without comments or the dependency-counter waits and
    padding the schedule decides."""
    lines = []
    for line in named.splitlines():
        line = re.sub(r"\s+", " ", line.split("//")[0]).strip()
        if not line or line.startswith(("/*", "*", ".", "s_wait_alu", "s_nop", "v_nop", "s_set_vgpr_msb")):
            continue
        # Cluster barrier labels carry a random suffix.
        lines.append(re.sub(r"(label_\w*?skipCB\w+?)_[A-Za-z0-9]{16}", r"\1_X", line))
    return lines


def _index(lines, label):
    return lines.index("label_%s:" % label)


def _scratch(lines):
    """Persistent kernels hold more named SGPRs, so the same temporaries get other numbers."""
    return [re.sub(r"\bs\d+\b", "sN", re.sub(r"s\[\d+:\d+\]", "s[N:N]", line)) for line in lines]
