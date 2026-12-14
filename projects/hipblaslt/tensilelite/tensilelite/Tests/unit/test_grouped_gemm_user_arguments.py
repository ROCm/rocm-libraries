# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Grouped GEMM kernels read each device UserArguments field into its own SGPRs.

When the caller passes a device pointer to GroupedGemm::run, the kernel takes the
LoadExternalStruct branch and reads its gemm's record of the public
DeviceUserArguments layout. That layout is fixed, whatever the kernel's
KernArgsVersion. The scalar loads in the branch issue with no wait between them
and may complete in any order, so two loads that write the same SGPR leave it
holding whichever result arrives last.

Checked on the kernels of the common GroupedGemm config
(Tests/common/groupedgemm/grouped_gemm.yaml), with each supported KernArgsVersion.
"""

import os
import re
import sys

import pytest

from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit

_CODEGEN = os.path.join(os.path.dirname(__file__), "characterization", "_codegen")
if _CODEGEN not in sys.path:
    sys.path.insert(0, _CODEGEN)

_CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "common", "groupedgemm",
                       "grouped_gemm.yaml")
_ARCH = "gfx942"

_EXTERNAL_BLOCK = re.compile(r"^label_LoadExternalStruct:\n(.*?)^label_LoadExternalStructEnd:",
                             re.M | re.S)
_SGPR_VALUE = re.compile(r"^\.set (sgpr\w+), (\d+)$", re.M)
_SCALAR_LOAD = re.compile(r"^s_load_dword\w*\s+(s\[[^\]]+\]|s\d+),", re.M)


def _registers(destination, values):
    """The SGPR numbers a load destination such as s37, s[28:43] or
    s[sgprAddressD:sgprAddressD+1] names."""
    if not destination.startswith("s["):
        return {int(destination[1:])}
    bounds = []
    for bound in destination[2:-1].split(":"):
        name, _, offset = bound.partition("+")
        bounds.append(int(name) if name.isdigit() else values[name] + int(offset or 0))
    return set(range(bounds[0], bounds[-1] + 1))


def _user_argument_loads(version, limit=8):
    """[(kernel name, [registers written by each load])] for the LoadExternalStruct
    block of each of the first kernels of the GroupedGemm config."""
    import config_harness as ch
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    assembler, iim = ch._toolchain_for(_ARCH)
    results = []
    with ch._isolated_globals_with_isa(iim):
        sols = ch._solutions_from_config_unguarded(_CONFIG, assembler, iim, limit_solutions=limit,
                                                   problem_index=0, problem_fingerprint=None,
                                                   expected_fork_count=None)
        kernels = sorted(generateKernelObjectsFromSolutions(sols),
                         key=lambda k: getKernelFileBase(False, k))[:limit]
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        for kernel in kernels:
            kernel["InternalSupportParams"]["KernArgsVersion"] = version
            base, src, err = ch._emit_one(kwa, kernel, False, True)
            assert err == 0, base
            block = _EXTERNAL_BLOCK.search(src)
            assert block, f"{base} has no LoadExternalStruct block"
            values = {name: int(value) for name, value in _SGPR_VALUE.findall(src)}
            loads = [_registers(d, values) for d in _SCALAR_LOAD.findall(block.group(1))]
            results.append((base, loads))
    return results


@pytest.mark.parametrize("version", [2, 3])
def test_user_argument_loads_write_disjoint_registers(version):
    results = _user_argument_loads(version)
    assert results
    for base, loads in results:
        assert loads, f"{base} loads no user arguments"
        written = set()
        for registers in loads:
            assert not registers & written, f"{base} loads s{sorted(registers & written)} twice"
            written |= registers
