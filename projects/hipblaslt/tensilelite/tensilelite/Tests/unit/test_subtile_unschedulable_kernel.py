# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A subtile candidate whose VGPR tile allocation never converges is dropped.

The MX multi-DU free-list allocator iterates the unrolled schedule until the
carried tile assignment repeats.  Some partition splits never repeat (2x18 MFMA
tiles split [8, 8, 2] along N).  That raises ScheduleNotConverged, which
KernelWriterAssembly drops as a per-kernel error (see
test_subtile_mxfp8_odd_scale_modes.test_partition_candidate_that_does_not_converge).
"""

from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import (
    LogicalScheduler,
    ReadGranularity,
    ScheduleNotConverged,
    SchedulerConfig,
    UnschedulableKernelError,
)

pytestmark = pytest.mark.unit


def _multiDuConfig(partitionSizeN):
    """The scheduler config mainLoop builds for MXFP8 MIWaveTile 2x18, DepthU 256, PGR1."""
    gran = ReadGranularity
    return SchedulerConfig(
        numMFMATilesM=2, numMFMATilesN=18, numSubIterK=1,
        lrA=gran(1, 1), lrB=gran(1, 1), grA=gran(1, 1), grB=gran(2, 1),
        lrSA=gran(2, 2), lrSB=gran(2, 2), grSA=gran(2, 2), grSB=gran(18, 2),
        partitionSizeM=2, partitionSizeN=partitionSizeN, pgr=1)


def test_non_converging_allocation_raises_not_converged():
    cfg = _multiDuConfig(9)
    assert cfg._partitionSizesN == [8, 8, 2]
    with pytest.raises(ScheduleNotConverged, match="did not converge after 8 unroll"):
        LogicalScheduler(cfg).build()


@pytest.mark.parametrize("partitionSizeN", [18, 6])
def test_converging_neighbours_still_build(partitionSizeN):
    LogicalScheduler(_multiDuConfig(partitionSizeN)).build()


def test_unschedulable_is_tolerated_by_get_source_file_string(monkeypatch):
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    def raiseUnschedulable(kernel):
        raise UnschedulableKernelError("assign_vgpr_tiles did not converge")

    kwa = object.__new__(KernelWriterAssembly)
    kwa.states = SimpleNamespace()
    monkeypatch.setattr(kwa, "_getKernelSource", raiseUnschedulable, raising=False)
    errcode, code = kwa.getSourceFileString({"KernelLanguage": "Assembly"})
    assert (errcode, code) == (-2, "")
