# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The subtile LR and scale offset set-up lets the sgpr pool grow instead of failing in the checkout.

A pool that refuses to grow raises from the checkout, which hides the overflow that
handleSubtileRegisterOverflow reports for the kernels it covers.  These temporaries are checked out
with preventOverflow=False, so the register budget check judges the final count.
"""

import pytest

import tensilelite.KernelWriter as KW
from rocisa.enum import RegisterType
from subtile_mxfp8_odd_test_helpers import emit

pytestmark = pytest.mark.unit

_TAGS = {
    "_applyWavePartitionLROffset_tmpSgpr",
    "_lraTileAssignment_legacy_stmp",
    "_applyScaleWavePartitionLROffset_tmpSgpr",
    "_lraTileAssignmentScaleSwizzled_legacy_tmpSgpr",
}
# One-byte scales take the span as is, so they need no temporary for the span scaled by bpe.
_SCALE_SPAN_TAG = "_graTileAssignmentScaleSwizzledCommon_stmp"


class _RecordingPool:
    """Forwards to a RegisterPool and records the preventOverflow of every checkout by tag."""

    def __init__(self, pool, record):
        self._pool = pool
        self._record = record

    def checkOut(self, size, tag="_untagged_", preventOverflow=-1):
        self._record.setdefault(tag, set()).add(preventOverflow)
        return self._pool.checkOut(size, tag, preventOverflow)

    def __getattr__(self, name):
        return getattr(self._pool, name)


def test_lr_and_scale_offset_temporaries_do_not_prevent_overflow(monkeypatch, gp_gfx950, gfx950_iim, assembler):
    record = {}
    makePool = KW.RegisterPool

    def recordingPool(size, regType, *args, **kwargs):
        pool = makePool(size, regType, *args, **kwargs)
        return _RecordingPool(pool, record) if regType == RegisterType.Sgpr else pool

    monkeypatch.setattr(KW, "RegisterPool", recordingPool)
    emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 4, 4, 2, 2], 256, 1,
         PrefetchLocalRead=1, StreamK=3, GlobalSplitU=0)
    assert _TAGS <= record.keys()
    assert {tag: record[tag] for tag in _TAGS} == {tag: {False} for tag in _TAGS}
    assert _SCALE_SPAN_TAG not in record
