# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""alpha == 0 short-circuit of static StreamK (StaticGrid, and the static sub-path of Hybrid).

With alpha == 0 a part that does not start its tile skips to
PersistentLoopClose, which is right for the tree reduction (the starting part
writes beta*C). With the parallel reduction (AddressFlags == 0) every part
owns a workspace slot that the PostGSU kernel sums, so the parallel test must
come before the skip and branch past it.
"""

from unittest.mock import MagicMock

import pytest

# Prime the component registry before StreamK imports (avoids circular import).
from tensilelite.KernelWriterAssembly import KernelWriterAssembly  # noqa: F401

from rocisa.code import Module
from rocisa.instruction import SCBranchSCC0

from tensilelite.Common.DataType import DataType
from tensilelite.Components.StreamK import StreamKHybrid, StreamKTwoTileDPFirst
from tensilelite.ExecutionPolicy import normalize_execution_policy


def _writer():
    writer = MagicMock()
    writer.labels.getNameInc.side_effect = lambda name: name + "_1"
    # Stand-in for the long branch, so the target stays visible.
    writer.longBranchScc0.side_effect = lambda label, posNeg=0, **kw: SCBranchSCC0(
        labelName=label.getLabelName())
    writer.acquirePersistentConstSgpr.side_effect = lambda kernel, name: name
    writer.isPersistentConstantsToVgprEnabled.return_value = False
    return writer


def _finish_static_tile(cls, streamk, monkeypatch):
    monkeypatch.setattr(cls, "tileIndexToWorkGroup",
                        lambda self, writer, kernel, sTmp: Module("tileIndexToWorkGroup"))
    kernel = normalize_execution_policy({"StreamK": streamk})
    kernel["ProblemType"] = {"ComputeDataType": DataType("s")}
    return list(cls().finishStaticTile(_writer(), kernel, None, None, 0).flatitems())


def _index(text, predicate):
    return next(i for i, line in enumerate(text) if predicate(line))


@pytest.mark.parametrize("cls,streamk", [(StreamKTwoTileDPFirst, 3), (StreamKHybrid, 5)])
def test_parallel_parts_do_not_skip_their_store(cls, streamk, monkeypatch):
    items = _finish_static_tile(cls, streamk, monkeypatch)

    text = [str(x).split("//")[0].strip() for x in items]
    skip = _index(text, lambda t: t == "s_cbranch_scc0 label_PersistentLoopClose")
    start_test = _index(text, lambda t: t.startswith("s_cmp_eq_u32 s[sgprStreamKLocalStart], 0"))
    parallel_test = _index(text, lambda t: t.startswith("s_cmp_eq_u64 s[sgprAddressFlags:"))
    parallel_branch = text[parallel_test + 1]

    assert parallel_test < start_test < skip
    # The parallel branch lands on the alpha label, past the skip.
    assert parallel_branch.startswith("s_cbranch_scc1 label_SKAlphaCheck")
    alpha_label = parallel_branch.split()[-1]
    assert text.index(alpha_label + ":") > skip
