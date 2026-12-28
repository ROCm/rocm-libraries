# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The main-loop family of a gfx1250 kernel written without the loop model.

A family is the unit in which the token-to-contract migration hands kernels over to the GIR frame
pipeline: kernels of one family rotate their LDS buffers the same way, so one set of frame records
describes them all. `classify` returns exactly one family. When several features are present, the
one that changes the rotation most wins, in the order the checks are listed in `classify`.

Persistence is not a family. Almost every gfx1250 production kernel is a persistent StreamK
kernel, and a persistent kernel runs the same main loop once per tile: the tile loop only adds the
edge from one tile's epilogue to the next tile's prologue. `persistence` reports it so that each
family is checked with and without the tile loop. PrefetchAcrossPersistent is a family because it
carries LDS buffers across that edge.

`FAMILIES` lists them. MX, the metadata of a sparse operand, the wave count, `ScheduleIterAlg` and
`TDMFuse` change the storages and the agents of a family, not its rotation, so they make no family
of their own. TDMSplit has no family: Solution rejects it without the loop model. It rejects TDM on
one of A and B, and TDM with one LDS buffer, for every kernel, so those are out of scope.
"""

from ... import ExecutionPolicy

LOOP_MODEL = "loop_model"
OUT_OF_SCOPE = "out_of_scope"

TDM2_PGR2 = "tdm2_pgr2"
TDM2_PAP = "tdm2_pap"
TDM2_PGR1 = "tdm2_pgr1"
TDM2_EPS = "tdm2_eps"
TDM3 = "tdm3"
DCP = "dcp"
LOCAL_WRITE = "local_write"

FAMILIES = (TDM2_PGR2, TDM2_PAP, TDM2_PGR1, TDM3, DCP, TDM2_EPS, LOCAL_WRITE)

NOT_PERSISTENT = "none"
DATA_PARALLEL = "data_parallel"
STREAM_K = "stream_k"


def _tensorPgr(kernel):
    """The prefetch depth of A and of B. A per-tensor value of -1 inherits PrefetchGlobalRead."""
    pgr = int(kernel.get("PrefetchGlobalRead", 0) or 0)

    def level(tc):
        value = kernel.get("PrefetchGlobalRead%s" % tc)
        return pgr if value is None or int(value) < 0 else int(value)

    return level("A"), level("B")


def classify(kernel):
    """The family of `kernel`, a solution state or kernel dict."""
    if kernel.get("UseLoopModel"):
        return LOOP_MODEL
    tdmA, tdmB = bool(kernel.get("enableTDMA")), bool(kernel.get("enableTDMB"))
    if tdmA != tdmB or (tdmA and kernel.get("1LDSBuffer") == 1):
        return OUT_OF_SCOPE
    if not tdmA:
        return LOCAL_WRITE
    pgrA, pgrB = _tensorPgr(kernel)
    if pgrA != pgrB:
        return DCP
    if int(kernel.get("NumLdsBlk", 2) or 2) >= 3:
        return TDM3
    if kernel.get("ExpandPointerSwap"):
        return TDM2_EPS
    if kernel.get("PrefetchAcrossPersistent"):
        return TDM2_PAP
    if pgrA <= 1:
        return TDM2_PGR1
    return TDM2_PGR2


def persistence(kernel):
    """Whether `kernel` runs a tile loop, and which: StreamK or persistent data-parallel."""
    if ExecutionPolicy.isStreamK(kernel):
        return STREAM_K
    if ExecutionPolicy.isPersistentDataParallel(kernel):
        return DATA_PARALLEL
    return NOT_PERSISTENT
