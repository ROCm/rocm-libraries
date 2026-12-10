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

`ROLLOUT_ORDER` is the order in which families are handed over: by their share of the gfx1250 and
gfx1250-strict production logic, then the families production does not use. MX, the wave count,
`ScheduleIterAlg` and `TDMFuse` change the storages and the agents of a family, not its rotation,
so they are attributes. TDMSplit has no family: Solution rejects it without the loop model.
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

ROLLOUT_ORDER = (TDM2_PGR2, TDM2_PAP, TDM2_PGR1, TDM3, DCP, TDM2_EPS)

#: What each family is, for reports.
DESCRIPTIONS = {
    TDM2_PGR2: "TDM on A and B, two LDS buffers, PrefetchGlobalRead 2",
    TDM2_PAP: "TDM on A and B, two LDS buffers, PrefetchAcrossPersistent: the next tile's "
              "prefetch is issued before the current tile's epilogue",
    TDM2_PGR1: "TDM on A and B, two LDS buffers, PrefetchGlobalRead 0 or 1",
    TDM2_EPS: "two LDS buffers with ExpandPointerSwap: two physical loop copies",
    TDM3: "three LDS buffers (TDMPlusLdsBuf)",
    DCP: "decoupled PGR: A and B prefetch to different depths",
    OUT_OF_SCOPE: "no TDM on both operands, sparse, or 1LDSBuffer: keeps memory tokens",
    LOOP_MODEL: "UseLoopModel: GIR authors the contract already",
}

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
    problemType = kernel.get("ProblemType", {}) or {}
    if kernel.get("UseLoopModel"):
        return LOOP_MODEL
    if not (kernel.get("enableTDMA") and kernel.get("enableTDMB")) \
            or problemType.get("Sparse") or kernel.get("1LDSBuffer") == 1:
        return OUT_OF_SCOPE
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


def attributes(kernel):
    """What varies inside a family: the tile loop, MX scales, the wave count, the schedule, the
    TDM fusion."""
    problemType = kernel.get("ProblemType", {}) or {}
    wavefront = int(kernel.get("WavefrontSize", 0) or 0)
    return {
        "persistence": persistence(kernel),
        "mx": bool(problemType.get("MXBlockA") or problemType.get("MXBlockB")),
        "waves": int(kernel.get("NumThreads", 0) or 0) // wavefront if wavefront else 0,
        "sia": kernel.get("ScheduleIterAlg"),
        "tdm_fuse": kernel.get("TDMFuse"),
    }
