# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from .SdmaRingEmitter import CURSOR_PAIR_BYTES, FUSED_A2A_PEER_FIELDS, PEER_GROUP_BYTES

# Fused GEMM.A2A kernarg segment layout.
#
# When either A2A fusion mode is set, Signature appends a fixed-size segment at
# the tail of the kernarg buffer. These args are kernarg metadata ONLY -- no
# defineSgpr, not counted in numSgprToLoad. Readers take each arg on demand by
# absolute byte offset into a scratch SGPR freed right after use. A WG maps to a
# single dst_rank, so it reads exactly one peer group.
#
# The slot count is a COMPILE-TIME constant, independent of the runtime W.
FUSED_A2A_MAX_RANKS = 8

# The bound below is the wave32 arm's 31, not the wave64 arm's 63: neither this
# constant nor its C++ twin (client/include/FusedA2AKernArg.hpp) knows the wave
# width of the kernel that will consume it, so the only sound bound is the one
# that holds for both arms. 31 is the mask's CEILING, not a recommendation --
# the shipped 8 is the world size this ABI is built for, not a placeholder.
# `raise`, not `assert`: `python -O` strips asserts.
if FUSED_A2A_MAX_RANKS > 31:
    raise ValueError(
        "FUSED_A2A_MAX_RANKS=%d exceeds the %d the DRAIN EXEC mask can encode: the "
        "S_BFM width operand is 5 bits on the wave32 arm and 6 on the wave64 arm, so "
        "a world size of 32 (resp. 64) wraps the width to 0, EXEC becomes empty, the "
        "DRAIN poll never issues, and the barrier is silently skipped -- the epilogue "
        "then reads peer tiles that have not arrived. Re-derive the mask before "
        "raising this, and raise FUSED_A2A_MAX_RANKS in "
        "client/include/FusedA2AKernArg.hpp to match."
        % (FUSED_A2A_MAX_RANKS, 31))

FUSED_A2A_LINE_BYTES = 64


def _fusedA2AAlignLine(nbytes):
    return -(-nbytes // FUSED_A2A_LINE_BYTES) * FUSED_A2A_LINE_BYTES


# Counter-block region offsets, twinned with kCursorBytes / kCounter*Offset in
# client/src/DeviceContext.cpp; the flag-block offset and the
# FusedDrain bits with their namesakes in client/include/FusedA2AKernArg.hpp.
# The three leading counter regions are sized by FUSED_A2A_MAX_RANKS rather than
# the runtime W. Each region starts on a 64-byte line; the trailing
# variable-size region gets no tail padding.
FUSED_A2A_CURSOR_BYTES = _fusedA2AAlignLine(FUSED_A2A_MAX_RANKS * CURSOR_PAIR_BYTES)
FUSED_A2A_COUNTER2_OFFSET = FUSED_A2A_CURSOR_BYTES
FUSED_A2A_COUNTER3_OFFSET = _fusedA2AAlignLine(
    FUSED_A2A_COUNTER2_OFFSET + FUSED_A2A_MAX_RANKS * 4)
FUSED_A2A_COUNTER1_OFFSET = _fusedA2AAlignLine(FUSED_A2A_COUNTER3_OFFSET + 4)
FUSED_A2A_OUTBOUND_OFFSET = _fusedA2AAlignLine(FUSED_A2A_MAX_RANKS * 4)
# FusedA2A=A2AGemm layout of the same block: the cursor region is shared, then the
# flag block, then numTokenBlocks block tallies and one grid tally, then the election
# counters, each on the next line past the previous region.
FUSED_A2A_A2AGEMM_FLAG_OFFSET = FUSED_A2A_CURSOR_BYTES
# FusedA2A=A2AGemm layout of a peer's flagPtr block: done[src] is set once rank src
# has finished reading this rank's B.
FUSED_A2A_A2AGEMM_DONE_OFFSET = 0
FUSED_A2A_DRAIN_RECV = 1
FUSED_A2A_DRAIN_SEND = 2
# Bytes of the rank's own block one A2AGemm tail work-group copies.
FUSED_A2A_TAIL_COPY_BYTES = 65536

# (argName, byteSize) in addArg() order. Both the offset map and the segment
# size derive from this one list, so an arg added to the segment cannot reach
# only one of them:
#   peer_<j>_<f>     peer j's pointers, incl. self; field order and group stride
#                    come from SdmaRingEmitter
#   counter_ptr      this device's counter base
#   FusedDrain       runtime drain flag (NOT a compile-time gate)
#   FusedAM          A2A feature-row count (first AM rows PUSH, rest local)
#   FusedNumCu       this device's CU count
#
# One group per peer, so a work-group computes one base and reaches every
# pointer it needs for that peer by immediate offset.
_FUSED_A2A_SEGMENT_ARGS = (
    [("peer_%u_%s" % (j, f), 8)
     for j in range(FUSED_A2A_MAX_RANKS) for f in FUSED_A2A_PEER_FIELDS]
    + [("counter_ptr", 8),
       ("FusedMyRank", 4), ("FusedW", 4), ("FusedDrain", 4), ("FusedAM", 4),
       ("FusedNumCu", 4)])

def fusedA2AKernArgLayout():
    """Return {argName: intra-segment byte offset} for the fused-A2A segment.

    The offsets are relative to the segment base (peer_0_flagPtr == 0). Order and
    sizes MUST match the addArg() sequence in SignatureDefault.__call__.
    """
    layout = {}
    off = 0
    for name, size in _FUSED_A2A_SEGMENT_ARGS:
        layout[name] = off
        off += size
    return layout

FUSED_A2A_SEGMENT_BYTES = sum(size for _, size in _FUSED_A2A_SEGMENT_ARGS)

assert all(fusedA2AKernArgLayout()["peer_%u_%s" % (j, FUSED_A2A_PEER_FIELDS[0])] == j * PEER_GROUP_BYTES
           for j in range(FUSED_A2A_MAX_RANKS)), "peer groups must be contiguous from the segment base"
