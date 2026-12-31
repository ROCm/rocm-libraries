# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The one writer of the LDS memory tokens of a kernel written without the loop model.

Nothing else writes a token; `Tests/unit/source_only/test_check_memtoken_writes.py` enforces it.

- `LdsStorageMap.install` builds a kernel's token tables.
- `LdsCursor` moves the text phase of each LDS role where the writer emits a buffer swap.
- The `GirFrameRecorder` entry points put tokens on instructions (`ldsAccess`, `barrier`) and on
  the TDM components that issue them (`tdmIssue`, `tdmStore`), binding private tagger callbacks
  for those components to invoke when they issue.

The state lives in a single `LdsTokenState` dataclass on `writer.states.ldsTokens`. AdaptiveGemmNTAB
and RAP snapshot and restore `states` around code they emit twice, and a cursor kept anywhere else
would not come back with it. The recorder is a view over `states` and the writer's `ActionLog`, so
`recorderOf(writer)` builds one whenever it is needed, for a unit test's stub writer as for the
real one.

Each entry point names the storage the access touches and its role, and attaches the token the
legacy code computed for it, so the token stream does not change. A storage whose cursors leave no
choice (a local write; the epilogue, mailbox, staged-tile and store-remap storages) needs no token
from its call site: the entry point takes the one it can carry. With the storage check on
(`TENSILELITE_GIR_FRAME_CHECK=1` in the environment), it also asks
`LdsStorageMap.candidates` which token lists that storage can carry in that role at the current
cursors, and raises `GirFrameCheckError` for any other.

The check reads the same `LdsCursor` the tokens come from. It catches a call site that names the
wrong token or the wrong storage, not a cursor that is itself wrong: a swap that is missing or
emitted twice moves the token and the candidates together, and the check passes. For the fills and
reads of a recorded kernel, `Finalize` compares the tokens with the address swaps instead (K6).

In GIR frame modes Lower and Own, a kernel written without the loop model is also described to
StinkyTofu (`recordsKernel`). Between `beginRegion` and `endRegion` -- the region StinkyTofu
analyses -- each entry point puts provisional GIR action data on its instructions: one action per
call, naming the slot each token names as an absolute phase, and an `ActionRecord` in the kernel's
`ActionLog`. The swap helpers mark the instructions of each LDS-address swap with `swap`, and a TDM descriptor rebuild
marks its LDS-address writes with `rebuild`. `Finalize` then names the actions and their anchors in
program order and derives the frame contract from the marked swaps.

A kernel whose tokens nothing reads, or whose contract gives them back to StinkyTofu (Lower), gets
none (`Mode.writesTokens`): its entry points put only the action data on their instructions, and
`checkNoTokens` refuses one that has a token anyway.

The barrier planner runs on the finished kernel and asks which LDS buffers each instruction names
(`buffersOf`). The record of an instruction's action says it; an instruction StinkyTofu is told
nothing about, such as one outside that region or in a kernel that stays Off, takes a `NOTE` record
that says only this. The notes are gone before the kernel is converted (`dropNotes`).

Some legacy tokens name the buffer the DCP token gate collapses to rather than their storage's
phase. Under that gate the MXSA, MXSB, Metadata, B-owner and stash TDM arms carry the plain tensor
cursor, which the gate pins to buffer 0, while the reads of those operands carry the per-side
cursor. They are kept; the plain cursor is a fill candidate for this reason.

Decoupled PGR gives one LDS side two buffers and the other one, so its operands do not share a ring,
and with a shared descriptor set its tokens name no buffer at all. The buffer such an access goes to
comes from the slot cursors of its side (`LdsTokenState.slotIdx`) instead.
"""

import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

from .. import TDMSplit as _tdm_split
from ..DecouplePGR import (DCP_THICK_GATE_TOKENS, dcpLdsSide, decoupledSingleBuffered,
                           decoupledThickGateRelaxation, decouplePGRBlocks)
from ..TDMFuse import tdmFusedGroups, tdmMemberIsLive, tdmStashedMembers
from . import Mode as GirFrameMode

#: Storage kinds.
OPERAND = "operand"          # one operand's main-loop LDS buffers: A, B, MXSA, MXSB, Metadata
EPILOGUE = "epilogue"        # the epilogue vector scratch: bias, scaleAlpha, scaleA, scaleB
MAILBOX = "mailbox"          # the persistent work-item mailbox, over main-loop buffer 0
STAGED_TILE = "staged_tile"  # TDMStoreInst's staged C/D tile, over main-loop buffer 0
STORE_REMAP = "store_remap"  # storeRemap's staging, over main-loop buffer 0

#: Roles.
READ = "read"    # a ds_read
WRITE = "write"  # a ds_write
FILL = "fill"    # a tensor_load_to_lds
DRAIN = "drain"  # a tensor_store_from_lds


class Storage(NamedTuple):
    """An LDS storage an access touches: its kind, and for an operand its tensor."""
    kind: str
    tc: str = ""


def operand(tc):
    return Storage(OPERAND, tc)


EPILOGUE_LDS = Storage(EPILOGUE)
MAILBOX_LDS = Storage(MAILBOX)
STAGED_TILE_LDS = Storage(STAGED_TILE)
STORE_REMAP_LDS = Storage(STORE_REMAP)
#: What a barrier ordering the local writes guards: the write cursor of every operand.
LOCAL_WRITES = Storage(OPERAND)

#: Streams: each moves one kind of LDS address through an operand's buffers.
READ_STREAM = "read"      # the local-read address (localReadSwapOffsets)
TENSOR_STREAM = "tensor"  # the TDM LDS write address (tdmSwapLdsOffset)
WRITE_STREAM = "write"    # the local-write address (localWriteSwapOffsets)
_ROLE_STREAMS = {READ: READ_STREAM, WRITE: WRITE_STREAM, FILL: TENSOR_STREAM}

#: The main-loop operands, in storage-id order.
OPERANDS = ("A", "B", "MXSA", "MXSB", "Metadata")

#: Action record kinds.
ACCESS = "access"    # an LDS access through ldsAccess, tdmIssue or tdmStore
SWAP = "swap"        # the instructions of one LDS-address swap
REBUILD = "rebuild"  # LDS-address writes that keep their buffer, such as a TDM descriptor rebuild's
PARITY = "parity"    # a wave-parity test that touches no LDS and only gives its block an action
RESET = "reset"      # the LDS-address writes of a TDM descriptor rebuild back to buffer 0
FENCE = "fence"      # a workgroup barrier the writer keeps, with the buffers it guards
NOTE = "note"        # no action: the buffers an instruction names, for the barrier planner alone
ANCHOR = "anchor"    # a scheduling fence that emits nothing, which keeps an empty block a block of the frame
#: The kinds in no compute section: a fence the planner adds at the end, and an anchor, which
#: emits nothing. Neither sets the LDS addresses, so neither starts or ends a section.
UNSECTIONED = (FENCE, ANCHOR)


class ActionRecord(NamedTuple):
    """What the recorder notes about one action, by its provisional id: the stream an access
    belongs to, the kind of storage it touches and whether that rotates, the stream and operands a
    swap moves, or the stream of each buffer a fence guards ("" for one that does not rotate), in
    the order of its accesses. `ahead` is how many buffers past the one its LDS address points at an
    access goes, by its own offset: ExpandPointerSwap's second loop copy reads the other buffer that
    way instead of swapping the address. `detour` marks a swap on an arm the tokens do not follow
    (`GirFrameRecorder.detour`). `section` numbers the compute section the action is in, of which
    ReuseAcrossPersistent emits two; a fence or anchor is in none (`UNSECTIONED`), since the planner
    adds a fence at the end and an anchor is added after the recording.
    `buffers` is what the barrier planner takes an access or barrier to touch, as the numbers of
    `LdsTokenState`, or None when it names none. They can name what no access of the contract does,
    such as the epilogue's own buffer."""
    kind: str
    stream: str = ""
    rotating: bool = False
    members: tuple = ()
    storage: str = ""
    guards: tuple = ()
    ahead: int = 0
    detour: bool = False
    section: int = 0
    buffers: tuple = None

    def streamOf(self, index):
        """The stream the action's access number `index` rotates in, or "" when it does not."""
        if self.kind == FENCE:
            return self.guards[index]
        return self.stream if self.rotating else ""


@dataclass
class LdsTokenState:
    """Memory-token tables and cursor indices for one kernel, owned by `GirFrameRecorder`."""
    buffer0: int = 0
    buffer1: int = 1
    bufferMeta: int = 4
    # First token of the TDMSplit half-1 block used when tokens rotate. Buffer tokens occupy
    # 0..numLDSBlk-1 and metadata uses bufferMeta (4), so the half-1 block starts past both.
    splitBase: int = 8
    split: list = field(default_factory=list)
    dcp: dict = field(default_factory=dict)
    epilogue: int = 0
    dcpTokenGate: bool = False
    readIdx: int = 0
    tensorIdx: int = 0
    # The buffers a TDM fill can write where `tensorIdx` names another (`tensorTagged`).
    fillIdx: Optional[tuple] = None
    writeIdx: int = 0
    directToLdsIdx: int = 0
    # Under the DCP token gate, the read and tensor cursors of each side.
    sideIdx: dict = field(default_factory=lambda: {"read": {"A": 0, "B": 0},
                                                   "tensor": {"A": 0, "B": 0}})
    lockReadSwap: bool = False
    # Under decoupled PGR, how many LDS buffers each side has, and the one each cursor is at.
    blocks: dict = field(default_factory=dict)
    slotIdx: dict = field(default_factory=lambda: {"read": {"A": 0, "B": 0},
                                                   "tensor": {"A": 0, "B": 0}})


class Stamp(NamedTuple):
    """The provisional GIR action data of one action: what `_attachTokens` puts on its
    instructions until `Finalize` names the action and its anchor."""
    action: int
    kind: str  # a rocisa GirActionKind name
    accesses: tuple = ()


class ActionLog:
    """What the recorder notes about each action of one kernel, by its provisional id. It lives on
    the writer (`writer.girActions`), not on `states`: AdaptiveGemmNTAB and RAP restore `states`
    before they emit code a second time, and every copy stays in the kernel, so each copy's actions
    take ids of their own."""

    def __init__(self):
        self.records = {}
        #: How many compute sections were begun.
        self.sections = 0

    def add(self, record):
        action = len(self.records)
        self.records[action] = record._replace(section=max(self.sections - 1, 0))
        return action


class GirFrameCheckError(RuntimeError):
    """A kernel the GIR frame recorder or `Finalize` refuses: a token the storage its call site
    names cannot carry, or one the token strip cannot clear, an access that holds no LDS
    instruction, or a frame that misses an access or a swap (K1), writes a stream's LDS address
    without a mark (K5), or fills or reads a buffer its LDS address does not point at (K6)."""


def checking():
    """Whether the storage check runs."""
    return os.environ.get("TENSILELITE_GIR_FRAME_CHECK") == "1"


def recordsKernel(kernel):
    """Whether the recorder describes `kernel`'s LDS accesses to StinkyTofu: in GIR frame mode
    Lower or Own, for a kernel written without the loop model, which states its own contract."""
    return not kernel.get("UseLoopModel") and GirFrameMode.girFrameMode(kernel) != GirFrameMode.OFF


def notesBuffers(kernel):
    """Whether the recorder notes the buffers of every LDS access and barrier of `kernel`: when it
    is written without the loop model and the barrier planner may run on it."""
    return not kernel.get("UseLoopModel") and GirFrameMode.readsTokens(kernel)


def dropNotes(body, records):
    """Clear the action data of every instruction of `body` whose record is a NOTE."""
    from ...ir import sched_is_instruction
    for item in body.flatitems():
        data = item.getGirActionData() if sched_is_instruction(item) else None
        if data is not None and records[data["action_id"]].kind == NOTE:
            item.clearGirActionData()


def _stamp(inst, data):
    """Put the provisional GIR action data `data` on `inst`."""
    from rocisa.instruction import GirActionKind
    inst.setGirActionData(data.action, data.action, getattr(GirActionKind, data.kind),
                          [dict(access) for access in data.accesses])
    return inst


def _attachTokens(inst, tokens, data=None):
    """Put `tokens` on `inst`, and the provisional GIR action data `data` when there is one."""
    from rocisa.container import MemTokenData
    inst.setMemToken(MemTokenData(list(tokens)))
    if data is not None:
        _stamp(inst, data)
    return inst


def checkNoTokens(body, kernelName=""):
    """Refuse a token on any instruction of `body`, a kernel written without them. Tokens on some
    of its LDS accesses alone would order those against nothing."""
    from ...ir import sched_is_instruction
    left = [item for item in body.flatitems()
            if sched_is_instruction(item) and item.getMemToken() is not None]
    if left:
        raise GirFrameCheckError("%s is written without memory tokens, but %d instruction(s) carry "
                                 "one, such as %s"
                                 % (kernelName or "kernel", len(left),
                                    [type(item).__name__ for item in left[:3]]))


def liveOperands(kernel):
    """The main-loop operands `kernel` carries."""
    operands = ["A", "B"] + [tc for tc in ("MXSA", "MXSB") if tdmMemberIsLive(kernel, tc)]
    if (kernel.get("ProblemType") or {}).get("Sparse"):
        operands.append("Metadata")
    return tuple(operands)


def setMembers(kernel, tc):
    """The operands one TDM load or LDS-address swap issued for `tc` moves: the members of the
    fused set it owns, but a stashed member moves alone, and the subtile path, which keeps one
    descriptor per tensor, moves each tensor alone."""
    stashed = tdmStashedMembers(kernel)
    if tc not in stashed and not kernel.get("UseSubtileImpl"):
        for group in tdmFusedGroups(kernel):
            if tc in group:
                return tuple(member for member in group if member not in stashed)
    return (tc,)


def addressStreams(inst, kernel):
    """The (operand, stream) pairs whose LDS address `inst` writes."""
    from ...ir import sched_rocisa_view
    regName = getattr(getattr(sched_rocisa_view(inst), "dst", None), "regName", None)
    if regName is None:
        return ()
    for tc in OPERANDS:
        if regName.name == "LocalReadAddr%s" % tc:
            return ((tc, READ_STREAM),)
        if regName.name == "LocalWriteAddr%s" % tc:
            return ((tc, WRITE_STREAM),)
        if str(regName) == "tdm%sGroup0+1" % tc:
            return tuple((member, TENSOR_STREAM) for member in setMembers(kernel, tc))
    if regName.name == "LDSBufferReadInc":
        return tuple((tc, READ_STREAM) for tc in OPERANDS)
    if regName.name == "LDSBufferWriteInc":
        return tuple((tc, stream) for tc in OPERANDS for stream in (TENSOR_STREAM, WRITE_STREAM))
    return ()


def dropTokens(code):
    """Strip every token from `code`, a module or a list of items: under GIR frame mode Own, the
    GIR action data names the storage instead. Returns how many instructions held a token; only
    an instruction holds one, and anything else holding one would keep it past the strip."""
    from ...ir import sched_is_instruction
    stripped = 0
    for item in (code.flatitems() if hasattr(code, "flatitems") else code):
        if sched_is_instruction(item):
            if item.getMemToken() is not None:
                item.setMemToken(None)
                stripped += 1
        elif getattr(item, "getMemToken", None) is not None and item.getMemToken() is not None:
            raise GirFrameCheckError("a %s holds a memory token the GIR token strip cannot clear"
                                     % type(item).__name__)
    return stripped


def _flatItems(item):
    """Every item inside `item` when it is a module, else `item` itself."""
    return item.flatitems() if hasattr(item, "flatitems") else [item]


def _instructions(item, kinds):
    """`item` itself, or when it is a module every one of `kinds` inside it. A LogicalLeaf counts as
    the rocisa instruction it stands for."""
    from ...ir import sched_rocisa_view
    flatitems = getattr(item, "flatitems", None)
    if flatitems is None:
        return [item]
    return [inner for inner in flatitems() if isinstance(sched_rocisa_view(inner), kinds)]


class LdsStorageMap:
    """Which token names which LDS storage, in the tables `install` wrote into `states`."""

    def __init__(self, states):
        self.states = states

    @staticmethod
    def install(states, kernel):
        """Write `kernel`'s token tables and its starting cursors into `states.ldsTokens`."""
        t = states.ldsTokens = LdsTokenState()
        # Collapse legacy stages for 1LDSBuffer or a per-tensor single-buffered side;
        # per-tensor DCP tokens are installed below.
        if kernel["1LDSBuffer"] or decoupledSingleBuffered(kernel):
            t.buffer1 = 0
            t.split = [[1, 2], [1, 2]]
        else:
            # [bufferParity][half]; half-0 reuses buffer token so MXSA/MXSB share it
            t.split = [[t.buffer0, 2], [t.buffer1, 6]]
        if kernel["TDMPlusLdsBuf"] == 1:
            # Rotating tokens (see LdsCursor.next) reach numLDSBlk-1, so split needs one
            # row per physical buffer (indexing row 2 of the 2-row table above is out of range),
            # and buffer token 2 would otherwise collide with that table's half-1 token for
            # buffer 0 -- the barrier pass would then treat writes to buffer 2 and reads of buffer
            # 0's second half as the same resource. Renumber the half-1 tokens into a block
            # disjoint from the buffer tokens (0..numLDSBlk-1) and from bufferMeta, so
            # every token names exactly one LDS region. The 2-buffer numbering above is left
            # untouched so existing TDMSplit kernels keep their token stream byte-for-byte.
            half1Tokens = [t.splitBase + blk for blk in range(states.numLDSBlk)]
            reserved = set(range(states.numLDSBlk)) | {t.bufferMeta}
            assert not (set(half1Tokens) & reserved), \
                "TDMSplit half-1 tokens %s alias the buffer/metadata tokens %s; raise " \
                "splitBase(%u)" % (half1Tokens, sorted(reserved), t.splitBase)
            t.split = [[blk, half1Tokens[blk]] for blk in range(states.numLDSBlk)]
        # Separate A/B tokens let wait-count insertion relax the thick gate independently.
        gate = decoupledThickGateRelaxation(kernel)
        if gate is not None and gate.mechanism == DCP_THICK_GATE_TOKENS:
            _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(kernel)
            t.dcp = {
                "A": [0, 1 if numLdsBlkA > 1 else 0],
                "B": [2, 3 if numLdsBlkB > 1 else 2],
            }
            t.dcpTokenGate = True
            t.sideIdx = {kind: {side: t.dcp[side][0] for side in ("A", "B")}
                         for kind in ("read", "tensor")}
        if decoupledSingleBuffered(kernel):
            _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(kernel)
            t.blocks = {"A": numLdsBlkA, "B": numLdsBlkB}
        # Epilogue scratch must not alias a TDM/PAP token: otherwise scheduling
        # its LDS stores drains unrelated prefetched tensor loads.
        if kernel.get("_SeparateEpilogueLds", False):
            usedTokens = set(range(states.numLDSBlk)) | {t.bufferMeta}
            usedTokens.update(token for row in t.split for token in row)
            if t.dcpTokenGate:
                usedTokens.update(token for row in t.dcp.values() for token in row)
            t.epilogue = max(usedTokens) + 1
        states.girTagging = GirFrameMode.writesTokens(kernel)
        states.girRecording = recordsKernel(kernel)
        states.girNoting = notesBuffers(kernel)
        states.girRegionOpen = False
        # The writer keeps its barriers, and StinkyTofu is told what each one guards. Under Own GIR
        # places the fences, and the writer's go.
        states.girFencing = states.girRecording \
            and GirFrameMode.girFrameMode(kernel) == GirFrameMode.LOWER

    def ringOf(self, tc):
        """How many LDS buffers operand `tc` rotates through."""
        blocks = self.states.ldsTokens.blocks
        return blocks[dcpLdsSide(tc)] if blocks else self.states.numLDSBlk

    def slotsOf(self, storage, role, tc, tokens):
        """The buffers of operand `tc` a `role` access of `storage` carrying `tokens` touches. Under
        decoupled PGR the buffers of one side lie over several of the other's, so a storage that
        does not rotate is named as every one of them."""
        t = self.states.ldsTokens
        if not t.blocks:
            return [self.slotOf(int(token)) for token in tokens]
        if storage.kind != OPERAND:
            return range(self.ringOf(tc))
        return (t.slotIdx[_ROLE_STREAMS[role]][dcpLdsSide(tc)],)

    def slotOf(self, token):
        """The main-loop buffer `token` names. The recorded families name buffers by their index."""
        if not 0 <= token < self.states.numLDSBlk:
            raise GirFrameCheckError("token %d names no main-loop buffer of %d"
                                     % (token, self.states.numLDSBlk))
        return token

    def allTokens(self):
        """Every token the tables name, for the storage check and for a no-op atomic whose following
        tensor loads can write any LDS buffer. `buffer0` and `buffer1` are always among them: the
        first is in the buffer range, the second there or in `split`."""
        t = self.states.ldsTokens
        tokens = set(range(self.states.numLDSBlk)) | {t.bufferMeta, t.epilogue}
        tokens.update(token for row in t.split for token in row)
        if t.dcpTokenGate:
            tokens.update(token for row in t.dcp.values() for token in row)
        return tokens

    def candidates(self, storage, role):
        """The token lists `storage` can carry in `role` at the current cursors."""
        t = self.states.ldsTokens
        if storage.kind == EPILOGUE:
            return [[t.epilogue]]
        # These lie over main-loop buffer 0. TDMStoreInst rejects PrefetchAcrossPersistent, whose
        # next tile's loads would write that buffer under the staged tile (tdmStoreRejectReason).
        if storage.kind in (MAILBOX, STAGED_TILE, STORE_REMAP):
            return [[t.buffer0]]
        if role == WRITE:
            return [[t.writeIdx]]
        cursor = t.readIdx if role == READ else t.tensorIdx
        sides = t.sideIdx["read" if role == READ else "tensor"]
        if not t.dcpTokenGate:
            out = [[cursor]]
        elif role == READ:
            out = [[sides[dcpLdsSide(storage.tc)]]]
        else:
            out = [[cursor], [sides["A"]], [sides["B"]], sorted(set(sides.values()))]
        kernel = getattr(self.states, "kernel", {})
        if _tdm_split.split_of(kernel, storage.tc)[0] > 1 and 0 <= cursor < len(t.split):
            row = list(t.split[cursor])
            out += [[token] for token in row] + [row]
        return out

    def only(self, storage, role):
        """The token list `storage` carries in `role` when its cursors leave no choice: a local
        write, and the epilogue, mailbox, staged-tile and store-remap storages."""
        if storage.kind == OPERAND and role != WRITE:
            raise GirFrameCheckError("a %s of %s carries the token of its TDMSplit half, DCP side or "
                                     "GIR; the call site names its tokens" % (role, storage))
        candidates = self.candidates(storage, role)
        if len({tuple(tokens) for tokens in candidates}) != 1:
            raise GirFrameCheckError("a %s of %s can carry any of %s; the call site names its tokens"
                                     % (role, storage, candidates))
        return list(candidates[0])


class LdsCursor:
    """The text phase of each LDS role: the buffer the next read (`readIdx`), tensor load
    (`tensorIdx`), local write (`writeIdx`) or direct-to-LDS load (`directToLdsIdx`) touches, and
    under the DCP token gate the per-side read and tensor cursors. It advances where the writer
    emits a buffer swap."""

    def __init__(self, states):
        self.states = states

    def next(self, idx):
        """The buffer after `idx`.

        For the 3-buffer non-DTL TDM TDMPlusLdsBuf path the tokens rotate 0->1->2->0 (mod
        `numLDSBlk`) so each token names exactly one physical LDS buffer and stays in lockstep with
        the modulo-N address rotation in `tdmSwapLdsOffset` / `localReadSwapOffsets`. That keeps
        the auto barrier pass from either missing a write/read hazard or over-syncing the prefetch
        the 3rd buffer exists to hide. Every other configuration (2 buffers, DTL, PGR>=3) keeps the
        binary 0<->1 toggle.

        `TDMPlusLdsBuf == 1` alone names this path: assignDerivedParameters clears the parameter
        unless TDM A+B + PGR2, and pins NumLdsBlk to 3 wherever it stays set, so numLDSBlk needs no
        separate check. It is compared against 1 because the unresolved auto value -1 is truthy.
        """
        if self.states.kernel.get("TDMPlusLdsBuf", 0) == 1:
            return (idx + 1) % self.states.numLDSBlk
        t = self.states.ldsTokens
        return t.buffer1 if idx == t.buffer0 else t.buffer0

    def swapRead(self):
        """Advance the read cursor, and under the DCP gate each side's, unless `lockRead` froze it.

        The lock holds for every caller. The two swaps `_kernelBody` emits between loop bodies when
        `numItersPLR` is 0 (RAP's k-tiles, and the plain loop copies) never meet it: only an OptNLL
        body locks, those follow the loop, and AdaptiveGemmNTAB restores `states` before it emits
        the next loop."""
        t = self.states.ldsTokens
        if not t.lockReadSwap:
            t.readIdx = self.next(t.readIdx)
            self._swapSides("read")
            self._swapSlots("read")

    def swapTensor(self):
        """Advance the tensor cursor, and under the DCP gate each side's."""
        t = self.states.ldsTokens
        t.tensorIdx = self.next(t.tensorIdx)
        self._swapSides("tensor")
        self._swapSlots("tensor")

    def swapWrite(self):
        t = self.states.ldsTokens
        t.writeIdx = self.next(t.writeIdx)

    def swapDirectToLds(self):
        t = self.states.ldsTokens
        t.directToLdsIdx = self.next(t.directToLdsIdx)

    def _swapSides(self, kind):
        t = self.states.ldsTokens
        if t.dcpTokenGate:
            for side, current in t.sideIdx[kind].items():
                stages = t.dcp[side]
                t.sideIdx[kind][side] = stages[1] if current == stages[0] else stages[0]

    def _swapSlots(self, kind):
        t = self.states.ldsTokens
        for side, blocks in t.blocks.items():
            t.slotIdx[kind][side] = (t.slotIdx[kind][side] + 1) % blocks

    def lockRead(self):
        """Freeze the read cursor: from the OptNLL body on, every read stays on one buffer."""
        self.states.ldsTokens.lockReadSwap = True

    def mark(self):
        """Where every cursor stands, for `rewindTo`."""
        return deepcopy(self.states.ldsTokens)

    def rewindTo(self, mark):
        """Set every cursor back to `mark`, ahead of code that control enters where the code marked
        did, such as the next of several bodies of which one runs."""
        self.states.ldsTokens = deepcopy(mark)

    @contextmanager
    def tensorTagged(self, token, buffers):
        """Tag the tensor loads issued inside the block with `token`, then restore the cursor.

        A PAP prefetch group writes the bank its own token names, not the one the tensor cursor
        holds, and the cursor is the same afterwards. `buffers` are the banks the group can write,
        which StinkyTofu is told: a spatial cluster's `token` names another, and which one
        ReuseAcrossPersistent's group writes depends on how many k-tiles ran.
        """
        t = self.states.ldsTokens
        previous = t.tensorIdx, t.fillIdx
        t.tensorIdx, t.fillIdx = token, tuple(buffers)
        try:
            yield
        finally:
            t.tensorIdx, t.fillIdx = previous

    def resetForTailLoop(self):
        """Point every cursor at buffer 0 before tail-loop codegen."""
        t = self.states.ldsTokens
        t0 = t.buffer0
        t.writeIdx = t0
        t.readIdx = t0
        t.tensorIdx = t0
        t.directToLdsIdx = t0
        if t.dcpTokenGate:
            for sides in t.sideIdx.values():
                for side in sides:
                    sides[side] = t.dcp[side][0]
        for sides in t.slotIdx.values():
            for side in sides:
                sides[side] = 0

    def backEdgeMap(self):
        """Map each LDS token to the token naming the same LDS region one iteration later.

        A token names a physical buffer only for the iteration it was emitted from: the runtime LDS
        addresses advance one block per loop body, so on trip `k+1` the instruction tagged `t`
        touches whatever the instruction tagged `map[t]` touched on trip `k`.
        postMainLoopBarrierCheckAndReset uses that to carry loop-tail phases onto the right token
        across the back edge. Empty when the tokens do not rotate, which leaves the carry an
        identity, what the binary 0<->1 toggle already amounts to once ExpandPointerSwap's two loop
        copies have each taken it.

        A token is not an LDS buffer index, so the advance cannot be arithmetic on the token: the
        read path builds it as `split[buffer][half]`, which for TDMSplit puts the half-1
        tokens in a numbering disjoint from the buffer tokens. Rotate the buffer row with `next`,
        the same primitive codegen swaps with, then read the token back out of the same table so
        each LDS region stays in its own ring. Tokens outside the table (the metadata token) name
        no rotating buffer and are left out, so the caller's lookup falls back to identity.
        """
        if self.states.kernel.get("TDMPlusLdsBuf", 0) != 1:
            return {}
        splitTable = self.states.ldsTokens.split
        backEdgeMap = {}
        for buf, row in enumerate(splitTable):
            # One swap per loop body is what the body itself does to the read and tensor tokens,
            # so a whole iteration advances the buffer loopCopies times.
            nextBuf = buf
            for _ in range(self.states.unrollLoopCopies):
                nextBuf = self.next(nextBuf)
            for half, token in enumerate(row):
                backEdgeMap[token] = splitTable[nextBuf][half]
        return backEdgeMap

    def tailBarrierTokens(self):
        """Every token an explicit tail-loop barrier must list; the auto-barrier pass does not cover
        them."""
        t = self.states.ldsTokens
        tokens = [t.buffer0]
        if t.dcpTokenGate:
            for stages in t.dcp.values():
                tokens.extend(stages)
        if _tdm_split.any_split(self.states.kernel):
            for row in t.split:
                tokens.extend(row)
        return sorted(set(tokens))


class GirFrameRecorder:
    """The token entry points, over `states` and the kernel's `actions`: see the module docstring."""

    def __init__(self, states, actions=None):
        self.states = states
        self.actions = ActionLog() if actions is None else actions
        self.storages = LdsStorageMap(states)
        self.cursor = LdsCursor(states)

    def _check(self, storage, role, tokens):
        """Refuse `tokens` unless `storage` can carry them in `role` at the current cursors. The
        cursors themselves are taken as right; see the module docstring."""
        if not checking():
            return
        tokens = [int(token) for token in tokens]
        if storage is None:
            unknown = set(tokens) - self.storages.allTokens()
            if unknown:
                raise GirFrameCheckError("token(s) %s name no LDS storage of this kernel"
                                         % sorted(unknown))
            return
        candidates = self.storages.candidates(storage, role)
        if tokens not in candidates:
            raise GirFrameCheckError("%s: a %s of %s carries tokens %s; that storage carries one of %s"
                                     % (getattr(self.states, "kernelName", "") or "kernel", role,
                                        storage, tokens, candidates))

    def recording(self):
        """Whether an access emitted now is described to StinkyTofu: the kernel is recorded and
        its code lies in the region StinkyTofu analyses."""
        return bool(getattr(self.states, "girRegionOpen", False))

    def beginRegion(self):
        """Code from here on lies in the region StinkyTofu analyses, from the new tile's setup
        through the last no-load loop."""
        self.states.girRegionOpen = bool(getattr(self.states, "girRecording", False))
        if self.actions is not None:
            self.actions.sections += 1

    def endRegion(self):
        self.states.girRegionOpen = False

    def _newAction(self, record):
        return self.actions.add(record)

    def _tagging(self):
        """Whether the kernel's instructions carry tokens (`Mode.writesTokens`)."""
        return bool(getattr(self.states, "girTagging", True))

    def _tag(self, inst, tokens, data=None):
        """Put `tokens` on `inst` in a kernel written with them, and the provisional GIR action data
        `data` when there is one."""
        if self._tagging():
            return _attachTokens(inst, tokens, data)
        return inst if data is None else _stamp(inst, data)

    def _note(self, tokens):
        """The provisional data of an instruction that names the buffers `tokens` and is no action
        of the contract, or None when the kernel's buffers are not noted."""
        if not getattr(self.states, "girNoting", False):
            return None
        return Stamp(self._newAction(ActionRecord(NOTE, buffers=tuple(int(t) for t in tokens))),
                     "Other")

    def buffersOf(self, inst):
        """The buffers `inst` names, or None. When the storage check runs, its token must say the
        same, or be missing in a kernel written without tokens."""
        data = inst.getGirActionData()
        buffers = self.actions.records[data["action_id"]].buffers if data is not None else None
        if checking():
            memToken = inst.getMemToken()
            tokens = None if memToken is None else tuple(int(t) for t in memToken.tokens)
            if tokens != (buffers if self._tagging() else None):
                raise GirFrameCheckError("%s: a %s carries tokens %s but is recorded with buffers %s"
                                         % (getattr(self.states, "kernelName", "") or "kernel",
                                            type(inst).__name__, tokens, buffers))
        return buffers

    def _accessStamp(self, storage, role, tokens, ahead=0):
        """The provisional action data of a `role` access of `storage` carrying `tokens`: a note of
        them where no access is described, or None when there is nothing to say either.

        It states the slot each token names as an absolute phase; `Finalize` turns that into a
        generation and delta. A storage that does not rotate lies over main-loop buffer 0, as its
        token says, so it is named as that slot of every operand. An access that names no storage,
        which only the LDS no-op atomics do, is emitted outside the region and refused inside it."""
        if not self.recording():
            return self._note(tokens) if tokens else None
        if storage is None:
            raise GirFrameCheckError("an LDS access that names no storage lies in the region "
                                     "StinkyTofu analyses, which cannot describe it")
        kernel = self.states.kernel
        rotating = storage.kind == OPERAND
        if not rotating:
            members = liveOperands(kernel)
        elif role == FILL:
            members = setMembers(kernel, storage.tc)
        else:
            members = (storage.tc,)
        # The storage names a whole buffer, but a wave writes only its own part of one that does
        # not rotate: two of its writes never conflict across waves, while a read of it still may.
        crossAgent = kernel["NumThreads"] // kernel["WavefrontSize"] > 1 \
            and (rotating or role not in (WRITE, FILL))
        fillIdx = self.states.ldsTokens.fillIdx
        named = tokens
        if rotating and role == FILL and fillIdx is not None:
            named = fillIdx
            # A fill that can write any of several buffers follows no rotation: it is named as all.
            rotating = len(named) == 1
        accesses = tuple({"is_write": role in (WRITE, FILL), "operand": OPERANDS.index(member),
                          "ring": self.storages.ringOf(member), "gen": -1, "gdelta": 0,
                          "absolute": slot, "cross_agent": crossAgent}
                         for member in members
                         for slot in self.storages.slotsOf(storage, role, member, named))
        action = self._newAction(ActionRecord(ACCESS, _ROLE_STREAMS.get(role, ""), rotating,
                                              storage=storage.kind, ahead=ahead,
                                              buffers=tuple(int(t) for t in tokens) or None))
        return Stamp(action, "Tensor" if role in (FILL, DRAIN) else "Ds", accesses)

    def ldsAccess(self, item, storage, role, tokens=None, gir=False, ahead=0):
        """Put `tokens` on the LDS access `item`, or on every LDS instruction of the module `item`:
        a `role` access of `storage`. Without `tokens`, the one list the storage can carry
        (`LdsStorageMap.only`). `tokens=()` names none: the access keeps no token, and when it is
        recorded StinkyTofu learns of it without the storage it touches. `gir` says GIR chose the
        tokens, in its own numbering, so the storage check does not apply. `ahead` is the access's
        `ActionRecord.ahead`. A ds_bpermute moves data between lanes without touching LDS memory, so
        it carries the tokens, which the barrier planner orders it by, but describes no access. An
        `item` with no LDS instruction is refused: its access would go out without a token. Returns
        `item`."""
        from rocisa.instruction import DSBPermuteB32, DSLoadInstruction, DSStoreInstruction
        from ...ir import sched_rocisa_view
        kinds = (DSLoadInstruction, DSStoreInstruction)
        accesses = [inst for inst in _instructions(item, kinds)
                    if isinstance(sched_rocisa_view(inst), kinds)]
        if not accesses:
            raise GirFrameCheckError("a %s of %s was given a %s with no LDS instruction to tag"
                                     % (role, storage, type(item).__name__))
        unnamed = tokens is not None and len(tokens) == 0
        if tokens is None:
            tokens = self.storages.only(storage, role)
        elif not (gir or unnamed):
            self._check(storage, role, tokens)
        data = None if gir else self._accessStamp(storage, role, tokens, ahead)
        for inst in accesses:
            permute = isinstance(sched_rocisa_view(inst), DSBPermuteB32)
            if unnamed:
                if data is not None and not permute:
                    _stamp(inst, data)
            else:
                self._tag(inst, tokens, self._note(tokens) if permute and not gir else data)
        return item

    def retagWrite(self, write):
        """Put the token of the buffer the write cursor names now on `write`, a local write built
        earlier. Its operand and its own offset stay as they were built. Returns `write`."""
        data = write.getGirActionData()
        if data is None or self.actions.records[data["action_id"]].kind == NOTE:
            tokens = self.storages.only(LOCAL_WRITES, WRITE)
            self._tag(write, tokens, self._note(tokens))
            return write
        operands = [OPERANDS[access["operand"]] for access in data["accesses"]]
        return self.ldsAccess(write, operand(*operands), WRITE,
                              ahead=self.actions.records[data["action_id"]].ahead)

    def tdmIssue(self, comp, storage, tokens, girTokens=None):
        """Name the tokens the next load `comp` issues carries: GIR's when it states them, else
        `tokens`, a fill of `storage`. Returns them.

        The name is good for one load: issuing it unbinds the tagger, so a second load that was
        not named is refused instead of carrying the first one's tokens, which the cursor may have
        left behind. `comp.mem_token` stays: the component's `sync LDS` comment prints it."""
        if girTokens is not None:
            named = [int(token) for token in girTokens]
            action = None
        else:
            self._check(storage, FILL, tokens)
            named = list(tokens)
            action = self._accessStamp(storage, FILL, tokens)

        def tagOnce(inst):
            comp._tagLoad = None
            self._tag(inst, named, action)

        comp.mem_token = named
        comp._tagLoad = tagOnce
        return comp.mem_token

    def tdmStore(self, store, tokens=None):
        """Name the tokens the staged-tile transfers of `store` carry: by default the one list the
        staged tile can carry. Unlike `tdmIssue`, this names every transfer `store` issues: the
        staged tile has one token whatever the cursors do. Its loads fill the staged tile and its
        stores read it, as the buffer the token names, though the tile can be larger than one."""
        if tokens is None:
            tokens = self.storages.only(STAGED_TILE_LDS, DRAIN)
        else:
            self._check(STAGED_TILE_LDS, DRAIN, tokens)
        named = list(tokens)
        girLoad = self._accessStamp(STAGED_TILE_LDS, FILL, tokens)
        girStore = self._accessStamp(STAGED_TILE_LDS, DRAIN, tokens)
        store.mem_token = named
        store._tagStore = lambda inst, t=named, a=girStore: self._tag(inst, t, a)
        store._tagLoad = lambda inst, t=named, a=girLoad: self._tag(inst, t, a)
        return store

    def swap(self, item, tc, stream):
        """Mark the instructions of `item`, the swap of `tc`'s `stream` LDS address, as one action:
        it moves that stream of every operand it names on by one buffer. `Finalize` counts these
        on every path. An internal swap emits no instruction and moves no runtime address.
        Returns `item`."""
        from ...ir import sched_is_instruction
        if not self.recording():
            return item
        instructions = [inst for inst in _flatItems(item) if sched_is_instruction(inst)]
        if not instructions:
            return item
        members = setMembers(self.states.kernel, tc) if stream == TENSOR_STREAM else (tc,)
        data = Stamp(self._newAction(ActionRecord(SWAP, stream, True, members)), "Other")
        for inst in instructions:
            _stamp(inst, data)
        return item

    def paritySwap(self, item, test, tc):
        """Mark `item`, a swap of the TDM LDS address of the set of `tc` that branches on the wave
        parity `test` reads: each wave swaps the address of the operand its descriptor holds. Every
        wave runs `test`, so that instruction counts as the swap of the whole set, and the writes on
        the arms as moving nothing: a wave that skips one holds no descriptor of that operand.
        Returns `item`."""
        if not self.recording():
            return item
        self.swap(test, tc, TENSOR_STREAM)
        writes = [inst for inst in _flatItems(item)
                  if addressStreams(inst, self.states.kernel)]
        members = setMembers(self.states.kernel, tc)
        data = Stamp(self._newAction(ActionRecord(REBUILD, TENSOR_STREAM, members=members)), "Other")
        for inst in writes:
            _stamp(inst, data)
        return item

    def oneSide(self, item, side):
        """Narrow the fills of `item`, code that only the waves whose descriptors hold LDS side `side`
        run, to the operands of that side: a set that A and B share names both. A swap there would
        move a phase on some waves alone, so it is refused. Returns `item`."""
        from ...ir import sched_is_instruction
        if not self.recording():
            return item
        for inst in _flatItems(item):
            data = inst.getGirActionData() if sched_is_instruction(inst) else None
            if data is None:
                continue
            record = self.actions.records[data["action_id"]]
            if record.kind != ACCESS or record.stream != TENSOR_STREAM:
                raise GirFrameCheckError("%s: %s reads LDS or moves an LDS address on some waves alone"
                                         % (self.states.kernelName, inst))
            accesses = [access for access in data["accesses"]
                        if dcpLdsSide(OPERANDS[access["operand"]]) == side]
            if not accesses:
                raise GirFrameCheckError("%s: %s fills nothing of LDS side %s"
                                         % (self.states.kernelName, inst, side))
            _stamp(inst, Stamp(data["action_id"], "Tensor", accesses))
        return item

    def detour(self, item):
        """Mark the swaps in `item` as lying on an arm the tokens do not follow: it swaps addresses
        without moving the cursors, so the tokens past the join name buffers as the other arm leaves
        them, and `Finalize` takes its reference path down that one. Returns `item`."""
        if not self.recording():
            return item
        records = self.actions.records
        for inst in _flatItems(item):
            data = getattr(inst, "getGirActionData", lambda: None)()
            if data is not None and records[data["action_id"]].kind == SWAP:
                records[data["action_id"]] = records[data["action_id"]]._replace(detour=True)
        return item

    def parityTest(self, item):
        """Give the instructions of `item`, a test of the wave parity that touches no LDS, an action, so
        that the block they lie in has one: the header of the loop the buffers rotate in needs it, and
        a loop body that starts with a branch on the parity would have none. Returns `item`."""
        from ...ir import sched_is_instruction
        if self.recording():
            data = Stamp(self._newAction(ActionRecord(PARITY)), "Other")
            for inst in _flatItems(item):
                if sched_is_instruction(inst):
                    _stamp(inst, data)
        return item

    def rewrite(self, item, tc, stream):
        """Mark the instructions of `item` as one action that writes the `stream` LDS address of `tc`
        with the value it holds and so moves no stream. Returns `item`."""
        from ...ir import sched_is_instruction
        if not self.recording():
            return item
        instructions = [inst for inst in _flatItems(item) if sched_is_instruction(inst)]
        if instructions:
            data = Stamp(self._newAction(ActionRecord(REBUILD, stream, members=(tc,))), "Other")
            for inst in instructions:
                _stamp(inst, data)
        return item

    def rebuild(self, item, keeps):
        """Mark the TDM LDS-address writes of `item`, one rebuild of TDM descriptors, as one action
        that moves no stream. With `keeps` the rebuild puts each set back in the buffer it was in;
        it tells the buffers apart by one block offset, so it can keep one of two buffers only.
        Without, it leaves every set at buffer 0, and `Finalize` refuses an access of those streams
        after it. Returns `item`."""
        from ...ir import sched_is_instruction
        if not self.recording():
            return item
        writes, members = [], set()
        for inst in _flatItems(item):
            moved = [member for member, stream in addressStreams(inst, self.states.kernel)
                     if stream == TENSOR_STREAM] if sched_is_instruction(inst) else []
            if moved:
                writes.append(inst)
                members.update(moved)
        if not writes:
            return item
        if keeps and self.states.numLDSBlk != 2:
            raise GirFrameCheckError("%s: a TDM descriptor rebuild keeps one of two LDS buffers, but "
                                     "the kernel rotates %d" % (self.states.kernelName,
                                                                self.states.numLDSBlk))
        members = tuple(member for member in OPERANDS if member in members)
        data = Stamp(self._newAction(ActionRecord(REBUILD if keeps else RESET, TENSOR_STREAM,
                                                  members=members)), "Other")
        for inst in writes:
            _stamp(inst, data)
        return item

    def _fenceStamp(self, storage, tokens, guards):
        """The provisional action data of a barrier carrying `tokens`: a note of them when the
        kernel's barriers are not described or nothing says what this one guards. `Finalize` refuses
        the latter inside the region StinkyTofu analyses, and drops the data of a barrier outside it.

        A barrier that `guards` accesses guards the buffers those accesses name with its tokens, so
        it takes each one's operand and stream with its slot, and rotates with it. One ahead of the
        next local writes (`LOCAL_WRITES`) guards the buffer each operand is filled in next; the
        recorded families fill LDS with tensor loads, so it rotates with those. One that orders a
        storage that does not rotate guards slot 0 of every operand, as an access of it says. A token
        that names no main-loop buffer, such as the epilogue's own, has no slot."""
        if not getattr(self.states, "girFencing", False) \
                or not all(0 <= int(token) < self.states.numLDSBlk for token in tokens):
            return self._note(tokens)
        guarded = {}
        for inst, token in guards:
            data = inst.getGirActionData()
            if data is None:
                continue
            record, slot = self.actions.records[data["action_id"]], self.storages.slotOf(int(token))
            for index, access in enumerate(data["accesses"]):
                if access["absolute"] == slot:
                    stream = record.streamOf(index)
                    guarded.setdefault((stream, access["operand"], slot), (access, stream))
        if not guards and storage is not None:
            stream = TENSOR_STREAM if storage.kind == OPERAND else ""
            for member in liveOperands(self.states.kernel):
                for token in tokens:
                    access = {"is_write": bool(stream), "operand": OPERANDS.index(member),
                              "ring": self.states.numLDSBlk, "gen": -1, "gdelta": 0,
                              "absolute": self.storages.slotOf(int(token)), "cross_agent": True}
                    guarded[(stream, access["operand"], access["absolute"])] = (access, stream)
        if not guarded:
            return self._note(tokens)
        accesses, streams = zip(*guarded.values())
        return Stamp(self._newAction(ActionRecord(FENCE, guards=streams,
                                                  buffers=tuple(int(t) for t in tokens))),
                     "Fence", accesses)

    def barrier(self, item, tokens=None, storage=None, guards=()):
        """Put `tokens` on the barrier `item`, or on every barrier in it, which orders `storage`'s
        accesses, or for no storage in particular any the tables name. Without `tokens`, the one
        list `storage`'s writes carry. `guards` names the accesses that need it, as `(instruction,
        token)` pairs. Returns `item`."""
        from rocisa.instruction import SBarrier
        if tokens is None:
            if storage is None:
                raise GirFrameCheckError("a barrier that names no storage must name its tokens")
            tokens = self.storages.only(storage, WRITE)
        else:
            self._check(storage, WRITE, tokens)
        fence = self._fenceStamp(storage, tokens, guards)
        for inst in _instructions(item, (SBarrier,)):
            self._tag(inst, tokens, fence)
        return item


def recorderOf(writer):
    """The recorder over `writer`'s current states and its kernel's action log."""
    return GirFrameRecorder(writer.states, getattr(writer, "girActions", None))
