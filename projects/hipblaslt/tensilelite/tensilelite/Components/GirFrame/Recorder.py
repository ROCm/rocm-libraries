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
would not come back with it. The recorder is a view over `states` with no state of its own, so
`recorderOf(writer)` builds one whenever it is needed, for a unit test's stub writer as for the
real one.

Each entry point names the storage the access touches and its role, and attaches the token the
legacy code computed for it, so the token stream does not change. A storage whose cursors leave no
choice (a local write; the epilogue, mailbox, staged-tile and store-remap storages) needs no token
from its call site: the entry point takes the one it can carry. With the storage check on
(`TENSILELITE_GIR_FRAME_CHECK=1` in the environment), it also asks
`LdsStorageMap.candidates` which token lists that storage can carry in that role at the current
cursors, and raises `GirFrameCheckError` for any other. The storages and roles named here are what
the accesses will be described with once the recorder states GIR frame facts instead of tokens.

The check reads the same `LdsCursor` the tokens come from. It catches a call site that names the
wrong token or the wrong storage, not a cursor that is itself wrong: a swap that is missing or
emitted twice moves the token and the candidates together, and the check passes.

Some legacy tokens name the buffer the DCP token gate collapses to rather than their storage's
phase. Under that gate the MXSA, MXSB, Metadata, B-owner and stash TDM arms carry the plain tensor
cursor, which the gate pins to buffer 0, while the reads of those operands carry the per-side
cursor. They are kept; the plain cursor is a fill candidate for this reason.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import NamedTuple

from .. import TDMSplit as _tdm_split
from ..DecouplePGR import (DCP_THICK_GATE_TOKENS, dcpLdsSide, decoupledSingleBuffered,
                           decoupledThickGateRelaxation, decouplePGRBlocks)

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
    writeIdx: int = 0
    directToLdsIdx: int = 0
    # Under the DCP token gate, the read and tensor cursors of each side.
    sideIdx: dict = field(default_factory=lambda: {"read": {"A": 0, "B": 0},
                                                   "tensor": {"A": 0, "B": 0}})
    lockReadSwap: bool = False


class GirFrameCheckError(RuntimeError):
    """A token that the storage its call site names cannot carry, or an access that is none."""



def checking():
    """Whether the storage check runs."""
    return os.environ.get("TENSILELITE_GIR_FRAME_CHECK") == "1"


def _attachTokens(inst, tokens):
    """Put `tokens` on `inst`."""
    from rocisa.container import MemTokenData
    inst.setMemToken(MemTokenData(list(tokens)))
    return inst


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
        # Epilogue scratch must not alias a TDM/PAP token: otherwise scheduling
        # its LDS stores drains unrelated prefetched tensor loads.
        if kernel.get("_SeparateEpilogueLds", False):
            usedTokens = set(range(states.numLDSBlk)) | {t.bufferMeta}
            usedTokens.update(token for row in t.split for token in row)
            if t.dcpTokenGate:
                usedTokens.update(token for row in t.dcp.values() for token in row)
            t.epilogue = max(usedTokens) + 1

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

    def swapTensor(self):
        """Advance the tensor cursor, and under the DCP gate each side's."""
        t = self.states.ldsTokens
        t.tensorIdx = self.next(t.tensorIdx)
        self._swapSides("tensor")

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

    def toggleWrite(self):
        """The ExpandPointerSwap even exit's write swap: the two-buffer toggle, also when tokens
        rotate over three buffers."""
        t = self.states.ldsTokens
        t.writeIdx = t.buffer1 if t.writeIdx == t.buffer0 else t.buffer0

    def lockRead(self):
        """Freeze the read cursor: from the OptNLL body on, every read stays on one buffer."""
        self.states.ldsTokens.lockReadSwap = True

    @contextmanager
    def tensorTagged(self, token):
        """Tag the tensor loads issued inside the block with `token`, then restore the cursor.

        A PAP prefetch group writes the bank its own token names, not the one the tensor cursor
        holds, and the cursor is the same afterwards.
        """
        t = self.states.ldsTokens
        previous = t.tensorIdx
        t.tensorIdx = token
        try:
            yield
        finally:
            t.tensorIdx = previous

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
    """The token entry points, over `states`: see the module docstring."""

    def __init__(self, states):
        self.states = states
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

    def ldsAccess(self, item, storage, role, tokens=None, gir=False):
        """Put `tokens` on the LDS access `item`, or on every LDS instruction of the module `item`:
        a `role` access of `storage`. Without `tokens`, the one list the storage can carry
        (`LdsStorageMap.only`). `gir` says GIR chose the tokens, in its own numbering, so the
        storage check does not apply. An `item` with no LDS instruction is refused: its access would
        go out without a token. Returns `item`."""
        from rocisa.instruction import DSLoadInstruction, DSStoreInstruction
        from ...ir import sched_rocisa_view
        kinds = (DSLoadInstruction, DSStoreInstruction)
        accesses = [inst for inst in _instructions(item, kinds)
                    if isinstance(sched_rocisa_view(inst), kinds)]
        if not accesses:
            raise GirFrameCheckError("a %s of %s was given a %s with no LDS instruction to tag"
                                     % (role, storage, type(item).__name__))
        if tokens is None:
            tokens = self.storages.only(storage, role)
        elif not gir:
            self._check(storage, role, tokens)
        for inst in accesses:
            _attachTokens(inst, tokens)
        return item

    def tdmIssue(self, comp, storage, tokens, girTokens=None):
        """Name the tokens the next load `comp` issues carries: GIR's when it states them, else
        `tokens`, a fill of `storage`. Returns them.

        The name is good for one load: issuing it unbinds the tagger, so a second load that was
        not named is refused instead of carrying the first one's tokens, which the cursor may have
        left behind. `comp.mem_token` stays for the callers that read it after the issue."""
        if girTokens is not None:
            named = [int(token) for token in girTokens]
        else:
            self._check(storage, FILL, tokens)
            named = list(tokens)

        def tagOnce(inst):
            comp._tagLoad = None
            _attachTokens(inst, named)

        comp.mem_token = named
        comp._tagLoad = tagOnce
        return comp.mem_token

    def tdmStore(self, store, tokens=None):
        """Name the tokens the staged-tile transfers of `store` carry: by default the one list the
        staged tile can carry. Unlike `tdmIssue`, this names every transfer `store` issues: the
        staged tile has one token whatever the cursors do."""
        if tokens is None:
            tokens = self.storages.only(STAGED_TILE_LDS, DRAIN)
        else:
            self._check(STAGED_TILE_LDS, DRAIN, tokens)
        named = list(tokens)
        store.mem_token = named
        store._tagStore = lambda inst, t=named: _attachTokens(inst, t)
        store._tagLoad = lambda inst, t=named: _attachTokens(inst, t)
        return store

    def barrier(self, item, tokens=None, storage=None):
        """Put `tokens` on the barrier `item`, or on every barrier in it, which orders `storage`'s
        accesses, or for no storage in particular any the tables name. Without `tokens`, the one
        list `storage`'s writes carry. Returns `item`."""
        from rocisa.instruction import SBarrier
        if tokens is None:
            if storage is None:
                raise GirFrameCheckError("a barrier that names no storage must name its tokens")
            tokens = self.storages.only(storage, WRITE)
        else:
            self._check(storage, WRITE, tokens)
        for inst in _instructions(item, (SBarrier,)):
            _attachTokens(inst, tokens)
        return item


def recorderOf(writer):
    """The recorder over `writer`'s current states."""
    return GirFrameRecorder(writer.states)
