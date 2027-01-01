# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GIR nodes -- the GEMM-dataflow IR (layer 2): what a program is made of.

Four sections, in dependency order: the nouns (Tile/Gen/Ref), the verbs (Move/Mma/Mark), the
control flow (Pred/terminators/Block/Program), and the two things layered directly on those --
the Ref accessors every hop-shaped question goes through, and the Region/PendingMark model the
analyses use to propose a Mark before a pass places it.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto


# ===========================================================================
# BlockRole / Phase — structural authority independent of opaque block ids
class BlockRoleKind(Enum):
    PROLOGUE = auto()
    PREFETCH_PEEL = auto()
    PREFETCH_SKIP = auto()
    PREFETCH_SKIP_ENTRY = auto()
    STEADY_COPY = auto()
    DRAIN = auto()
    SHORT = auto()
    JOIN = auto()
    PERSIST_GUARD = auto()  # skips the outer loop when there is no tile
    TILE_SETUP = auto()   # header of the outer loop: every pointer and ring is rebuilt here
    TILE_CLOSE = auto()   # latch of the outer loop: the tile is finished here
    PAP_COLD_LOAD = auto()  # first tile's chunk-0 load before entering the outer loop
    PAP_GUARD = auto()    # skips next-tile PAP prefetch on the last tile
    PAP_PREFETCH = auto()  # next tile's chunk-0 load inside the last drain stage
    RAP_REUSE_GUARD = auto()  # outer RAP branch: next reuse tile, next resident group, or exit
    RAP_SECTION = auto()   # one statically unrolled K-section (k in 0..R-1) inside a RAP tile
    OTHER = auto()


@dataclass(frozen=True)
class BlockRole:
    """LoopIR-projected role for a Block (opaque id ≠ taxonomy).

    `variant` distinguishes parallel tile copies within one program (0 for the
    default / fill copy, 1 for the RAP reuse copy) so emitters never inspect
    block label strings.
    """

    kind: BlockRoleKind = BlockRoleKind.OTHER
    index: int = 0
    count: int = 1
    variant: int = 0

    @classmethod
    def prologue(cls, peel_depth=0, variant: int = 0):
        return cls(BlockRoleKind.PROLOGUE, count=max(0, int(peel_depth)), variant=int(variant))

    @classmethod
    def steady_copy(cls, i: int, n: int, variant: int = 0):
        return cls(BlockRoleKind.STEADY_COPY, index=i, count=n, variant=int(variant))

    @classmethod
    def drain(cls, j: int = 0, variant: int = 0):
        return cls(BlockRoleKind.DRAIN, index=j, variant=int(variant))

    @classmethod
    def short(cls, j: int = 0, variant: int = 0):
        return cls(BlockRoleKind.SHORT, index=j, variant=int(variant))

    @classmethod
    def prefetch_peel(cls, generation: int, copies: int = 1, variant: int = 0):
        return cls(
            BlockRoleKind.PREFETCH_PEEL,
            index=int(generation),
            count=max(1, int(copies)),
            variant=int(variant),
        )

    @classmethod
    def prefetch_skip(cls, generation: int, variant: int = 0):
        return cls(BlockRoleKind.PREFETCH_SKIP, index=int(generation), variant=int(variant))

    @classmethod
    def prefetch_skip_entry(cls, generation: int, variant: int = 0):
        return cls(BlockRoleKind.PREFETCH_SKIP_ENTRY, index=int(generation), variant=int(variant))

    @classmethod
    def persist_guard(cls):
        return cls(BlockRoleKind.PERSIST_GUARD)

    @classmethod
    def tile_setup(cls, variant: int = 0):
        return cls(BlockRoleKind.TILE_SETUP, variant=int(variant))

    @classmethod
    def tile_close(cls, variant: int = 0):
        return cls(BlockRoleKind.TILE_CLOSE, variant=int(variant))

    @classmethod
    def pap_cold_load(cls, variant: int = 0):
        return cls(BlockRoleKind.PAP_COLD_LOAD, variant=int(variant))

    @classmethod
    def pap_guard(cls, variant: int = 0):
        return cls(BlockRoleKind.PAP_GUARD, variant=int(variant))

    @classmethod
    def pap_prefetch(cls, variant: int = 0):
        return cls(BlockRoleKind.PAP_PREFETCH, variant=int(variant))

    @classmethod
    def rap_reuse_guard(cls):
        return cls(BlockRoleKind.RAP_REUSE_GUARD)

    @classmethod
    def rap_section(cls, k: int, n: int, variant: int = 0):
        return cls(BlockRoleKind.RAP_SECTION, index=int(k), count=int(n), variant=int(variant))

    @classmethod
    def join(cls, generation: int = 0, variant: int = 0):
        return cls(BlockRoleKind.JOIN, index=int(generation), variant=int(variant))


@dataclass(frozen=True)
class RelativePhase:
    """Ref phase: loop-carried Relative(gen, delta) — replaces gen+gdelta triad."""

    gen: object
    delta: int = 0


@dataclass(frozen=True)
class AbsolutePhase:
    """Ref phase: Absolute(n) — replaces abs_gen."""

    value: int


# ===========================================================================
# 4.2  Tile, Gen, Ref -- the nouns
@dataclass(frozen=True)
class Tile:
    """A logical operand fragment -- 'what data', no color / no address.

 operand -- 'A'|'B'|'C'|'acc'|'scaleA'|'scaleB'|'meta'|... (open set; identity of an Mma
 operand is read from here, -- there is no separate `role` map).
 space -- 'global'|'shared'|'register'.
    """
    operand: str
    space:   str
    coord:   tuple = ()          # ((axis, val|None), ...) -- hashable form of the coord dict
    shape:   tuple = ()          # (("regs", n), ("bytes", n), ...) -- hashable size record


@dataclass(frozen=True)
class Gen:
    """A loop-carried GENERATION -- the ONE SSA value class in GIR.

 Defined by a Phi in a loop header; the back-edge transfer is v' = (v + adv) % ring.
 `ring` is the buffer ring size S (1 = in-place, the generation never changes).
    """
    id:   int
    ring: int


@dataclass(frozen=True)
class Ref:
    """A USE of a Tile inside an instruction.

    A shared Ref carries one explicit ``RelativePhase`` or
    ``AbsolutePhase``. Register refs carry a concrete group/slot/unit.
    """
    tile:     Tile
    phase:    object = None      # RelativePhase | AbsolutePhase | None
    # -- register residence (concrete after enumeration;)
    group:    object = None      # register group INDEX (0..VgprPartition-1); None if not a reg use
    slot:     object = None      # concrete rotation slot within that group
    reg_ring: object = None      # register rotation WIDTH W for this group -- a LoopIR fact GIR
                                 # CONSUMES : read from the LoopIR slot Expr.mod, never
                                 # decided in GIR; reg_band only validates it.
    unit_index: int = 0          # dense lifetime unit inside this group's rotation block
    unit_indexes: tuple = ()     # every lifetime unit this register write defines
    issue_axes: tuple = ()       # invariant axes that delimit re-read residency events
    covers:   tuple = ()
    # -- size --
    size_regs:  int = 0
    size_bytes: int = 0


# ===========================================================================
# 4.3  Move and Mma -- the verbs (unified srcs/dsts; semantics from Tile.operand)

# `FILL_OPS` is "lands in registers", which covers the DirectToVgpr hop that never touches LDS.
# The hazard each `deps` entry settles.  WAR splits on WHERE the refill lands: a rotation puts it
# in the next buffer, so the ring already orders it; in-place reuses the same one, so it does not.
HAZARD_KINDS = (
    "RAW-residency",   # read-after-write: the producer's data must still be resident
    "crossing-RAW",    # RAW whose producer is the PREVIOUS trip's tensor_load, across the back edge
    "rotation-WAR",    # write-after-read into the NEXT ring buffer -- the rotation is the order
    "inplace-WAR",     # write-after-read into the SAME buffer -- nothing but this edge orders it
)

MOVE_OPS = ("tensor_load", "ds_load", "global_load", "store")
FILL_OPS = ("ds_load", "global_load")


@dataclass
class Move:
    """THE data-movement verb: one hop down the memory hierarchy.

 srcs -- (Ref,) e.g. a global tile.
 dsts -- (Ref,) e.g. a shared tile at a Gen (a tensor_load), or a register (a ds_load).
 op   -- the LoopIR operation lowercased, one of `MOVE_OPS`; it names the INSTRUCTION, not a
         direction -- which side holds the shared ref says whether LDS is written or read.
 deps -- RAW + WAR edges carried from the LoopIR awaits (kind on each dep, / analysis).
    """
    srcs: tuple
    dsts: tuple
    op: str = ""
    deps: tuple = ()
    advance: int = 0
    issue: tuple = ()            # invariant-axis pass that owns this residency event
    # The movement's CANONICAL members.  A copy may carry refs for only the members present on
    # this region, but it is still one movement; readers key on identity, so it is stated here
    # rather than re-derived from whichever refs survived.
    unit: tuple = ()
    # True when a global->shared copy targets the NEXT outer tile (PAP prefetch) and therefore
    # rebuilds its global-read descriptor from scratch rather than advancing the current tile's.
    next_tile: bool = False


@dataclass
class Mma:
    """THE compute verb -- OPEN operand set via srcs/dsts.

 Operand identity (A vs B vs scaleA vs meta vs C) is read from each `Ref.tile.operand`;
 there is no `role` vocabulary. plain=(A,B); MX=(A,B,scaleA,scaleB); sparse=(A,B,meta);
 fused=(A,B,C). `dsts` is the accumulator ('acc').
 """
    srcs:  tuple
    dsts:  tuple
    coord: tuple = ()            # ((axis, val), ...) over the 6 axes
    block: str = ""             # hardware wmma block group
    deps:  tuple = ()


# ===========================================================================
# 4.4  Mark -- a semantic point (+ the region-based insertion model)
MARK_KINDS = (
    "phase_boundary", "swap", "gr_increment", "region_increment",
    "descriptor_enable", "gl2_prefetch", "chunk_pin", "buffer_pin",
    "guard_anchor",
)


@dataclass
class Mark:
    """A body element carrying NO data movement or compute -- only a GEMM-semantic FACT at a
    program point for L3 to realize (R-SEMANTIC).  `Mark('swap', {hop, gen_from, gen_to})` is
    the FACT "the read generation changes here", NOT a v_xor.

    kind -- one of MARK_KINDS (native from LoopIR structure, or produced by an analysis).
    """
    kind: str
    at:   dict = field(default_factory=dict)


# ===========================================================================
# 4.5  Control-flow primitives (the CFG terminators)
_PRED_OPS = (">=", ">", "==", "<", "<=", "!=")


@dataclass(frozen=True)
class Bound:
    """The right-hand side of a terminator predicate: the constant `const` when `var` is empty,
    else the trip-count symbol `var` offset by `const` (negative for `T - M`).
    """
    var:   str = ""
    const: int = 0

    def render(self) -> str:
        if not self.var:
            return str(self.const)
        if self.const:
            return f"{self.var} {'-' if self.const < 0 else '+'} {abs(self.const)}"
        return self.var


@dataclass(frozen=True)
class Pred:
    """A STRUCTURED symbolic predicate over trip-count symbols (no hardware): `lhs op rhs`."""
    lhs:   str
    op:    str
    rhs:   Bound = field(default_factory=Bound)
    label: str = ""

    def __post_init__(self):
        if self.op not in _PRED_OPS:
            raise ValueError(f"Pred.op {self.op!r} not in {list(_PRED_OPS)}")

    def render(self) -> str:
        return f"{self.lhs} {self.op} {self.rhs.render()}"

    def negated(self) -> "Pred":
        """The complement predicate (the fall-through arm of a branch on ``self``)."""
        return Pred(self.lhs, _NEGATED_OP[self.op], self.rhs)


_NEGATED_OP = {
    ">=": "<", "<": ">=", ">": "<=", "<=": ">", "==": "!=", "!=": "==",
}


@dataclass(frozen=True)
class Goto:
    """Unconditional terminator."""
    target: str


@dataclass(frozen=True)
class CondGoto:
    """Conditional terminator -- the peel-validity guard AND the loop back-edge.

 There is no separate loop-back primitive : the steady back-edge is just a CondGoto
 whose taken target dominates it. "Is this a back-edge?" is a graph property answered by
 back_edges(prog) over the CFG, not by a distinct node type.
 """
    pred:     Pred
    t_target: str                # taken block
    f_target: str                # fall-through block


@dataclass(frozen=True)
class Trips:
    """A loop's DYNAMIC TRIP COUNT: `(var - sub) // div`, or the constant `-sub` when `var` is ""."""
    var: str = "T"
    sub: int = 0
    div: int = 1

    def render(self) -> str:
        base = self.var if not self.sub else (
            f"{self.var} - {self.sub}" if self.var else str(-self.sub))
        return base if self.div == 1 else f"({base}) // {self.div}"


def trips_to_pred(trips: "Trips", label: str = "") -> Pred:
    """Encode a counted-loop trip test as a Pred for CondGoto (Pillar 4).

    ``Trips(var, sub, div)`` continues while ``(var - sub) // div > 0``. For the
    common ``div==1`` case that is ``var > sub`` (with empty var → constant).
    """
    lhs = trips.var or "T"
    return Pred(lhs, ">", Bound(const=int(trips.sub)), label=label)


def counted_back_edge(trips: "Trips", continue_target: str, exit_target: str, label: str = "") -> CondGoto:
    """General counted latch encoded as an ordinary conditional branch."""
    return CondGoto(trips_to_pred(trips, label=label), continue_target, exit_target)


@dataclass(frozen=True)
class Return:
    """Function-early-exit terminator -- a SINK with no successors."""


@dataclass(frozen=True)
class CondChain:
    """Multi-exit terminator -- an ORDERED chain of guarded exits, then a default."""
    arms:    tuple               # ((Pred, target), ...) -- ORDERED; first satisfied arm is taken
    default: str                 # fall-through when no arm matches
    default_label: str = ""      # scaffold label for the default edge, when it is a real branch

    def __post_init__(self):
        if not self.arms:
            raise ValueError("CondChain needs at least one guarded exit (use Goto for none)")
        for a in self.arms:
            if not (isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], Pred)):
                raise ValueError(f"CondChain arm {a!r} is not a (Pred, target) pair")


# ===========================================================================
# 4.6  Block and Program (the minimal CFG)
def successor_labels(blk):
    """THE successor list of a block -- the single authority every CFG walk uses."""
    return terminator_targets(blk.term)


def terminator_targets(term):
    """Where a terminator can go. THE definition -- every caller delegates here.

    Missing a case here is silent -- the caller just sees fewer successors -- so there is exactly
    one copy of it.
    """
    if isinstance(term, Goto):
        return [term.target]
    if isinstance(term, CondGoto):
        return [term.t_target, term.f_target]
    if isinstance(term, Return):
        return []                       # a sink: no successors, no dominance/back-edge role
    if isinstance(term, CondChain):
        return [tgt for _p, tgt in term.arms] + [term.default]
    return []


def is_loop_latch(term, edge_target=None):
    """Whether a ``CondGoto`` taken arm closes on ``edge_target``.

    The authoritative latch bit lives on ``Program.edge_semantics``; this
    syntax-only helper is intentionally conservative without a target.
    """
    return (
        isinstance(term, CondGoto)
        and edge_target is not None
        and term.t_target == edge_target
    )


# Leaving the modelled region is an edge like any other, so its destination is a block like any
# other -- one CFG, every consumer.
EXIT = "end"


@dataclass
class Block:
    """One GIR basic block; ``term`` is the sole CFG authority."""
    phase: str
    phis:  list = field(default_factory=list)
    body:  list = field(default_factory=list)
    term:  object = None
    role:  str = "all"
    block_role: object = field(default_factory=BlockRole)
    model_only: bool = False     # GIR reasons about this block; NO backend emits it (see below)

    @property
    def label(self) -> str:
        return self.phase

    @property
    def is_exit(self) -> bool:
        return self.phase == EXIT


class ExitBlock(Block):
    """The program's exit: nothing to run, and no successor to name.

    `phis` and `body` stay writable, and for the same reason: neither a phi nor a Mark is WORK.
    A phi is this join reconciling its predecessors; a Mark here is the exit stating what the
    code past it requires, which is the only way a consumer outside the program can be served.
    No instruction belongs in it -- there is nowhere for one to run.
    """

    def __init__(self):
        self.phase = EXIT
        self.phis = []
        self.body = []
        self.term = None
        self.role = "all"
        self.block_role = BlockRole()
        self.model_only = False


@dataclass(frozen=True)
class GenPhi:
    """A general frame phi: `gen = phi(pred0:value0, pred1:value1, ...)`.

    ``None`` forwards the value produced by that predecessor edge.
    """
    gen:       Gen
    incomings: tuple = ()


@dataclass
class Program:
    """The whole mainloop as one minimal CFG.

 blocks -- {label: Block}, insertion-ordered.
 entry -- entry block label.
 tiles -- interned Tile table (optional; may be empty).
    """
    blocks:  dict = field(default_factory=dict)
    entry:   str = "prologue"
    tiles:   dict = field(default_factory=dict)
    params:  dict = field(default_factory=dict)
    meta:    dict = field(default_factory=dict)
    version: int = 0
    pending: list = field(default_factory=list)   # PendingMarks from CollectPendingMarksPass
    # Canonical per-edge state and generation registry.
    edge_semantics: dict = field(default_factory=dict)  # {(src,dst): EdgeSemantics}
    edge_attrs:     dict = field(default_factory=dict)  # {(src,dst): EdgeAttr}
    gens:           dict = field(default_factory=dict)  # {(operand,region): Gen}

    def __post_init__(self):
        self.ensure_exit()

    def ensure_exit(self):
        """Every program has an exit, so `s in prog.blocks` keeps the exit arms by itself."""
        if EXIT not in self.blocks:
            self.blocks[EXIT] = ExitBlock()
        return self.blocks[EXIT]

    def add_block(self, blk: Block):
        """Append `blk`, keeping the exit last so it stays the sink of the insertion order."""
        tail = self.blocks.pop(EXIT, None)
        self.blocks[blk.label] = blk
        if tail is not None and blk.label != EXIT:
            self.blocks[EXIT] = tail
        return blk

    def block(self, label: str) -> Block:
        return self.blocks[label]

    def bump(self):
        self.version += 1

    def walk_rpo(self):
        """Reverse-postorder over the minimal CFG (follows terminators), so a block is yielded
        after its non-back-edge predecessors.  Back-edges (target dominates source) do not
        gate ordering."""
        order, seen, stack = [], set(), []
        succ_labels = successor_labels

        # iterative post-order, skipping edges that revisit an on-stack node (back-edges)
        def visit(label):
            stack.append(label)
            seen.add(label)
            for s in succ_labels(self.blocks[label]):
                if s in self.blocks and s not in seen:
                    visit(s)
            stack.pop()
            order.append(label)

        if self.entry in self.blocks:
            visit(self.entry)
        # any block unreachable from entry still appears (defensive), in insertion order
        for label in self.blocks:
            if label not in seen:
                order.append(label)
        order.reverse()
        return [self.blocks[l] for l in order]


# ===========================================================================
# Ref accessors -- the one answer to "which operand(s) does this hop name?"
SHARED = "shared"
REGISTER = "register"


def _shared_only(refs):
    """Every Ref in `refs` that resides in shared space, in order."""
    return tuple(r for r in refs if r.tile.space == SHARED)


def first_shared_ref(refs):
    """The single shared Ref in `refs`, or None.

    For the read hop, whose source is one operand's shared tile; a second shared src would be a
    different movement, not a member of this one.
    """
    for r in refs:
        if r.tile.space == SHARED:
            return r
    return None


def _rotation_state(ref):
    """The rotation state a shared Ref names -- what a pointer register must hold to serve it."""
    if isinstance(ref.phase, RelativePhase):
        return (ref.phase.gen.ring, ref.phase.delta, None)
    if isinstance(ref.phase, AbsolutePhase):
        return (None, 0, ref.phase.value)
    return (None, 0, None)


def copy_unit(inst):
    """`(members, refs)` for a global->shared copy Move, or `(None, None)` if `inst` is not one.

    `members` is the tuple of operand names the movement carries -- `('A',)` unfused, `('A','B')`
    for the fused AB group multi-wave TDM realizes as one aliased descriptor.
    """
    if not isinstance(inst, Move):
        return (None, None)
    refs = _shared_only(inst.dsts)
    if not refs:
        return (None, None)
    states = {_rotation_state(r) for r in refs}
    if len(states) > 1:
        raise RuntimeError(
            "GIR: fused copy movement %s names %d shared destinations whose pointers rotate "
            "DIFFERENTLY %s -- a fused group is one cooperative instruction, so its members must "
            "share a ring depth and an offset for one register to serve them all. Differing "
            "rotation needs separate pointers, which the swap/increment analyses cannot express "
            "as a single def."
            % (tuple(r.tile.operand for r in refs), len(refs), sorted(map(str, states))))
    return (tuple(inst.unit) if inst.unit else tuple(r.tile.operand for r in refs), refs)


def descriptor_unit(prog, members):
    """The DESCRIPTOR a copy movement issues on: the fused group it belongs to, not the members it
 happens to carry.  An asymmetric split gives region 0 the whole group and region 1 only the split
 member, and every pointer fact -- the region walk, the buffer swap -- belongs to the ONE physical
 descriptor both of them use."""
    keys = prog.meta.get("unit_regions", {}) or {}
    if tuple(members) in keys:
        return tuple(members)
    for key in keys:
        if set(members) <= set(key):
            return key
    return tuple(members)


def read_operand(inst):
    """The operand of a shared->register read Move, or None if `inst` is not one."""
    if not isinstance(inst, Move):
        return None
    src = first_shared_ref(inst.srcs)
    if src is None or not any(d.tile.space == REGISTER for d in inst.dsts):
        return None
    return src.tile.operand


def read_pointer_operands(prog):
    """Every operand that reads shared->register, in first-seen order."""
    out = []
    for block in prog.blocks.values():
        for inst in block.body:
            operand = read_operand(inst)
            if operand is not None and operand not in out:
                out.append(operand)
    return tuple(out)


def read_pointer_unit(prog, operand):
    """The read POINTER `operand` rotates: `descriptor_unit`'s mirror, from the target's groups.

    Absent any, every operand is its own pointer -- the per-operand `LocalReadAddr` xor.
    """
    for group in prog.meta.get("read_pointer_groups", ()) or ():
        if operand in group:
            return tuple(group)
    return (operand,)


def covered_coords(ref) -> tuple:
    """Every coordinate ONE reference fills -- its absorbed axes, re-inserted.

    `ref.covers` is `((axis, extent), ...)`: the inner axes this one instruction spans, which the
    hop's varying-axis set has already had removed. Empty means the reference fills exactly
    `ref.tile.coord`, which is every ordinary read.
    """
    axes = getattr(ref, "covers", None) or ()
    coord = ref.tile.coord
    if not axes:
        return (coord,)
    named = {a for a, _v in coord}
    out = [coord]
    for name, ext in axes:
        n = max(1, int(ext))
        if n <= 1:
            continue                  # degenerate: the cross product is the identity
        if name in named:             # partial coverage -- the coord holds the group index
            out = [tuple((a, v + j) if a == name else (a, v) for a, v in c)
                   for c in out for j in range(n)]
        else:                         # full absorption -- the axis left the varying set entirely
            out = [c + ((name, v),) for c in out for v in range(n)]
    return tuple(out)


BLOCK_ENTRY = "<entry>"
BLOCK_EXIT  = "<exit>"

# Where in its legal window a Mark lands.  The choice is per Mark kind, not global: a descriptor
# change wants to be as early as legal, a pointer change wants to sit between its two usages.
EARLIEST = "earliest"   # every TDM descriptor change: gr_increment and the copy-hop swap
MIDPOINT = "midpoint"   # the LDS read pointer, and the GL2 prefetch


@dataclass(frozen=True)
class Region:
    """A legal placement window over one block's body (opaque ordinals).

    block  -- the block LABEL the placement point lands in.
    after  -- place strictly AFTER this anchor (a body node, or BLOCK_ENTRY).
    before -- place strictly BEFORE this anchor (a body node, or BLOCK_EXIT).
    """
    block:  str
    after:  object = BLOCK_ENTRY
    before: object = BLOCK_EXIT
    policy: str = EARLIEST


def region_slot(body, anchor, opening):
    """A Region anchor as a slot index: `after` -> just past it, `before` -> the slot it occupies.

    Identity, never equality: Move/Mma/Mark are value-comparing dataclasses, so two structurally
    identical instructions in one body would otherwise resolve to the same slot."""
    if anchor is BLOCK_ENTRY or anchor == BLOCK_ENTRY:
        return 0
    if anchor is BLOCK_EXIT or anchor == BLOCK_EXIT:
        return len(body)
    for i, node in enumerate(body):
        if node is anchor:
            return i + 1 if opening else i
    return 0 if opening else len(body)


@dataclass
class PendingMark:
    """An un-placed Mark: the FACT (a Mark) plus WHERE it may legally go (a Region).

    `anchor` is filled by PlacementPass (a concrete body node or a boundary sentinel); apply
    inserts `mark` immediately before `anchor`, or at block entry/exit for a sentinel.
    """
    mark:   object            # a Mark
    region: Region
    anchor: object = None     # resolved by PlacementPass; None until then
    edges:  tuple = ()        # what this Mark is CHARGED with, for the layer that names it
    options: tuple = ()       # every legal Region, ACROSS BLOCKS; the naming layer picks one


def is_prologue_role(kind) -> bool:
    return kind in {
        BlockRoleKind.PROLOGUE,
        BlockRoleKind.PREFETCH_PEEL,
        BlockRoleKind.PREFETCH_SKIP,
        BlockRoleKind.JOIN,
    }


#: Control of the outer loop around one tile's pipeline.  These blocks hold no operation.
OUTER_LOOP_ROLES = frozenset({
    BlockRoleKind.PERSIST_GUARD,
    BlockRoleKind.TILE_SETUP,
    BlockRoleKind.TILE_CLOSE,
    BlockRoleKind.PAP_GUARD,
    BlockRoleKind.RAP_REUSE_GUARD,
})


def blocks_for_role(prog, kind, variant=None):
    """Blocks with ``kind`` in structural role order, independent of ids."""
    return tuple(sorted(
        (
            block
            for block in prog.blocks.values()
            if block.block_role.kind is kind
            and (variant is None or int(block.block_role.variant) == int(variant))
        ),
        key=lambda block: (int(block.block_role.variant), int(block.block_role.index)),
    ))


def pipeline_entry(prog) -> str:
    """Where one tile's pipeline starts: its prologue, or the program entry without one."""
    prologue = blocks_for_role(prog, BlockRoleKind.PROLOGUE)
    return prologue[0].label if prologue else prog.entry


def block_for_role(prog, kind, index=0, variant=None):
    """The unique block with one structural role/index (and optional tile `variant`)."""
    matches = tuple(
        block
        for block in blocks_for_role(prog, kind, variant=variant)
        if int(block.block_role.index) == int(index)
    )
    if len(matches) != 1:
        raise RuntimeError(
            "GIR requires exactly one %s(%d) block, found %d"
            % (kind.name, int(index), len(matches))
        )
    return matches[0]


def steady_copy_count(prog) -> int:
    return max(
        (
            int(block.block_role.count)
            for block in prog.blocks.values()
            if block.block_role is not None
            and block.block_role.kind is BlockRoleKind.STEADY_COPY
        ),
        default=1,
    )


def drain_count(prog) -> int:
    return sum(
        1
        for block in prog.blocks.values()
        if block.block_role is not None
        and block.block_role.kind is BlockRoleKind.DRAIN
    )


def frame_contract_basis(prog, block) -> int:
    """Block-local phase offset projected into StinkyTofu's stable frame."""
    if block.block_role.kind is not BlockRoleKind.DRAIN:
        return 0
    return -drain_count(prog) + int(block.block_role.index)


def chunk_index(prog, block) -> int:
    """Global chunk coordinate represented by a role."""
    role = block.block_role
    if role is None:
        return 0
    if role.kind in (BlockRoleKind.STEADY_COPY, BlockRoleKind.RAP_SECTION):
        return int(role.index)
    if role.kind is BlockRoleKind.DRAIN:
        return steady_copy_count(prog) + int(role.index)
    if role.kind is BlockRoleKind.SHORT:
        return int(role.index)
    return 0


def folded_frame_base(prog, block) -> int:
    """Chunk base used when the steady loop takes zero trips."""
    if block.block_role.kind not in {
        BlockRoleKind.STEADY_COPY,
        BlockRoleKind.DRAIN,
    }:
        return 0
    return chunk_index(prog, block) - 1


def reference_origin(prog, block) -> int:
    """Absolute origin added to a RelativePhase delta for timeline analyses.

    A delta is stated from the chunk the block computes, a drain's as much as a copy's.
    `frame_contract_basis` re-states it in StinkyTofu's frame, which is a different timeline.
    """
    return chunk_index(prog, block)


def pin_steps(prog, kind, unit, hop=None):
    """`{block: step}` for pins of `kind` naming this pointer.

    A pin carries a STEP, not a value, when the consumer it stands for runs past the block.
    """
    out = {}
    for lab, block in prog.blocks.items():
        for inst in block.body:
            if not isinstance(inst, Mark) or inst.kind != kind:
                continue
            if inst.at.get("step") is None or tuple(inst.at.get("unit") or ()) != tuple(unit):
                continue
            if hop is None or inst.at.get("hop") == hop:
                out[lab] = int(inst.at["step"])
    return out


def peel_unit_skew(prog):
    """Per-descriptor chunk lag derived from absolute prologue copies."""
    reached = {}
    for block in prog.blocks.values():
        if not is_prologue_role(block.block_role.kind):
            continue
        for inst in block.body:
            if not isinstance(inst, Move):
                continue
            members, dsts = copy_unit(inst)
            if (
                members is None
                or not dsts
                or not isinstance(dsts[0].phase, AbsolutePhase)
            ):
                continue
            unit = descriptor_unit(prog, members)
            reached[unit] = max(
                reached.get(unit, 0),
                int(dsts[0].phase.value),
            )
    deepest = max(reached.values(), default=0)
    return {
        unit: generation - deepest
        for unit, generation in reached.items()
        if generation != deepest
    }


def prefetch_guard(prog, prologue_label=None):
    """Derive the split prefetch ladder from block roles.

    When `prologue_label` is given, resolve the diamond rooted at that specific
    `PROLOGUE` block (needed when multiple prologues exist, e.g. RAP fill and
    reuse copies).
    """
    if prologue_label is not None:
        entry = prog.blocks.get(prologue_label)
        if entry is None or not isinstance(entry.term, CondGoto):
            return None
        targets = (prog.blocks.get(entry.term.f_target),
                   prog.blocks.get(entry.term.t_target))
        peel = next(
            (b for b in targets
             if b is not None and b.block_role.kind is BlockRoleKind.PREFETCH_PEEL),
            None,
        )
        if peel is None:
            return None
        skip = next(
            (b for b in targets
             if b is not None and b.block_role.kind is BlockRoleKind.PREFETCH_SKIP),
            None,
        )
        join = (prog.blocks.get(peel.term.target)
                if isinstance(peel.term, Goto) else None)
        if join is not None and join.block_role.kind is not BlockRoleKind.JOIN:
            join = None
    else:
        peel = next(
            (
                block for block in prog.blocks.values()
                if block.block_role.kind is BlockRoleKind.PREFETCH_PEEL
            ),
            None,
        )
        if peel is None:
            return None
        skip = next(
            (
                block for block in prog.blocks.values()
                if block.block_role.kind is BlockRoleKind.PREFETCH_SKIP
                and block.block_role.index == peel.block_role.index
            ),
            None,
        )
        join = next(
            (
                block for block in prog.blocks.values()
                if block.block_role.kind is BlockRoleKind.JOIN
                and block.block_role.index == peel.block_role.index
            ),
            None,
        )
    # The entry guard is a second diamond on the join's own edge, so its two arms are simply
    # where the join's terminator goes -- taken is the short trip's, the other the long trip's.
    entry_skip = entry_long = None
    if join is not None and isinstance(join.term, CondGoto):
        entry_skip, entry_long = join.term.t_target, join.term.f_target
    return {
        "gen": int(peel.block_role.index),
        "copies": int(peel.block_role.count),
        "block": peel.label,
        "skip": None if skip is None else skip.label,
        "join": None if join is None else join.label,
        "skip_entry": entry_skip,
        "entry": entry_long,
    }
