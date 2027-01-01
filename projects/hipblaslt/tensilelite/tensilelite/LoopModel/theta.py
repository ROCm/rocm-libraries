# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field

from .loopir import (
    DS_LOAD,
    GLOBAL,
    GLOBAL_LOAD,
    REGISTER,
    SHARED,
    STORE,
    TENSOR_LOAD,
)


def group_labels(count: int) -> tuple:
    """Register groups are indexed, not named: group i is `g{i}` for every count."""
    return tuple(f"g{i}" for i in range(count))


#: Canonical mapping from ReuseAcrossPersistent value (0, 1, 2) to resident operand names.
RAP_RESIDENT_TCS = {0: (), 1: ("A", "MXSA"), 2: ("B", "MXSB")}
RAP_RESIDENT_SIDE = {1: "A", 2: "B"}


def rap_resident_tcs(rap: int) -> tuple:
    """Tensor chars held resident for ReuseAcrossPersistent (0 -> (), 1 -> A/MXSA, 2 -> B/MXSB)."""
    return RAP_RESIDENT_TCS[int(rap or 0)]


def rap_resident_side(rap: int):
    """Primary matrix side ('A' or 'B') held resident by ReuseAcrossPersistent, or None."""
    return RAP_RESIDENT_SIDE.get(int(rap or 0))


def rap_min_resident_ktiles(pgr: int) -> int:
    """Minimum number of resident k-tiles required by RAP (`PrefetchGlobalRead + 1`)."""
    return max(1, int(pgr) + 1)

@dataclass
class Fragment:
    """Register placement and the movement that fills it."""
    broadcast_axes: set = field(default_factory=set)
    parts: tuple = (1,)
    labels: tuple = None
    grouping_mode: str = None
    group_policy: dict = None
    fragment_elements: int = 4
    vector_elements: int = 0
    coverage: object = None
    instances_per_instruction: int = 1
    agent_group_size: int = 0
    coverage_stride: int = 1             #: tiles between a sub-agent and its partner
    offsets: dict = field(default_factory=dict)
    ring_depths: dict = None          #: VA -- buffers of one unit, per group
    vgpr_group: int = 1               #: VG -- the factor the prefetch unit is DIVIDED by
    coverage_tiles: int = 0           #: tiles the parent operand's ring covers, 0 when it is one
    read_lead: int = -1               #: PLR in THIS operand's units, -1 when it is the parent's
    agent_axis: object = None          #: free axis this fragment's agent walks, or None
    carrier_slot: int = 0              #: placed carrier width; 0 asks geometry for the capacity

    space = REGISTER

    def __post_init__(self):
        if isinstance(self.parts, int):
            if self.parts < 1:
                raise RuntimeError(f"Fragment.parts={self.parts} must be >=1")
            self.parts = (1,) * self.parts

    def groups(self) -> tuple:
        if self.labels is not None:
            return tuple(self.labels)
        return tuple(f"g{i}" for i in range(len(self.parts)))

    def policy_of(self, group):
        gp = self.group_policy or {}
        return gp.get(group, gp.get("*", "unroll"))


@dataclass(frozen=True)
class RegionLayout:
    """Storage-region geometry for one shared placement."""
    axes: tuple = ()
    span: dict = field(default_factory=dict)
    free_split: int = 1
    wave_span: int = 1
    agents: int = 1                   #: waves executing one instruction; 1 is no agent variation
    free_tiles: int = 0               #: free TILES the operand spans, MIWaveTile * MIWaveGroup
    wave_granule: int = 0             #: tiles one wave group covers before it repeats, VW * WG
    #: The extra axes a WmmaFactor makes, a superset of `axes` -- every storage region is one
    #: value of such an axis, but a factor need not have storage behind it.  Empty means the
    #: two coincide, which is every kernel whose factors come from TDMSplit.
    factor_axes: tuple = ()

    @property
    def order_axes(self) -> tuple:
        """The axes TRAVERSAL treats as the extra level; `axes` is what STORAGE is cut on."""
        return self.factor_axes or self.axes

    @property
    def wave_relative(self) -> bool:
        """Whether ONE instruction's region depends on the agent that executes it.

        One wave group covers `VW * WG` tiles before it repeats, so a region holding a whole
        number of those groups holds the same tiles for every agent.  A region that does not --
        `ceil(free_tiles / free_split) % wave_granule != 0` -- cuts a group in half, and the
        agents of one read then land on opposite sides of the boundary.  A wave confined to
        fewer regions than exist is the same statement, so `wave_span < free_split` is kept:
        never wrong, only too narrow.
        """
        if max(1, int(self.wave_span)) < max(1, int(self.free_split)):
            return True
        split = max(1, int(self.free_split))
        if split <= 1 or max(1, int(self.agents)) <= 1:
            return False
        tiles, granule = int(self.free_tiles), int(self.wave_granule)
        if tiles <= 0 or granule <= 0:
            return True        # unmeasured: assume the cut aliases rather than miss a hazard
        return (-(-tiles // split)) % granule != 0

    def index(self, coord) -> tuple:
        at = dict(coord)
        return tuple(int(at.get(axis, 0)) // max(1, int(self.span.get(axis, 1)))
                     for axis in self.axes)


@dataclass
class Global:
    """Global-memory placement."""
    vector_elements: int = 0
    coverage: object = None
    offsets: dict = field(default_factory=dict)

    space = GLOBAL


@dataclass
class Shared:
    """Shared-memory placement and its incoming copy."""
    vector_elements: int = 0
    split: int = 1
    ring_depth: int = 0
    regions: RegionLayout = field(default_factory=RegionLayout)
    coverage: object = None
    offsets: dict = field(default_factory=dict)

    space = SHARED


@dataclass(frozen=True)
class Movement:
    """Movement between adjacent placements."""
    source: object
    destination: object

    @property
    def src(self) -> str:
        return self.source.space

    @property
    def dst(self) -> str:
        return self.destination.space

    @property
    def vector_elems(self) -> int:
        return int(getattr(self.destination, "vector_elements", 0) or 0)

    @property
    def coverage(self):
        return getattr(self.destination, "coverage", None)

    @property
    def agent_group_size(self) -> int:
        return int(
            getattr(self.destination, "agent_group_size", 0) or 0
        )

    @property
    def coverage_stride(self) -> int:
        return max(1, int(getattr(self.destination, "coverage_stride", 1) or 1))

    @property
    def split(self) -> int:
        return max(1, int(getattr(self.destination, "split", 1) or 1))

    @property
    def is_bulk(self) -> bool:
        return self.op is TENSOR_LOAD

    @property
    def op(self):
        if (self.src, self.dst) == (GLOBAL, SHARED):
            return TENSOR_LOAD
        if (self.src, self.dst) == (SHARED, REGISTER):
            return DS_LOAD
        if (self.src, self.dst) == (GLOBAL, REGISTER):
            return GLOBAL_LOAD
        if (self.src, self.dst) in (
            (REGISTER, SHARED),
            (SHARED, GLOBAL),
            (REGISTER, GLOBAL),
        ):
            return STORE
        raise RuntimeError(
            f"movement {self.src}->{self.dst} has no LoopIR operation"
        )

    @property
    def offsets(self) -> dict:
        return getattr(self.destination, "offsets", {})


@dataclass
class Trajectory:
    """Ordered placements for one operand."""
    placements: list

    def __init__(self, *placements):
        if len(placements) == 1 and isinstance(placements[0], (list, tuple)):
            placements = tuple(placements[0])
        self.placements = list(placements)
        if not self.placements:
            raise RuntimeError("a trajectory needs at least one placement")
        self._derive()

    def _derive(self):
        """Settle what the placement list implies.  Every mutator below ends by calling this.

        A hop is a PAIR of neighbours, so the movements and the four lookups are all restated
        whenever `placements` changes -- and only then.
        """
        self._movements = tuple(Movement(a, b)
                                for a, b in zip(self.placements, self.placements[1:]))
        self._shared = next((p for p in self.placements if isinstance(p, Shared)), None)
        self._fragment = next((p for p in reversed(self.placements)
                               if isinstance(p, Fragment)), None)
        self._shared_fill = next((m for m in self._movements
                                  if isinstance(m.destination, Shared)), None)
        self._fragment_fill = next((m for m in self._movements
                                    if isinstance(m.destination, Fragment)), None)
        fill = self._fragment_fill
        self._shared_read = fill if fill is not None and isinstance(fill.source, Shared) else None

    @property
    def movements(self) -> tuple:
        return self._movements

    @property
    def shared(self):
        return self._shared

    @property
    def fragment(self):
        return self._fragment

    @property
    def shared_fill(self):
        return self._shared_fill

    @property
    def fragment_fill(self):
        return self._fragment_fill

    @property
    def shared_read(self):
        return self._shared_read

    def add(self, placement):
        self.placements.append(placement)
        self._derive()

    def replace(self, old, new):
        self.placements[self.placements.index(old)] = new
        self._derive()


@dataclass
class Operand:
    """Tensor identity and its placement trajectory."""
    name: str
    free_mode: str
    trajectory: Trajectory
    elem_bytes: int = 2
    role: str = "input"
    effect: object = None

    @property
    def is_output(self) -> bool:
        return self.role == "output"

    @property
    def is_input(self) -> bool:
        return self.role == "input"

    @property
    def kind(self) -> str:
        """``mma``, ``scale``, or ``output``.

        The two matrix inputs are ``mma``. Every other fragment input, including
        MX scales and metadata, is ``scale``.
        """
        if self.is_output:
            return "output"
        if self.name in ("A", "B"):
            return "mma"
        if self.is_input and self.fragment is not None:
            return "scale"
        return "other"

    @property
    def movements(self) -> tuple:
        return self.trajectory.movements

    @property
    def fragment(self):
        return self.trajectory.fragment

    @fragment.setter
    def fragment(self, value):
        old = self.trajectory.fragment
        if old is None:
            self.trajectory.add(value)
        else:
            self.trajectory.replace(old, value)

    @property
    def frag_elems(self) -> int:
        return self.fragment.fragment_elements if self.fragment is not None else 0

    @property
    def lds_buffers(self) -> int:
        shared = self.trajectory.shared
        return int(shared.ring_depth) if shared is not None else 0

    @property
    def region_axes(self) -> tuple:
        shared = self.trajectory.shared
        return shared.regions.axes if shared is not None else ()

    @property
    def factor_axes(self) -> tuple:
        """The extra axes this operand's walk steps, storage behind them or not."""
        shared = self.trajectory.shared
        return shared.regions.order_axes if shared is not None else ()

    @property
    def region_span(self) -> dict:
        shared = self.trajectory.shared
        return shared.regions.span if shared is not None else {}

    def region_of(self, coord) -> tuple:
        shared = self.trajectory.shared
        return shared.regions.index(coord) if shared is not None else ()

    @property
    def split(self) -> int:
        shared = self.trajectory.shared
        return max(1, shared.split) if shared is not None else 1

    def validate_trajectory(self):
        ranks = {GLOBAL: 0, SHARED: 1, REGISTER: 2}
        values = [
            ranks.get(placement.space)
            for placement in self.trajectory.placements
        ]
        delta = sum(
            right - left
            for left, right in zip(values, values[1:])
            if left is not None and right is not None
        )
        if delta and ((delta > 0) == self.is_output):
            raise RuntimeError(
                f"operand {self.name!r} is role={self.role!r}, but its "
                "trajectory runs the other way"
            )


# ---  ------------------------------------------------------------------------------------------------

AGENT_LEVELS = ("block", "wave", "subwave")

ASSIGNMENT_ROLES = ("read", "copy")


@dataclass(frozen=True)
class AgentAxisAssignment:
    """Assign one loop axis to a hardware-agent level."""
    axis:   str
    level:  str
    extent: int
    origin: tuple = ()
    role:   str = "read"

    def __post_init__(self):
        if self.level not in AGENT_LEVELS:
            raise RuntimeError("agent level %r not in %r" % (self.level, AGENT_LEVELS))
        if int(self.extent) < 1:
            raise RuntimeError("agent extent must be >= 1, got %r" % (self.extent,))
        if self.role not in ASSIGNMENT_ROLES:
            raise RuntimeError("assignment role %r not in %r" % (self.role, ASSIGNMENT_ROLES))

    @property
    def opclass(self) -> str:
        return self.origin[0] if self.origin else ""

    @property
    def rank(self) -> int:
        return AGENT_LEVELS.index(self.level)


@dataclass(frozen=True)
class AgentAssignment:
    """Loop-axis assignment and producer/consumer partition."""
    axis_assignments: tuple = ()

    def __post_init__(self):
        limit = AGENT_LEVELS.index("wave")
        object.__setattr__(self, "_served",
                           frozenset(r.axis for r in self.axis_assignments
                                     if r.rank <= limit and r.role == "read"))

    def assignments_at(self, *levels, role: str = "read") -> tuple:
        return tuple(r for r in self.axis_assignments if r.level in levels and r.role == role)

    def coarser_than(self, level: str, role: str = "read") -> tuple:
        lim = AGENT_LEVELS.index(level)
        return tuple(r for r in self.axis_assignments if r.rank <= lim and r.role == role)

    def copy_agent_count(self, opname: str, default: int = 1) -> int:
        hits = [item for item in self.axis_assignments
                if item.role == "copy" and item.opclass == opname]
        if not hits:
            return default
        return max(int(item.extent) for item in hits)

    def served_axes(self) -> frozenset:
        return self._served

    def group_size_over(self, axes, level: str = "subwave") -> int:
        hits = [item for item in self.assignments_at(level) if item.axis in axes]
        if not hits:
            return 0
        if len(hits) > 1:
            raise RuntimeError(
                "%d axes assigned to %s within one presence set (%s)"
                % (len(hits), level, ", ".join(sorted(item.axis for item in hits))))
        return int(hits[0].extent)

def mode_role(name) -> str:
    """Logical K/M/N role of a factorized mode name, or ``None``.

    A factorized mode is the role plus `o` (outer) or `i` (inner), so the role is its head.
    """
    role = str(name)[:1]
    return role if role in ("K", "M", "N") else None


def readahead_level_of(inner, region_names):
    """`(name, extent, span)` of the axis one PLR step advances: the OUTERMOST non-region axis.

 A step must REACH something, so a degenerate axis is never the level: it is in the nest whatever
 its extent, and choosing it would make the answer depend on that.  `span` counts every axis INSIDE
 the level, REGION AXES INCLUDED, because one step covers them; a split outside the level is not
 covered, so the read-ahead re-issues there.
    """
    regions = set(region_names or ())
    at = next((i for i, axis in enumerate(inner)
               if axis.name not in regions
               and max(1, int(axis.extent.constant_value)) > 1), None)
    if at is None:
        return None
    span = 1
    for axis in inner[at + 1:]:
        span *= max(1, int(axis.extent.constant_value))
    return (
        inner[at].name,
        max(1, int(inner[at].extent.constant_value)),
        span,
    )


@dataclass(frozen=True)
class OperandGeometry:
    """What one operand's traversal is, given the nest -- derived once, at `Theta` construction.

    Every field below is a function of `ord`, the operand's own `region_axes`, and the axes its
    fragment declares it constant over.  None of the three moves after the theta is built: the
    register-depth search re-partitions `parts`/`labels`/`ring_depths`, which nothing here reads.
    """
    broadcast: frozenset            #: intra-iteration axes the operand does NOT depend on
    presence: tuple                 #: the walked axes it does vary over, outer -> inner
    varying: tuple                  #: `presence` as (name, extent), its physical tile modes
    role_modes: tuple               #: `varying` minus the region axes that select storage
    outer_role: str                 #: outermost logical role it varies on
    inner_role: str                 #: innermost -- the prefetch-unit axis
    reloads_whole_set: bool         #: invariant over the global outermost role
    rotation: tuple                 #: modes whose tile product is one rotation unit
    grouping: tuple                 #: the one contiguous mode register groups partition
    original_prefetch: tuple        #: every factor of the inner role, region factors included
    prefetch_unit: tuple            #: `original_prefetch` per region
    unit_enumerator: tuple          #: factors of the axis that enumerates successive units
    summation_modes: tuple          #: `varying` restricted to the reduction axes
    reduction_ring: tuple           #: the reduction ring when a free prefetch factor is packed
    coverage_candidates: tuple = () #: `varying` minus the reduction axes (tile-coverage axes)


@dataclass
class Theta:
    operands: list
    ord: tuple  # the full permutation of looped axes, outer -> inner
    reg_bytes: int = 4
    lanes: int = 32
    #: who shares one movement.  ONE entry per unit fuses every region of its walk; SEVERAL name
    #: the steps of that walk, the first cooperative and each later one its own movement.
    fused_copy_groups: list = field(default_factory=list)
    agent_assignment: AgentAssignment = field(default_factory=AgentAssignment)
    wave_count: int = 1
    per_region_completion: bool = False
    # The scaffold folds the drain into the steady loop and clamps the overrun loads, so the
    # model must say the same: all T chunks in the loop, no peeled ramp-out.
    suppress_no_load_loop: bool = False
    # A tail loop runs after the modelled region, consuming the chunk past the last one the
    # model fetches.  The emitter's own gate is `if not kernel["NoTailLoop"]`.
    tail_loop: bool = False
    # Whether an enclosing runtime loop (persist) pipelines across trips (PAP).
    # False keeps the enclosing loop unpipelined around the inner pipeline.
    prefetch_across_persistent: bool = False
    # ReuseAcrossPersistent (RAP): 0 = off, 1 = keep A (and MXSA) resident in
    # VGPRs across persistent tiles, 2 = keep B (and MXSB) resident.
    reuse_across_persistent: int = 0
    # Number of resident k-tiles held across persistent tiles when RAP is on.
    rap_resident_ktiles: int = 0
    _register_timeline_cache: dict = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self):
        """The axis nest is fixed at construction, so split it here rather than on every read.

        Nothing rebinds `theta.ord`; use `dataclasses.replace` to get a theta with a different
        nest, which runs this again.
        """
        self.ord = tuple(self.ord)
        if int(self.reuse_across_persistent) not in (0, 1, 2):
            raise ValueError(
                "reuse_across_persistent must be 0, 1, or 2, got %r"
                % (self.reuse_across_persistent,)
            )
        self.reuse_across_persistent = int(self.reuse_across_persistent)
        self.rap_resident_ktiles = int(self.rap_resident_ktiles)
        if self.reuse_across_persistent:
            if self.rap_resident_ktiles < 1:
                raise ValueError(
                    "rap_resident_ktiles must be >= 1 when reuse_across_persistent is enabled, "
                    "got %r" % (self.rap_resident_ktiles,)
                )
        for operand in self.operands:
            operand.validate_trajectory()
        self.inner = tuple(
            axis for axis in self.ord
            if axis.extent.constant_value != 0
        )
        self.outer = tuple(
            axis for axis in self.ord
            if axis.extent.constant_value == 0
        )
        extents = {
            axis.name: max(1, int(axis.extent.constant_value))
            for axis in self.inner
        }
        # THE LOOP ORDER IS THE AXIS GROUND TRUTH, so nothing may drop a tile axis it kept.
        self._inner_axes = tuple(axis for axis in self.inner
                                 if axis.name in self._TILE_REGION
                                 or extents[axis.name] > 1)
        if not self._inner_axes and self.inner:
            self._inner_axes = (self.inner[-1],)
        self._stepping_axes = tuple(axis for axis in self._inner_axes
                                    if max(1, int(axis.extent.constant_value)) > 1)
        self._readahead_level = readahead_level_of(self._inner_axes, self.region_axis_names())
        base = {operand.name: self._derive_presence(operand) for operand in self.operands}
        self._summation_names = self._derive_summation_names(
            {name: presence for name, (_b, presence, _v) in base.items()})
        self._summation_axes = tuple(axis for axis in self._inner_axes
                                     if axis.name in self._summation_names)
        #: the per-operand traversal, keyed by name because `replace(theta, ord=...)` reuses the
        #: SAME Operand objects -- a field on the operand would be the second theta's, not this one's
        self._geometry = {operand.name: self._derive_geometry(operand, base[operand.name])
                          for operand in self.operands}
        self._read_merge = {}
        from .geometry import derive_coverage_factors
        self._coverage_factors = {
            (operand.name, movement.coverage):
                derive_coverage_factors(self, operand, movement.coverage)
            for operand in self.operands
            for movement in operand.trajectory.movements
            if movement.coverage is not None}

    # --- convenience lookups ------------------------------------------------
    def coverage_factors(self, operand, coverage) -> dict:
        """This coverage's factors, derived once in `__post_init__`.

        A coverage the trajectory does not carry is a gap in the enumeration, not a slow path."""
        key = (operand.name, coverage)
        if key not in self._coverage_factors:
            raise RuntimeError("no settled coverage factors for %r: this theta's trajectory does "
                               "not carry that coverage" % (key[0],))
        return self._coverage_factors[key]

    def op(self, name):
        """The operand of this name."""
        for operand in self.operands:
            if operand.name == name:
                return operand
        raise RuntimeError("no operand %r in theta (have %s)"
                         % (name, ", ".join(operand.name for operand in self.operands)))

    def rap_resident_operands(self) -> tuple:
        """Input operand names held resident in VGPRs across persistent tiles."""
        candidates = rap_resident_tcs(self.reuse_across_persistent)
        if not candidates:
            return ()
        present = {operand.name for operand in self.operands}
        return tuple(name for name in candidates if name in present)

    def outer_persistent_axes(self) -> tuple:
        """Runtime outer axes enclosing the reduction chunk axis (empty when non-persistent)."""
        reduction = self.reduction_chunk_mode()
        return tuple(axis for axis in self.outer_axes() if axis is not reduction)

    def rap_reuse_axis(self):
        """Inner persistent axis iterated across reuse tiles under RAP, or None."""
        if not self.reuse_across_persistent:
            return None
        persistent = self.outer_persistent_axes()
        return persistent[-1] if len(persistent) >= 2 else None

    def axis_param_name(self, axis) -> str:
        """Symbolic trip parameter name for one runtime axis, derived from nest position."""
        if axis is self.reduction_chunk_mode():
            return "T"
        persistent = self.outer_persistent_axes()
        idx = next((i for i, a in enumerate(persistent) if a is axis), None)
        if idx is not None:
            if self.reuse_across_persistent and len(persistent) == 2:
                return ("G", "U")[idx]
            if len(persistent) == 1 and axis.name == "persist":
                return "P"
        return f"{axis.name}_extent"

    def agent_distributed(self, opname) -> bool:
        if self.op(opname).trajectory.shared is None:
            return False
        return self.wave_count > 1

    def movement_units(self):
        copy_ops = [operand for operand in self.operands if operand.trajectory.shared is not None]
        by_name = {operand.name: operand for operand in copy_ops}
        units, seen = [], set()
        for op in copy_ops:
            key = next((tuple(tile for tile in group if tile in by_name)
                        for group in self.fused_copy_groups
                        if op.name in group), (op.name,))
            if key in seen:
                continue
            seen.add(key)
            members = [by_name[name] for name in key]
            # THE WALK IS AS LONG AS THE LONGEST MEMBER.  A member with fewer regions than the
            # unit does not move on every step; `Operand.split` says how many it owns, and the
            # The decoder copy side skips it on region steps it does not own.
            units.append((key, members, max(max(1, operand.split) for operand in members)))
        return units

    def levels(self):
        return list(self.ord)

    def outer_axes(self):
        return self.outer

    def reduction_chunk_mode(self):
        outer = self.outer_axes()
        return outer[-1] if outer else None

    def summation_chunk_name(self, default=None):
        axis = self.reduction_chunk_mode()
        return axis.name if axis is not None else default

    #: tile axis -> its outer factor axis
    _TILE_REGION = {"Ki": "Ko", "Mi": "Mo", "Ni": "No"}

    def inner_axes(self) -> tuple:
        """The inner axes a traversal INDEXES: every tile axis the loop order states.

        A wave tile of one is still indexed by its own free axis, and that is the axis one
        register buffer holds a value of.  `stepping_axes()` answers where the walk MOVES.
        """
        return self._inner_axes

    def stepping_axes(self) -> tuple:
        """The inner axes the walk MOVES over -- `inner_axes` less the degenerate ones."""
        return self._stepping_axes

    def geometry(self, operand) -> OperandGeometry:
        """This operand's traversal under this nest, derived once in `__post_init__`."""
        return self._geometry[operand.name]

    def region_axis_names(self) -> frozenset:
        """Every extra axis some operand's walk steps -- a WmmaFactor's, storage or not."""
        return frozenset(axis for operand in self.operands
                         for axis in (operand.factor_axes or ()))

    def global_outer_role(self) -> str:
        """Outermost logical role in `ord`: an extra-axis factor selects a slot, not an order."""
        regions = self.region_axis_names()
        names = [axis.name for axis in self._inner_axes if axis.name not in regions] \
            or [axis.name for axis in self._inner_axes]
        return next((role for role in map(mode_role, names) if role is not None), None)

    def readahead_level(self):
        """The read-ahead level: a property of `ord`, shared by every operand that walks it."""
        return self._readahead_level

    def _derive_presence(self, operand):
        """`(broadcast, presence, varying)` -- the first pass, which the reduction axes need."""
        walked = {axis.name for axis in self._inner_axes}
        fragment = operand.fragment
        declared = set(fragment.broadcast_axes) if fragment is not None else set()
        broadcast = frozenset({name for name in declared if name in walked}
                              | {name for name in self.wave_served_axes() if name in walked})
        presence = tuple(axis for axis in self._inner_axes if axis.name not in broadcast)
        return broadcast, presence, tuple(
            (
                axis.name,
                max(1, int(axis.extent.constant_value)),
            )
            for axis in presence
        )

    def _derive_summation_names(self, presence) -> frozenset:
        """The axes the output is NOT present on: the reduction axes."""
        on_output = {axis.name for operand in self.operands if operand.is_output
                     for axis in presence[operand.name]}
        served = self.wave_served_axes()
        return frozenset(axis.name for axis in self._inner_axes
                         if axis.name not in on_output and axis.name not in served)

    def _derive_geometry(self, operand, base) -> OperandGeometry:
        """Build one `OperandGeometry`.  See its docstring for why this is settled here."""
        broadcast, presence, varying = base
        # The FACTOR axes, not the storage ones: the prefetch unit, the rotation and the
        # grouping are all "per one value of the extra axis", storage behind it or not.
        regions = set(operand.factor_axes or ())
        role_modes = tuple((name, extent) for name, extent in varying
                           if name not in regions) or varying
        roles = [mode_role(name) for name, _extent in role_modes if mode_role(name) is not None]
        # OUTER is a stepping question, INNER an indexing one; a role steps when ANY of its
        # axes does, the region factor `role_modes` strips included.
        role_steps = {}
        for name, extent in varying:
            role = mode_role(name)
            if role is not None:
                role_steps[role] = role_steps.get(role, 1) * max(1, int(extent))
        outer_role = next((role for role in roles if role_steps.get(role, 1) > 1), None)
        inner_role = roles[-1] if roles else None

        reloads = outer_role is not None and outer_role != self.global_outer_role()
        rotation = varying if reloads else tuple(
            (name, extent) for name, extent in varying if mode_role(name) != outer_role)
        grouping = tuple((name, extent) for name, extent in rotation
                         if name not in regions)[:1]

        original = tuple((name, extent) for name, extent in varying
                         if mode_role(name) == inner_role)
        prefetch = tuple((name, extent) for name, extent in original if name not in regions)
        enumerator = tuple((name, extent) for name, extent in varying
                           if mode_role(name) == outer_role)
        summation = tuple((name, extent) for name, extent in varying
                          if name in self._summation_names)
        # The reduction ring only stands in when a free prefetch factor is packed into each slot.
        rotation_names = {name for name, _extent in rotation}
        unpacked = 1
        for name, extent in prefetch:
            if name not in rotation_names and name not in regions:
                unpacked *= max(1, int(extent))
        level = self._readahead_level
        reduction = tuple((name, extent) for name, extent in rotation
                          if name in self._summation_names) \
            if (level and level[0] in self._summation_names and unpacked > 1) else ()

        coverage_candidates = tuple((name, extent) for name, extent in varying
                                    if name not in self._summation_names)
        return OperandGeometry(broadcast=broadcast, presence=presence, varying=varying,
                               role_modes=role_modes, outer_role=outer_role,
                               inner_role=inner_role, reloads_whole_set=reloads,
                               rotation=rotation, grouping=grouping,
                               original_prefetch=original, prefetch_unit=prefetch,
                               unit_enumerator=enumerator, summation_modes=summation,
                               reduction_ring=reduction,
                               coverage_candidates=coverage_candidates)

    def off_at(self, opname, operation, level_name) -> int:
        operand = self.op(opname) if isinstance(opname, str) else opname
        movement = next(
            (item for item in operand.movements if item.op is operation),
            None,
        )
        return int(movement.offsets.get(level_name, 0)) if movement is not None else 0

    def movement_offsets(self) -> dict:
        return {
            (operand.name, movement.op, level): int(depth)
            for operand in self.operands
            for movement in operand.movements
            for level, depth in movement.offsets.items()
        }

    def output_operands(self):
        return [operand for operand in self.operands if operand.is_output]

    def wave_served_axes(self) -> set:
        return self.agent_assignment.served_axes()

