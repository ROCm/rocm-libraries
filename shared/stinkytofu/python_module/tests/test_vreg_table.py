"""Tests for the placement of a module's virtual registers by runOptimizationPipeline:
the placement read back, and the exceptions with which it refuses a VRegTable while the
module stays unchanged. The modules come from the logical IR (lower_logical_module) and
run the full gfx1250 pipeline at OptLevel 0, whose first pass is VRegPlacementPass.
The tests from _table() on need no module: they read a hand-built VRegTable's analyses
(control flow, liveness, conflicts, pressure, constraints, placement) and its checks."""

import pytest
from stinkytofu import (
    DSLoadB128,
    LogicalModule,
    SEndpgm,
    VAddF32,
    VMulPKF32,
    VRegAllocationError,
    VRegInternalError,
    VRegTable,
    VRegTableError,
    lower_logical_module,
)


def _build(
    *,
    vgpr_budget=1024,
    strategy="fmha-automatic-candidate",
    attach=True,
    add_spans=None,
):
    """A module with virtual operands and its table: Addr (v0, preloaded) is read by a
    load into A, A[2, 4) is read into B, and A[3] is written from B[1] and A[0]. Each
    analyzed point states its uses and its operand spans as different lists, so that a
    mix-up of the two shows.

    Args:
        add_spans: the operand spans of the v_add_f32 point instead of its own.

    Returns:
        (module, table, logical); `logical` has to stay alive while `module` is used.
    """
    table = VRegTable()
    table.configure(vgpr_budget=vgpr_budget, sgpr_budget=106, strategy=strategy)
    table.block("label_entry", [])
    addr = table.declare("v", 1, "Addr", fixed_start=0, preloaded=True)
    a = table.declare("v", 4, "A")
    b = table.declare("v", 2, "B")
    logical = LogicalModule("kernel")
    logical.add_label("label_entry")
    logical.add(DSLoadB128(table.reg(a, 0, 4), table.reg(addr)))
    table.point(
        0, 1, [(addr, 0, 1, "r"), (a, 0, 4, "w")], [(a, 0, 4, "w"), (addr, 0, 1, "r")]
    )
    logical.add(VMulPKF32(table.reg(b, 0, 2), table.reg(a, 2, 2), table.reg(a, 2, 2)))
    table.point(
        0,
        1,
        [(a, 2, 2, "r"), (b, 0, 2, "w")],
        [(b, 0, 2, "w"), (a, 2, 2, "r"), (a, 2, 2, "r")],
    )
    logical.add(VAddF32(table.reg(a, 3, 1), table.reg(b, 1, 1), table.reg(a, 0, 1)))
    spans = (
        [(a, 3, 1, "w"), (b, 1, 1, "r"), (a, 0, 1, "r")]
        if add_spans is None
        else add_spans
    )
    table.point(0, 1, [(a, 0, 1, "r"), (b, 1, 1, "r"), (a, 3, 1, "w")], spans)
    logical.add(SEndpgm())
    table.unanalyzed(0, 1)
    module = lower_logical_module(logical, [12, 5, 0], {"OptLevel": 0})
    if attach:
        table.attach(module)
    return module, table, logical


def _instructions(module):
    return [
        " ".join(line.split())
        for line in module.emitAssembly().splitlines()
        if line.strip()
    ]


def test_exception_classes():
    assert issubclass(VRegAllocationError, ValueError)
    assert issubclass(VRegTableError, ValueError)
    assert not issubclass(VRegAllocationError, VRegTableError)
    assert not issubclass(VRegTableError, VRegAllocationError)
    # A strategy that breaks its contract is StinkyTofu's bug, not the table's.
    assert issubclass(VRegInternalError, RuntimeError)
    assert not issubclass(VRegInternalError, ValueError)


def test_the_pipeline_places_the_table_and_the_placement_is_read_back():
    module, table, _logical = _build()
    assert VRegTable.of(module).to_dict() == table.to_dict()
    assert module.getVRegPlacement() is None
    module.runOptimizationPipeline()
    # A[0, 4) and A[2, 4) make A start even, B[0, 2) B. A takes the lowest even start
    # whose registers miss v0, B the lowest even start whose [0, 2) misses A[0] at v2
    # and A[2, 4) at v4-v5: v0, which Addr no longer needs.
    placement = {
        "starts": [0, 2, 0],
        "high_water": (6, 0),
        "vgpr_resource_count": 16,
        "pressure": (5, 0),
        "budget": (1024, 106),
    }
    assert module.getVRegPlacement() == placement
    text = _instructions(module)
    assert "ds_load_b128 v[2:5], v0" in text
    assert "v_pk_mul_f32 v[0:1], v[4:5], v[4:5]" in text
    assert "v_add_f32 v5, v1, v2" in text
    # The table alone gives the same placement.
    assert table.placement() == {**placement, "order": [(1, 0, 1024), (2, 0, 1024)]}


@pytest.mark.parametrize(
    ("vgpr_budget", "category", "vreg", "vreg_name"),
    [
        # A's only even start at which its registers fit, 0, holds Addr: the strategy
        # fails.
        (5, "allocator_strategy_failed", 1, "A"),
        # Addr and A hold 5 VGPRs at the load: the plan fails before the strategy runs.
        (4, "pressure_lower_bound_exceeds_budget", None, None),
    ],
)
def test_an_allocation_failure_raises_and_leaves_the_module_unchanged(
    vgpr_budget, category, vreg, vreg_name
):
    module, table, _logical = _build(vgpr_budget=vgpr_budget)
    before = module.emitAssembly()
    with pytest.raises(VRegAllocationError) as raised:
        module.runOptimizationPipeline()
    error = raised.value
    assert (error.category, error.kind, error.vreg, error.vreg_name) == (
        category,
        "v",
        vreg,
        vreg_name,
    )
    assert str(error).startswith(
        f"runOptimizationPipeline: VRegPlacementPass: allocation failure {category} "
    )
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None
    # The module is as built: with the budget of the table raised, the same module is
    # placed.
    table.configure(
        vgpr_budget=1024, sgpr_budget=106, strategy="fmha-automatic-candidate"
    )
    table.attach(module)
    module.runOptimizationPipeline()
    assert module.getVRegPlacement()["starts"] == [0, 2, 0]


def test_an_operand_its_point_does_not_name_is_a_table_error():
    # The table says that v_add_f32 reads Addr where the instruction reads B[1].
    addr, a = 0, 1
    module, _, _logical = _build(
        add_spans=[(a, 3, 1, "w"), (addr, 0, 1, "r"), (a, 0, 1, "r")]
    )
    before = module.emitAssembly()
    with pytest.raises(VRegTableError) as raised:
        module.runOptimizationPipeline()
    assert raised.value.text == (
        "virtual operand 6 (1 registers) of instruction 2 starts at register 1 of 'B', "
        "which no operand span of point 2 contains"
    )
    assert module.emitAssembly() == before


def test_a_virtual_operand_without_a_table_is_a_table_error():
    module, _, _logical = _build(attach=False)
    before = module.emitAssembly()
    with pytest.raises(VRegTableError) as raised:
        module.runOptimizationPipeline()
    assert (
        raised.value.text
        == "virtual operand 1 (4 registers) in a function without a VRegTable"
    )
    assert module.emitAssembly() == before


# The register ranges of _table() as liveness() and conflicts() list them, (id, lo, hi).
# Each starts at register 0 of its virtual register, so the same tuple is also the part
# (id, offset, count) that an edge or a coexistence pair names.
_ADDR = (0, 0, 2)  # Addr[0,2)
_A = (1, 0, 2)  # A[0,2)
_A0 = (1, 0, 1)  # A[0,1)
_B = (2, 0, 1)  # B[0,1)
# The edges of _table(): Addr with A[0,2) (the load), Addr, A[0] and B pairwise (the
# write of B, which reads A[0] and Addr).
_EDGES = [(*_ADDR, *_A0), (*_ADDR, *_A), (*_ADDR, *_B), (*_A0, *_B)]


def _table():
    """A table without a module, for the read-out methods: Addr (id 0, 2 registers,
    preloaded, fixed at v0) is read by a load into A (id 1, 2 registers) in block 0,
    which an unanalyzed branch to block 1 ends; in block 1 B (id 2) is written from
    A[0] and Addr, then read. A[1] is written by the load and never read.
    """
    table = VRegTable()
    table.configure(
        vgpr_budget=16, sgpr_budget=106, strategy="fmha-automatic-candidate"
    )
    table.block("label_entry", [1])
    table.block("label_tail", [])
    addr = table.declare("v", 2, "Addr", fixed_start=0, preloaded=True)
    a = table.declare("v", 2, "A")
    b = table.declare("v", 1, "B")
    table.point(
        0, 1, [(addr, 0, 2, "r"), (a, 0, 2, "w")], [(a, 0, 2, "w"), (addr, 0, 2, "r")]
    )
    table.unanalyzed(0, 1)
    table.point(
        1,
        1,
        [(a, 0, 1, "r"), (addr, 0, 2, "r"), (b, 0, 1, "w")],
        [(b, 0, 1, "w"), (a, 0, 1, "r"), (addr, 0, 2, "r")],
    )
    table.point(1, 1, [(b, 0, 1, "r")], [(b, 0, 1, "r")])
    return table


def _constraint(**changes):
    """A constraint dict as constraints() and placement_problem() give it: declare()'s
    defaults with `changes`."""
    out = {
        "fixed_start": None,
        "preloaded": False,
        "alignment": 1,
        "residue": 0,
        "end_exclusive": None,
        "single_segment": False,
        "nonspillable": True,
    }
    out.update(changes)
    return out


def test_control_flow_of_a_table():
    # Points 0, 2 and 3 are analyzed: ordinal 0 in block 0, ordinals 1 and 2 in block 1;
    # point 1 (the branch) is not.
    assert _table().control_flow() == {
        "blocks": [
            {"successors": [1], "reachable": True, "first": 0, "count": 1},
            {"successors": [], "reachable": True, "first": 1, "count": 2},
        ],
        "instructions": [(0, 0, 0), (1, 0, 2), (1, 1, 3)],
    }


def test_liveness_of_a_table():
    # Defined: Addr from the entry (preloaded), A from the load, B from its write.
    # Live: Addr and A[0] up to their reads at ordinal 1, B from ordinal 1 to 2. A[1] is
    # never read: of the live sets, only the load's live_during (which has the operand
    # A[0,2)) holds it.
    # live_during = live_before + live_after + the operand spans.
    live = _table().liveness()
    assert live["blocks"] == [
        {
            "live_in": [_ADDR],
            "live_out": [_ADDR, _A0],
            "defined_in": [_ADDR],
            "defined_out": [_ADDR, _A],
        },
        {
            "live_in": [_ADDR, _A0],
            "live_out": [],
            "defined_in": [_ADDR, _A],
            "defined_out": [_ADDR, _A, _B],
        },
    ]
    assert live["instructions"] == [
        {
            "ordinal": 0,
            "live_before": [_ADDR],
            "live_after": [_ADDR, _A0],
            "live_during": [_ADDR, _A],
            "in_flight": [],
            "defined_before": [_ADDR],
            "defined_after": [_ADDR, _A],
        },
        {
            "ordinal": 1,
            "live_before": [_ADDR, _A0],
            "live_after": [_B],
            "live_during": [_ADDR, _A0, _B],
            "in_flight": [],
            "defined_before": [_ADDR, _A],
            "defined_after": [_ADDR, _A, _B],
        },
        {
            "ordinal": 2,
            "live_before": [_B],
            "live_after": [],
            "live_during": [_B],
            "in_flight": [],
            "defined_before": [_ADDR, _A, _B],
            "defined_after": [_ADDR, _A, _B],
        },
    ]
    # (block, index in block, ordinal, part, part): the operand spans of one instruction
    # that belong to different virtual registers, pairwise.
    assert live["coexistence"] == [
        (0, 0, 0, *_ADDR, *_A),
        (1, 0, 1, *_ADDR, *_A0),
        (1, 0, 1, *_ADDR, *_B),
        (1, 0, 1, *_A0, *_B),
    ]


def test_conflicts_and_check_pressure_of_a_table():
    # The groups: the live_during set of ordinals 0 to 2, then live_in and live_out of
    # each block at positions 3 + 2 * block and 3 + 2 * block + 1 (3 = the number of
    # analyzed instructions). The widest VGPR group is the first one with 4 registers.
    conflicts = _table().conflicts()
    groups = [
        ("instruction live_during", 0, 0, 0, [_ADDR, _A], (4, 0)),
        ("instruction live_during", 1, 1, 0, [_ADDR, _A0, _B], (4, 0)),
        ("instruction live_during", 2, 1, 1, [_B], (1, 0)),
        ("block live_in", 3, 0, None, [_ADDR], (2, 0)),
        ("block live_out", 4, 0, None, [_ADDR, _A0], (3, 0)),
        ("block live_in", 5, 1, None, [_ADDR, _A0], (3, 0)),
        ("block live_out", 6, 1, None, [], (0, 0)),
    ]
    keys = ("source", "position", "block", "index", "registers", "widths")
    assert conflicts["groups"] == [dict(zip(keys, group)) for group in groups]
    assert conflicts["pressure"] == {
        "v": {"width": 4, "group": 0, "active_spans": [_ADDR, _A]},
        "s": {"width": 0, "group": None, "active_spans": []},
    }
    # The groups give all 4 edges; the coexistence pairs of liveness() add none.
    assert conflicts["edges"] == _EDGES
    assert conflicts["edges_from_groups"] == 4
    assert conflicts["degree_edges"] == [3, 3, 2]
    assert conflicts["degree_neighbours"] == [2, 2, 2]

    table = _table()
    # The configured bound (16), and a bound equal to the peak, pass.
    assert table.check_pressure() is None
    assert table.check_pressure(vgpr_budget=4) is None
    with pytest.raises(ValueError) as raised:
        table.check_pressure(vgpr_budget=3)
    assert str(raised.value) == (
        "VRegTable.check_pressure: pressure_lower_bound_exceeds_budget: VGPR pressure "
        "lower bound 4 exceeds compilation budget 3 at position 0 (block 0 'label_entry', "
        "instruction 0): instruction live_during subrange union exceeds budget: "
        "Addr[0,2), A[0,2)"
    )


def test_an_in_flight_part_keeps_its_registers():
    # A[1], which no instruction reads, is still being written by the load while B is
    # written (ordinal 1).
    base = _table()
    table = _table()
    table.in_flight(1, 1, 1, [(1, 1)])
    live = table.liveness()
    assert live["instructions"][1]["in_flight"] == [(1, 1, 2)]
    assert live["instructions"][1]["live_during"] == [_ADDR, _A, _B]
    # Nothing else of liveness() changes.
    live["instructions"][1].update(in_flight=[], live_during=[_ADDR, _A0, _B])
    assert live == base.liveness()
    # Group 1 (ordinal 1) holds all of A now: one more edge, A[0,2) with B, and a VGPR
    # peak of 5 there.
    conflicts = table.conflicts()
    assert conflicts["edges"] == [*_EDGES, (*_A, *_B)]
    assert conflicts["degree_edges"] == [3, 4, 3]
    assert conflicts["pressure"]["v"] == {
        "width": 5,
        "group": 1,
        "active_spans": [_ADDR, _A, _B],
    }
    assert base.check_pressure(vgpr_budget=4) is None
    with pytest.raises(ValueError) as raised:
        table.check_pressure(vgpr_budget=4)
    assert str(raised.value) == (
        "VRegTable.check_pressure: pressure_lower_bound_exceeds_budget: VGPR pressure "
        "lower bound 5 exceeds compilation budget 4 at position 1 (block 1 'label_tail', "
        "instruction 0): instruction live_during subrange union exceeds budget: "
        "Addr[0,2), A[0,2), B[0,1)"
    )
    # A is placed first (it has an alignment), at v2: v0-v1 hold Addr. B, which may not
    # take v0-v1 (Addr) or v2 (A[0]), takes v3 without the in-flight part and v4 with it.
    assert base.placement()["starts"] == [0, 2, 3]
    assert table.placement()["starts"] == [0, 2, 4]


def test_constraints_and_placement_problem_of_a_table():
    # The 2-register operands Addr[0,2) and A[0,2) each need an even start; Addr's fixed
    # start 0 is one. Without require() constraints, merged is authored_and_width.
    table = _table()
    constraints = [
        _constraint(fixed_start=0, preloaded=True, alignment=2),
        _constraint(alignment=2),
        _constraint(),
    ]
    assert table.constraints() == {
        "authored_and_width": constraints,
        "merged": constraints,
    }
    assert table.placement_problem() == {
        "budget": (16, 106),
        "strategy": "fmha-automatic-candidate",
        "constraints": constraints,
        "edges": _EDGES,
        "pressure": (4, 0),
        "fixed": [(0, 0)],
    }


def test_a_requirement_constrains_the_start_of_its_virtual_register():
    # A start of A that is a multiple of 4, stated for the part A[0,2).
    table = _table()
    table.require(1, 0, 2, alignment=4)
    constraints = table.constraints()
    assert constraints["authored_and_width"][1] == _constraint(alignment=2)
    # Merged with the even start the operand needs: 0 mod 4.
    assert constraints["merged"] == [
        _constraint(fixed_start=0, preloaded=True, alignment=2),
        _constraint(alignment=4),
        _constraint(),
    ]
    assert table.placement_problem()["constraints"] == constraints["merged"]
    # A cannot start at v0 (Addr) and moves from v2 to v4; B then takes v2, the lowest
    # register that holds neither Addr (v0-v1) nor A[0] (v4).
    assert _table().placement()["starts"] == [0, 2, 3]
    assert table.placement()["starts"] == [0, 4, 2]


def test_verify_placement_and_verify_strategy_failure():
    table = _table()
    # The placement of placement(): A and B end highest, at 4; 16 VGPRs (one granule);
    # the peak and the budget of placement_problem().
    assert table.verify_placement([0, 2, 3]) == {
        "starts": [0, 2, 3],
        "high_water": (4, 0),
        "vgpr_resource_count": 16,
        "pressure": (4, 0),
        "budget": (16, 106),
    }
    with pytest.raises(ValueError) as raised:
        table.verify_placement([0, 1, 3])
    assert str(raised.value) == (
        "VRegTable.verify_placement: invalid result congruence (vregs=1): VReg A: "
        "start 1 does not satisfy x == 0 (mod 2)"
    )
    # B at v2, the register of A[0], which the write of B reads.
    with pytest.raises(ValueError) as raised:
        table.verify_placement([0, 2, 2])
    assert str(raised.value) == (
        "VRegTable.verify_placement: invalid result conflict (vregs=1,2): conflicting "
        "subranges overlap for VReg IDs 1 and 2"
    )
    # A strategy may fail to place A, but not Addr, whose start is fixed.
    failure = table.verify_strategy_failure(
        "allocator_strategy_failed", "v", 1, "no start for A"
    )
    assert failure == {
        "category": "allocator_strategy_failed",
        "kind": "v",
        "vreg": 1,
        "text": "no start for A",
    }
    with pytest.raises(ValueError) as raised:
        table.verify_strategy_failure(
            "allocator_strategy_failed", "v", 0, "no start for Addr"
        )
    assert str(raised.value) == (
        "VRegTable.verify_strategy_failure: invalid result failure_fixed_vreg "
        "(vregs=-): strategy failure cannot target a fixed VReg"
    )
