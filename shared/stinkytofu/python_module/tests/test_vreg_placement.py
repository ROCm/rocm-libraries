"""Tests for the placement of a module's virtual registers by runOptimizationPipeline: the placement
read back, and the exceptions with which it refuses a VRegTable while the module stays unchanged."""

import pytest
from stinkytofu import (
    AsmBuilder,
    VRegAllocationError,
    VRegInternalError,
    VRegTable,
    VRegTableError,
)


def _build(*, vgpr_budget=1024, strategy="fmha-automatic-candidate", attach=True, add_spans=None):
    """A module with virtual operands and its table: Addr (v0, preloaded) is read by a load into A,
    A[1, 3) is read into B, and A[3] is written from B[1] and A[0]. Each analyzed point states its
    uses and its operand spans as different lists, so that a mix-up of the two shows.

    Args:
        add_spans: the operand spans of the v_add_f32 point instead of its own.

    Returns:
        (module, table, (addr, a, b)).
    """
    table = VRegTable()
    table.configure(vgpr_budget=vgpr_budget, sgpr_budget=106, strategy=strategy)
    table.block("label_entry", [])
    addr = table.declare("v", 1, "Addr", fixed_start=0, preloaded=True)
    a = table.declare("v", 4, "A")
    b = table.declare("v", 2, "B")
    builder = AsmBuilder("gfx1250", "kernel", {"OptLevel": 0})
    builder.instruction("ds_load_b128", [table.reg(a, 0, 4)], [table.reg(addr)])
    table.point(0, 1, [(addr, 0, 1, "r"), (a, 0, 4, "w")], [(a, 0, 4, "w"), (addr, 0, 1, "r")])
    builder.instruction("v_pk_mul_f32", [table.reg(b, 0, 2)], [table.reg(a, 1, 2), table.reg(a, 1, 2)])
    table.point(0, 1, [(a, 1, 2, "r"), (b, 0, 2, "w")], [(b, 0, 2, "w"), (a, 1, 2, "r"), (a, 1, 2, "r")])
    builder.instruction("v_add_f32", [table.reg(a, 3, 1)], [table.reg(b, 1, 1), table.reg(a, 0, 1)])
    spans = [(a, 3, 1, "w"), (b, 1, 1, "r"), (a, 0, 1, "r")] if add_spans is None else add_spans
    table.point(0, 1, [(a, 0, 1, "r"), (b, 1, 1, "r"), (a, 3, 1, "w")], spans)
    builder.instruction("s_endpgm", [], [])
    table.unanalyzed(0, 1)
    module = builder.finish()
    if attach:
        table.attach(module)
    return module, table, (addr, a, b)


def _instructions(module):
    return [" ".join(line.split()) for line in module.emitAssembly().splitlines() if line.strip()]


def test_exception_classes():
    assert issubclass(VRegAllocationError, ValueError)
    assert issubclass(VRegTableError, ValueError)
    assert not issubclass(VRegAllocationError, VRegTableError)
    assert not issubclass(VRegTableError, VRegAllocationError)
    # A strategy that breaks its contract is StinkyTofu's bug, not the table's.
    assert issubclass(VRegInternalError, RuntimeError)
    assert not issubclass(VRegInternalError, ValueError)


def test_the_pipeline_places_the_table_and_the_placement_is_read_back():
    module, _, _ = _build()
    assert module.getVRegPlacement() is None
    module.runOptimizationPipeline()
    # A takes the lowest odd start whose registers miss v0, B the lowest even start whose [0, 2)
    # misses A[0, 3) at v1-v3; A[3] (v4) shares a register with B[0], which is dead by then.
    assert module.getVRegPlacement() == {
        "starts": [0, 1, 4],
        "high_water": (6, 0),
        "vgpr_resource_count": 16,
        "pressure": (5, 0),
        "budget": (1024, 106),
    }
    text = _instructions(module)
    assert any(line.startswith("ds_load_b128 v[1:4], v0") for line in text)
    assert "v_pk_mul_f32 v[4:5], v[2:3], v[2:3]" in text
    assert "v_add_f32 v4, v5, v1" in text


@pytest.mark.parametrize(
    ("vgpr_budget", "category", "vreg", "vreg_name"),
    [
        # B finds no even start in [0, 3] that misses A at v1-v3: the strategy fails.
        (5, "allocator_strategy_failed", 2, "B"),
        # A finds no odd start in [0, 0]: the plan fails before the strategy runs.
        (4, "alignment_or_frame_fragmentation", 1, "A"),
    ],
)
def test_an_allocation_failure_raises_and_leaves_the_module_unchanged(vgpr_budget, category, vreg, vreg_name):
    module, table, _ = _build(vgpr_budget=vgpr_budget)
    before = module.emitAssembly()
    with pytest.raises(VRegAllocationError) as raised:
        module.runOptimizationPipeline()
    error = raised.value
    assert (error.category, error.kind, error.vreg, error.vreg_name) == (category, "v", vreg, vreg_name)
    assert str(error).startswith(f"runOptimizationPipeline: VRegPlacementPass: allocation failure {category} ")
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None
    # The module is as built: with the budget of the table raised, the same module is placed.
    table.configure(vgpr_budget=1024, sgpr_budget=106, strategy="fmha-automatic-candidate")
    table.attach(module)
    module.runOptimizationPipeline()
    assert module.getVRegPlacement()["starts"] == [0, 1, 4]


@pytest.mark.parametrize(
    ("strategy", "text"),
    [
        ("best", "unknown placement strategy 'best'"),
        ("widest-first-first-fit", "placement strategy 'widest-first-first-fit' is not built in"),
        ("", "placement strategy 'widest-first-first-fit' (the default) is not built in"),
    ],
)
def test_a_strategy_that_cannot_place_the_table_is_a_table_error(strategy, text):
    module, _, _ = _build(strategy=strategy)
    before = module.emitAssembly()
    with pytest.raises(VRegTableError) as raised:
        module.runOptimizationPipeline()
    assert not isinstance(raised.value, VRegAllocationError)
    assert raised.value.text == text
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None


def test_an_operand_its_point_does_not_name_is_a_table_error():
    # The table says that v_add_f32 reads Addr where the instruction reads B[1].
    addr, a = 0, 1
    module, _, _ = _build(add_spans=[(a, 3, 1, "w"), (addr, 0, 1, "r"), (a, 0, 1, "r")])
    before = module.emitAssembly()
    with pytest.raises(VRegTableError) as raised:
        module.runOptimizationPipeline()
    assert raised.value.text == (
        "virtual operand 6 (1 registers) of instruction 2 starts at register 1 of 'B', "
        "which no operand span of point 2 contains"
    )
    assert module.emitAssembly() == before


def test_a_virtual_operand_without_a_table_is_a_table_error():
    module, _, _ = _build(attach=False)
    before = module.emitAssembly()
    with pytest.raises(VRegTableError) as raised:
        module.runOptimizationPipeline()
    assert raised.value.text == "virtual operand 1 (4 registers) in a function without a VRegTable"
    assert module.emitAssembly() == before
