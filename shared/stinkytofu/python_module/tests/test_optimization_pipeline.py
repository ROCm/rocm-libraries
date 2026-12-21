"""Tests for the module option OptimizationPipeline through runOptimizationPipeline:
"fmha-minimal" places the VRegTable and runs no pass of the full pipeline after it, and
a module it refuses, or an unknown value, raises ValueError while the module stays
unchanged. The modules come from the logical IR (lower_logical_module)."""

import pytest
from stinkytofu import (
    LogicalModule,
    SEndpgm,
    VAddF32,
    VRegAllocationError,
    VRegTable,
    lower_logical_module,
)


def _build(options, *, vgpr_budget=1024):
    """A module built with `options` and its table attached: Y = X + X, then
    X = Y + X, with X preloaded at v0.

    Returns:
        (module, logical); `logical` has to stay alive while `module` is used.
    """
    table = VRegTable()
    table.configure(
        vgpr_budget=vgpr_budget, sgpr_budget=106, strategy="fmha-automatic-candidate"
    )
    table.block("label_entry", [])
    x = table.declare("v", 1, "X", fixed_start=0, preloaded=True)
    y = table.declare("v", 1, "Y")
    logical = LogicalModule("kernel")
    logical.add_label("label_entry")
    logical.add(VAddF32(table.reg(y), table.reg(x), table.reg(x)))
    table.point(
        0,
        1,
        [(x, 0, 1, "r"), (y, 0, 1, "w")],
        [(y, 0, 1, "w"), (x, 0, 1, "r"), (x, 0, 1, "r")],
    )
    logical.add(VAddF32(table.reg(x), table.reg(y), table.reg(x)))
    table.point(
        0,
        1,
        [(y, 0, 1, "r"), (x, 0, 1, "r"), (x, 0, 1, "w")],
        [(x, 0, 1, "w"), (y, 0, 1, "r"), (x, 0, 1, "r")],
    )
    logical.add(SEndpgm())
    table.unanalyzed(0, 1)
    module = lower_logical_module(logical, [12, 5, 0], options)
    table.attach(module)
    return module, logical


def _instructions(module):
    return [
        " ".join(line.split())
        for line in module.emitAssembly().splitlines()
        if line.strip()
    ]


def test_fmha_minimal_places_the_table_and_adds_no_entry_prologue():
    module, _logical = _build({"OptLevel": 0, "OptimizationPipeline": "fmha-minimal"})
    module.runOptimizationPipeline()
    assert module.getVRegPlacement()["starts"] == [0, 1]
    # InsertVgprMsbPass may add an s_set_vgpr_msb, and the s_nop it needs after a label,
    # depending on the VGPR MSB mode the toolchain reports.
    msb = ("s_nop", "s_set_vgpr_msb")
    assert [line for line in _instructions(module) if not line.startswith(msb)] == [
        "label_entry:",
        "v_add_f32 v1, v0, v0",
        "v_add_f32 v0, v1, v0",
        "s_endpgm",
    ]
    # The full pipeline places the same table and adds its entry prologue.
    full, _full_logical = _build({"OptLevel": 0})
    full.runOptimizationPipeline()
    assert full.getVRegPlacement()["starts"] == [0, 1]
    assert "s_mov_b64 s[64:65], 0" in _instructions(full)


@pytest.mark.parametrize(
    ("options", "reasons"),
    [
        ({"OptLevel": 1}, "OptLevel is 1, must be 0"),
        # fmha-minimal does not run InsertTensorOpVNopPass.
        (
            {"OptLevel": 0, "RequiresVNopAfterTensorOp": True},
            "RequiresVNopAfterTensorOp is set",
        ),
        (
            {"OptLevel": 0, "EnableWaitCntInsertion": True, "VerifyEach": True},
            "EnableWaitCntInsertion is set; VerifyEach is set",
        ),
    ],
)
def test_fmha_minimal_refuses_a_module_that_needs_a_pass_it_drops(options, reasons):
    # A budget of 1 VGPR would fail the placement; the refusal comes first.
    module, _logical = _build(
        {**options, "OptimizationPipeline": "fmha-minimal"}, vgpr_budget=1
    )
    before = module.emitAssembly()
    with pytest.raises(ValueError) as raised:
        module.runOptimizationPipeline()
    assert not isinstance(raised.value, VRegAllocationError)
    assert str(raised.value) == (
        f"runOptimizationPipeline: OptimizationPipeline 'fmha-minimal' refused: "
        f"{reasons}. Unset OptimizationPipeline to run the full gfx1250 pipeline."
    )
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None


def test_an_unknown_pipeline_is_refused():
    module, _logical = _build({"OptLevel": 0, "OptimizationPipeline": "fast"})
    before = module.emitAssembly()
    with pytest.raises(ValueError) as raised:
        module.runOptimizationPipeline()
    assert str(raised.value) == (
        "runOptimizationPipeline: OptimizationPipeline: unknown value 'fast' "
        "(known: '', 'fmha-minimal')"
    )
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None
