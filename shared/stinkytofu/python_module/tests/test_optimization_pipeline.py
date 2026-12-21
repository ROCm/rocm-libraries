"""Tests for the module option OptimizationPipeline through runOptimizationPipeline:
"fmha-minimal" places the VRegTable and then runs only InsertVgprMsbPass, and a module
it refuses, or an unknown value, raises ValueError while the module stays unchanged.
The modules come from the logical IR (lower_logical_module)."""

import pytest
from stinkytofu import (
    LogicalModule,
    SEndpgm,
    VAddF32,
    VRegTable,
    lower_logical_module,
)


def _build(options, *, vgpr_budget=1024):
    """A module built with `options` and its table attached: Y = X + X, then
    X = Y + X, with X preloaded at v0.

    Returns:
        (module, logical).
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


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"OptLevel": 1, "OptimizationPipeline": "fmha-minimal"},
            "OptimizationPipeline 'fmha-minimal' refused: OptLevel is 1, must be 0. "
            "Unset OptimizationPipeline to run the full gfx1250 pipeline.",
        ),
        (
            {"OptLevel": 0, "OptimizationPipeline": "fast"},
            "OptimizationPipeline: unknown value 'fast' (known: '', 'fmha-minimal')",
        ),
    ],
)
def test_a_refused_module_or_an_unknown_value_raises_value_error(options, message):
    # A budget of 1 VGPR would fail the placement; the OptimizationPipeline check comes
    # first.
    module, _logical = _build(options, vgpr_budget=1)
    before = module.emitAssembly()
    with pytest.raises(ValueError) as raised:
        module.runOptimizationPipeline()
    assert str(raised.value) == "runOptimizationPipeline: " + message
    assert module.emitAssembly() == before
    assert module.getVRegPlacement() is None
