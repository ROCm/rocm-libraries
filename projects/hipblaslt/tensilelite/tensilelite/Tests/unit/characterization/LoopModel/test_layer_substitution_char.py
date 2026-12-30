# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Layer-substitution characterization across real ownership boundaries."""

from __future__ import annotations

from tensilelite.LoopModel.loopir import (
    DRAIN,
    PROLOGUE,
    Axis,
    Loop,
    Param,
    Program,
    Region,
)
from tensilelite.Lowering.cfg_patterns import CfgPattern, LinearPhase
from tensilelite.Lowering.gir import check_plan
from tensilelite.Lowering.gir.nodes import EXIT
from tensilelite.Lowering.loopir_to_gir import lower_to_gir
from test_loopmodel import BF16_NT_KMN, decode_theta, theta


def test_rewritten_loopir_relowers_from_the_new_tree():
    """A real control-tree rewrite changes GIR without decoder consultation."""
    trips = Param("T")
    iteration = Axis("K", trips)
    original = Program(
        (trips,),
        (iteration,),
        (),
        (Loop(iteration, 0, trips, ()),),
    )
    rewritten = Program(
        (trips,),
        (iteration,),
        (),
        (
            Region(DRAIN),
            Loop(iteration, 0, trips, ()),
        ),
    )
    before = lower_to_gir(
        original,
        include_dependencies=False,
    )
    after = lower_to_gir(
        rewritten,
        include_dependencies=False,
    )
    assert set(before.blocks) == {"entry", "entry_exit", EXIT}
    assert set(after.blocks) == {"drain", "drain_exit", EXIT}
    assert before.edge_semantics != after.edge_semantics


def test_hand_authored_regions_substitute_for_decoder():
    """Hand-authored linear regions lower without touching decoder."""
    program = Program((), (), (), (Region(PROLOGUE), Region(DRAIN)), ())
    assert isinstance(CfgPattern.match_root(program), LinearPhase)
    gir = lower_to_gir(program, None, include_dependencies=False)
    assert "prologue" in gir.blocks and "drain" in gir.blocks


def test_each_scaffold_edit_preserves_complete_edge_authority():
    from tensilelite.Lowering.gir.analysis import AnalysisManager
    from tensilelite.Lowering.gir.nodes import terminator_targets
    from tensilelite.Lowering.gir.passes.early_exit import EarlyExitPass
    from tensilelite.Lowering.gir.passes.fold_short_path import FoldShortPathPass
    from tensilelite.Lowering.gir.passes.split_prefetch_guard import (
        SplitPrefetchGuardPass,
    )

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    gir = lower_to_gir(decoded.program, decoded.profile)
    manager = AnalysisManager()
    for edit in (
        FoldShortPathPass(),
        EarlyExitPass(),
        SplitPrefetchGuardPass(),
    ):
        edit.run(gir, manager)
        manager.invalidate()
        edges = {
            (source, target)
            for source, block in gir.blocks.items()
            for target in terminator_targets(block.term)
        }
        assert set(gir.edge_semantics) == edges
        assert set(gir.edge_attrs) == edges
        assert all(
            set(attrs.transfers) == set(gir.gens.values())
            for attrs in gir.edge_attrs.values()
        )


def test_opaque_id_gir_reaches_contract_and_emit_plan():
    from tensilelite.Components.LoopModel.Program import (
        exerciseLoopModelProgram,
    )
    from tensilelite.Lowering.gir.nodes import (
        Block,
        BlockRole,
        Mark,
        Program as GirProgram,
        Return,
    )

    gir = GirProgram(entry="node_17")
    gir.add_block(Block(
        phase="node_17",
        block_role=BlockRole(),
        body=[Mark("guard_anchor", {})],
        term=Return(),
    ))
    result = exerciseLoopModelProgram(
        gir,
        verify=True,
    )
    assert set(result.emit_plan) == {"node_17", EXIT}
    assert result.emit_plan[EXIT] == []
    assert result.frame.actions
    assert result.program.blocks["node_17"].block_role == BlockRole()


def test_injected_program_passes_end_to_end_without_decoder(monkeypatch):
    import tensilelite.Components.LoopModel.Program as entry

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    def reject_decoder(*_args, **_kwargs):
        raise AssertionError("suite injection consulted decode_theta")

    monkeypatch.setattr(entry, "decode_theta", reject_decoder)
    result = entry.exerciseLoopModelProgram(
        decoded.program,
        decoded.profile,
        verify=True,
    )
    assert not check_plan(result.program)
    assert result.frame.contract.generations
    assert any(result.emit_plan.values())
