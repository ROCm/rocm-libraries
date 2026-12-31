# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tail folding on the UseLoopModel path: what the GIR advance and the GIR region walk can carry.

The loop model emits the K-dim shrink itself (`Components/LoopModel/TdmRegion.tdmIncrementGir`),
mirroring `KernelWriterAssembly.tdmIncrementABWaveSperated` row for row, and it walks the TDMSplit
storage regions itself (`_tailFoldRegionKDim`) where the scaffold walks them inside `globalReadDo`.
That walk moves the folded K extent by the region's step in BYTES, so a K dim counted in dim1 rows
(NN / NT / TT) or MatrixInstK groups has no step for it and the kernel keeps its tail loop.
"""

from pathlib import Path

import pytest

from config_harness import assert_assembles, emit_kernels_from_config
from tensilelite.SolutionStructs.Solution import loopModelCarriesFoldedKRegionWalk

pytestmark = pytest.mark.unit

# TDMSplitA/B: 0 = none, 1 = the free (MT) axis, 2 = the reduction (DU) axis.
_NO_SPLIT, _MT_SPLIT, _DU_SPLIT = 0, 1, 2

_WALK_CONFIG = Path(__file__).parent / "test_data" / "tail_fold_du_split_gfx1250.yaml"
# Same walk on a 2-byte type, where the K dim counts ELEMENTS and the region step is still bytes.
_WALK_CONFIG_2B = Path(__file__).parent / "test_data" / "tail_fold_du_split_bf16_gfx1250.yaml"


def _state(tluA=False, tluB=False, splitA=_NO_SPLIT, splitB=_NO_SPLIT, ulm=True):
    return {
        "UseLoopModel": ulm,
        "TDMSplitA": splitA,
        "TDMSplitB": splitB,
        "ProblemType": {"TLUA": tluA, "TLUB": tluB, "Sparse": 0},
    }


@pytest.mark.parametrize("tluA, tluB", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("splitA, splitB", [(_DU_SPLIT, _NO_SPLIT), (_NO_SPLIT, _DU_SPLIT),
                                            (_DU_SPLIT, _DU_SPLIT)])
def test_a_du_split_walking_a_dim1_k_dim_keeps_the_tail_loop(tluA, tluB, splitA, splitB):
    """The split is on the SET, which is one descriptor, so either operand's DU split walks both.

    Folding here would leave region r > 0 of the partial last k-tile reading a full region past K.
    """
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=tluA, tluB=tluB, splitA=splitA, splitB=splitB)) is False


@pytest.mark.parametrize("splitA, splitB", [(_NO_SPLIT, _NO_SPLIT), (_MT_SPLIT, _NO_SPLIT),
                                            (_MT_SPLIT, _MT_SPLIT)])
def test_a_dim1_k_dim_folds_while_no_split_cuts_k(splitA, splitB):
    """An MT split walks the FREE axis: the K extent does not move, so there is nothing to carry."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=True, tluB=True, splitA=splitA, splitB=splitB)) is True


@pytest.mark.parametrize("splitA, splitB", [(_DU_SPLIT, _NO_SPLIT), (_DU_SPLIT, _DU_SPLIT)])
def test_a_byte_counted_k_dim_folds_through_a_du_split(splitA, splitB):
    """K-contiguous A and B step their K dim by the address increment, which the walk does have."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=False, tluB=False, splitA=splitA, splitB=splitB)) is True


@pytest.mark.parametrize("tluA, tluB", [(True, True), (False, False)])
def test_the_scaffold_path_is_not_restricted(tluA, tluB):
    """Only the loop model walks the regions itself; the scaffold's walk is inside globalReadDo,
    so this predicate must say nothing about a kernel that is not on the loop model path."""
    assert loopModelCarriesFoldedKRegionWalk(
        _state(tluA=tluA, tluB=tluB, splitA=_DU_SPLIT, splitB=_DU_SPLIT, ulm=False)) is True


@pytest.fixture(scope="module")
def all_kernels():
    # MatrixInstruction {4 waves, 1 wave} x TDMSplitA x TDMSplitB over {none, DU} x TDMFuse
    # {wave-separated, every-wave}. EVERY fork has to emit: folding is derived, so one that cannot
    # carry the walk keeps its tail loop instead of failing to generate.
    # 12 of the 16 survive: a one-wave kernel does not take TDMFuse 1 (SolutionStructs rejects it).
    results = emit_kernels_from_config(_WALK_CONFIG, limit=16, arch="gfx1250", canonical=False,
                                       expected_fork_count=16)
    assert len(results) == 12
    for name, _, error in results:
        assert error == 0, (name, error)
    return results


@pytest.fixture(scope="module")
def two_byte_kernel():
    results = emit_kernels_from_config(_WALK_CONFIG_2B, limit=1, arch="gfx1250", canonical=False,
                                       expected_fork_count=1)
    assert len(results) == 1 and results[0][2] == 0, results[0][:1]
    return results[0]


def test_the_region_step_is_converted_to_k_dim_units(two_byte_kernel):
    """The step is a BYTE count; the extent counts K dim units of 2^(16-shift) bytes. For a 1-byte
    type those coincide, so only a wider type shows whether the conversion is there at all -- a
    2-byte type must take HALF the step off the extent, not the whole byte count."""
    name, source, _ = two_byte_kernel
    assert "-= region step" in source, (name, "the 2-byte config stopped walking regions")
    conv = [l for l in source.splitlines() if "region step in K dim units" in l]
    assert conv, (name, "the byte step is subtracted from a field that does not count bytes")
    assert all("0x1" in l.split("//")[0] for l in conv), (name, conv[:1])


def test_single_wave_walks_the_extent_too(all_kernels):
    """A one-wave kernel owns its descriptor and walks the base through `tdm<tc>GlobalSplitIncs`.
    The extent is measured from that base, so it owes the same move -- it used to walk the base
    and leave the extent behind, which reads a region past K on the partial last k-tile."""
    single = [(n, s) for n, s, _ in all_kernels
              if "SplitIncs" in s and "TailFolding:" in s and "-= region step" in s]
    assert single, "no single-wave DU-split folding kernel in the config"
    for name, source in single:
        assert "K region step is its own split increment" in source, name
        assert "this region is wholly past K" in source, name


@pytest.fixture(scope="module")
def walk_kernels(all_kernels):
    folding = [r for r in all_kernels if "TailFolding:" in r[1]]
    assert folding, "the config stopped folding altogether"
    return folding


def test_an_every_wave_pair_walking_a_du_split_keeps_its_tail_loop(all_kernels):
    """`tailFoldStepShift` turns ONE per-wave address increment into the K step of whichever
    tensor that wave carries, so the pair has to be wave-separated. TDMFuse 1-3 without MX give A
    and B sets of their own, each advanced by its own increment, and there is no single increment
    to shift -- the fold is simply not taken, rather than taken and then unemittable."""
    unfolded = [(n, s) for n, s, _ in all_kernels if "TailFolding:" not in s]
    assert unfolded, "no kernel declined the fold"
    for name, source in unfolded:
        assert "label_TailLoopBeginL" in source, (name, "declined the fold AND lost the tail loop")
        assert "-= region step" not in source, name


def _walkers(kernels):
    # Any emitter that moves the folded extent by the region step, however it words it, so this
    # finds the walk on a tree that has not been fixed yet instead of quietly matching nothing.
    return [(n, s) for n, s, _ in kernels if "-= region step" in s]


def test_the_region_walk_saturates_the_folded_k_extent(walk_kernels):
    """On the partial last k-tile the remainder is smaller than one region, and an unsigned wrap
    would make tensor_dim0 -- the bound the hardware clamps against -- enormous, so region r > 0
    would read real data past K instead of the zeros it owes."""
    walkers = _walkers(walk_kernels)
    assert walkers, "no kernel walked a DU split's regions"
    for name, source in walkers:
        clamp = source.count("this region is wholly past K")
        assert clamp, (name, "the region walk moves the K extent without saturating it")
        assert clamp == source.count("K extent -= region step"), (name, clamp)


def test_the_region_walk_restores_the_extent_it_saturated(walk_kernels):
    """A saturating subtract has no inverse, and StaggerU wraps to k-tile 0, so k-tiles do follow
    the partial one: the extent is put back whole from the SGPR the forward move saved it in."""
    for name, source in _walkers(walk_kernels):
        saves = [line for line in source.splitlines() if "the walk back cannot undo a saturate" in line]
        assert saves, name
        # One per descriptor SET, so a single-wave kernel -- where A and B each own one -- holds two.
        held = {line.split("s[sgprtdm")[1].split("]")[0] for line in saves}
        assert held, name
        for sgpr in held:
            assert f".set sgprtdm{sgpr}," in source, (name, sgpr)
            # The walk back reads that register rather than stepping the extent by the region step.
            assert source.count(f"s[sgprtdm{sgpr}]") > len(
                [l for l in saves if sgpr in l]), (name, sgpr, "saved but never read back")
        assert "K dim += region step" not in source, name


def test_a_kernel_with_no_du_split_keeps_the_plain_fold(walk_kernels):
    """The saturate belongs to the region walk; a kernel that does not walk regions must not grow
    one, and must not reserve the SGPR that holds the extent across a walk it never makes."""
    plain = [(n, s) for n, s, _ in walk_kernels if "K extent -= region step" not in s]
    assert plain, "no unsplit kernel left to check"
    for name, source in plain:
        assert "TailFoldK" not in source, name
        assert "this region is wholly past K" not in source, name


def test_every_fork_assembles(all_kernels):
    for name, source, _ in all_kernels:
        assert_assembles(source, name)
