# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""On-GPU numeric parity for DSA top-k selection (gfx942 / gfx950).

Compiles the kernel, launches it through the numpy ``run_manifest`` path, and
grades the selected indices against ``hostpack.ref_topk_select``.

The gate is an exact index-set match, not a tolerance. Selection emits integer
positions, so a near-miss is a bug rather than rounding, and a selection error
that survived this stage would be absorbed into the attention tolerance
downstream and become very hard to attribute.

The shapes deliberately cover the cases where the selection's edges live rather
than only the happy path: rows the causal bound leaves shorter than k, a key
length that is not a multiple of the block, a tie-heavy score matrix that
exercises the tie budget at the threshold, and both radix digit widths.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from rocke.tests.lanes import arch_skip_reason

pytestmark = pytest.mark.gpu

_ARCHES = ("gfx942", "gfx950")

# (Q, Sk, k, block_size, bits_per_pass, q_pos_base, ties, label)
_SHAPES = [
    (4, 256, 32, 256, 8, 1024, False, "basic"),
    # The mixed row: the causal bound falls strictly inside the row, so a real
    # selection (k < n_valid) runs with the poisoned future region present in
    # the same row. Every other case either sees the whole row or is a short
    # row that selects everything, so neither catches a kernel that reads past
    # the bound while still having enough candidates to fill k.
    (8, 1024, 64, 256, 8, 500, False, "bound_inside_the_row"),
    (4, 256, 32, 256, 8, 0, False, "causal_short_rows"),
    (8, 1024, 64, 256, 8, 4096, False, "wider"),
    (4, 300, 32, 256, 8, 4096, False, "ragged_seqlen_k"),
    (4, 256, 32, 256, 8, 1024, True, "ties_at_threshold"),
    (4, 256, 32, 256, 4, 1024, False, "bits_per_pass_4"),
    (4, 256, 32, 64, 4, 1024, False, "single_wave_block"),
    # The fifth admitted tile. It had no golden and no GPU case until the tile
    # tables were derived from the admitted set rather than curated beside it,
    # yet dispatch would hand it back.
    (4, 512, 128, 1024, 4, 4096, False, "wide_block_narrow_digit"),
    (2, 64, 48, 256, 8, 0, False, "k_near_seqlen_k_causal"),
    # The size the models actually ship: k=2048 over a long context, at the
    # widest block the validator admits. Everything above runs a small k and a
    # 256-lane block, so nothing else exercises the 1024-lane scan or a tie
    # budget and output row of this size.
    (2, 8192, 2048, 1024, 8, 8192, False, "shipping_k2048_b1024"),
]


def _gpu_arch() -> str:
    """Torch-free device probe; empty string when no GPU is reachable."""
    try:
        from rocke.runtime.hip_module import get_device_arch

        return str(get_device_arch(0))
    except Exception:  # pragma: no cover - depends on the host
        return ""


def _launch(arch, Q, Sk, k, block, bits, q_pos_base, **manifest_kwargs):
    """Compile, launch and grade one shape. Returns the run summary."""
    from rocke.helpers.compile import compile_kernel
    from rocke.run_manifest import run_manifest

    from builders.common.dsa.topk_manifest import make_dsa_topk_manifest
    from kernels.common.dsa_topk import (
        TopkSpec,
        TopkTileSpec,
        build_dsa_topk,
        dsa_topk_signature,
    )

    spec = TopkSpec(
        seqlen_q=Q,
        seqlen_k=Sk,
        k=k,
        tile=TopkTileSpec(block_size=block, bits_per_pass=bits),
    )
    artifact = compile_kernel(build_dsa_topk(spec, arch=arch), arch=arch)
    assert artifact.hsaco_bytes > 0

    manifest = make_dsa_topk_manifest(
        artifact=artifact,
        spec=spec,
        args_signature=dsa_topk_signature(spec),
        q_pos_base=q_pos_base,
        default_shape=(Q, Sk, k),
        **manifest_kwargs,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        man_path = tmp / "topk.manifest.json"
        hsaco_path = tmp / f"{spec.kernel_name()}.hsaco"
        man_path.write_text(json.dumps(manifest))
        hsaco_path.write_bytes(artifact.hsaco)
        return run_manifest(man_path, hsaco_path, shape=None, verify=True)


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("Q,Sk,k,block,bits,q_pos_base,ties,label", _SHAPES)
def test_topk_selection_matches_oracle(
    arch, Q, Sk, k, block, bits, q_pos_base, ties, label
):
    if arch not in _gpu_arch():
        pytest.skip(arch_skip_reason((arch,), f"needs a {arch} GPU"))
    summary = _launch(arch, Q, Sk, k, block, bits, q_pos_base, ties=ties)
    assert summary.bad_count == 0, (
        f"{arch}/{label}: {summary.bad_count}/{summary.total} selected entries "
        f"differ from the oracle"
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_a_causal_base_before_the_sequence_start_selects_nothing(arch):
    """The device clamp, exercised on the device rather than only in the oracle.

    ``q_pos_base`` is a runtime argument that dispatch does not carry, so the
    kernel clamps it rather than trusting it. Every other case here runs a base
    the host validator would accept, which left that clamp with no GPU coverage
    at all: the floor was reachable only through the numpy oracle. The manifest
    flag drops the host's lower bound so the device sees the bad value.

    Every row's bound falls before the start of the sequence, so the whole score
    matrix is poison and the correct answer is a count of zero and an
    all-sentinel row. The buffers are prefilled with a pattern the kernel never
    writes, so a kernel that simply skipped the row would fail rather than
    inherit a plausible-looking zero.
    """
    if arch not in _gpu_arch():
        pytest.skip(arch_skip_reason((arch,), f"needs a {arch} GPU"))
    summary = _launch(arch, 4, 256, 32, 256, 8, -4096, allow_negative_q_pos_base=True)
    assert summary.bad_count == 0, (
        f"{arch}: {summary.bad_count}/{summary.total} entries differ; a row whose "
        f"causal bound precedes the sequence must report count 0 and all sentinel"
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_device_ranks_a_positive_nan_above_every_score(arch):
    """A positive NaN must be selected first, then the normal top ``k - 1``.

    This asserts a PASS. It used to assert a nonzero mismatch count, and the
    name and prose below described that version long after the assertion
    changed, which is the opposite reading: someone following the old text
    would have treated a correct pass as a regression.

    Scores are finite by contract and the kernel runs no ``fcmp uno``, so it
    neither rejects nor keeps NaN. A positive NaN keeps its bits through the
    key mapping and so ranks above every real score. The expectation is built
    from the real algorithm on finite data, the ordinary oracle over the row
    with the NaN masked to ``-inf`` at ``k - 1``, plus the NaN's own position.
    It deliberately does not reuse the kernel's key, or expectation and kernel
    would share the special case and the test would prove nothing.

    So this fails if the device stops ranking a positive NaN highest, which
    includes the kernel becoming NaN-aware without the contract being updated,
    and it also fails if the row is merely wrong in some ordinary way, which a
    mismatch-count assertion could not distinguish.

    A negative NaN is NOT caught: it takes the inverting branch, ranks below
    every score, and the oracle also ranks it last, so both agree and the row
    silently drops a key. That half is pinned in
    ``test_dsa_topk_spec.test_a_negative_nan_slips_through_the_exact_match_gate``
    and is deliberately not closed here.
    """
    if arch not in _gpu_arch():
        pytest.skip(arch_skip_reason((arch,), f"needs a {arch} GPU"))
    summary = _launch(arch, 4, 256, 32, 256, 8, 1024, inject_nan=True)
    assert summary.bad_count == 0, (
        f"{arch}: {summary.bad_count}/{summary.total} entries differ from the "
        f"NaN-aware expectation; the device must rank a positive NaN above "
        f"every real score and otherwise select normally"
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_surplus_workgroups_write_nothing(arch):
    """The in_grid guard, reached on device for the first time.

    ``seqlen_q`` rides in the ABI and the kernel zeroes both loop bounds when
    ``q >= seqlen_q``, so a grid launched wider than the extent writes neither
    output. Nothing could reach that: ``dsa_topk_grid`` returns exactly
    ``seqlen_q`` workgroups, so deleting the guard passed every test.

    The manifest takes a test-only ``grid_pad`` that launches surplus
    workgroups, and sizes a guard region past each output's real extent,
    prefilled with a pattern the kernel never writes. A guarded workgroup that
    wrote anyway lands in the guard rather than in a neighbouring allocation,
    so this fails here instead of corrupting something that only shows up
    elsewhere. The real rows are graded against the oracle as usual, so a guard
    that passed by the kernel writing nothing at all would still fail.
    """
    if arch not in _gpu_arch():
        pytest.skip(arch_skip_reason((arch,), f"needs a {arch} GPU"))
    summary = _launch(arch, 4, 256, 32, 256, 8, 1024, grid_pad=3)
    assert summary.bad_count == 0, (
        f"{arch}: {summary.bad_count}/{summary.total} entries wrong; either the "
        f"real rows diverge from the oracle or a surplus workgroup wrote past "
        f"the end of topk_idx or topk_count"
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_signed_zeros_astride_the_threshold_rank_together(arch):
    """+0.0 and -0.0 are equal floats and must select as equal keys.

    ``emit_sortable_key`` normalises negative zero on the integer bits before
    the order-preserving map, because the map's branch is taken on the sign bit
    and would otherwise rank -0.0 below every positive zero. Nothing in the
    suite caught that: the tie fixture's thresholds are 1.0 or 1.5, so no case
    ever put a signed zero at the k-th boundary and deleting the normalisation
    still passed.

    This shape rounds the scores to integers, so about a third of each row is
    exactly zero, flips half of those to -0.0 and takes k near half the row,
    which lands the threshold on zero with the signed zeros straddling it.
    Removing the normalisation changes the selected set in every row.
    """
    if arch not in _gpu_arch():
        pytest.skip(arch_skip_reason((arch,), f"needs a {arch} GPU"))
    summary = _launch(arch, 4, 256, 128, 256, 8, 4096, signed_zeros=True)
    assert summary.bad_count == 0, (
        f"{arch}: {summary.bad_count}/{summary.total} entries differ; -0.0 and "
        f"+0.0 must produce equal keys and tie-break on position"
    )


def test_every_admitted_tile_has_a_gpu_case():
    """Coverage must follow admission, not trail it by an edit.

    The golden derives its tile table from ``topk_tile_space()`` so a newly
    admitted tile fails there until it is recorded. This file's shapes are
    hand-written, because each one also picks a sequence length, a k and a
    causal base that the tile alone does not imply, so the same derivation
    would not say anything useful. This test is the substitute: widen
    ``TOPK_BLOCK_SIZES`` or ``TOPK_BITS_PER_PASS`` and it fails here until a
    shape exists for the new tile.

    Runs on any host. It reads the shape table, it does not launch.
    """
    from kernels.common.dsa_topk import topk_tile_space

    covered = {(block, bits) for _, _, _, block, bits, _, _, _ in _SHAPES}
    missing = sorted(set(topk_tile_space()) - covered)
    assert not missing, (
        f"dispatch admits {missing} but no GPU numeric shape exercises them; "
        f"add a shape or narrow TOPK_BLOCK_SIZES / TOPK_BITS_PER_PASS"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
