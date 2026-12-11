# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``run_manifest`` adapter for the DSA top-k selection (numpy pack + oracle).

Importing this module registers kind ``dsa_topk``. The manifest carries
``runner_module`` so ``python -m rocke.run_manifest`` can import this file on a
cluster node that has ``library/`` on ``PYTHONPATH`` -- no platform edit, no
torch. It allocates the device buffers, launches the kernel, copies the selected
indices back, and grades them against ``hostpack.ref_topk_select``.

The gate here is exact, not a tolerance. Selection produces integer indices, so
a near-miss is a bug rather than rounding, and a selection error that slips
through at this stage would later be absorbed into the attention tolerance and
become very hard to find.

``--shape`` is ``seqlen_q, seqlen_k, k`` (the three ints the remote CLI
forwards); ``q_pos_base`` lives on the manifest.
"""

from __future__ import annotations

from .launch_common import I32_MAX, resolve_shape, with_size_bytes
from kernels.common.dsa_topk import validate_causal_base, validate_runtime_dims

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from rocke.helpers.manifest import make_simple_op_manifest
from rocke.runtime.host_buffers import as_u8_buffer, nbytes, require_numpy
from rocke.runtime.hip_module import Runtime
from rocke.runtime.packing import pack_args
from rocke.run_manifest import register_manifest_runner

from .hostpack import TOPK_SENTINEL, ref_topk_select

KIND = "dsa_topk"
RUNNER_MODULE = "builders.common.dsa.topk_manifest"

# seqlen_q, seqlen_k, k. seqlen_k must exceed k or the shape is the dense
# fallback rather than a selection problem.
_DEFAULT_SHAPE = (8, 1024, 64)


# Masked (future) keys are filled with a large positive score rather than the
# indexer's negative sentinel. The kernel derives the causal bound from
# q_pos_base and should never read past it, so poisoning that region with the
# most attractive scores in the row turns a causality bug into an immediate
# exact-match failure. A negative sentinel there would be ignored by a buggy
# kernel exactly as it is by a correct one, and the test would pass regardless.
_POISON_SCORE = 1.0e30


def _validate_q_pos_base(
    q_pos_base: int, seqlen_q: int, *, allow_negative: bool = False
) -> None:
    """Raise if the causal base would wrap the kernel's i32 candidate count.

    The bound lives with the kernel, in
    :func:`kernels.common.dsa_topk.validate_causal_base`, and is not restated
    here. It used to be, and the transcription is how it inherited the
    indexer's looser ceiling.
    """
    ok, why = validate_causal_base(q_pos_base, seqlen_q, allow_negative=allow_negative)
    if not ok:
        raise ValueError(why)


def _validate_offsets(seqlen_q: int, seqlen_k: int, k: int) -> None:
    """Raise if the launched shape breaches a runtime-dimension gate.

    The gates themselves live with the kernel, in
    :func:`kernels.common.dsa_topk.validate_runtime_dims`, and are not restated
    here. They used to be, and the transcription is how the two drifted: a fix
    to one copy left the other admitting a shape it should refuse. The manifest
    runs them because ``--shape`` can replace the shape the spec was validated
    against, so passing ``is_valid_spec`` at build time says nothing about the
    dimensions the device actually receives.
    """
    ok, why = validate_runtime_dims(seqlen_q, seqlen_k, k)
    if not ok:
        raise ValueError(why)


def make_scores(
    seqlen_q: int,
    seqlen_k: int,
    q_pos_base: int = 0,
    *,
    seed: int = 0,
    ties: bool = False,
    signed_zeros: bool = False,
    inject_nan: bool = False,
):
    """Build a score matrix with the future-key region poisoned.

    With ``ties`` the scores are quantised onto a small set of values so many
    keys collide at the threshold, which is what exercises the tie budget and
    the lowest-position-wins rule. Otherwise they are continuous random f32,
    where a tie at the k-th boundary is vanishingly unlikely, which is the clean
    case the exact index-set gate wants.
    """
    np = require_numpy()
    rng = np.random.default_rng(seed)
    scores = rng.standard_normal((seqlen_q, seqlen_k)).astype(np.float32)
    if signed_zeros:
        # Round to integers so roughly a third of the row is exactly zero, then
        # give half of those zeros the negative sign. +0.0 and -0.0 are equal as
        # floats, so a correct kernel and the oracle must rank them together.
        # Pick k near half the row and the k-th threshold lands on zero, which
        # puts the signed zeros astride the tie boundary: exactly where deleting
        # the negative-zero normalisation in emit_sortable_key changes the
        # answer, and nowhere else does it.
        scores = np.round(scores).astype(np.float32)
        rows, cols = np.nonzero(scores == 0.0)
        half = (np.arange(rows.size) % 2) == 1
        scores[rows[half], cols[half]] = np.float32(-0.0)
    elif ties:
        scores = np.round(scores * 2.0).astype(np.float32) / 2.0
    positions = np.arange(seqlen_k, dtype=np.int64)[None, :]
    bound = (q_pos_base + np.arange(seqlen_q, dtype=np.int64))[:, None]
    scores[positions > bound] = np.float32(_POISON_SCORE)
    if inject_nan:
        # One positive NaN per row, inside the causally valid prefix so the
        # kernel actually ranks it. Out of contract on purpose: this exists to
        # assert that the exact-match gate FAILS, which is the only half of a
        # NaN breach this stage detects. See validate the claim in
        # test_dsa_topk_spec.test_a_negative_nan_slips_through_the_exact_match_gate
        # for the half it does not.
        for q in range(seqlen_q):
            valid = int(min(seqlen_k, max(0, q_pos_base + q + 1)))
            if valid > 0:
                scores[q, valid // 2] = np.float32("nan")
    return scores


def make_dsa_topk_manifest(
    *,
    artifact,
    spec,
    args_signature: Sequence[Mapping[str, Any]],
    q_pos_base: int = 0,
    default_shape: Sequence[int] = _DEFAULT_SHAPE,
    ties: bool = False,
    signed_zeros: bool = False,
    inject_nan: bool = False,
    allow_negative_q_pos_base: bool = False,
    warmup_iters: int = 5,
    timed_iters: int = 100,
    notes: str = "",
) -> Dict[str, Any]:
    """Emit a v1 manifest the remote ``run_manifest`` path can execute.

    ``allow_negative_q_pos_base`` is for the device clamp's own test and nothing
    else. See :func:`_validate_q_pos_base`.
    """
    # Both checks read the shape that will actually be launched, not the spec's.
    # They used to disagree: q_pos_base was checked against spec.seqlen_q while
    # the offsets were checked against default_shape, so a default_shape with a
    # larger seqlen_q than the spec passed the base check and then overflowed on
    # device. The launch path at _run_and_check validates the same two against
    # the resolved shape again, because --shape can replace it there.
    Q, Sk, K = (int(x) for x in default_shape)
    _validate_q_pos_base(q_pos_base, Q, allow_negative=allow_negative_q_pos_base)
    _validate_offsets(Q, Sk, K)
    note = notes or (
        "DSA top-k selection. --shape is seqlen_q,seqlen_k,k; pack/check live in "
        f"{RUNNER_MODULE}."
    )
    return make_simple_op_manifest(
        artifact=artifact,
        kind=KIND,
        op="dsa_topk",
        dtype=str(getattr(spec, "dtype", "f32")),
        threads_per_block=int(spec.tile.block_size),
        default_shape=(Q, Sk, K),
        args_signature=with_size_bytes(args_signature),
        warmup_iters=warmup_iters,
        timed_iters=timed_iters,
        notes=note,
        extra={
            "runner_module": RUNNER_MODULE,
            # block_size and bits_per_pass are compiled into the kernel, so the
            # runner rejects a --shape that would need a different binary.
            # seqlen_q, seqlen_k and k are runtime args and may differ.
            "block_size": int(spec.tile.block_size),
            "bits_per_pass": int(spec.tile.bits_per_pass),
            "q_pos_base": int(q_pos_base),
            "ties": bool(ties),
            "signed_zeros": bool(signed_zeros),
            "inject_nan": bool(inject_nan),
            "allow_negative_q_pos_base": bool(allow_negative_q_pos_base),
        },
    )


def run_dsa_topk_manifest_problem(
    manifest: dict, shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """Problem builder: ``(make_args, grid, block, flop, bytes_xfer, check)``."""
    from kernels.common.dsa_topk import TopkSpec, TopkTileSpec, dsa_topk_grid

    np = require_numpy()
    Q, Sk, K = resolve_shape(manifest, shape, kind=KIND, dims="Q, Sk, k")
    q_pos_base = int(manifest.get("q_pos_base", 0))
    _validate_q_pos_base(
        q_pos_base,
        Q,
        allow_negative=bool(manifest.get("allow_negative_q_pos_base", False)),
    )
    _validate_offsets(Q, Sk, K)
    threads = int(manifest["threads_per_block"])
    bits = int(manifest.get("bits_per_pass", 8))
    # block_size and bits_per_pass are compiled into the binary, so a shape
    # that would need a different one is a wrong launch, not a reshape. The
    # manifest carried "block_size" for this and nothing read it, which left
    # the claim in make_dsa_topk_manifest's comment unenforced.
    declared_block = manifest.get("block_size")
    if declared_block is not None and int(declared_block) != threads:
        raise ValueError(
            f"manifest block_size {int(declared_block)} does not match "
            f"threads_per_block {threads}: the binary was compiled for one "
            f"block size and cannot be launched at another"
        )
    ties = bool(manifest.get("ties", False))
    signed_zeros = bool(manifest.get("signed_zeros", False))
    inject_nan = bool(manifest.get("inject_nan", False))
    signature = list(manifest["args_signature"])

    scores = make_scores(
        Q,
        Sk,
        q_pos_base,
        ties=ties,
        signed_zeros=signed_zeros,
        inject_nan=inject_nan,
    )
    topk_idx = np.full((Q, K), TOPK_SENTINEL, dtype=np.int32)
    topk_count = np.zeros(Q, dtype=np.int32)
    ref_idx, ref_count = ref_topk_select(scores, K, q_pos_base)

    # Grid from the kernel's own helper (never a hand copy, so it cannot drift):
    # rebuild the spec for the resolved shape and ask it. The rebuilt spec is
    # used only to size the launch; the kernel is already compiled.
    grid = dsa_topk_grid(
        TopkSpec(
            seqlen_q=Q,
            seqlen_k=Sk,
            k=K,
            tile=TopkTileSpec(block_size=threads, bits_per_pass=bits),
        )
    )
    block = (threads, 1, 1)
    # Selection is comparison work, not arithmetic; report no flops rather than
    # invent a number. The traffic is the real cost: the radix passes plus the
    # compaction each stream the score row.
    flop = 0.0
    n_passes = 32 // bits
    # Only the causally valid prefix of each row is ever read, so charging the
    # full matrix would overstate the traffic by the masked fraction. At a small
    # q_pos_base that fraction is nearly everything, and the derived bandwidth
    # came out above what the hardware can physically deliver.
    valid_elems = int(
        np.minimum(Sk, q_pos_base + np.arange(Q, dtype=np.int64) + 1).clip(0).sum()
    )
    bytes_xfer = float(valid_elems * scores.itemsize * (n_passes + 1) + topk_idx.nbytes)

    def make_args(rt: Runtime):
        s_dev = rt.alloc(nbytes(scores))
        i_dev = rt.alloc(nbytes(topk_idx))
        c_dev = rt.alloc(nbytes(topk_count))
        rt.memcpy_h2d(s_dev, as_u8_buffer(scores), nbytes(scores))
        # Prefill with a byte pattern the kernel never writes (0x7F7F7F7F).
        # Zero-filling hid missing writes: zero is a valid index and a valid
        # count, so a slot the kernel never touched read back as a plausible
        # answer and the exact-match gate could pass on an unwritten buffer.
        rt.memset(i_dev, 0x7F, nbytes(topk_idx))
        rt.memset(c_dev, 0x7F, nbytes(topk_count))
        ptrs = (s_dev, i_dev, c_dev)
        args = pack_args(
            signature,
            {
                "scores": s_dev,
                "topk_idx": i_dev,
                "topk_count": c_dev,
                "q_pos_base": q_pos_base,
                "seqlen_q": Q,
                "seqlen_k": Sk,
                "k": K,
            },
        )
        return args, ptrs

    def check(rt: Runtime, ptrs):
        total = int(topk_idx.size + topk_count.size)
        if not verify:
            return 0.0, 0, total
        rt.memcpy_d2h(as_u8_buffer(topk_idx), ptrs[1], nbytes(topk_idx))
        rt.memcpy_d2h(as_u8_buffer(topk_count), ptrs[2], nbytes(topk_count))
        # Exact match on both tensors. The counts are checked first because a
        # wrong count makes the index diff hard to read.
        bad = int((topk_count != ref_count).sum())
        bad += int((topk_idx != ref_idx).sum())
        return float(bad), bad, total

    return make_args, grid, block, flop, bytes_xfer, check


register_manifest_runner(KIND, run_dsa_topk_manifest_problem)
