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

from .launch_common import resolve_shape, with_size_bytes
from kernels.common.dsa_topk import (
    int_field_errors,
    topk_tile_space,
    validate_causal_base,
    validate_runtime_dims,
)

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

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

# Byte-filled 0x7F7F7F7F, which the kernel never writes: not a valid index
# (it exceeds any tested seqlen_k), not a valid count, and not the sentinel.
_GUARD_FILL = 0x7F7F7F7F

#: Upper bound on the test-only grid padding. A handful of surplus
#: workgroups is all the in_grid guard needs, and each one costs a guard row.
_MAX_GRID_PAD = 64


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
    # A measurement guard, not a correctness one: the kernel handles
    # seqlen_k <= k correctly, but every candidate is then selected and the run
    # times an identity rather than a selection. A harness that reported that
    # number as top-k performance would be measuring the wrong path, and the
    # reader of the row could not tell. The validator deliberately does not
    # carry this, because it is a statement about the benchmark rather than
    # about the kernel.
    if int(seqlen_k) <= int(k):
        raise ValueError(
            f"{KIND}: seqlen_k ({seqlen_k}) <= k ({k}) selects every candidate, "
            f"so this run would time an identity rather than a selection"
        )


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
        # kernel actually ranks it. Out of contract on purpose: the row is
        # graded against _nan_expectation, not the ordinary oracle, so the run
        # pins that the device keeps the NaN plus the normal top k-1. A correct
        # kernel passes. It fails if the device stops ranking a positive NaN
        # highest, which includes becoming NaN-aware without saying so.
        #
        # Only a positive NaN is visible at all. The negative one agrees with
        # the oracle and slips through, pinned in
        # test_dsa_topk_spec.test_a_negative_nan_slips_through_the_exact_match_gate.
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
    grid_pad: int = 0,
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
    # Type-checked, not coerced, at the writer. The runner has its own gate on
    # the same fields, because --shape can replace them after this runs. The
    # writer used to run int() over default_shape and bool() over every flag,
    # so 1024.9 became a dimension and the string "false" became True, which
    # could switch off the causal lower bound in a manifest that read as if it
    # left it on.
    if len(tuple(default_shape)) != 3:
        raise ValueError(
            f"{KIND} default_shape must be [Q, Sk, k], got {default_shape!r}"
        )
    bad = int_field_errors(
        seqlen_q=default_shape[0],
        seqlen_k=default_shape[1],
        k=default_shape[2],
        q_pos_base=q_pos_base,
        grid_pad=grid_pad,
    )
    if bad:
        raise ValueError(f"{KIND} manifest: {bad}")
    # int() AFTER the gate, not instead of it. The gate admits numpy integers
    # on purpose, and the extras are json.dumps'd, where an np.int64 raises
    # "not JSON serializable". Dropping the coercion with the gate took that
    # out, which is a narrowing the gate never intended.
    for _name, _value in (
        ("ties", ties),
        ("signed_zeros", signed_zeros),
        ("inject_nan", inject_nan),
        ("allow_negative_q_pos_base", allow_negative_q_pos_base),
    ):
        if type(_value) is not bool:
            raise ValueError(
                f"{KIND} manifest field {_name!r} must be a bool, got {_value!r}"
            )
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
            "ties": ties,
            "signed_zeros": signed_zeros,
            "inject_nan": inject_nan,
            "allow_negative_q_pos_base": allow_negative_q_pos_base,
            "grid_pad": int(grid_pad),
        },
    )


def _nan_expectation(scores, k: int, q_pos_base: int):
    """What a row must select when a positive NaN is in it.

    NaN is out of contract, so ``ref_topk_select`` is not the reference here:
    it sorts on the floats and numpy ranks any NaN last, which is the opposite
    of what the kernel's key does. Grading against the kernel's own key instead
    would be worse, because then the expectation and the kernel would share the
    special case and the test would prove nothing.

    So the expectation is built from the real algorithm on finite data plus one
    stated extra element: the top ``k - 1`` of the row with the NaN masked out,
    chosen by the ordinary oracle, with the NaN's own position added. That says
    exactly the claim under test, that a positive NaN outranks every real
    score, and it fails if the device merely gets the row wrong in some other
    way, which an assertion on the mismatch count alone would not.
    """
    np = require_numpy()
    nan_mask = np.isnan(scores)
    masked = np.where(nan_mask, np.float32(-np.inf), scores)
    idx, count = ref_topk_select(masked, max(k - 1, 0), q_pos_base)
    out_idx = np.full((scores.shape[0], k), TOPK_SENTINEL, dtype=np.int32)
    out_count = np.zeros(scores.shape[0], dtype=np.int32)
    for q in range(scores.shape[0]):
        nan_cols = np.nonzero(nan_mask[q])[0]
        picked = list(idx[q, : count[q]]) + [int(c) for c in nan_cols]
        picked = sorted(set(picked))[:k]
        out_count[q] = len(picked)
        out_idx[q, : len(picked)] = np.array(picked, dtype=np.int32)
    return out_idx, out_count


def _flag(manifest: Mapping[str, Any], name: str) -> bool:
    """Read a JSON boolean, refusing anything that merely looks like one.

    ``bool()`` was used here, and ``bool("false")`` is ``True``: a manifest
    written by hand, or round-tripped through a tool that stringifies, could
    turn on ``allow_negative_q_pos_base`` while reading as if it turned it off.
    These flags change what the run means, so a wrong one is a silently
    different test rather than an error.
    """
    value = manifest.get(name, False)
    if type(value) is not bool:
        raise ValueError(
            f"{KIND} manifest field {name!r} must be a JSON boolean, got "
            f"{value!r} ({type(value).__name__})"
        )
    return value


def run_dsa_topk_manifest_problem(
    manifest: dict, shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """Problem builder: ``(make_args, grid, block, flop, bytes_xfer, check)``."""
    from kernels.common.dsa_topk import TopkSpec, TopkTileSpec, dsa_topk_grid

    np = require_numpy()
    Q, Sk, K = resolve_shape(
        manifest, shape, kind=KIND, dims="Q, Sk, k", default=_DEFAULT_SHAPE
    )
    # The runner gates too, because --shape and a hand-written manifest both
    # reach here without passing the writer. int() alone let q_pos_base "5",
    # 1.9 or True launch as 5, 1 or 1 while the oracle used the coerced value,
    # so the exact-match gate graded a different problem than the manifest
    # described.
    _raw_qpb = manifest.get("q_pos_base", 0)
    _raw_grid_pad = manifest.get("grid_pad", 0)
    if "bits_per_pass" not in manifest:
        raise ValueError(
            f"{KIND} manifest is missing bits_per_pass; it is compiled into "
            f"the binary and the traffic model counts passes with it, so a "
            f"default would silently describe a different kernel"
        )
    bad = int_field_errors(
        q_pos_base=_raw_qpb,
        threads_per_block=manifest["threads_per_block"],
        bits_per_pass=manifest["bits_per_pass"],
        grid_pad=_raw_grid_pad,
    )
    if bad:
        raise ValueError(f"{KIND} manifest: {bad}")
    q_pos_base = int(_raw_qpb)
    _validate_q_pos_base(
        q_pos_base,
        Q,
        allow_negative=_flag(manifest, "allow_negative_q_pos_base"),
    )
    _validate_offsets(Q, Sk, K)
    threads = int(manifest["threads_per_block"])
    bits = int(manifest["bits_per_pass"])
    # block_size and bits_per_pass are compiled into the binary, so a shape
    # that would need a different one is a wrong launch, not a reshape. The
    # manifest carried "block_size" for this and nothing read it, which left
    # the claim in make_dsa_topk_manifest's comment unenforced.
    # The binary was built for one tile, and the runner is the last place that
    # can say so before a launch. Re-applying the admitted set here costs
    # nothing and catches a manifest written against a tile the validator no
    # longer admits.
    if (threads, bits) not in topk_tile_space():
        raise ValueError(
            f"{KIND}: (block_size={threads}, bits_per_pass={bits}) is not an "
            f"admitted tile; built tiles are {topk_tile_space()}"
        )
    declared_block = manifest.get("block_size")
    if declared_block is not None and int(declared_block) != threads:
        raise ValueError(
            f"manifest block_size {int(declared_block)} does not match "
            f"threads_per_block {threads}: the binary was compiled for one "
            f"block size and cannot be launched at another"
        )
    ties = _flag(manifest, "ties")
    signed_zeros = _flag(manifest, "signed_zeros")
    inject_nan = _flag(manifest, "inject_nan")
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
    if inject_nan:
        ref_idx, ref_count = _nan_expectation(scores, K, q_pos_base)
    else:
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
    # Test-only: launch more workgroups than there are query rows. The kernel's
    # in_grid guard exists for a padded or fused launch, and dsa_topk_grid
    # always returns exactly seqlen_q, so without this no fixture could reach
    # the guard at all and deleting it passed every test. The surplus
    # workgroups must write nothing, which the guard region below checks.
    grid_pad = int(_raw_grid_pad)
    # Bounded on both sides. It is test-only, and it sizes a guard allocation of
    # grid_pad * k int32 on the host, so an unbounded value is an out-of-memory
    # rather than a refusal.
    if not 0 <= grid_pad <= _MAX_GRID_PAD:
        raise ValueError(
            f"{KIND} grid_pad must be in [0, {_MAX_GRID_PAD}], got {grid_pad}"
        )
    if grid_pad:
        grid = (grid[0] + grid_pad, grid[1], grid[2])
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

    # Guard rows past the real extent of each output, sized for the surplus
    # workgroups. A guarded workgroup that wrote anyway lands here instead of
    # in another allocation, so the failure is an assertion rather than a
    # corrupted neighbour that only shows up somewhere else.
    guard_idx = np.full((max(grid_pad, 0), K), _GUARD_FILL, dtype=np.int32)
    guard_count = np.full(max(grid_pad, 0), _GUARD_FILL, dtype=np.int32)

    def make_args(rt: Runtime):
        s_dev = rt.alloc(nbytes(scores))
        i_dev = rt.alloc(nbytes(topk_idx) + nbytes(guard_idx))
        c_dev = rt.alloc(nbytes(topk_count) + nbytes(guard_count))
        rt.memcpy_h2d(s_dev, as_u8_buffer(scores), nbytes(scores))
        # Prefill with a byte pattern the kernel never writes (0x7F7F7F7F).
        # Zero-filling hid missing writes: zero is a valid index and a valid
        # count, so a slot the kernel never touched read back as a plausible
        # answer and the exact-match gate could pass on an unwritten buffer.
        rt.memset(i_dev, 0x7F, nbytes(topk_idx) + nbytes(guard_idx))
        rt.memset(c_dev, 0x7F, nbytes(topk_count) + nbytes(guard_count))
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
        if grid_pad:
            rt.memcpy_d2h(
                as_u8_buffer(guard_idx), ptrs[1] + nbytes(topk_idx), nbytes(guard_idx)
            )
            rt.memcpy_d2h(
                as_u8_buffer(guard_count),
                ptrs[2] + nbytes(topk_count),
                nbytes(guard_count),
            )
            bad += int((guard_idx != _GUARD_FILL).sum())
            bad += int((guard_count != _GUARD_FILL).sum())
            total += int(guard_idx.size + guard_count.size)
        return float(bad), bad, total

    return make_args, grid, block, flop, bytes_xfer, check


register_manifest_runner(KIND, run_dsa_topk_manifest_problem)
