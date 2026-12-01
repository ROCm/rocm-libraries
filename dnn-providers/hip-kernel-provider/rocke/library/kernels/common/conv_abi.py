# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The single source of truth for the AOT convolution kernarg ABI.

An AOT conv kernel takes its problem shape as kernel arguments, so three
places have to agree on one ordered list of names:

1. the kernel builders in ``kernels/common/conv_implicit_gemm*.py``, which
   emit ``b.param(...)`` in declaration order;
2. :func:`conv_args_signature` / :func:`conv_direct_args_signature` below,
   which turn that order into the launch signature;
3. :mod:`kernels.common.conv_args`, which produces the ``values`` dict.

This is convolution-specific, so it lives next to the conv instances rather
than in the platform's generic ``helpers``. The C++ engine keeps the same
lists next to its conv instances (``instance_conv_abi.h``); the byte-identity
gate compares the kernels built from both.

Kernargs are packed *positionally* from the signature
(:func:`rocke.runtime.packing.pack_args` only uses names to look values up),
so a disagreement is not a missing-key error — it silently shifts every
argument past the first divergence and the kernel reads garbage. Declaring
the order once here and asserting it from
``library/tests/test_conv_abi.py`` is what keeps that from happening.

Ordering rule
-------------
``[pointers, byte sizes, AOT problem block, direction-specific extras]``.
The AOT block is a fixed-offset prefix shared by every variant of a
direction, so optional trailing args (``ws_ptr``, ``ks``, ``sub_gemm_buf``,
...) can be added without moving anything before them.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "STREAMK_REDUCTIONS",
    "ArgSpec",
    "conv_arg_names",
    "conv_args_signature",
    "conv_bias_arg_names",
    "conv_desc_names",
    "conv_direct_arg_names",
    "conv_direct_args_signature",
    "conv_direct_transform_signature",
    "conv_fwd_problem_block",
    "conv_manifest_args_signature",
]

# Pointer triple + byte-size triple that opens every direction's list.
_LEADING_ARGS = 6

# ``(name, kind)`` where kind is one of:
#   "a" / "b" / "d"  -- global pointer carrying the matching operand dtype
#   "bias"           -- global pointer to the per-channel bias vector; it has
#                       the output (D) dtype
#   "f32*" / "i32*"  -- global pointer with a fixed element type
#   "i32"            -- scalar
#   "f32"            -- fp32 scalar (the bias tail's clamp bounds)
ArgSpec = Tuple[str, str]


def _dims(is_3d: bool) -> List[ArgSpec]:
    """Problem extents, filter extents, and the conv attributes."""
    out: List[ArgSpec] = [
        ("p_N", "i32"),
        ("p_Hi", "i32"),
        ("p_Wi", "i32"),
        ("p_C", "i32"),
        ("p_K", "i32"),
        ("p_Y", "i32"),
        ("p_X", "i32"),
    ]
    if is_3d:
        out += [("p_Z", "i32"), ("p_Di", "i32")]
    out += [
        ("p_sH", "i32"),
        ("p_sW", "i32"),
        ("p_pH", "i32"),
        ("p_pW", "i32"),
        ("p_dH", "i32"),
        ("p_dW", "i32"),
    ]
    if is_3d:
        out += [("p_sD", "i32"), ("p_pD", "i32"), ("p_dD", "i32")]
    out += [("p_groups", "i32"), ("p_Ho", "i32"), ("p_Wo", "i32")]
    if is_3d:
        out += [("p_Do", "i32")]
    out += [("p_cpg", "i32"), ("p_kpg", "i32")]
    return out


def _magic(prefix: str, names: List[str]) -> List[ArgSpec]:
    """A ``(mult, shift)`` pair per divisor.

    One pair per divisor of the corresponding ``unmerge_magic`` step. The
    divisors are the *individual* extents, not their products:
    ``UnmergeMagicDiv`` peels one extent at a time from the last lower coord
    backwards (``tmp //= dims[i]``), so ``m -> (n, ho, wo)`` divides by
    ``Wo`` and then by ``Ho`` — never by ``Ho*Wo``.
    """
    out: List[ArgSpec] = []
    for n in names:
        out.append((f"p_magic_{prefix}{n}_mult", "i32"))
        out.append((f"p_magic_{prefix}{n}_shift", "i32"))
    return out


def _grid() -> List[ArgSpec]:
    return [("p_num_pid_m", "i32"), ("p_num_pid_n", "i32")]


def _fwd_arg_names(*, is_3d: bool = False, split_k: bool = False) -> List[ArgSpec]:
    """Forward implicit-GEMM conv: ``A`` (N[D]HWC), ``B`` (K[Z]YXC), ``D`` (N[D]HWK).

    ``split_k`` is the split-K binary's ABI: the fp32 workspace its slices
    store into, then the slice width and degree (wgrad's ``ks`` /
    ``ks_count``).
    """
    out: List[ArgSpec] = [
        ("A", "a"),
        ("B", "b"),
        ("D", "d"),
        ("A_bytes", "i32"),
        ("B_bytes", "i32"),
        ("D_bytes", "i32"),
    ]
    out += _dims(is_3d)
    # K_gemm = [Z*]Y*X*cpg (reduction), M = N*[Do*]Ho*Wo (output spatial).
    out += [("p_K_gemm", "i32"), ("p_M", "i32")]
    # Row-major strides in elements.
    out += [("p_A_stride_n", "i32")]
    if is_3d:
        out += [("p_A_stride_di", "i32")]
    out += [("p_A_stride_hi", "i32"), ("p_A_stride_wi", "i32")]
    out += [("p_B_stride_k", "i32")]
    if is_3d:
        out += [("p_B_stride_z", "i32")]
    out += [("p_B_stride_y", "i32"), ("p_B_stride_x", "i32")]
    out += [("p_D_stride_n", "i32")]
    if is_3d:
        out += [("p_D_stride_do", "i32")]
    out += [("p_D_stride_ho", "i32"), ("p_D_stride_wo", "i32")]
    # m -> (n, [do,] ho, wo): divisors Wo, Ho[, Do].
    out += _magic("m_", (["Do"] if is_3d else []) + ["Ho", "Wo"])
    # k -> ([z,] y, x, c): divisors cpg, X[, Y].
    out += _magic("k_", (["Y"] if is_3d else []) + ["X", "cpg"])
    out += _grid()
    if split_k:
        out += [("ws_ptr", "f32*"), ("ws_bytes", "i32")]
        out += [("ks", "i32"), ("ks_count", "i32")]
    return out


def conv_bias_arg_names() -> List[ArgSpec]:
    """The per-output-channel bias tail of a forward kernel built with ``bias``.

    ``Bias`` points at a contiguous vector of K (= groups * kpg) values in the
    output dtype; ``Bias_bytes`` sizes the buffer resource the kernel reads it
    through, so a channel past it reads 0 (the A/B/D pointer + bytes
    convention) and 0 bytes is a conv without bias. ``Act_lo`` / ``Act_hi``
    clamp the biased fp32 sum before the rounding (``(-inf, +inf)``: none,
    ``(0, +inf)``: ReLU). Appended after every other argument, split-K tails
    included, so a kernel without bias keeps its list unchanged.
    """
    return [
        ("Bias", "bias"),
        ("Bias_bytes", "i32"),
        ("Act_lo", "f32"),
        ("Act_hi", "f32"),
    ]


def conv_fwd_problem_block(*, is_3d: bool = False) -> List[ArgSpec]:
    """The forward AOT problem block on its own, without the leading pointers.

    A fused kernel that embeds the forward conv body (``deep_fused_conv_pool``)
    keeps its own pointer convention and appends this block, so it picks up the
    same runtime problem args in the same order.
    """
    return _fwd_arg_names(is_3d=is_3d)[_LEADING_ARGS:]


# Stream-K reductions of the wgrad kernel, as ABI selectors.
STREAMK_REDUCTIONS = ("atomic", "workspace", "linear", "tree")

# The stream-K launch block: the host-computed iteration partition. The kernel
# is shape- and pool-agnostic, so every value the partition derives from the
# launch shape and the CTA pool arrives here rather than being baked in.
_STREAMK_SCALARS = (
    "sk_iters_per_tile",  # ceil(wg_K / tile_k): MAC iterations per output tile
    "sk_dp_tiles",  # tiles owned whole by data-parallel CTAs / the DP sweep
    "sk_ctas",  # stream-K CTAs (0 for an all-data-parallel partition)
    "sk_iters_per_cta",  # base iterations per stream-K CTA; never 0 (a divisor)
    "sk_extra_iters",  # the first sk_extra_iters stream-K CTAs own one more
    "sk_pool",  # the CTA pool; the persistent launch's DP-sweep stride
    "sk_tree_rounds",  # pairwise rounds the tree fixup runs
)


def _wgrad_arg_names(
    *,
    is_3d: bool = False,
    two_stage: bool = False,
    streamk: Optional[str] = None,
    ws_flags: bool = False,
) -> List[ArgSpec]:
    """Weight-gradient conv: ``dY`` (N[D]HWK), ``X`` (N[D]HWC), ``dW`` (K[Z]YXC).

    GEMM mapping: ``M = kpg``, ``N = [Z*]Y*X*cpg``, ``K = N*[Do*]Ho*Wo``.

    ``ks`` (slice width) and ``ks_count`` (number of slices) are always
    present. The split-K degree is a launch parameter, never a compile-time
    constant, so one binary serves every degree and the block-z decode is the
    same shape whether the kernel is split or not:

        group = z // ks_count ;  slice = z % ks_count
        k_lo  = slice * ks    ;  k_hi  = k_lo + ks

    ``ks`` is the slice width: ``wg_K`` split ``ks_count`` ways and rounded
    up to a whole number of ``tile_k`` tiles (``ConvArgs`` computes it). With
    ``ks_count > 1`` it must be a multiple of ``tile_k``: the K loop steps a
    tile at a time from ``k_lo``, so a ragged ``ks`` would run each slice's
    last tile into the next slice and count those elements twice. The tail
    past ``wg_K`` reads zero through the descriptor bounds.

    An unsplit launch passes ``ks_count = 1`` and ``ks`` = ``wg_K`` rounded
    up to ``tile_k``, which collapses that to ``group = z``, ``k_lo = 0``,
    ``k_hi`` = the padded ``wg_K``. Making the
    two cases one removes the pair of ABI flags that used to select between
    them -- and with them the chance of building a kernel against one variant
    and launching it with the other.

    ``streamk`` names the stream-K reduction of a stream-K kernel, ``None``
    otherwise. The ``workspace`` reduction reuses the two-stage scratch pair;
    ``linear`` and ``tree`` add their flag and partial buffers after
    ``ks_count``, and every reduction then appends the partition block
    (``_STREAMK_SCALARS``). A stream-K kernel ignores ``ks``/``ks_count`` --
    it partitions K itself -- but keeps them so the prefix is unchanged.
    """
    out: List[ArgSpec] = [
        ("dY", "a"),
        ("X", "b"),
        ("dW", "d"),
        ("dY_bytes", "i32"),
        ("X_bytes", "i32"),
        ("dW_bytes", "i32"),
    ]
    out += _dims(is_3d)
    out += [("p_wg_M", "i32"), ("p_wg_N", "i32"), ("p_wg_K", "i32")]
    out += [("p_dY_stride_n", "i32")]
    if is_3d:
        out += [("p_dY_stride_do", "i32")]
    out += [("p_dY_stride_ho", "i32"), ("p_dY_stride_wo", "i32")]
    out += [("p_X_stride_n", "i32")]
    if is_3d:
        out += [("p_X_stride_di", "i32")]
    out += [("p_X_stride_hi", "i32"), ("p_X_stride_wi", "i32")]
    out += [("p_dW_stride_k", "i32")]
    if is_3d:
        out += [("p_dW_stride_z", "i32")]
    out += [("p_dW_stride_y", "i32"), ("p_dW_stride_x", "i32")]
    # k_wg -> (n, [do,] ho, wo): divisors Wo, Ho[, Do].
    out += _magic("k_", (["Do"] if is_3d else []) + ["Ho", "Wo"])
    # n_wg -> ([z,] y, x, c): divisors cpg, X[, Y].
    out += _magic("n_", (["Y"] if is_3d else []) + ["X", "cpg"])
    out += _grid()
    # ---- variant-specific extras ----
    if two_stage or streamk == "workspace":
        out += [("ws_ptr", "f32*"), ("ws_bytes", "i32")]
    # The split-K slice width and degree, always. `ks` alone is not enough:
    # decoding block_id_z needs the number of slices, which is a different
    # quantity from how wide each one is.
    out += [("ks", "i32"), ("ks_count", "i32")]
    if streamk in ("linear", "tree"):
        out += [("sk_flags", "i32*"), ("sk_partials", "f32*")]
    if ws_flags:
        # WgradConvSpec.ws_fuse: the per-tile counters of the fused reduction.
        if not two_stage:
            raise ValueError("ws_flags extends the wgrad two-stage ABI only")
        out += [("sk_flags", "i32*")]
    if streamk is not None:
        out += [(name, "i32") for name in _STREAMK_SCALARS]
    return out


def _dgrad_arg_names(*, is_3d: bool = False) -> List[ArgSpec]:
    """Data-gradient conv: ``dY`` (N[D]HWK), ``W`` (K[Z]YXC), ``dX`` (N[D]HWC).

    GEMM mapping: ``M = N*[Di*]Hi*Wi``, ``N = cpg``, ``K = [Z*]Y*X*kpg``.

    The 3-D form is declared here even though ``DgradConvSpec.validate()``
    still rejects 3-D: the ABI is the contract, and writing it down once --
    laid out the same way the forward and wgrad blocks are -- is what lets the
    kernel be built against a fixed target rather than having the argument
    order invented alongside it. Until the kernel lands, asking for
    ``is_3d=True`` yields a signature nothing can be launched with, which is
    the honest answer; the spec validator is what refuses the build.
    """
    out: List[ArgSpec] = [
        ("dY", "a"),
        ("W", "b"),
        ("dX", "d"),
        ("dY_bytes", "i32"),
        ("W_bytes", "i32"),
        ("dX_bytes", "i32"),
    ]
    out += _dims(is_3d)
    out += [("p_dg_M", "i32"), ("p_dg_N", "i32"), ("p_dg_K", "i32")]
    out += [("p_dY_stride_n", "i32")]
    if is_3d:
        out += [("p_dY_stride_do", "i32")]
    out += [("p_dY_stride_ho", "i32"), ("p_dY_stride_wo", "i32")]
    out += [("p_W_stride_k", "i32")]
    if is_3d:
        out += [("p_W_stride_z", "i32")]
    out += [("p_W_stride_y", "i32"), ("p_W_stride_x", "i32")]
    out += [("p_dX_stride_n", "i32")]
    if is_3d:
        out += [("p_dX_stride_di", "i32")]
    out += [("p_dX_stride_hi", "i32"), ("p_dX_stride_wi", "i32")]
    # Only the ``m`` decode needs magic pairs, for the dX store descriptor:
    # ``m -> (n, [di,] hi, wi)`` divides by Wi, then Hi[, then Di]. The dY / W
    # load descriptors and the strided epilogues decode ``m`` and ``k`` by
    # fields of the tilde sub-GEMM record, which differ per record; their
    # magic pairs ride in sub_gemm_buf (see pack_sub_gemm_buffer), not here.
    out += _magic("m_", (["Di"] if is_3d else []) + ["Hi", "Wi"])
    out += _grid()
    # The tilde decomposition record buffer is always present.
    out += [("sub_gemm_buf", "i32*"), ("num_sub_gemms", "i32")]
    return out


def conv_arg_names(
    *,
    direction: str = "fwd",
    is_3d: bool = False,
    two_stage: bool = False,
    streamk: Optional[str] = None,
    split_k: bool = False,
    split_tail: bool = False,
    split_flags: bool = False,
    split_det: bool = False,
    bias: bool = False,
) -> List[ArgSpec]:
    """The implicit-GEMM conv kernarg ABI for one direction.

    ``direction`` is ``"fwd"``, ``"wgrad"`` or ``"dgrad"``. All three share
    the pointer triple, the byte triple and the extent block, and differ only
    in which GEMM dims, strides and magic families follow -- so taking the
    direction as data rather than as three separate entry points lets the
    callers that already dispatch on it (the manifest emitter, the grouped
    dispatcher, the AOT cache) stop branching.

    ``two_stage`` is wgrad's deterministic epilogue, and on fwd the split-K
    binary (fp32 workspace slabs + a Stage 2 reduce). dgrad has neither, so it
    is rejected there rather than ignored: silently accepting it would hand
    back a signature that does not match any kernel the flag can build.

    ``streamk`` (wgrad only) is the stream-K reduction, or ``None`` for a
    kernel without stream-K. Stream-K partitions K itself, so it excludes the
    two-stage split-K variant.

    ``split_k`` (fwd only) selects the atomic (MFMA) forward split-K binary's
    ABI: the problem block followed by ``ks`` (slice width, a multiple of
    tile_k) and ``ks_count`` (slices; gridDim.z = groups * ks_count), no
    workspace -- the slices add into D. wgrad always carries that pair, so the
    flag is only meaningful for fwd; the workspace (WMMA) split is
    ``two_stage``. ``split_tail`` (fwd split-K only) appends ``full_tiles``:
    the tiles, in launch order, that run the whole reduction unsplit
    (``ImplicitGemmConvSpec.split_tail``).

    ``bias`` (fwd only) appends the per-output-channel bias tail
    (:func:`conv_bias_arg_names`) after everything else
    (``ImplicitGemmConvSpec.bias``).
    """
    if bias and direction != "fwd":
        raise ValueError(f"bias extends the fwd ABI only (got direction={direction!r})")
    if split_tail and not (split_k and direction == "fwd"):
        raise ValueError("split_tail extends the fwd split-K ABI only")
    if split_k and direction != "fwd":
        raise ValueError(
            f"split_k selects the fwd split-K ABI (got direction={direction!r}; "
            f"wgrad always carries ks/ks_count)"
        )
    if split_k and two_stage:
        raise ValueError(
            "split_k (the atomic fwd split-K ABI) and two_stage (the workspace "
            "fwd split-K ABI) are exclusive"
        )
    if two_stage and direction not in ("wgrad", "fwd"):
        raise ValueError(
            f"two_stage is a wgrad / fwd split-K variant (got direction={direction!r})"
        )
    if streamk is not None:
        if direction != "wgrad":
            raise ValueError(
                f"streamk is a wgrad-only variant (got direction={direction!r})"
            )
        if streamk not in STREAMK_REDUCTIONS:
            raise ValueError(
                f"unknown stream-K reduction {streamk!r}; expected one of "
                f"{STREAMK_REDUCTIONS}"
            )
        if two_stage:
            raise ValueError("streamk and two_stage are exclusive: both partition K_wg")
    if direction == "fwd":
        out = _fwd_arg_names(is_3d=is_3d, split_k=two_stage)
        if split_k:
            out += [("ks", "i32"), ("ks_count", "i32")]
        if split_tail:
            out += [("full_tiles", "i32")]
        if split_flags:
            # ImplicitGemmConvSpec.split_flag_store: the per-tile flag pairs.
            if not split_k:
                raise ValueError("split_flags extends the fwd split-K ABI only")
            out += [("sk_flags", "i32*")]
        if split_det:
            # ImplicitGemmConvSpec.split_det: the per-tile counters and the
            # f32 partial-tile slots.
            if not split_k or split_flags:
                raise ValueError(
                    "split_det extends the fwd split-K ABI only (no split_flags)"
                )
            out += [("sk_flags", "i32*"), ("sk_partials", "f32*")]
        if bias:
            out += conv_bias_arg_names()
        return out
    if split_det:
        raise ValueError("split_det is a fwd-only variant")
    if direction == "wgrad":
        return _wgrad_arg_names(
            is_3d=is_3d,
            two_stage=two_stage,
            streamk=streamk,
            **({"ws_flags": True} if split_flags else {}),
        )
    if direction == "dgrad":
        return _dgrad_arg_names(is_3d=is_3d)
    raise ValueError(
        f"unknown direction {direction!r}; expected 'fwd', 'wgrad' or 'dgrad'"
    )


def conv_direct_arg_names(
    *, direction: str = "fwd", bias: bool = False
) -> List[ArgSpec]:
    """Direct grouped convolution: ``A`` (NHWC), ``B`` (KRSC), ``D`` (NHWK).

    Direct conv splits its parameters differently from implicit GEMM. The
    filter extents (``KH``, ``KW``), ``stride``, ``PAD`` and the per-group
    channel counts (``cpg``, ``kpg``) stay build-time: they shape the unrolled
    MFMA chain, the LDS row layout and the tap offsets, so they are kernel
    *capabilities*, the same kind of thing as a tile size. The AOT cache keys
    on them and refuses a problem that disagrees.

    Everything that merely sizes the work -- batch, spatial extents and the
    group count -- is a runtime kernarg, which is what lets one compiled
    kernel serve any image size.

    The weight tensor needs no stride args: its strides are products of
    ``KH``/``KW``/``cpg`` alone, all build-time.

    The non-grouped forward kernel (``conv_direct_nongrouped``, ``groups ==
    1``) takes the same block but bakes less: its channel counts only bound
    its channel loop and masks, so it reads them from ``p_total_c`` /
    ``p_total_k`` (and the weight row length from ``p_total_c``) instead.

    ``direction="wgrad"`` binds dY (NHWK) to ``A`` and X (NHWC) to ``B``; ``D``
    is the fp32 dW the kernel atomically accumulates into, which is
    filter-shaped and so needs no stride args either.

    ``bias`` (fwd only) appends the per-output-channel bias tail
    (:func:`conv_bias_arg_names`) after everything else, the implicit-GEMM
    forward's convention: a direct forward kernel built with ``bias``, and the
    split-C fold that launches with the same block.
    """
    # Without this check any other string fell through to the forward ABI and
    # handed back a signature for a kernel that does not exist.
    if direction not in ("fwd", "dgrad", "wgrad"):
        raise ValueError(
            f"direct conv has no {direction!r} kernel; "
            f"expected 'fwd', 'dgrad' or 'wgrad'"
        )
    if bias and direction != "fwd":
        raise ValueError(f"bias extends the fwd ABI only (got direction={direction!r})")
    out: List[ArgSpec] = [
        ("A", "a"),
        ("B", "b"),
        ("D", "d"),
        ("A_bytes", "i32"),
        ("B_bytes", "i32"),
        ("D_bytes", "i32"),
        ("p_N", "i32"),
        ("p_Hi", "i32"),
        ("p_Wi", "i32"),
        ("p_Ho", "i32"),
        ("p_Wo", "i32"),
        ("p_groups", "i32"),
        ("p_total_c", "i32"),  # groups * cpg
        ("p_total_k", "i32"),  # groups * kpg
    ]
    # Strides of the activation-shaped tensors. Forward runs NHWC -> NHWK, so
    # A is the activation and D the output; dgrad runs the other way, so the
    # two stride triples swap layouts; wgrad reads dY through A and X through
    # B and writes the filter-shaped dW. The names follow the tensor, not the
    # operand slot, so a launch-site typo is visible.
    if direction == "wgrad":
        out += [
            ("p_dY_stride_n", "i32"),  # Ho*Wo*total_k
            ("p_dY_stride_ho", "i32"),  # Wo*total_k
            ("p_dY_stride_wo", "i32"),  # total_k
            ("p_X_stride_n", "i32"),  # Hi*Wi*total_c
            ("p_X_stride_hi", "i32"),  # Wi*total_c
            ("p_X_stride_wi", "i32"),  # total_c
        ]
    elif direction == "dgrad":
        out += [
            ("p_dY_stride_n", "i32"),  # Ho*Wo*total_k
            ("p_dY_stride_ho", "i32"),  # Wo*total_k
            ("p_dY_stride_wo", "i32"),  # total_k
            ("p_dX_stride_n", "i32"),  # Hi*Wi*total_c
            ("p_dX_stride_hi", "i32"),  # Wi*total_c
            ("p_dX_stride_wi", "i32"),  # total_c
        ]
    else:
        out += [
            ("p_A_stride_n", "i32"),  # Hi*Wi*total_c
            ("p_A_stride_hi", "i32"),  # Wi*total_c
            ("p_A_stride_wi", "i32"),  # total_c
            ("p_D_stride_n", "i32"),  # Ho*Wo*total_k
            ("p_D_stride_ho", "i32"),  # Wo*total_k
            ("p_D_stride_wo", "i32"),  # total_k
        ]
    if bias:
        out += conv_bias_arg_names()
    return out


def conv_desc_names(arg_names: Sequence[ArgSpec]) -> List[str]:
    """Just the names, in order — handy for assertions and error messages."""
    return [name for name, _ in arg_names]


# ---------------------------------------------------------------------
# Launch signatures
# ---------------------------------------------------------------------


def _conv_signature(
    arg_names, dtype_a: str, dtype_b: str, dtype_d: str
) -> List[Dict[str, Any]]:
    """Turn an ordered :mod:`kernels.common.conv_abi` name list into a
    launch signature.

    The name list is the ABI; this only attaches manifest types to it, so the
    signature can never drift from what the kernel builders declare.
    """
    # ``tf32`` is a compute mode over fp32 tensors, so its pointers are f32.
    _ir = {"fp16": "f16", "bf16": "bf16", "fp32": "f32", "tf32": "f32"}

    def _ptr(dt: str) -> str:
        return f"ptr<{_ir.get(dt, dt)}, global>"

    kind_to_type = {
        "a": _ptr(dtype_a),
        "b": _ptr(dtype_b),
        "d": _ptr(dtype_d),
        # The bias vector carries the output dtype.
        "bias": _ptr(dtype_d),
        "f32*": "ptr<f32, global>",
        "i32*": "ptr<i32, global>",
        "i32": "i32",
        "f32": "f32",
    }
    out: List[Dict[str, Any]] = []
    for name, kind in arg_names:
        ty = kind_to_type[kind]
        size = 4 if ty in ("i32", "f32") else 8
        out.append({"name": name, "type": ty, "size_bytes": size})
    return out


def conv_args_signature(
    dtype: str = "fp16",
    *,
    direction: str = "fwd",
    dtype_b: Optional[str] = None,
    dtype_d: Optional[str] = None,
    is_3d: bool = False,
    two_stage: bool = False,
    streamk: Optional[str] = None,
    split_k: bool = False,
    split_tail: bool = False,
    split_flags: bool = False,
    split_det: bool = False,
    bias: bool = False,
) -> List[Dict[str, Any]]:
    """Implicit-GEMM conv launch signature for one direction.

    ``direction`` is ``"fwd"``, ``"wgrad"`` or ``"dgrad"``; ``dtype`` sets all
    three operand types unless ``dtype_b`` / ``dtype_d`` override them, which
    mixed-precision configs need. ``two_stage`` adds wgrad's f32 workspace
    pair and is rejected for the other two directions; ``streamk`` selects a
    stream-K wgrad kernel's ABI by its reduction.

    One entry point rather than three: the direction is already a value every
    caller has in hand, so making it an argument removes the per-direction
    branch each of them used to carry.
    """
    return _conv_signature(
        conv_arg_names(
            direction=direction,
            is_3d=is_3d,
            two_stage=two_stage,
            streamk=streamk,
            split_k=split_k,
            split_tail=split_tail,
            split_flags=split_flags,
            **({"split_det": True} if split_det else {}),
            **({"bias": True} if bias else {}),
        ),
        dtype,
        dtype_b or dtype,
        dtype_d or dtype,
    )


def conv_direct_args_signature(
    dtype: str = "fp16", *, direction: str = "fwd", bias: bool = False
) -> List[Dict[str, Any]]:
    """Direct grouped-conv AOT launch signature.

    ``dtype`` is the activation/filter element type (``fp16`` or ``bf16``).
    The wgrad kernel accumulates dW through fp32 atomics, so its ``D`` is
    always ``fp32``. ``bias`` (fwd only) adds the per-output-channel bias tail.
    """
    dtype_d = "fp32" if direction == "wgrad" else dtype
    return _conv_signature(
        conv_direct_arg_names(direction=direction, **({"bias": True} if bias else {})),
        dtype,
        dtype,
        dtype_d,
    )


def conv_direct_transform_signature(
    dtype: str = "fp16", runtime_channels: bool = False
) -> List[Dict[str, Any]]:
    """Launch signature of the MFMA dgrad's weight-transform kernels: source,
    destination and their byte sizes, then -- for the runtime-channel ones --
    the per-group channel counts."""
    from kernels.common.conv_direct_grouped import DIRECT_WEIGHT_TRANSFORM_RTC_ARGS

    names = [("A", "a"), ("D", "d"), ("A_bytes", "i32"), ("D_bytes", "i32")]
    if runtime_channels:
        names += [(n, "i32") for n in DIRECT_WEIGHT_TRANSFORM_RTC_ARGS]
    return _conv_signature(names, dtype, dtype, dtype)


def conv_manifest_args_signature(
    dtype: str = "fp16", *, conv_layout: str = "implicit_gemm", direction: str = "fwd"
) -> List[Dict[str, Any]]:
    """Launch signature for a conv manifest, picked by its ``conv_layout``.

    Every direct builder tags its layout with a variant suffix
    (``direct_grouped``, ``direct_grouped_4c``); all of them share one ABI.
    The 3-D block interleaves the depth extents with the 2-D ones, so the
    layout -- not just the direction -- picks the implicit-GEMM signature.
    """
    if conv_layout.startswith("direct"):
        return conv_direct_args_signature(dtype, direction=direction)
    return conv_args_signature(
        dtype, direction=direction, is_3d=conv_layout == "implicit_gemm_3d"
    )
