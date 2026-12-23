# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MLA decode split rule and merge launch rule: pure arithmetic, standard library only.

Kept free of rocKE imports so a host that must not import rocKE (a benchmark process with
its own compiler runtime) can load this file by path and use the exact rule
:func:`dispatch.mla.decode.mla_decode_plan` applies.

**Split rule.** Splitting one batch row's ``T`` KV tiles over ``S`` workgroups costs, per
row, about ``a * T / S`` (the longest split's tile loop) plus ``b * S`` (the merge reads one
partial slot per split, and each split pays a fixed prologue/epilogue): the sum is least at
``S = sqrt((a / b) * T / R)`` with ``R = B * HG`` rows (batch rows times head groups) sharing
the merge, so

    S0 = clamp(round(sqrt(K * T / R)), 1, min(fill, T / min_tiles)),
    fill = floor(num_cus * wg_per_cu / R)

where ``K = a / b`` is a per-arch constant (:data:`ARCH_SPLIT_K`), ``T = ceil(max_len / BN)``
and ``fill`` keeps the grid ``(HG, B, S)`` within one wave of resident workgroups (a partial
second wave costs a whole extra main-kernel pass at one resident workgroup per CU).

Past about :data:`SAT_FRACTION` of the resident workgroups the KV stream saturates HBM, so
more splits stop shortening the main kernel; the rule then falls back to ``cap =
floor(SAT_FRACTION * target / R)`` unless using all ``fill`` workgroups shrinks the longest
split (``ceil(T / S)`` tiles) below :data:`SAT_CHUNK_GAIN` of what ``cap`` gives (the grid is
then rebalanced rather than saturated). The constants were fitted to split-count sweeps of the
shapes in ``mla_decode_absorbed_shapes.json``, but the rule is a formula: nothing in it names a shape.

**Route rule and streamk workgroup count.** Route streamk (persistent workgroups dealt equal shares of
the launch's KV tiles) pays a fixed cost per segment a workgroup walks (the Q reload, the ring fill, the
epilogue and up to two partial slots) that route split pays once per workgroup, so for uniform rows it
only ties split where split fills the machine. :func:`choose_route` picks streamk where measured
sweeps (the shapes of ``mla_decode_absorbed_shapes.json`` with uniform rows and with rows drawn
uniformly in ``[ctx / 4, ctx]``, both archs) show it faster: launches of at least
``STREAM_MIN_TOKENS`` tokens with ragged rows, and the one uniform
case in which the narrow split grid leaves CUs idle (gfx942, H a multiple of 128). The workgroup count
is ``P = K sqrt(T)`` (:func:`stream_workgroups`): the longest walk shrinks as ``1 / P`` while the
partial traffic of the merge grows with it.
"""

from __future__ import annotations

from math import ceil, floor, sqrt

#: Resident workgroups per CU of the main kernel, per arch (one: 512 VGPR + AGPR and an LDS ring
#: that fills the CU's LDS).
ARCH_WG_PER_CU = {"gfx942": 1, "gfx950": 1}
#: ``K = a / b`` of the split rule: the cost of one KV tile of a split relative to the cost one
#: split adds per batch row (merge slot traffic and per-split fixed work), in tiles.
ARCH_SPLIT_K = {"gfx942": 32.0, "gfx950": 18.0}
#: Fraction of the resident workgroups past which more splits no longer pay (see the module docstring).
SAT_FRACTION = 0.8
#: Longest-split shrink factor above which the full ``fill`` grid is kept over the saturation cap.
SAT_CHUNK_GAIN = 0.8
#: Minimum KV tiles a split should hold (a split with fewer pays its prologue for nothing).
DEFAULT_MIN_TILES = 1
#: ``K`` of the route-streamk workgroup count ``P = K sqrt(T)`` (see :func:`stream_workgroups`).
ARCH_STREAM_K = {"gfx942": 4.0, "gfx950": 4.0}
#: Total KV tiles up to which H = 128k route streamk takes the narrow layout (see :func:`stream_narrow`).
STREAM_NARROW_MAX_TILES = 4096
#: KV tokens in the launch from which route streamk can beat route split (see :func:`choose_route`).
STREAM_MIN_TOKENS = {"gfx942": 1 << 18, "gfx950": 1 << 18}
#: Tokens from which the gfx942 narrow-split clause of :func:`choose_route` applies.
STREAM_NARROW_TOKENS = 1 << 18
#: ``mean_len / max_len`` up to which rows count as ragged for the route choice.
STREAM_RAGGED_RATIO = 0.75

_INT32_MAX = (1 << 31) - 1
#: Elements of one head's partial output (the latent value width).
_V_DIM = 512


def split_count(
    arch: str,
    num_batches: int,
    head_groups: int,
    max_len: int,
    block_n: int,
    num_cus: int,
    num_heads: int = 0,
    *,
    wg_per_cu: int | None = None,
    min_tiles: int = DEFAULT_MIN_TILES,
) -> int:
    """Split count ``S`` of route split (see the module docstring for the formula).

    ``S > 1`` is also capped so the partials (``B * S * num_heads * 512`` f32) stay addressable
    with 32-bit offsets when ``num_heads`` is given.
    """
    if wg_per_cu is None:
        wg_per_cu = ARCH_WG_PER_CU[arch]
    tiles = max(1, ceil(max_len / block_n))
    rows = num_batches * head_groups
    target = num_cus * wg_per_cu
    fill = target // rows
    ideal = floor(sqrt(ARCH_SPLIT_K[arch] * tiles / rows) + 0.5)
    splits = max(1, min(ideal, fill, tiles // min_tiles))
    cap = max(1, floor(SAT_FRACTION * target / rows))
    if splits > cap and ceil(tiles / splits) > SAT_CHUNK_GAIN * ceil(tiles / cap):
        splits = cap
    if splits > 1 and num_heads:
        splits = max(1, min(splits, _INT32_MAX // (num_batches * num_heads * _V_DIM)))
    return splits


def stream_total_tiles(
    num_batches: int, block_n: int, max_len: int, mean_len: float | None = None
) -> int:
    """KV tiles of the whole launch as the plan sees them: ``B * ceil(mean_len / block_n)``.

    The plan knows ``max_len`` and, when the caller can say, the mean row length; without it the rows are
    taken as uniform (``mean_len = max_len``). Never below 1.
    """
    mean = max_len if mean_len is None else min(mean_len, max_len)
    return max(1, num_batches * ceil(max(mean, 1) / block_n))


def stream_workgroups(
    arch: str,
    num_batches: int,
    head_groups: int,
    max_len: int,
    block_n: int,
    num_cus: int,
    *,
    mean_len: float | None = None,
    wg_per_cu: int | None = None,
) -> int:
    """Workgroups ``P`` per head group of route streamk.

    Every workgroup walks ``T / P`` tiles and writes up to two partial slots, so the partial traffic the merge
    reads grows with ``P`` while the longest walk shrinks as ``1 / P``: the optimum is ``P = K sqrt(T)``
    (:data:`ARCH_STREAM_K`), with ``T`` the total tiles of the launch (:func:`stream_total_tiles`), at most one
    resident wave (``num_cus * wg_per_cu / head_groups``) and at most ``T``. Fitted to workgroup-count sweeps of
    the benchmark shapes (the best count of each shape; the curve is flat around it).
    """
    if wg_per_cu is None:
        wg_per_cu = ARCH_WG_PER_CU[arch]
    tiles = stream_total_tiles(num_batches, block_n, max_len, mean_len)
    ideal = floor(ARCH_STREAM_K[arch] * sqrt(tiles) + 0.5)
    return max(1, min(ideal, num_cus * wg_per_cu // head_groups, tiles))


def stream_narrow(
    arch: str,
    num_batches: int,
    max_len: int,
    block_n: int,
    *,
    mean_len: float | None = None,
) -> bool:
    """Whether H = 128k route streamk takes the 16-heads-per-wave, 4-wave workgroup (two head groups per 128 heads).

    The narrow kernel has the shorter prologue and epilogue (a segment pays both), the wide one streams faster
    per workgroup; narrow wins while the launch is dominated by fixed time, i.e. while the total tile count is
    at most :data:`STREAM_NARROW_MAX_TILES` (the break-even measured on both archs).
    """
    del arch
    return (
        stream_total_tiles(num_batches, block_n, max_len, mean_len)
        <= STREAM_NARROW_MAX_TILES
    )


def choose_route(
    arch: str,
    num_heads: int,
    num_batches: int,
    max_len: int,
    num_cus: int,
    *,
    mean_len: float | None = None,
) -> str:
    """The faster route, ``"split"`` or ``"streamk"``, for this launch (the rule of the module docstring).

    ``mean_len`` is the mean row length when the caller knows it (``None``: uniform rows). Route streamk
    pays a persistent workgroup's fixed cost per segment (Q reload, ring fill, epilogue, partial slots up
    to ``2 P``) and wins only where that is small against the work it balances:

    * **Ragged rows** (``mean_len / max_len <= STREAM_RAGGED_RATIO``) with at least
      ``STREAM_MIN_TOKENS[arch]`` KV tokens in the launch: route split sizes every split from the longest
      row, so the shorter rows leave workgroups idle for the whole launch, while streamk deals equal tile
      shares.
    * **gfx942, H a multiple of 128, uniform rows**: when route split would take the narrow layout
      (:func:`narrow_waves`, two 16-head groups per 128 heads, 4 waves) at
      :data:`STREAM_NARROW_TOKENS` or more tokens, the wide layout of streamk (32 heads per wave, one head
      group, every CU busy) streams faster than the narrow split grid, which fills only about four fifths
      of the CUs.

    Everything else (small launches, uniform rows) stays on route split.
    """
    mean = max_len if mean_len is None else min(mean_len, max_len)
    tokens = num_batches * max(mean, 1)
    if tokens >= STREAM_MIN_TOKENS[arch] and mean <= STREAM_RAGGED_RATIO * max_len:
        return "streamk"
    if (
        arch == "gfx942"
        and num_heads % 128 == 0
        and tokens >= STREAM_NARROW_TOKENS
        and narrow_waves(arch, num_batches, 0, 0, num_cus)
    ):
        return "streamk"
    return "split"


def merge_slot_waves(num_splits: int, merge_workgroups: int, num_cus: int) -> int:
    """Waves per merge workgroup (they take disjoint slots of a row).

    Few slots do not feed several waves (their duplicated ``lse`` pass and the LDS reduction only
    cost), so one wave per 8 slots, a power of two, at most 4; a grid of fewer workgroups than CUs
    (``B = 1``) takes up to 8 so the slot loop still fills the machine.
    """
    cap = 4 if merge_workgroups >= num_cus else 8
    waves = 1
    while waves < cap and 8 * waves * 2 <= num_splits:
        waves *= 2
    return waves


def narrow_waves(
    arch: str,
    num_batches: int,
    num_splits: int,
    narrow_head_groups: int,
    num_cus: int,
    wg_per_cu: int | None = None,
) -> bool:
    """Whether H = 128k decode takes the 16-heads-per-wave, 4-wave workgroup (two head groups per
    128 heads) over the wide layout (gfx950: 8 waves; gfx942: 32 heads per wave).

    * gfx950: the narrow kernel has the shorter prologue and epilogue, the 8-wave kernel streams
      faster per workgroup; narrow wins while its grid ``(HG4, B, S)`` is still one wave of
      resident workgroups, i.e. while the launch is dominated by fixed time.
    * gfx942: the second head group supplies the parallelism that few batch rows lack, and the
      narrow layout keeps fewer accumulators live; with many rows (``B`` past ``cus / 16``) the
      wide layout's single pass over each KV tile wins (KV traffic is not doubled).
    """
    if wg_per_cu is None:
        wg_per_cu = ARCH_WG_PER_CU.get(arch, 1)
    if arch == "gfx950":
        return narrow_head_groups * num_batches * num_splits <= num_cus * wg_per_cu
    if arch == "gfx942":
        return 16 * num_batches <= num_cus * wg_per_cu
    return False


def narrow_keeps_splits(arch: str) -> bool:
    """True when the split count of the wide layout is kept for the narrow one (gfx950); False when it is
    re-derived with the narrow layout's head groups (gfx942)."""
    return arch == "gfx950"


#: KV pool size (bytes of the rows one launch reads) from which the non-temporal KV load policy pays on gfx942:
#: a pool that fits the MALL is re-read from cache by graph replays, which streaming loads would bypass.
KV_NT_POOL_BYTES = 256 << 20
_ROW_BYTES = 1152


def kv_nt(arch: str, num_batches: int, max_len: int, head_groups: int = 1) -> bool:
    """Whether the gfx942 main kernel loads the KV tiles with the non-temporal policy.

    Large pools only, and only when one workgroup row covers all heads (``head_groups == 1``): with
    several head groups the groups of a (batch row, split) read the same KV tiles and the second
    read is served by the cache, which streaming loads bypass, so the policy stays off there.
    """
    return (
        arch == "gfx942"
        and head_groups == 1
        and num_batches * max_len * _ROW_BYTES >= KV_NT_POOL_BYTES
    )


#: Archs whose main kernel can store bf16 partials (``kernels.mla._mla_decode_common.ARCH_PARTIAL_DTYPES``).
BF16_PARTIAL_ARCHS = ("gfx942", "gfx950")


def partial_dtype(arch: str, num_splits: int) -> str:
    """Storage dtype of ``part_o`` of a split launch with ``num_splits`` splits.

    Every split launch of an arch that can store bf16 partials stores them as bf16: the merge
    streams the partials back from memory, so halving the bytes shortens both the main kernel's
    stores and the merge at every shape (the cost is one extra bf16 rounding of each split's
    normalised ``O``, below the rounding of the bf16 output itself).
    """
    return "bf16" if arch in BF16_PARTIAL_ARCHS and num_splits > 1 else "f32"
