# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx1201 ``direct_a`` GEMM candidates, shared by the FP16 and BF16 families.

The palette is measured on gfx1201 FP16. The classes come from timing every
tile the pipeline admits on random and framework-sized shapes; each one held
on shapes drawn after it was fixed. Direct A fragment reads need a K loop
long enough to amortise the prologue. A row stride that is a multiple of
16 KiB makes the 16 rows of one fragment load alias in the caches. Requests
with such a stride take the split-K tiles, which lose far less to it, over
the outputs they were measured ahead on, and above those the unsplit tiles
with a K stagger spread over the 16 KiB; packed requests the K-64 LDS tiles
divide go to those where they are ahead. Partial M/N tiles and the K tail are built into
the pipeline, so M and N are free and K is any multiple of 16. A request with
row strides other than K gets the same tile with ``row_strides`` set. BF16
uses the same classes: the kernel differs only in the matrix atom.
"""

from __future__ import annotations

from typing import Callable, Tuple

from ...helpers.manifest import gemm_args_signature
from ...helpers.spec import ceil_div_grid
from ...instances.common.gemm_direct_a import direct_a_launch_supported
from ...instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_universal_gemm,
    is_valid_spec,
)
from ..core import Capability, KernelCandidate, OperatorRequest, selector_matches
from .binding import gemm_rcr_binding
from .common import GemmRequest

DIRECT_A_ARCHES = ("gfx1201",)
_MICRO_MAX_OUTPUT = 1 << 16
_TINY_MAX_OUTPUT = 1 << 17
_SMALL_MAX_OUTPUT = 1 << 19
_WIDE_MIN_OUTPUT = 1 << 20
# From this K on, larger outputs take the 96-wide tile whatever N is: the
# 128x64 tile falls behind on some row strides there and the wide one does not.
_LONG_K = 10240
_LONG_K_WIDE_MIN_OUTPUT = 3 << 19
# A large tall output takes it from a shorter K: the 128x64 tall tile falls
# well behind there on every N measured, by more the larger the output.
_TALL_WIDE_MIN_K = 9200
_TALL_WIDE_MIN_OUTPUT = 1 << 22
# The shortest K each output band is measured ahead of the LDS tiles on.
_TINY_MIN_K = 64
_SMALL_MIN_K = 48
_MIN_K = 128
# A row stride that is a multiple of this many 16-bit elements is 16 KiB.
_ALIASING_STRIDE = 8192
# The 128x64 tile against the 64x64 tile is not monotonic in output size: it
# follows how many 128x64 workgroups the output makes against the 64 compute
# units. Measured bands of that count (inclusive) where the 64x64 tile is ahead.
_SMALL_TILE_WORKGROUPS = ((1, 48), (65, 80))
# A long K loop over a small output: a narrow B tile with a long K step keeps
# the workgroup count up and the K loop short. Measured from 64 rows and
# columns and 2^14 outputs up, on strides that do not alias.
_DEEP_MIN_K = 2048
_DEEP_MIN_SIDE = 64
_DEEP_MIN_OUTPUT = 1 << 14
_DEEP_MAX_OUTPUT = 1 << 18
# M whose second row of 64-row tiles is at most a third full: above the
# smallest outputs the two-wave 32-row tile is ahead there.
_DEEP_LOW_M = (65, 85)
# Above the Deep outputs a partial tile is worth a tile of its own where it is a
# large share of the work: M that leaves the second row of 128-row tiles mostly
# empty, and a tall output whose N pads at least this much (in percent) more on
# 64-wide tiles than on 48-wide ones.
_PARTIAL_TILE_MIN_OUTPUT = _DEEP_MAX_OUTPUT
_LOW_M = (129, 192)
_NARROW_N_PADDING = 115
# A short K loop over a very large output takes the widest B tile at half the
# K step.
_WIDE128_MAX_K = 1024
_WIDE128_MIN_OUTPUT = 1 << 22
# A long K loop over an output too small to fill the machine splits K between
# groups of waves in one block: several times the waves, in one launch. From
# this K on it is ahead of every unsplit tile. Measured from 16 rows and
# columns and 2^10 outputs up, on strides that do not alias.
_SPLIT_MIN_K = 4096
_SPLIT_MIN_SIDE = 16
_SPLIT_MIN_OUTPUT = 1 << 10
# The smallest outputs gain from a much shorter K.
_SPLIT_SHORT_MIN_K = 768
_SPLIT_SHORT_MAX_OUTPUT = 1 << 13
# Between the two, from this K: the 16-row tile's outputs split four ways,
# and where both sides reach the Deep 16 sizes the split kernels are ahead of
# the 64x16 tile on every shape measured, four groups of the 32-row one-wave
# tile up to 2^15 outputs and two groups of the two-wave tile above.
_SPLIT_MID_MIN_K = 2048
_SPLIT_MID_WIDE_MAX_OUTPUT = 1 << 15
# Many rows of A under a few columns do not gain from the one-wave split
# tiles: by 1024 rows they were level with the unsplit tile on average and
# some shapes ran half as fast again. The same shape turned on its side
# (N long) does gain.
_SPLIT_MAX_M = 896
# More rows than that, under 33 to 64 columns. Beyond 1500 rows the
# four-wave 64x32 tile is ahead. Up to 1500 rows, two groups of the two-wave
# tile are from 48 columns, and below 48 four groups of a 48-wide one-wave
# tile, which covers the columns with one tile. Below 33 columns no tile
# measured is consistently ahead of the one-wave 16-wide one.
_MANY_ROWS_N = (33, 64)
_MANY_ROWS_SPLIT_MIN_N = 48
_MANY_ROWS_SPLIT_MAX_M = 1500
# (largest output, class), read in order. The one-wave tiles read B straight
# into registers; four groups of them are ahead up to 2^15 outputs, on the
# 16-row tile and then on the 32-row one, and two groups of the 32-row tile
# up to 2^16. Above that the two-wave tile shares its B tile through LDS.
_SPLIT_BANDS = (
    (3 << 12, "split4"),
    (1 << 15, "split4_wide"),
    (1 << 16, "split2_wide"),
    (1 << 17, "split2"),
)
# Rows of a 16 KiB multiple (a stride of 8192 j elements; packed, that is
# K = 8192 j). The split kernels are ahead there by more than on other
# strides, up to an output that depends on the multiple. (largest output,
# class), read in order; "" leaves the request to the unsplit tiles. Rows of
# exactly 16 KiB: four groups of the 32-row tile up to 2^18 outputs. Above
# that the unsplit tiles with the long stagger below are ahead of every
# split kernel.
_ALIASING_16K_SPLIT_BANDS = (
    (3 << 12, "split4"),
    (1 << 18, "split4_wide"),
)
# The other odd multiples (48 KiB, 80 KiB, 112 KiB): the two-wave tile from
# 2^16 to 2^18 outputs, behind above.
_ALIASING_SPLIT_BANDS = (
    (3 << 12, "split4"),
    (1 << 16, "split4_wide"),
    (1 << 18, "split2"),
)
# Multiples of 32 KiB: the one-wave tiles fall far behind on some shapes from
# 3·2^13 outputs and every split kernel is behind above 2^16. From 2^17 to
# 3·2^16 the four-wave 64x32 tile is ahead of the 64x64 one where both sides
# reach 160; with a shorter side it loses on some shapes. It is not measured
# against the K-64 LDS tiles, which keep the outputs they divide.
_ALIASING_32K_ROWS = 16384
_ALIASING_32K_DEEP_MIN_SIDE = 160
_ALIASING_32K_SPLIT_BANDS = (
    (3 << 12, "split4"),
    (3 << 13, "split4_wide"),
    (1 << 16, "split2"),
    (1 << 17, ""),
    (3 << 16, "deep32"),
)
# On such rows the 16-row split tile is also ahead where one side is under
# 16, down to the 7 measured. A request with a stride other than K was
# measured from K 2048, and its split classes stop at 2^17 outputs: above,
# the unsplit tiles are level or ahead.
_ALIASING_SPLIT_MIN_SIDE = 7
_ALIASING_THIN_MAX_OUTPUT = 1 << 17
_ALIASING_STRIDED_MIN_K = 2048
_ALIASING_STRIDED_MAX_OUTPUT = 1 << 17
# Above the split outputs, 16 KiB rows take the unsplit two-wave, 64x64 and
# 128x96 tiles with a K stagger that spreads the workgroups over the whole
# 16 KiB the rows alias at, instead of over eight adjacent K tiles: four
# phases 2048 elements apart where the output has at most 16 column tiles,
# and 32 phases 256 apart where it has more. Either one is behind on the
# other kind of output, and the eight adjacent phases are behind on both.
# The 64x32 tile gains nothing from it. The phase has to follow the launch
# index: taken from the tile's row and column instead, in any combination
# measured, it is behind.
_ALIASING_STAGGER_CLASSES = ("tiny", "small", "wide96")
_ALIASING_STAGGER_MIN_OUTPUT = (1 << 16) + 1
_ALIASING_STAGGER_FEW_COLUMNS = 16
_ALIASING_STAGGER_PHASES = (4, 32)
# With that stagger the direct tiles are ahead of the K-64 LDS tiles on the
# outputs those divide, between these sizes.
_ALIASING_LDS_TILE_MAX_SMALL_OUTPUT = 1 << 18
_ALIASING_LDS_TILE_MIN_LARGE_OUTPUT = (1 << 21) + 1

# class -> (tile M, N, K, waves), GROUP_M
_CLASS_TILES = {
    "split4": ((16, 16, 128, 1), 4),
    "split4_wide": ((32, 32, 64, 1), 4),
    "split4_48": ((48, 48, 32, 1), 4),
    "split2_wide": ((32, 32, 64, 1), 4),
    "split2": ((32, 32, 128, 2), 4),
    "deep16": ((64, 16, 256, 4), 8),
    "deep32": ((64, 32, 128, 4), 16),
    "micro": ((16, 16, 128, 1), 4),
    "tiny": ((32, 32, 128, 2), 4),
    "small": ((64, 64, 64, 4), 4),
    "small_tall": ((64, 64, 64, 4), 8),
    "narrow48": ((128, 48, 64, 4), 8),
    "low192": ((192, 48, 64, 4), 8),
    "tall": ((128, 64, 64, 4), 8),
    "wide96": ((128, 96, 64, 4), 4),
    "wide128": ((128, 128, 32, 4), 4),
    "default": ((128, 64, 64, 4), 4),
}
# class -> split_k: that many groups of the tile's waves in one block.
_CLASS_SPLIT_K = {
    "split4": 4,
    "split4_wide": 4,
    "split4_48": 4,
    "split2_wide": 2,
    "split2": 2,
}
# Workgroups that share rows start one K tile apart, eight phases of them. A
# longer step spreads them further than the caches keep the shared rows.
_K_STAGGER = 8
# class -> its own K stagger. On the one-wave 16-wide tile, eight phases with
# the grouped-M raster run far behind on some outputs of many rows whose
# columns leave a partial second tile. Four phases do not, and are level or
# ahead elsewhere; dropping the raster instead costs outputs of many columns.
_CLASS_K_STAGGER = {"micro": 4}
# Last resort: any M and N with K a multiple of 16.
_FALLBACK_TILE = ((64, 64, 64, 4), 4)


def _aliasing_class(req: GemmRequest, output: int) -> str:
    """The class of a request with a row stride that is a multiple of 8192
    where one is measured ahead on such rows, or ``""``."""
    side = min(req.M, req.N)
    if output < _SPLIT_MIN_OUTPUT or side < _ALIASING_SPLIT_MIN_SIDE:
        return ""
    if not req.packed() and (
        req.K < _ALIASING_STRIDED_MIN_K or output > _ALIASING_STRIDED_MAX_OUTPUT
    ):
        return ""
    if side < _SPLIT_MIN_SIDE:
        return "split4" if output <= _ALIASING_THIN_MAX_OUTPUT else ""
    many_rows = req.M > _SPLIT_MAX_M
    strides = [s for s in req.row_strides() if s % _ALIASING_STRIDE == 0]
    rows_16k = all(stride == _ALIASING_STRIDE for stride in strides)
    if rows_16k:
        bands = _ALIASING_16K_SPLIT_BANDS
    elif all(stride % _ALIASING_32K_ROWS for stride in strides):
        bands = _ALIASING_SPLIT_BANDS
    else:
        bands = _ALIASING_32K_SPLIT_BANDS
    shape_class = next((name for largest, name in bands if output <= largest), "")
    if many_rows and shape_class in ("split4", "split4_wide") and not rows_16k:
        # The one-wave tiles are not reliably ahead under many rows of A.
        return "split2"
    if shape_class == "deep32" and (
        min(req.M, req.N) < _ALIASING_32K_DEEP_MIN_SIDE
        or (req.M % 64 == 0 and req.N % 64 == 0)
    ):
        return ""
    return shape_class


def direct_a_class(req: GemmRequest) -> str:
    """The measured direct-A class of ``req``, or ``""`` when it has none."""
    output = req.M * req.N
    if req.K % 16:
        return ""
    aliasing = any(stride % _ALIASING_STRIDE == 0 for stride in req.row_strides())
    if aliasing:
        shape_class = _aliasing_class(req, output)
        if shape_class:
            return shape_class
    if (
        not aliasing
        and output >= _SPLIT_MIN_OUTPUT
        and min(req.M, req.N) >= _SPLIT_MIN_SIDE
        and req.M <= _SPLIT_MAX_M
    ):
        if req.K >= _SPLIT_MIN_K:
            for largest, shape_class in _SPLIT_BANDS:
                if output <= largest:
                    return shape_class
        elif req.K >= _SPLIT_SHORT_MIN_K and output <= _SPLIT_SHORT_MAX_OUTPUT:
            return "split4"
        elif req.K >= _SPLIT_MID_MIN_K:
            if output <= _SPLIT_BANDS[0][0]:
                return "split4"
            if (
                min(req.M, req.N) >= _DEEP_MIN_SIDE
                and _DEEP_MIN_OUTPUT <= output <= _MICRO_MAX_OUTPUT
            ):
                if output <= _SPLIT_MID_WIDE_MAX_OUTPUT:
                    return "split4_wide"
                return "split2"
    if (
        not aliasing
        and req.K >= _SPLIT_MIN_K
        and req.M > _SPLIT_MAX_M
        and output <= _TINY_MAX_OUTPUT
        and _MANY_ROWS_N[0] <= req.N <= _MANY_ROWS_N[1]
    ):
        if req.M > _MANY_ROWS_SPLIT_MAX_M:
            return "deep32"
        return "split2" if req.N >= _MANY_ROWS_SPLIT_MIN_N else "split4_48"
    if (
        not aliasing
        and req.K >= _DEEP_MIN_K
        and _DEEP_MIN_OUTPUT <= output <= _DEEP_MAX_OUTPUT
        and min(req.M, req.N) >= _DEEP_MIN_SIDE
    ):
        if output <= _MICRO_MAX_OUTPUT:
            return "deep16"
        return "tiny" if _DEEP_LOW_M[0] <= req.M <= _DEEP_LOW_M[1] else "deep32"
    if output <= _TINY_MAX_OUTPUT:
        if req.K < _TINY_MIN_K:
            return ""
        return "micro" if output <= _MICRO_MAX_OUTPUT else "tiny"
    if req.K < _MIN_K:
        # Short K loops are measured on the 64x64 tile alone.
        if not aliasing and output <= _SMALL_MAX_OUTPUT and req.K >= _SMALL_MIN_K:
            return "small"
        return ""
    if aliasing:
        # The K-64 LDS tiles keep the outputs they divide, outside the sizes
        # the long stagger puts the direct tiles ahead on.
        if (
            req.packed()
            and req.M % 64 == 0
            and req.N % 64 == 0
            and not (
                _ALIASING_LDS_TILE_MAX_SMALL_OUTPUT
                < output
                < _ALIASING_LDS_TILE_MIN_LARGE_OUTPUT
            )
        ):
            return ""
        return "wide96" if output > _SMALL_MAX_OUTPUT else "small"
    tall = req.M >= 8 * req.N
    partial_tiles = output > _PARTIAL_TILE_MIN_OUTPUT
    if partial_tiles and tall and req.N > 64:
        padded_64, padded_48 = -(-req.N // 64) * 64, -(-req.N // 48) * 48
        if padded_64 * 100 >= padded_48 * _NARROW_N_PADDING:
            return "narrow48"
    workgroups = -(-req.M // 128) * -(-req.N // 64)
    if any(low <= workgroups <= high for low, high in _SMALL_TILE_WORKGROUPS):
        return "small_tall" if tall else "small"
    if tall:
        if req.K >= _TALL_WIDE_MIN_K and output >= _TALL_WIDE_MIN_OUTPUT:
            return "wide96"
        return "tall"
    if partial_tiles and _LOW_M[0] <= req.M <= _LOW_M[1]:
        return "low192"
    if req.K >= _LONG_K and output >= _LONG_K_WIDE_MIN_OUTPUT:
        return "wide96"
    # Below that a 96-wide tile only pays when N has no partial tile to waste.
    if req.N % 96 == 0 and output >= _WIDE_MIN_OUTPUT:
        return "wide96"
    if req.K <= _WIDE128_MAX_K and output >= _WIDE128_MIN_OUTPUT:
        return "wide128"
    return "default"


def _k_stagger(
    req: GemmRequest,
    shape_class: str | None,
    tile: Tuple[int, int, int, int],
    phases: int,
) -> Tuple[int, int]:
    """The K stagger of ``req`` on its class: (phases, step in K tiles)."""
    # Both strides have to alias: with only one on such a stride the long
    # stagger gains nothing and loses on some shapes.
    if (
        shape_class in _ALIASING_STAGGER_CLASSES
        and req.M * req.N >= _ALIASING_STAGGER_MIN_OUTPUT
        and all(stride % _ALIASING_STRIDE == 0 for stride in req.row_strides())
        and (req.packed() or req.K >= _ALIASING_STRIDED_MIN_K)
    ):
        few, many = _ALIASING_STAGGER_PHASES
        columns = -(-req.N // tile[1])
        phases = few if columns <= _ALIASING_STAGGER_FEW_COLUMNS else many
        return phases, max(1, _ALIASING_STRIDE // phases // tile[2])
    return phases, 1


def _spec(
    name: str,
    dtype: str,
    tile: Tuple[int, int, int, int],
    group_m: int,
    row_strides: bool,
    split_k: int = 1,
    k_stagger: int = _K_STAGGER,
    k_stagger_step: int = 1,
) -> UniversalGemmSpec:
    tile_m, tile_n, tile_k, waves = tile
    return UniversalGemmSpec(
        name=name,
        tile=TileSpec(tile_m, tile_n, tile_k, waves, 1, 1, 16, 16, 16),
        trait=TraitSpec(
            pipeline="direct_a",
            scheduler="intrawave",
            epilogue="default",
            lds_swizzle=True,
            group_m=group_m,
            k_stagger=k_stagger,
            k_stagger_step=k_stagger_step,
            row_strides=row_strides,
            split_k=split_k,
        ),
        data=DataSpec(dtype_a=dtype, dtype_b=dtype, dtype_c=dtype, layout="RCR"),
        wave_size=32,
        block_size=32 * waves * split_k,
    )


def _grid(spec: UniversalGemmSpec, req: OperatorRequest) -> Tuple[int, int, int]:
    # The split-K groups share a block, so K adds no grid dimension.
    assert isinstance(req, GemmRequest)
    t = spec.tile
    return ceil_div_grid((req.N, t.tile_n), (req.M, t.tile_m))


def _candidate(
    *,
    name: str,
    spec_id: str,
    shape_class: str | None,
    tile: Tuple[int, int, int, int],
    group_m: int,
    split_k: int,
    k_stagger: int,
    priority: int,
    family: str,
    algorithm: str,
    abi_version: str,
    dtype: str,
    request_errors: Callable[[OperatorRequest], list],
) -> KernelCandidate:
    def spec_for(req: GemmRequest) -> UniversalGemmSpec:
        phases, step = _k_stagger(req, shape_class, tile, k_stagger)
        return _spec(
            name, dtype, tile, group_m, not req.packed(), split_k, phases, step
        )

    def support(req: OperatorRequest) -> Tuple[bool, str]:
        errors = request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, GemmRequest)
        ok, why = selector_matches(req, candidate)
        if not ok:
            return False, why
        if shape_class is not None and direct_a_class(req) != shape_class:
            return False, f"request is outside the direct-A {shape_class} class"
        spec = spec_for(req)
        ok, why = is_valid_spec(spec, req.arch)
        if not ok:
            return False, why
        return direct_a_launch_supported(spec, req.M, req.N, req.K, *req.row_strides())

    def select(req: OperatorRequest) -> UniversalGemmSpec:
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, GemmRequest)
        return spec_for(req)

    candidate = KernelCandidate(
        name=name,
        family=family,
        algorithm=algorithm,
        spec_id=spec_id,
        abi_version=abi_version,
        priority=priority,
        capability=Capability(
            arches=DIRECT_A_ARCHES, dtypes=(dtype,), layouts=("RCR",)
        ),
        _supports=support,
        select_spec=select,
        # Without a spec: the signature of a packed request.
        signature=lambda spec: gemm_args_signature(
            dtype=dtype, row_strides=bool(spec and spec.trait.row_strides)
        ),
        grid=_grid,
        block=lambda spec: (int(spec.block_size), 1, 1),
        sweep_space=lambda req: (select(req),) if candidate.admits(req)[0] else (),
        build=build_universal_gemm,
        bind=lambda result, verify: gemm_rcr_binding(result, verify, dtype=dtype),
    )
    return candidate


def gfx1201_direct_a_candidates(
    *,
    dtype: str,
    family: str,
    algorithm: str,
    abi_version: str,
    request_errors: Callable[[OperatorRequest], list],
    class_priority: int,
    fallback_priority: int,
) -> Tuple[Tuple[KernelCandidate, ...], KernelCandidate]:
    """The measured classes at ``class_priority`` and the last-resort
    candidate at ``fallback_priority``."""
    common = dict(
        family=family,
        algorithm=algorithm,
        abi_version=abi_version,
        dtype=dtype,
        request_errors=request_errors,
    )
    classes = tuple(
        _candidate(
            name=f"universal_gemm_{dtype}_gfx1201_direct_a"
            + ("" if shape_class == "default" else f"_{shape_class}"),
            spec_id=f"gfx1201_direct_a_{shape_class}",
            shape_class=shape_class,
            tile=tile,
            group_m=group_m,
            split_k=_CLASS_SPLIT_K.get(shape_class, 1),
            k_stagger=_CLASS_K_STAGGER.get(shape_class, _K_STAGGER),
            priority=class_priority,
            **common,
        )
        for shape_class, (tile, group_m) in _CLASS_TILES.items()
    )
    tile, group_m = _FALLBACK_TILE
    fallback = _candidate(
        name=f"universal_gemm_{dtype}_gfx1201_direct_a_any",
        spec_id="gfx1201_direct_a_any",
        shape_class=None,
        tile=tile,
        group_m=group_m,
        split_k=1,
        k_stagger=_K_STAGGER,
        priority=fallback_priority,
        **common,
    )
    return classes, fallback
