# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MLA decode: host plan and dispatch candidates (gfx942, gfx950).

A decode request is an :class:`~dispatch.mla.common.MLARequest` with
``op="mla_decode_fwd"``: one query token per sequence (``total_q == num_seqs``),
the absorbed query (``absorbed_query=True``, 512 latent + 64 rope = 576 wide,
``d_nope=512``, ``d_rope=64``, ``d_v=512``), page size 1, ``max_seqlen_k`` the
longest KV length. The prefill API is untouched: the prefill candidates only
admit ``d_nope=128`` / ``d_v=128`` requests, which a decode request never is.

:func:`mla_decode_plan` is the policy half (pure arithmetic, no kernel build): it
picks the kernel spec, the split count ``S`` (route split) or workgroup count
``P`` (route streamk), the grids and the workspace sizes. The candidates wrap it
so ``dispatch_mla`` returns the main kernel's real grid. The main kernel itself
lives in the arch module ``kernels.mla.mla_decode_<arch>``.
"""

from __future__ import annotations

import dataclasses
import importlib
from dataclasses import dataclass
from math import ceil
from typing import Mapping, Tuple

from rocke.dispatch.core import (
    Capability,
    CandidateRegistry,
    KernelCandidate,
    OperatorRequest,
    ShapeRange,
)

from kernels.mla._mla_decode_common import (
    ARCHS,
    QK_DIM,
    V_DIM,
    MlaDecodeSpec,
    decode_block,
    decode_grid,
    mla_decode_signature,
    num_partial_slots,
    stream_index_extent_ok,
    workspace_bytes,
)
from kernels.mla.mla_decode_merge import (
    DEFAULT_SLOT_WAVES,
    DIM_SPLITS,
    mla_decode_merge_block,
    mla_decode_merge_grid,
    merge_index_extent_ok,
    supports_mla_decode_merge,
)

from .common import (
    FAMILY,
    MLA_ABI_VERSION,
    MLARequest,
    _request_errors,
    _selector_matches,
    resolve_num_cus,
)
from .decode_rule import (
    ARCH_WG_PER_CU,
    DEFAULT_MIN_TILES,
    choose_route,
    merge_slot_waves as pick_merge_slot_waves,
    kv_nt,
    partial_dtype as pick_partial_dtype,
    narrow_keeps_splits,
    narrow_waves,
    split_count,
    stream_narrow,
    stream_workgroups,
)

DECODE_OP = "mla_decode_fwd"

#: Head counts the decode kernels are verified for on silicon (numeric tests, goldens); every other count is refused.
DECODE_HEADS = (64, 128)

#: CU counts when neither the request nor a live device of the arch gives one (the full gfx942 and gfx950 parts).
ARCH_DEFAULT_CUS = {"gfx942": 304, "gfx950": 256}
_INT32_MAX = (1 << 31) - 1


def device_num_cus(arch: str, num_cus: int = 0) -> int:
    """CU count a launch plans for: ``num_cus`` when positive, else the live device's when it is
    ``arch`` (as the prefill candidate resolves it), else the full part's :data:`ARCH_DEFAULT_CUS`.
    """
    return resolve_num_cus(arch, num_cus) or ARCH_DEFAULT_CUS[arch]


@dataclass(frozen=True)
class MlaDecodePlan:
    """What the host launches for one decode shape.

    ``num_splits`` is ``S`` for route split and ``P`` for route streamk (the
    kernel's ``num_splits`` argument). ``workspace`` holds the byte sizes of
    ``part_o`` / ``part_lse``; both are 0 when no partials exist (``S == 1``).
    ``merge`` says whether the merge kernel runs after the main kernel.
    """

    spec: MlaDecodeSpec
    num_batches: int
    max_len: int
    num_cus: int
    num_splits: int
    main_grid: tuple[int, int, int]
    main_block: tuple[int, int, int]
    merge: bool
    merge_slot_waves: int
    merge_grid: tuple[int, int, int] | None
    merge_block: tuple[int, int, int] | None
    num_slots: int
    workspace: Mapping[str, int]

    @property
    def route(self) -> str:
        return self.spec.route


#: Lazy-rescale threshold (log2 domain) the shipped spec runs with, keyed ``(arch, num_heads)``;
#: ``(arch, None)`` is the arch default. The running max is only re-based when it grows by more
#: than this, which removes most per-step VALU work (the unnormalised P stays below 2^32 in fp32
#: for tau 32; the kernels' numeric tests cover peaked softmax). Per-head-count entries override.
ARCH_LAZY_TAU: dict = {
    ("gfx942", None): 32.0,
    ("gfx950", None): 0.0,
    # H=128 on gfx950: a high threshold pays at long contexts and is neutral at small launches.
    ("gfx950", 128): 32.0,
    # H=64 on gfx950: a mid threshold skips most rescales and pays at nearly every shape; a
    # lower one is no better.
    ("gfx950", 64): 16.0,
}


def lazy_tau_for(arch: str, num_heads: int) -> float:
    """The shipped ``lazy_tau`` of ``(arch, num_heads)``: the exact entry, else the arch's."""
    for key in ((arch, num_heads), (arch, None)):
        if key in ARCH_LAZY_TAU:
            return ARCH_LAZY_TAU[key]
    return 0.0


#: Hardware limit of the y and z grid dimensions.
MAX_GRID_YZ = 65535
#: A KV pool row starts on a 16 B boundary: ``kv_row_stride`` (elements) is a multiple of 8.
KV_ROW_ALIGN_ELEMS = 8


def launch_refusal(
    arch: str, num_rows: int, kv_row_stride: int, sm_scale: float | None = None
) -> str:
    """Why a launch over a KV pool of ``num_rows`` rows of ``kv_row_stride`` elements cannot run
    on ``arch`` ('' when it can). The one gate the runner and the dispatch candidate share.

    * the pool extent ``num_rows * kv_row_stride * 2`` bytes within what the main kernel addresses
      (gfx942: 32-bit buffer offsets, ``KV_RSRC_BYTES``; gfx950 addresses with 64 bits): a larger
      pool would read zeros past the buffer range, silently;
    * ``kv_row_stride`` a multiple of :data:`KV_ROW_ALIGN_ELEMS` elements (16 B row alignment
      for the 16 B DMA loads) and at least the 576 latent columns;
    * ``sm_scale`` (when given) finite and ``> 0`` (the kernels fold ``log2(e) * sm_scale`` into
      the exp2 argument, and the running max assumes the scale does not flip the order of the scores).
    """
    if num_rows < 0:
        return f"num_rows={num_rows} must be >= 0"
    if kv_row_stride < QK_DIM or kv_row_stride % KV_ROW_ALIGN_ELEMS:
        return (
            f"kv_row_stride={kv_row_stride} must be >= {QK_DIM} and a multiple of "
            f"{KV_ROW_ALIGN_ELEMS} elements (16 B aligned rows)"
        )
    limit = getattr(_arch_module(arch), "KV_RSRC_BYTES", None)
    if limit is not None and num_rows * kv_row_stride * 2 > limit:
        return (
            f"KV pool of {num_rows} rows x {kv_row_stride} elements x 2 B = "
            f"{num_rows * kv_row_stride * 2} B exceeds the {limit} B the {arch} kernel can "
            "address (32-bit buffer offsets); split the pool"
        )
    if sm_scale is not None and not (0.0 < sm_scale < float("inf")):
        return f"sm_scale={sm_scale} must be finite and > 0"
    return ""


def check_launch(
    arch: str, num_rows: int, kv_row_stride: int, sm_scale: float | None = None
) -> None:
    """Raise ``ValueError`` with the reason when :func:`launch_refusal` refuses the launch.

    ``num_rows`` and ``kv_row_stride`` are the pool's real shape, which a request does not carry:
    dispatch admits a request with the dense row (576 elements) its ``num_kv_blocks`` implies
    (:func:`request_pool_refusal`), so a caller with a padded pool calls this with the real stride.
    """
    why = launch_refusal(arch, num_rows, kv_row_stride, sm_scale)
    if why:
        raise ValueError(why)


def default_decode_spec(
    arch: str, num_heads: int, route: str = "split", *, narrow: bool = False
) -> MlaDecodeSpec:
    """The spec dispatch ships for ``num_heads``: one head group when the count allows.

    ``H`` a multiple of 128 uses, on gfx950, 16 heads per wave with 8 waves (two
    waves per SIMD, 128 heads per workgroup) and, on gfx942, 32 heads per wave with
    4 waves (the AITER layout); otherwise (``H`` = 64) 16 heads per wave with 4 waves. ``narrow``
    (``H`` a multiple of 128) asks for 16 heads per wave x 4 waves over two head groups per 128
    heads instead (see
    :func:`dispatch.mla.decode_rule.narrow_waves`); :func:`mla_decode_plan` decides.
    """
    if num_heads not in DECODE_HEADS:
        raise ValueError(
            f"num_heads={num_heads}: the decode kernels are verified for num_heads in {DECODE_HEADS}"
        )
    tau = lazy_tau_for(arch, num_heads)
    if num_heads % 128 == 0 and arch == "gfx950" and not narrow:
        return MlaDecodeSpec(
            arch=arch,
            num_heads=num_heads,
            heads_per_wave=16,
            waves=8,
            route=route,
            lazy_tau=tau,
        )
    if num_heads % 128 == 0 and arch != "gfx950" and not narrow:
        return MlaDecodeSpec(
            arch=arch,
            num_heads=num_heads,
            heads_per_wave=32,
            route=route,
            lazy_tau=tau,
        )
    return MlaDecodeSpec(arch=arch, num_heads=num_heads, route=route, lazy_tau=tau)


def mla_decode_plan(
    arch: str,
    num_heads: int,
    num_batches: int,
    max_len: int,
    num_cus: int = 0,
    route: str = "auto",
    *,
    spec: MlaDecodeSpec | None = None,
    num_splits: int | None = None,
    wg_per_cu: int | None = None,
    min_tiles: int = DEFAULT_MIN_TILES,
    merge_slot_waves: int | None = None,
    mean_len: float | None = None,
) -> MlaDecodePlan:
    """Plan one decode launch.

    ``route`` is ``"split"``, ``"streamk"`` or ``"auto"`` (the default: the spec's route when ``spec`` is
    given, else :func:`dispatch.mla.decode_rule.choose_route`, the route measured faster for this
    ``(arch, H, B, max_len, mean_len)``; when the chosen streamk plan cannot be addressed with 32-bit
    arithmetic, route split is planned instead). ``mean_len`` is the mean row length when the caller knows it
    (``None``: the rows are uniform, ``max_len`` each); only the route choice and the streamk
    workgroup count read it. ``q`` and ``out`` are addressed with 32-bit element offsets, so a launch
    with ``B * H * 576`` elements past ``2^31 - 1`` is refused.

    Route split: ``S = split_count(...)`` (:mod:`dispatch.mla.decode_rule`; a formula in
    ``B``, the head groups ``HG``, ``max_len``, ``num_cus`` and the arch's workgroups per CU),
    capped so ``part_o`` stays addressable with 32-bit offsets; the merge kernel's waves per
    workgroup follow from ``S`` (:func:`dispatch.mla.decode_rule.merge_slot_waves`). Route
    streamk: ``P = stream_workgroups(...)`` persistent workgroups per head group (``K sqrt(T)``,
    at most one resident wave), merge waves 4. ``num_splits`` / ``merge_slot_waves`` override the
    rule (tests and sweeps); ``num_cus <= 0`` takes :data:`ARCH_DEFAULT_CUS`; ``wg_per_cu=None``
    takes :data:`~dispatch.mla.decode_rule.ARCH_WG_PER_CU`.
    """
    if arch not in ARCHS:
        raise ValueError(f"arch={arch!r}, expected one of {ARCHS}")
    if wg_per_cu is None:
        wg_per_cu = ARCH_WG_PER_CU[arch]
    if num_batches < 1 or max_len < 0 or wg_per_cu < 1 or min_tiles < 1:
        raise ValueError(
            f"mla_decode_plan(B={num_batches}, max_len={max_len}, wg_per_cu={wg_per_cu}, "
            f"min_tiles={min_tiles})"
        )
    if num_batches * num_heads * QK_DIM > _INT32_MAX:
        raise ValueError(
            f"B={num_batches} x H={num_heads} x {QK_DIM} query elements exceed the 32-bit "
            "offsets the kernels address q and out with; split the batch"
        )
    cus = num_cus if num_cus > 0 else ARCH_DEFAULT_CUS[arch]
    if route == "auto":
        route = (
            spec.route
            if spec is not None
            else choose_route(
                arch, num_heads, num_batches, max_len, cus, mean_len=mean_len
            )
        )
        if (
            route == "streamk"
            and spec is None
            and num_splits is None
            and not _stream_plan_fits(
                arch, num_heads, num_batches, max_len, cus, wg_per_cu, mean_len
            )
        ):
            route = "split"
    defaulted = spec is None
    if spec is None:
        spec = default_decode_spec(arch, num_heads, route)
        if (
            route == "streamk"
            and num_heads % 128 == 0
            and stream_narrow(arch, num_batches, max_len, spec.bn(), mean_len=mean_len)
        ):
            spec = default_decode_spec(arch, num_heads, route, narrow=True)
        if route == "split" and arch in ("gfx942", "gfx950") and num_heads % 128 == 0:
            narrow = default_decode_spec(arch, num_heads, route, narrow=True)
            s_wide = (
                num_splits
                if num_splits is not None
                else split_count(
                    arch,
                    num_batches,
                    spec.head_groups(),
                    max_len,
                    spec.bn(),
                    cus,
                    num_heads,
                    wg_per_cu=wg_per_cu,
                    min_tiles=min_tiles,
                )
            )
            if narrow_waves(
                arch, num_batches, s_wide, narrow.head_groups(), cus, wg_per_cu
            ):
                spec = narrow
                if narrow_keeps_splits(arch):
                    num_splits = s_wide
    elif (spec.arch, spec.num_heads, spec.route) != (arch, num_heads, route):
        raise ValueError(
            f"spec {spec} does not match arch={arch}, H={num_heads}, route={route}"
        )
    if defaulted and kv_nt(arch, num_batches, max_len, spec.head_groups()):
        spec = dataclasses.replace(spec, kv_nt=True)
    hg, bn = spec.head_groups(), spec.bn()

    if route == "split":
        extent_cap = _INT32_MAX // (num_batches * num_heads * V_DIM)
        if num_splits is None:
            num_splits = split_count(
                arch,
                num_batches,
                hg,
                max_len,
                bn,
                cus,
                num_heads,
                wg_per_cu=wg_per_cu,
                min_tiles=min_tiles,
            )
        if num_splits < 1:
            raise ValueError(f"num_splits={num_splits} must be >= 1")
        if num_splits > 1 and not merge_index_extent_ok(
            num_heads, num_batches * num_splits
        ):
            raise ValueError(
                f"B={num_batches} x S={num_splits} partial slots of H={num_heads} exceed 32-bit "
                f"part_o offsets (max S {extent_cap}); use fewer splits or a smaller batch"
            )
        merge = num_splits > 1
    elif route == "streamk":
        if num_splits is None:
            num_splits = stream_workgroups(
                arch,
                num_batches,
                hg,
                max_len,
                bn,
                cus,
                mean_len=mean_len,
                wg_per_cu=wg_per_cu,
            )
        if num_splits < 1:
            raise ValueError(f"num_splits={num_splits} must be >= 1")
        # the extent check is on the launch's real tiles: B rows of up to max_len tokens
        if not stream_index_extent_ok(num_batches * ceil(max_len / bn), num_splits):
            raise ValueError(
                f"P={num_splits} workgroups over up to {num_batches * ceil(max_len / bn)} tiles overflow the "
                "32-bit segment arithmetic; use fewer workgroups or a smaller batch"
            )
        if num_splits > 1 and not merge_index_extent_ok(num_heads, 2 * num_splits):
            raise ValueError(
                f"{2 * num_splits} partial slots of H={num_heads} exceed 32-bit part_o offsets"
            )
        merge = num_splits > 1
    else:
        raise ValueError(f"route={route!r}")
    if defaulted and merge:
        dtype = pick_partial_dtype(arch, num_splits)
        if dtype != spec.partial_dtype:
            spec = dataclasses.replace(spec, partial_dtype=dtype)

    merge_grid = merge_block = None
    if merge_slot_waves is None:
        merge_slot_waves = (
            pick_merge_slot_waves(num_splits, num_heads * num_batches * DIM_SPLITS, cus)
            if merge and route == "split"
            else DEFAULT_SLOT_WAVES
        )
    if merge:
        ok, why = supports_mla_decode_merge(
            arch, num_heads, route, merge_slot_waves, bn, spec.partial_dtype
        )
        if not ok:
            raise ValueError(why)
        merge_grid = mla_decode_merge_grid(num_heads, num_batches)
        merge_block = mla_decode_merge_block(merge_slot_waves)
    main_grid = decode_grid(spec, num_batches, num_splits)
    if max(main_grid[1:]) > MAX_GRID_YZ or (
        merge_grid and max(merge_grid[1:]) > MAX_GRID_YZ
    ):
        raise ValueError(
            f"B={num_batches}, S={num_splits} needs a grid {main_grid} / {merge_grid} past "
            f"{MAX_GRID_YZ} in y or z; split the batch"
        )
    return MlaDecodePlan(
        spec=spec,
        num_batches=num_batches,
        max_len=max_len,
        num_cus=cus,
        num_splits=num_splits,
        main_grid=main_grid,
        main_block=decode_block(spec),
        merge=merge,
        merge_slot_waves=merge_slot_waves,
        merge_grid=merge_grid,
        merge_block=merge_block,
        num_slots=num_partial_slots(spec, num_batches, num_splits),
        workspace=workspace_bytes(spec, num_batches, num_splits),
    )


def _stream_plan_fits(
    arch: str,
    num_heads: int,
    num_batches: int,
    max_len: int,
    cus: int,
    wg_per_cu: int,
    mean_len: float | None,
) -> bool:
    """Whether the default streamk plan of this launch passes the 32-bit extent checks of :func:`mla_decode_plan`."""
    try:
        spec = default_decode_spec(arch, num_heads, "streamk")
        if num_heads % 128 == 0 and stream_narrow(
            arch, num_batches, max_len, spec.bn(), mean_len=mean_len
        ):
            spec = default_decode_spec(arch, num_heads, "streamk", narrow=True)
        workgroups = stream_workgroups(
            arch,
            num_batches,
            spec.head_groups(),
            max_len,
            spec.bn(),
            cus,
            mean_len=mean_len,
            wg_per_cu=wg_per_cu,
        )
    except ValueError:
        return False
    return stream_index_extent_ok(
        num_batches * ceil(max_len / spec.bn()), workgroups
    ) and (workgroups == 1 or merge_index_extent_ok(num_heads, 2 * workgroups))


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _arch_module(arch: str):
    return importlib.import_module(f"kernels.mla.mla_decode_{arch}")


def _decode_request_errors(req: OperatorRequest) -> list[str]:
    errors = _request_errors(req)
    if errors:
        return errors
    assert isinstance(req, MLARequest)
    if req.op != DECODE_OP:
        errors.append(f"op={req.op!r}, the decode candidates serve {DECODE_OP!r}")
    if req.total_q != req.num_seqs:
        errors.append(
            f"decode takes one query token per sequence: total_q={req.total_q} != "
            f"num_seqs={req.num_seqs}"
        )
    if not req.absorbed_query:
        errors.append("decode takes the absorbed query: absorbed_query must be True")
    if req.num_heads not in DECODE_HEADS:
        errors.append(
            f"num_heads={req.num_heads}: the decode kernels are verified for num_heads in "
            f"{DECODE_HEADS}"
        )
    return errors


def request_pool_refusal(arch: str, req: MLARequest) -> str:
    """Why the request's KV pool cannot be addressed ('' when it can).

    ``num_kv_blocks`` is the pool's row count and is required (0 is "unknown": the kernels' offset
    arithmetic needs the pool size checked). A request carries no row stride, so this assumes dense
    576-element rows; the gate with the real stride is :func:`check_launch`, which the runner
    applies and any other launcher must.
    """
    if req.num_kv_blocks <= 0:
        return (
            "num_kv_blocks is required (the KV pool's row count): this kernel's 32-bit "
            "KV offsets need the pool size checked"
        )
    return launch_refusal(arch, req.num_kv_blocks, QK_DIM)


#: Knob variants the arch numeric tests run, as ``MlaDecodeSpec`` field overrides of the shipped spec
#: (the combinations a user may ask for through the sweep space).
TESTED_VARIANTS = {
    "gfx942": (
        {"kv_slots": 2},
        {"kv_slots": 3},
        {"heads_per_wave": 16},
        {"heads_per_wave": 32},
        {"heads_per_wave": 32, "kv_slots": 3},
        {"lazy_tau": 0.0},
        {"lazy_tau": 8.0},
        {"lazy_tau": 32.0},
    ),
    "gfx950": (
        {"heads_per_wave": 16, "waves": 4},
        {"heads_per_wave": 32, "waves": 4},
        {"heads_per_wave": 16, "waves": 8},
        {"lazy_tau": 0.0},
        {"lazy_tau": 32.0},
    ),
}


def decode_sweep_specs(
    arch: str,
    num_heads: int,
    route: str = "split",
    base: MlaDecodeSpec | None = None,
) -> Tuple[MlaDecodeSpec, ...]:
    """``base`` (default: the shipped spec) followed by every :data:`TESTED_VARIANTS` override that is a valid spec."""
    if base is None:
        base = default_decode_spec(arch, num_heads, route)
    specs = [base]
    names = {base.kernel_name()}
    for kw in TESTED_VARIANTS[arch]:
        try:
            spec = dataclasses.replace(base, **kw)
        except ValueError:
            continue
        if (
            spec.kernel_name() not in names
        ):  # a knob that restates a default is the same kernel
            names.add(spec.kernel_name())
            specs.append(spec)
    return tuple(specs)


def request_mean_len(req: MLARequest) -> float | None:
    """Mean row length a decode request implies, ``None`` when it says nothing.

    ``num_kv_blocks`` bounds the tokens of the batch (the pool the caller allocates holds at least its rows):
    when the pool holds exactly the batch's rows (page size 1, dense layout) ``num_kv_blocks / num_seqs``
    is the mean length, and a larger pool reads as longer rows, which is the conservative (uniform) direction.
    A pool whose rows are shared between sequences (prefix sharing) reads as shorter rows than they are, so
    the route choice may then pick streamk for rows that are uniform; only speed depends on it.
    """
    if req.num_kv_blocks <= 0 or req.num_seqs <= 0:
        return None
    return min(req.num_kv_blocks / req.num_seqs, float(req.max_seqlen_k))


def _make_decode_candidate(arch: str) -> KernelCandidate:
    """The decode main kernel of ``arch``, with the plan's grid.

    Capability states the absorbed geometry; the residual predicate is the arch
    module's ``supports_mla_decode_<arch>`` (the admission the capability cannot
    state as data) over the spec :func:`mla_decode_plan` picks. The plan picks the
    route too (:func:`dispatch.mla.decode_rule.choose_route`); the sweep space lists the
    shipped spec and the tested knob variants of both routes.
    """
    mod = _arch_module(arch)
    supports = getattr(mod, f"supports_mla_decode_{arch}")
    builder = getattr(mod, f"build_mla_decode_fwd_{arch}")
    name = f"mla_decode_fwd_{arch}"

    def plan_of(req: MLARequest, route: str = "auto") -> MlaDecodePlan:
        return mla_decode_plan(
            arch,
            req.num_heads,
            req.num_seqs,
            req.max_seqlen_k,
            device_num_cus(arch, req.num_cus),
            route,
            mean_len=request_mean_len(req),
        )

    def spec_for(req: MLARequest) -> MlaDecodeSpec:
        return plan_of(req).spec

    def support(req: OperatorRequest) -> Tuple[bool, str]:
        errors = _decode_request_errors(req)
        if errors:
            return False, "; ".join(errors)
        assert isinstance(req, MLARequest)
        ok, why = _selector_matches(req, candidate)
        if not ok:
            return False, why
        try:
            spec = spec_for(req)
        except ValueError as exc:
            return False, f"spec rejected: {exc}"
        ok, why = supports(spec)
        if not ok:
            return False, why
        why = request_pool_refusal(arch, req)
        if why:
            return False, why
        return True, "ok"

    def select(req: OperatorRequest) -> MlaDecodeSpec:
        ok, why = candidate.admits(req)
        if not ok:
            raise ValueError(f"{name} does not support request: {why}")
        assert isinstance(req, MLARequest)
        return spec_for(req)

    def grid(spec: MlaDecodeSpec, req: OperatorRequest) -> Tuple[int, int, int]:
        assert isinstance(req, MLARequest)
        shipped = plan_of(req)
        if spec == shipped.spec:
            return shipped.main_grid
        # a pinned spec (a sweep variant, possibly of the other route): its own grid
        return mla_decode_plan(
            arch,
            req.num_heads,
            req.num_seqs,
            req.max_seqlen_k,
            device_num_cus(arch, req.num_cus),
            spec.route,
            spec=spec,
            mean_len=request_mean_len(req),
        ).main_grid

    def sweep_space(req: OperatorRequest) -> Tuple[MlaDecodeSpec, ...]:
        if not candidate.admits(req)[0]:
            return ()
        assert isinstance(req, MLARequest)
        shipped = plan_of(req)
        specs = list(
            decode_sweep_specs(arch, req.num_heads, shipped.route, shipped.spec)
        )
        other = "streamk" if shipped.route == "split" else "split"
        for sp in decode_sweep_specs(
            arch, req.num_heads, other, plan_of(req, other).spec
        ):
            if sp not in specs:
                specs.append(sp)
        return tuple(sp for sp in specs if supports(sp)[0])

    candidate = KernelCandidate(
        name=name,
        family=FAMILY,
        algorithm="mla_decode",
        spec_id=f"{arch}_mla_decode_fwd",
        abi_version=MLA_ABI_VERSION,
        priority=10,
        capability=Capability(
            arches=(arch,),
            dtypes=("bf16",),
            shapes=(
                ShapeRange("num_heads", allowed=DECODE_HEADS),
                ShapeRange("d_nope", allowed=(V_DIM,)),
                ShapeRange("d_rope", allowed=(QK_DIM - V_DIM,)),
                ShapeRange("d_v", allowed=(V_DIM,)),
                ShapeRange("hdim_qk", allowed=(QK_DIM,)),
                ShapeRange("kv_lora_rank", allowed=(V_DIM,)),
                ShapeRange("page_block_size", allowed=(1,)),
                ShapeRange("total_q", min=1),
                ShapeRange("max_seqlen_k", min=1),
                ShapeRange("num_seqs", min=1),
            ),
            supports_features=frozenset({"causal", "absorbed_query"}),
            # A decode query sees the whole KV range, so ``causal`` is vacuous and
            # optional; the absorbed query is the only ABI.
            requires_features=frozenset({"absorbed_query"}),
        ),
        _supports=support,
        select_spec=select,
        signature=lambda spec: tuple(mla_decode_signature(spec)),
        grid=grid,
        block=decode_block,
        sweep_space=sweep_space,
        build=lambda spec, a: builder(spec),
    )
    return candidate


def register(registry: CandidateRegistry) -> None:
    """Register the decode candidate of every arch."""
    for arch in ARCHS:
        registry.register(_make_decode_candidate(arch))


__all__ = [
    "ARCH_DEFAULT_CUS",
    "DECODE_HEADS",
    "DECODE_OP",
    "DEFAULT_MIN_TILES",
    "ARCH_LAZY_TAU",
    "KV_ROW_ALIGN_ELEMS",
    "MAX_GRID_YZ",
    "check_launch",
    "decode_sweep_specs",
    "device_num_cus",
    "launch_refusal",
    "lazy_tau_for",
    "ARCH_WG_PER_CU",
    "MlaDecodePlan",
    "default_decode_spec",
    "mla_decode_plan",
    "register",
    "request_mean_len",
    "request_pool_refusal",
]
