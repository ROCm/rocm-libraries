# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The AOT cache for the direct convolution kernels.

Direct conv splits its parameters differently from implicit GEMM. Batch,
spatial extents and the group count are kernargs, so one binary serves any
image; the filter geometry (``KH``/``KW``), ``stride``, ``PAD`` and the
per-group channel counts (``cpg``/``kpg``) shape the unrolled MFMA chain and
the LDS row layout, so they are *capabilities* baked into the binary. A cache
therefore holds one binary per (capability, tuning knob) pair, and
``--run-from-cache`` offers a binary only to problems with exactly its
capabilities.

Which capabilities to build is a product decision. :data:`DIRECT_CAPABILITIES`
follows the set the reference direct-conv library covers on CDNA and drops
what rocke's kernels cannot compute (see the table's comments).

The non-grouped (``groups == 1``) forward kernel bakes less: its channel counts
are kernargs as well, so its capabilities record ``cpg = kpg = 0`` (runtime)
and one binary serves every ``C``/``K`` its tile divides. The wgrad kernel is
built the same way (``runtime_channels``): one binary per filter, padding and
tuning knob serves every per-group channel count its knobs fit. So is the
runtime-channel MFMA dgrad pipeline (``direct_dgrad_mfma_rtc``), which serves
dense as well as grouped problems: its compute pass keeps the weights of its
K-atoms in registers, so what it bakes is the *number* of K-atoms and M-tiles
(knobs ``k_atoms`` / ``m_tiles``), and the exact channel counts are kernargs.

The run side is split in two. :func:`direct_plans` is pure CPU: it picks the
cached kernels that fit a problem, re-validates each spec against the real
shape, and returns a launch plan -- binaries, signatures, grids and the
buffer each kernarg slot binds to. The benchmark only allocates memory and
launches the plan.
"""

from __future__ import annotations

import collections
import hashlib
import json
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmarks.common.kernel_cache import KernelCache, KernelIdentity
from benchmarks.common.kernel_sweep import BuildJob, compile_jobs
from benchmarks.common.tf32_verify import TF32_VERIFY_TOL
from kernels.common.conv_abi import conv_direct_transform_signature
from kernels.conv.direct_aot_jobs import (  # noqa: F401 (the grid and builder, re-exported)
    BLOCK_GROUPS,
    BLOCK_Q,
    DGRAD_4C_BLOCK_GROUPS,
    DGRAD_4C_BLOCK_Q,
    DGRAD_4C_FORMS,
    DGRAD_BLOCK_H,
    DGRAD_BLOCK_Q,
    DGRAD_FUSED_BLOCK_H,
    DGRAD_FUSED_BLOCK_H_LARGE,
    DGRAD_FUSED_CHANNELS,
    DGRAD_FUSED_EXIT_BLOCK_H,
    DGRAD_FUSED_FILTERS,
    DGRAD_FUSED_LDS_PAD,
    DGRAD_FUSED_WPE,
    DGRAD_FUSED_WPE_MAX_VGPRS,
    DGRAD_RTC_LOOP_MAX_ATOMS,
    DGRAD_RTC_M_TILES,
    DGRAD_RTC_MAX_KPG,
    DGRAD_RTC_VGPR_FILL,
    DGRAD_WAVES,
    DIRECT_CAPABILITIES,
    DIRECT_COMPILE_DTYPES,
    direct_capabilities,
    DIRECT_DIRECTIONS,
    DIRECT_DTYPE,
    DIRECT_DTYPES,
    DOUBLE_BUFFER,
    GROUPED_FOLD_K32,
    DW_BLOCK_W_DGRAD,
    DW_BLOCK_W_FWD,
    DW_BLOCK_WAVES,
    DW_COL_BLOCK_H,
    DW_COL_BLOCK_W,
    DW_TILED_BLOCK_H,
    DW_TILED_BLOCK_W,
    DW_TILED_BLOCK_WAVES,
    DW_TILED_UNROLL,
    DW_WIN_MFMA_FILTERS,
    DW_WIN_UNROLL_BUDGET,
    WGRAD_HPB,
    WGRAD_MFMA_K,
    WGRAD_WAVES_C_WIDE,
    WGRAD_WAVES_FIXED,
    WGRAD_WAVES_K_WIDE,
    DirectCaps,
    _caps_jobs,
    _caps_of,
    _dgrad_fused_rule_block_groups,
    _helper_identity,
    _split_reduce_identity,
    rr_wfmt_identity,
    count_direct_jobs,
    direct_grid_variants,
    dgrad_rtc_k_atoms,
    dgrad_rtc_spills,
    dgrad_rtc_vgprs,
    dgrad_waves,
    direct_dtype_triple,
    direct_job_for_identity,
    direct_kernel_for_job,
    direct_storage_dtype,
    probe_problem,
    tf32_is_emulated,
    tf32_narrow_reason,
    wgrad_reduce_identity,
    wgrad_slab_fold_identity,
    wgrad_waves,
)
from kernels.conv.direct_variants import (  # noqa: F401 (make_spec, validate_spec re-exported)
    DIRECT_DGRAD_FLEX_MFMA,
    DIRECT_DGRAD_REORGANIZE as _REORGANIZE,
    DIRECT_DGRAD_REORGANIZE_RTC as _REORGANIZE_RTC,
    DIRECT_DGRAD_TRANSPOSE as _TRANSPOSE,
    DIRECT_DGRAD_TRANSPOSE_RTC as _TRANSPOSE_RTC,
    DIRECT_HALO_VARIANTS as _HALO_VARIANTS,
    DIRECT_MFMA_DGRAD as _MFMA_DGRAD,
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_DW_DGRAD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_WGRAD,
    DIRECT_SPLIT_REDUCE as _SPLIT_REDUCE,
    DIRECT_FWD_RR_MFMA as _FWD_RR_MFMA,
    DIRECT_FWD_RR_WFMT as _RR_WFMT,
    DIRECT_WGRAD_FOLD as _WGRAD_FOLD,
    DIRECT_WGRAD_FOLDED as _WGRAD_FOLDED,
    direct_dgrad_kernarg_direction,
    direct_dgrad_weight_transforms,
    direct_wgrad_fold_knobs,
    direct_dgrad_workspaces,
    direct_entry_wave_reason,
    direct_spec_for_problem,
    direct_wgrad_reduce_spec,
    direct_wgrad_replicas,
    direct_wgrad_workspaces,
    make_direct_spec as make_spec,
    validate_direct_spec as validate_spec,
    variant_layout,
)

# --verify bound on the peak-normalised error max|out-ref| / max(max|ref|, 1)
# against an IEEE fp32 reference. The two TF32 rows, native (gfx942) and
# emulated (gfx950), are tf32_verify.TF32_VERIFY_TOL, shared with the
# implicit-GEMM driver. The scalar-FMA kernels run a tf32 problem in fp32 and
# clear either bound.
DIRECT_VERIFY_TOL = {
    "fp16": 5e-2,
    "bf16": 5e-2,
    "fp32": 1e-4,
    **TF32_VERIFY_TOL,
}


def direct_verify_tol(dtype: str, arch: str) -> float:
    """``--verify`` bound for a direct kernel of problem dtype ``dtype``."""
    if dtype == "tf32":
        return DIRECT_VERIFY_TOL[
            "tf32_emulated" if tf32_is_emulated(arch) else "tf32_native"
        ]
    direct_storage_dtype(dtype)  # reject an unknown dtype
    return DIRECT_VERIFY_TOL[dtype]


def _caps_worker(payload):
    return _caps_jobs(*payload)


def enumerate_direct_jobs(
    *,
    arch: str,
    target,
    directions: Sequence[str],
    dtype: str = DIRECT_DTYPE,
    jobs: int = 1,
    log=None,
    log_every_s: float = 5.0,
    python_only: bool = False,
    layout: str = "NHWC",
) -> List[BuildJob]:
    """Every direct kernel worth caching for ``arch``, pre-validated.

    ``python_only`` adds the families with no C++ mirror
    (``PYTHON_ONLY_DIRECT_VARIANTS``): the benchmark sweep builds them, the
    shipped grid does not.

    ``directions`` takes the benchmark's names, ``fwd``, ``dgrad`` and
    ``wgrad``. The MFMA dgrad entries pull in their weight-transform helpers.
    ``layout`` picks the capability table
    (:func:`kernels.conv.direct_aot_jobs.direct_capabilities`): ``"NHWC"``, the
    default, is :data:`DIRECT_CAPABILITIES`; ``"NCHW"`` is the separate
    native-NCHW table, which no NHWC reader walks.

    The grid is walked one (variant, capability) cell at a time; with
    ``jobs > 1`` the cells run in a process pool. Cells are merged in order,
    so the result (including its order) does not depend on ``jobs``. With
    ``log`` set a progress line is emitted at most every ``log_every_s``
    seconds, as for the implicit-GEMM enumeration.
    """
    for d in directions:
        if d not in DIRECT_DIRECTIONS:
            raise ValueError(
                f"direct conv has no {d!r} kernel; expected one of {DIRECT_DIRECTIONS}"
            )
    if dtype not in DIRECT_DTYPES:
        raise ValueError(f"direct conv builds {DIRECT_DTYPES}, not {dtype!r}")
    table = direct_capabilities(layout)
    wave_size = target.wave_size
    jobs = max(1, int(jobs))
    payloads = [
        (arch, wave_size, variant, direction, caps, dtype)
        for variant in direct_grid_variants(python_only, layout)
        for direction, caps_list in (table[variant],)
        if direction in directions
        for caps in caps_list
    ]

    total = 0
    if log is not None:
        total = count_direct_jobs(directions, arch, dtype, python_only, layout=layout)
        log(f"  {total} candidates to check with {jobs} process(es)")

    n_raw = n_valid = 0
    started = last_log = time.perf_counter()
    results: List[Optional[List[Tuple[str, BuildJob]]]] = [None] * len(payloads)

    def _done(idx: int, cell_raw: int, cell_out) -> None:
        nonlocal n_raw, n_valid, last_log
        results[idx] = cell_out
        n_raw += cell_raw
        n_valid += len(cell_out)
        if log is None:
            return
        now = time.perf_counter()
        if now - last_log >= log_every_s:
            last_log = now
            pct = 100.0 * n_raw / total if total else 0.0
            log(
                f"  enumerating: {n_raw}/{total} candidates checked "
                f"({pct:.1f}%), ~{n_valid} valid ({now - started:.0f}s)"
            )

    if jobs <= 1:
        for idx, payload in enumerate(payloads):
            _done(idx, *_caps_jobs(*payload))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(_caps_worker, payload): idx
                for idx, payload in enumerate(payloads)
            }
            for fut in as_completed(futures):
                _done(futures[fut], *fut.result())

    seen = set()
    per_direction: Dict[str, List[BuildJob]] = {d: [] for d in directions}
    for payload, cell_out in zip(payloads, results):
        for key, job in cell_out:
            if key not in seen:
                seen.add(key)
                per_direction[payload[3]].append(job)
    # Round-robin across directions, as the implicit-GEMM enumeration does, so
    # a --limit smoke build covers every requested direction.
    out: List[BuildJob] = []
    streams = [iter(per_direction[d]) for d in directions]
    while streams:
        still_running = []
        for stream in streams:
            job = next(stream, None)
            if job is not None:
                out.append(job)
                still_running.append(stream)
        streams = still_running
    if log is not None:
        log(
            f"  enumerated {n_raw} candidates -> {len(out)} unique valid "
            f"({time.perf_counter() - started:.0f}s)"
        )
    return out


def compile_all_direct(
    *,
    cache: KernelCache,
    arch: str,
    target,
    directions: Sequence[str],
    jobs: int = 1,
    limit: Optional[int] = None,
    log=print,
    dtype: str = DIRECT_DTYPE,
) -> int:
    """Populate ``cache`` with every direct kernel in :data:`DIRECT_CAPABILITIES`
    for operand dtype ``dtype``, the Python-only families included (the
    benchmark sweep measures them)."""
    log(
        f"AOT compile-all: enumerating direct variants for {arch}/{dtype} "
        f"({', '.join(directions)})"
    )
    all_jobs = enumerate_direct_jobs(
        arch=arch,
        target=target,
        directions=directions,
        dtype=dtype,
        jobs=jobs,
        log=log,
        python_only=True,
    )
    rc = compile_jobs(
        cache=cache,
        all_jobs=all_jobs,
        build=direct_kernel_for_job,
        arch=arch,
        dtype=dtype,
        directions=[f"direct_{d}" for d in directions],
        jobs=jobs,
        limit=limit,
        log=log,
    )
    if "fwd" in directions:
        prune_halo_entries(cache, all_jobs, log=log)
    return rc


def _elf_code_facts(hsaco: bytes) -> Optional[Tuple[bytes, int]]:
    """``(code digest, scratch bytes)`` of an ELF64 code object, or None for
    anything else.

    The code is the ``.text`` section followed by every kernel descriptor
    (``<kernel>.kd``): what the GPU executes and how it is launched, so two
    binaries with equal digests run identically whatever their symbol names.
    Only its SHA-256 is kept, so a sweep's worth of facts stays small.
    ``scratch`` is the largest descriptor's private segment size -- non-zero
    when the kernel spills.
    """
    if hsaco[:5] != b"\x7fELF\x02" or len(hsaco) < 64:
        return None
    (shoff,) = struct.unpack_from("<Q", hsaco, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", hsaco, 0x3A)
    secs = [
        struct.unpack_from("<IIQQQQII", hsaco, shoff + i * shentsize)
        for i in range(shnum)
    ]
    # (name, type, flags, addr, offset, size, link, info)
    strtab_off = secs[shstrndx][4]

    def cstr(off: int) -> str:
        return hsaco[off : hsaco.index(b"\0", off)].decode()

    text = b""
    kds = []
    for name_off, sh_type, _, _, off, size, link, _ in secs:
        if cstr(strtab_off + name_off) == ".text":
            text = hsaco[off : off + size]
        if sh_type != 2:  # SHT_SYMTAB
            continue
        names = secs[link][4]
        for sym in range(off, off + size, 24):
            st_name, _, _, shndx, value, st_size = struct.unpack_from(
                "<IBBHQQ", hsaco, sym
            )
            if not cstr(names + st_name).endswith(".kd") or shndx >= shnum:
                continue
            _, _, _, addr, sec_off, _, _, _ = secs[shndx]
            at = sec_off + value - addr
            kd = hsaco[at : at + st_size]
            # Bytes 16..24 locate the entry point relative to the descriptor:
            # file layout, not behaviour, so they are left out.
            kds.append(kd[:16] + kd[24:])
    if not kds:
        return None
    scratch = max(struct.unpack_from("<I", kd, 4)[0] for kd in kds)
    return hashlib.sha256(text + b"".join(sorted(kds))).digest(), scratch


def prune_halo_entries(cache: KernelCache, jobs: Sequence[BuildJob], log=print) -> int:
    """Drop the cached grouped-halo and split-C forward entries no sweep should
    be offered (the dense unsplit grid is left as it is).

    Two kinds, both only visible in the compiled code: binaries that spill to
    scratch (never the best of their shape), and ``waves_per_eu=3`` binaries
    whose code equals their ``waves_per_eu=None`` twin's -- the hint changed
    nothing, so the twin already is that kernel. The binaries stay in the blob
    store: a later ``--compile-all`` re-links those entries without compiling
    and this drops them again. Returns the number of entries dropped.
    """
    wanted = {
        j.identity
        for j in jobs
        if j.identity.direction == "direct_fwd"
        and (
            j.identity.algorithm == "direct_grouped_halo"
            or (
                j.identity.algorithm == "direct_nongrouped"
                and json.loads(j.identity.knobs).get("split_c", 1) > 1
            )
        )
    }
    present = {
        ident: path for ident, path in cache.list_all("direct_fwd") if ident in wanted
    }
    facts = {
        ident: _elf_code_facts(path.read_bytes()) for ident, path in present.items()
    }
    drop: Dict[KernelIdentity, str] = {}
    twins: Dict[KernelIdentity, Dict[object, KernelIdentity]] = {}
    for ident, fact in facts.items():
        if fact is not None and fact[1] > 0:
            drop[ident] = "spills"
        knobs = json.loads(ident.knobs)
        we = knobs.pop("waves_per_eu", None)
        key = replace(ident, knobs=json.dumps(knobs, sort_keys=True))
        twins.setdefault(key, {})[we] = ident
    for pair in twins.values():
        hinted, plain = pair.get(3), pair.get(None)
        if hinted is None or plain is None or hinted in drop:
            continue
        a, b = facts[hinted], facts[plain]
        if a is not None and b is not None and a[0] == b[0]:
            drop[hinted] = "same code as waves_per_eu=None"
    for ident in drop:
        cache.discard(ident)
    if drop:
        reasons = collections.Counter(drop.values())
        log(
            f"AOT compile-all: dropped {len(drop)} of {len(present)} grouped-halo "
            "and split-C forward entries ("
            + ", ".join(f"{n} {why}" for why, n in sorted(reasons.items()))
            + ")"
        )
    return len(drop)


# ---------------------------------------------------------------------------
# Running a problem out of the cache (CPU half)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectStep:
    """One kernel launch of a plan.

    ``buffers`` names the buffers bound to the A, B and D kernarg slots (B is
    ``None`` for the two-operand weight transforms). ``conv_args`` is ``None``
    for those too; a conv kernel takes its extents from it. ``scalars`` are
    the transforms' remaining kernargs (name, value), if any, and
    ``operand_args`` the kernarg names the A and D buffers and their sizes
    bind to when there is no ``conv_args``.
    """

    kernel_name: str
    hsaco_path: Path
    signature: list
    grid: Tuple[int, int, int]
    block: Tuple[int, int, int]
    buffers: Tuple[str, Optional[str], str]
    conv_args: object = None
    scalars: Tuple[Tuple[str, int], ...] = ()
    # Per A/B/D slot, ``(byte offset, byte size)`` of the window of its
    # buffer the step binds, or None for the whole buffer: a batch-split
    # launch sees only its images (see _batch_chunks).
    views: Tuple[Optional[Tuple[int, int]], ...] = ()
    operand_args: Tuple[str, str, str, str] = ("A", "D", "A_bytes", "D_bytes")


@dataclass(frozen=True)
class DirectPlan:
    """Everything needed to run one cached kernel (or pipeline) on a problem.

    Buffer names: ``x``/``w``/``y`` for forward, ``dy``/``w``/``dx`` for
    dgrad, ``dy``/``x``/``dw`` (fp32) for wgrad, plus the scratch buffers in
    ``workspaces`` (name -> bytes). The caller zeroes the ``zeroed`` ones
    before a run, as it zeroes wgrad's dW.
    """

    identity: KernelIdentity
    steps: Tuple[DirectStep, ...]
    workspaces: Dict[str, int] = field(default_factory=dict)
    zeroed: Tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.identity.label()


def _wgrad_slab_plan(cache, identity, hsaco_path, meta, spec, problem):
    """WIP: tiled wgrad ``slab``: the kernel stores one fp32 slab per split into
    the scratch ``ws`` (every element of every slab, so no zeroing) and the
    slab fold sums them into the 16-bit dW."""
    from kernels.common.conv_direct_wgrad_tiled import (
        WGRAD_SLAB_FOLD_ARGS,
        WgradSlabFoldSpec,
        check_wgrad_slab_fold_launch,
        wgrad_slab_fold_signature,
    )

    parts = spec.n_splits()
    if parts < 2:
        return None, "one split: no slabs to fold"
    n_el = problem.groups * problem.kpg * problem.KH * problem.KW * problem.cpg
    if n_el % 4:
        # the fold stores dW in quads and guards only a quad's first element
        return None, "slab fold needs dW elements in quads (a multiple of 4)"
    ws_bytes = 4 * parts * n_el
    if ws_bytes >= 1 << 31:
        return None, "slab scratch past 2 GiB"
    dt = identity.dtype_a
    slices = 8 if parts > 8 else 2
    fold_id = wgrad_slab_fold_identity(
        identity.arch,
        identity.wave_size,
        dt,
        slices,
        dt,
        llvm_flavor=identity.llvm_flavor,
    )
    entry = cache.entry_meta(fold_id)
    if entry is None:
        return None, "missing cached wgrad slab fold (rebuild the cache)"
    fspec = WgradSlabFoldSpec(out=dt, slices=slices)
    check_wgrad_slab_fold_launch(spec.n_splits(), parts, n_el, ws_bytes)
    grid, block = fspec.launch_geometry(n_el)
    main = _conv_step(
        identity, hsaco_path, meta, spec, problem, "wgrad", ("dy", "x", "ws")
    )
    fold = DirectStep(
        kernel_name=entry["kernel_name"],
        hsaco_path=cache.hsaco_path(fold_id),
        signature=wgrad_slab_fold_signature(fspec),
        grid=grid,
        block=block,
        buffers=("ws", None, "dw16"),
        scalars=tuple(zip(WGRAD_SLAB_FOLD_ARGS, (parts, n_el))),
    )
    return DirectPlan(identity, (main, fold), {"ws": ws_bytes}), "ok"


@dataclass(frozen=True)
class PlanOptions:
    """Which extra plans :func:`direct_plans` offers beside each cached
    kernel's own (all WIP, python only). The sweep's CLI sets them
    (``benchmark_direct_conv.py --no-dgrad-via-fwd`` ...)."""

    #: serve a dense stride-1 dgrad with every cached forward kernel as well (on
    #: gfx950 only, where it is validated)
    dgrad_via_fwd: bool = True
    #: dgrad via forward runs the tiled filter transpose where it is cached
    tiled_transpose: bool = True
    #: rr dgrad via forward formats the dgrad's own filter (no transpose)
    #: where that helper is cached
    rr_wfmt_dg: bool = True
    #: run a 1xS stride-1 forward with no row padding as the Sx1 forward over
    #: [N*H, W, 1, C] (the same bytes), on the width-1 (unfolded) tiles
    fold_1d: bool = True
    #: also serve a 1xN wgrad on a one-row image with the cached Nx1 kernels
    wgrad_exchange_hw: bool = True
    #: also serve a 1xN wgrad (no row padding, stride 1) as one image of N*H rows
    wgrad_fold_n: bool = True
    #: the folded wgrad's fold writes the 16-bit dW itself where the cache has
    #: that fold (the provider's way of running a 16-bit wgrad)
    wgrad_fold16: bool = False


DEFAULT_PLAN_OPTIONS = PlanOptions()


def rr_narrow_output_reason(variant: str, problem, knobs: dict) -> str:
    """Why the sweep does not offer an rr forward binary for ``problem``
    (``""``: it does). A selection preference, not a validity rule: a 3x1
    rr kernel without ``unfold`` computes a narrow output correctly, but
    an output of at most 8 columns leaves most of its 32-column tile idle,
    and the ``unfold`` form (32 images per tile) serves those layers."""
    if (
        variant == _FWD_RR_MFMA
        and problem.KW == 1
        and not knobs.get("unfold")
        and problem.Wo <= 8
    ):
        return (
            f"output width {problem.Wo} leaves most of the 32-column rr tile "
            "idle (the unfold form serves it)"
        )
    return ""


def _conv_step(identity, hsaco_path, meta, spec, problem, direction, buffers):
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_direct_grouped import direct_launch_geometry
    from kernels.common.conv_direct_nchw_dgrad import DirectNchwDgradSpec
    from kernels.common.conv_direct_nchw_fwd import DirectNchwFwdSpec
    from kernels.common.conv_direct_nongrouped import DirectNongroupedConvSpec

    if hasattr(spec, "check_launch_extents"):
        # A kernel that rebuilds its grid from the kernargs (the depthwise
        # MFMA wgrad's xcd_pair re-key) must get the extents it was sized for.
        spec.check_launch_extents(problem)
    if isinstance(
        spec, (DirectNongroupedConvSpec, DirectNchwFwdSpec, DirectNchwDgradSpec)
    ):
        grid, block = spec.grid(), (spec.threads_per_block, 1, 1)
    elif hasattr(spec, "launch_geometry"):
        grid, block = spec.launch_geometry()
    else:
        grid, block = direct_launch_geometry(spec)
    return DirectStep(
        kernel_name=meta["kernel_name"],
        hsaco_path=hsaco_path,
        # The ABI takes the storage type: a tf32 kernel's tensors are fp32.
        signature=conv_direct_args_signature(
            direct_storage_dtype(identity.dtype_a),
            direction=direction,
            dw16="dw16" in buffers,
            spec=spec,
        ),
        grid=grid,
        block=block,
        buffers=buffers,
        conv_args=ConvArgs.from_problem(problem, direction=direction),
    )


def _image_bytes(problem) -> Tuple[int, int]:
    """Bytes of one image of ``problem``'s activation and of its output, in
    the storage type (fp32 for an fp32 or tf32 problem)."""
    from kernels.common.conv_direct_grouped import _elem_bytes

    eb = _elem_bytes(getattr(problem, "dtype", DIRECT_DTYPE))
    in_img = eb * problem.H * problem.W * problem.total_c
    out_img = eb * problem.Ho * problem.Wo * problem.total_k
    return in_img, out_img


def _batch_chunks(problem) -> Optional[List[int]]:
    """Images per launch for a forward problem the LDS-halo kernels can only
    run in pieces, or None when one launch serves it.

    Those kernels address every operand through one 32-bit buffer resource and
    redirect masked accesses past ``_OOB_BASE``, so no operand may reach it
    (a 768x768x256 bf16 batch of 8 is 2.4 GB). The images are independent, so
    the batch is split into launches whose activation and output windows each
    fit; the chunks are balanced rather than greedy.
    """
    from kernels.common.conv_direct_nongrouped import _OOB_BASE

    in_img, out_img = _image_bytes(problem)
    per_launch = _OOB_BASE // max(in_img, out_img)
    if problem.N <= per_launch or per_launch < 1:
        return None
    n_steps = -(-problem.N // per_launch)
    base, extra = divmod(problem.N, n_steps)
    return [base + (i < extra) for i in range(n_steps)]


def plan_for(
    cache: KernelCache,
    identity: KernelIdentity,
    hsaco_path: Path,
    meta: dict,
    problem,
    arch: str,
    options: PlanOptions = DEFAULT_PLAN_OPTIONS,
) -> Tuple[Optional[DirectPlan], str]:
    """Launch plan for one cached kernel on ``problem``, or ``(None, why)``.

    The capability match (:meth:`KernelCache.supports_problem`) is necessary
    but not sufficient: the knobs' own shape rules are re-validated on the
    real problem by
    :func:`~kernels.conv.direct_variants.direct_spec_for_problem`, so a
    binary is only offered where a fresh build would accept the shape too.
    """
    from kernels.common import conv_direct_grouped as dc

    if not meta.get("kernel_name"):
        return None, "cache entry has no kernel_name (rebuild the cache)"
    variant = identity.algorithm
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    why = direct_entry_wave_reason(variant, identity.wave_size, meta, knobs)
    if why is not None:
        return None, why
    if variant in _HALO_VARIANTS and identity.direction == "direct_fwd":
        chunks = _batch_chunks(problem)
        if chunks is not None:
            if knobs.get("split_c", 1) > 1:
                return None, "a batch-split launch does not take split-C kernels"
            return _batch_split_plan(
                cache, identity, hsaco_path, meta, problem, arch, knobs, chunks
            )
    why = tf32_narrow_reason(variant, problem, knobs, arch)
    if why:
        return None, why
    why = rr_narrow_output_reason(variant, problem, knobs)
    if why:
        return None, why
    spec, why = direct_spec_for_problem(
        variant, problem, knobs, arch, identity.wave_size
    )
    if spec is None and variant in (
        DIRECT_NCHW_FWD,
        DIRECT_NCHW_DGRAD,
        DIRECT_NCHW_DGRAD_FPROP,
    ):
        # A batch whose tensors reach the masked-access offset runs as one
        # launch per group of images with the same binary.
        chunks = nchw_batch_chunks(variant, problem, knobs, arch, identity.wave_size)
        if chunks is not None:
            if knobs.get("split_c", 1) > 1:
                return None, "a batch-split launch does not take split-C kernels"
            return _nchw_batch_split_plan(
                identity, hsaco_path, meta, problem, arch, knobs, chunks
            )
    if spec is None:
        return None, why

    # The dgrad through the native-NCHW forward: the forward ABI over the
    # transposed problem (spec.problem), dY in, dX out.
    fprop = variant == DIRECT_NCHW_DGRAD_FPROP
    if (identity.direction == "direct_fwd" or fprop) and getattr(
        spec, "split_c", 1
    ) > 1:
        # Split-C: the conv pass writes fp32 partial sums into a workspace,
        # and the reduction folds them into y. Both take the forward ABI.
        from kernels.common.conv_args import ConvArgs

        src, dst = ("dy", "dx") if fprop else ("x", "y")
        if fprop:
            problem = spec.problem

        reduce_id = _split_reduce_identity(
            identity.arch,
            identity.wave_size,
            spec.split_c,
            identity.dtype_a,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(reduce_id)
        if entry is None:
            return None, f"missing cached {_SPLIT_REDUCE} helper (rebuild the cache)"
        fold_problem = problem
        if variant in (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD_FPROP):
            # The slab is a flat fp32 array, so the fold runs over one
            # "pixel" per output element rather than the conv's own extents.
            fold_problem = spec.fold_problem()
        reduce_spec = make_spec(_SPLIT_REDUCE, fold_problem, {"split_c": spec.split_c})
        conv = _conv_step(
            identity, hsaco_path, meta, spec, problem, "fwd", (src, "w", "ws_split")
        )
        if variant == DIRECT_NCHW_FWD:
            spec.check_split_c_workspace(problem, spec.workspace_bytes)
        fold = DirectStep(
            kernel_name=entry["kernel_name"],
            hsaco_path=cache.hsaco_path(reduce_id),
            signature=conv.signature,
            grid=reduce_spec.grid(fold_problem),
            block=(reduce_spec.threads, 1, 1),
            buffers=("ws_split", "w", dst),
            conv_args=ConvArgs.from_problem(fold_problem, direction="fwd"),
        )
        return (
            DirectPlan(identity, (conv, fold), {"ws_split": spec.workspace_bytes}),
            "ok",
        )
    if variant == _FWD_RR_MFMA:
        # The weight-format pass (KRSC -> MFMA operand tiles in ws_wf), then
        # the conv reading ws_wf as its weights.
        kw16 = spec.kw16
        fw = problem.KW
        nwk = spec.nwk
        wfmt_id = rr_wfmt_identity(
            identity.arch,
            identity.wave_size,
            identity.dtype_a,
            kw16,
            fw,
            nwk,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(wfmt_id)
        if entry is None:
            return None, f"missing cached {_RR_WFMT} helper (rebuild the cache)"
        wfmt_knobs = {} if kw16 == 4 else {"kw16": kw16}
        if fw != 3:
            wfmt_knobs["fw"] = fw
        if nwk != 2:
            wfmt_knobs["nwk"] = nwk
        grid, block = make_spec(_RR_WFMT, problem, wfmt_knobs).launch_geometry()
        fmt = DirectStep(
            kernel_name=entry["kernel_name"],
            hsaco_path=cache.hsaco_path(wfmt_id),
            signature=conv_direct_transform_signature(identity.dtype_a, True),
            grid=grid,
            block=block,
            buffers=("w", None, "ws_wf"),
            scalars=(("p_cpg", problem.cpg), ("p_kpg", problem.kpg)),
        )
        conv = _conv_step(
            identity, hsaco_path, meta, spec, problem, "fwd", ("x", "ws_wf", "y")
        )
        return (
            DirectPlan(identity, (fmt, conv), {"ws_wf": spec.workspace_bytes()}),
            "ok",
        )
    if identity.direction == "direct_fwd":
        step = _conv_step(
            identity, hsaco_path, meta, spec, problem, "fwd", ("x", "w", "y")
        )
        return DirectPlan(identity, (step,)), "ok"
    if variant == DIRECT_NCHW_WGRAD:
        # Its kernargs are the family's own (direct_nchw_wgrad_signature: a
        # 16-bit dW, the split degree and the runtime extents), not the
        # direct-conv block a DirectStep binds; launch it with
        # direct_nchw_wgrad_launch_values and spec.launch_grid(split).
        return None, (
            f"{DIRECT_NCHW_WGRAD} takes its own kernargs "
            "(direct_nchw_wgrad_launch_values), not the direct-conv block"
        )
    if identity.direction == "direct_wgrad" and variant in _WGRAD_FOLDED:
        # The pass stores one partial slot per partition into the scratch
        # ``ws``; the fold sums them into dW (written whole, no zeroing).
        from kernels.common.conv_direct_dw_wgrad import (
            DW_WGRAD_FOLD_ARGS,
            dw_wgrad_fold_signature,
        )

        caps = _caps_of(identity)
        fold_knobs = direct_wgrad_fold_knobs(variant, caps.KH, caps.KW, caps.cpg)
        # A helper built alongside identity's binary lowers at the same
        # flavor, so its identity (and so its cache key) names it.
        fold_id = _helper_identity(
            identity.arch,
            identity.wave_size,
            _WGRAD_FOLD,
            caps,
            fold_knobs,
            identity.dtype_a,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(fold_id)
        if entry is None:
            return None, "missing cached wgrad fold (rebuild the cache)"
        out = "dw"
        if options.wgrad_fold16 and identity.dtype_a in (
            "fp16",
            "bf16",
        ):
            # WIP: the fold writes the 16-bit dW itself when the cache has it
            fold16_knobs = dict(fold_knobs, out=identity.dtype_a)
            fold16_id = _helper_identity(
                identity.arch,
                identity.wave_size,
                _WGRAD_FOLD,
                caps,
                fold16_knobs,
                identity.dtype_a,
                llvm_flavor=identity.llvm_flavor,
            )
            entry16 = cache.entry_meta(fold16_id)
            if entry16 is not None:
                fold_knobs, fold_id, entry, out = (
                    fold16_knobs,
                    fold16_id,
                    entry16,
                    "dw16",
                )
        fold_spec = make_spec(_WGRAD_FOLD, problem, fold_knobs)
        channels = (
            spec.fold_channels() if hasattr(spec, "fold_channels") else problem.groups
        )
        grid, block = fold_spec.launch_geometry(channels)
        main = _conv_step(
            identity, hsaco_path, meta, spec, problem, "wgrad", ("dy", "x", "ws")
        )
        fold = DirectStep(
            kernel_name=entry["kernel_name"],
            hsaco_path=cache.hsaco_path(fold_id),
            signature=dw_wgrad_fold_signature(fold_spec),
            grid=grid,
            block=block,
            buffers=("ws", None, out),
            scalars=tuple(zip(DW_WGRAD_FOLD_ARGS, (spec.n_partitions(), channels))),
        )
        return DirectPlan(identity, (main, fold), {"ws": spec.workspace_bytes()}), "ok"
    if identity.direction == "direct_wgrad" and getattr(spec, "slab", False):
        return _wgrad_slab_plan(cache, identity, hsaco_path, meta, spec, problem)
    if identity.direction == "direct_wgrad":
        # dY rides A, X rides B, and D is the fp32 dW the kernel accumulates
        # into atomically (the caller zeroes it) -- or, for a two-stage
        # kernel, the replicated fp32 scratch the reduce helper then folds
        # into dW.
        replicas = direct_wgrad_replicas(spec)
        if replicas == 1:
            # WIP: a dw16 kernel stores the 16-bit dW whole, a pk16 one adds
            # packed pairs into it
            d16 = getattr(spec, "dw16", False) or getattr(spec, "pk16", False)
            out = "dw16" if d16 else "dw"
            step = _conv_step(
                identity, hsaco_path, meta, spec, problem, "wgrad", ("dy", "x", out)
            )
            return DirectPlan(identity, (step,)), "ok"
        from kernels.common.conv_wgrad_workspace_reduce import (
            wgrad_reduce_grid,
            wgrad_reduce_signature,
        )

        reduce_id = wgrad_reduce_identity(
            identity.arch,
            identity.wave_size,
            replicas,
            identity.dtype_a,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(reduce_id)
        if entry is None:
            return None, "missing cached wgrad reduce helper (rebuild the cache)"
        rspec = direct_wgrad_reduce_spec(variant, problem, replicas)
        reduce_step = DirectStep(
            kernel_name=entry["kernel_name"],
            hsaco_path=cache.hsaco_path(reduce_id),
            signature=wgrad_reduce_signature(rspec),
            grid=wgrad_reduce_grid(rspec),
            block=(rspec.block_size, 1, 1),
            buffers=("ws_wgrad", None, "dw"),
            scalars=(
                ("wg_M", rspec.wg_M),
                ("wg_N", rspec.wg_N),
                ("groups", rspec.groups),
            ),
            operand_args=("ws_ptr", "dw_ptr", "ws_bytes", "dw_bytes"),
        )
        step = _conv_step(
            identity, hsaco_path, meta, spec, problem, "wgrad", ("dy", "x", "ws_wgrad")
        )
        workspaces = direct_wgrad_workspaces(variant, spec)
        return (
            DirectPlan(
                identity, (step, reduce_step), workspaces, zeroed=tuple(workspaces)
            ),
            "ok",
        )
    if direct_dgrad_kernarg_direction(variant) == "fwd":
        # A single forward kernel over the transposed problem that reads the
        # original weights itself: forward ABI, transposed extents.
        step = _conv_step(
            identity, hsaco_path, meta, spec, spec.problem, "fwd", ("dy", "w", "dx")
        )
        return DirectPlan(identity, (step,)), "ok"
    if variant in (DIRECT_NCHW_DGRAD, DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_PATCH_DGRAD):
        # Takes the forward kernarg block of the (forward) problem: dY rides
        # the A slot, the KCYX-repacked weights B (the depthwise W as is), dX
        # the output.
        step = _conv_step(
            identity, hsaco_path, meta, spec, problem, "fwd", ("dy", "w", "dx")
        )
        return DirectPlan(identity, (step,)), "ok"
    if variant == DIRECT_DGRAD_FLEX_MFMA:
        return _dgrad_flex_plan(cache, identity, hsaco_path, meta, spec, problem)
    if variant not in _MFMA_DGRAD:
        step = _conv_step(
            identity, hsaco_path, meta, spec, problem, "dgrad", ("dy", "w", "dx")
        )
        return DirectPlan(identity, (step,)), "ok"

    # MFMA pipeline: W -> W_T (transpose), optionally W_T -> W_coa
    # (reorganize), then a forward pass over the transposed problem.
    caps = _caps_of(identity)
    runtime_channels = variant == "direct_dgrad_mfma_rtc"
    helpers = direct_dgrad_weight_transforms(knobs, variant)
    # The runtime-channel transforms take the original problem's per-group
    # channel counts as kernargs.
    scalars = (
        tuple(zip(dc.DIRECT_WEIGHT_TRANSFORM_RTC_ARGS, (problem.cpg, problem.kpg)))
        if runtime_channels
        else ()
    )
    steps = []
    for helper, helper_knobs, src, dst in helpers:
        helper_id = _helper_identity(
            identity.arch,
            identity.wave_size,
            helper,
            caps,
            helper_knobs,
            identity.dtype_a,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(helper_id)
        if entry is None:
            return None, f"missing cached {helper} helper (rebuild the cache)"
        helper_path = cache.hsaco_path(helper_id)
        helper_spec = make_spec(helper, problem, helper_knobs)
        grid, block = dc.direct_launch_geometry(helper_spec)
        steps.append(
            DirectStep(
                kernel_name=entry["kernel_name"],
                hsaco_path=helper_path,
                signature=conv_direct_transform_signature(
                    identity.dtype_a, runtime_channels
                ),
                grid=grid,
                block=block,
                buffers=(src, None, dst),
                scalars=scalars,
            )
        )
    weights = helpers[-1][3]
    # The compute pass is a *forward* kernel: forward ABI, transposed extents.
    steps.append(
        _conv_step(
            identity, hsaco_path, meta, spec, spec.problem, "fwd", ("dy", weights, "dx")
        )
    )
    workspaces = direct_dgrad_workspaces(problem, knobs)
    return DirectPlan(identity, tuple(steps), workspaces), "ok"


def _batch_split_plan(
    cache, identity, hsaco_path, meta, problem, arch, knobs, chunks
) -> Tuple[Optional[DirectPlan], str]:
    """One forward launch per batch chunk (see :func:`_batch_chunks`)."""
    from kernels.common.conv_direct_nongrouped import tile_w_candidates

    widths = tile_w_candidates(
        problem.Wo, make_spec(identity.algorithm, problem, knobs).atom_tile
    )
    if knobs["tile_w"] not in widths:
        return None, f"tile_w={knobs['tile_w']} does not fit Wo={problem.Wo}"
    in_img, out_img = _image_bytes(problem)
    steps = []
    n0 = 0
    for n in chunks:
        sub = replace(problem, N=n)
        spec = make_spec(identity.algorithm, sub, knobs)
        ok, why = validate_spec(identity.algorithm, spec, arch)
        if not ok:
            return None, why
        step = _conv_step(identity, hsaco_path, meta, spec, sub, "fwd", ("x", "w", "y"))
        views = ((n0 * in_img, n * in_img), None, (n0 * out_img, n * out_img))
        steps.append(replace(step, views=views))
        n0 += n
    return DirectPlan(identity, tuple(steps)), "ok"


def nchw_batch_chunk_refusal(variant: str, knobs: dict) -> Optional[str]:
    """Why ``variant`` with ``knobs`` cannot run as batch chunks, or None.

    A plain-store wgrad kernel (``atomic=False``) overwrites dW, so a second
    chunk would erase the first one's partial sums.
    """
    if variant == DIRECT_NCHW_WGRAD and not knobs.get("atomic", True):
        return "a batch-split wgrad launch needs the atomic dW epilogue"
    return None


def nchw_batch_chunks(
    variant: str, problem, knobs: dict, arch: str, wave_size: int
) -> Optional[List[int]]:
    """Images per launch for a native-NCHW forward / dgrad / wgrad problem
    whose tensors reach the masked-access offset (``_OOB_BASE``), or None when
    the kernel cannot take the problem in pieces either.

    Wgrad: only the atomic kernels (:func:`nchw_batch_chunk_refusal`); every
    chunk adds its partial sums into the one caller-zeroed dW
    (:func:`nchw_wgrad_chunk_launches` gives each chunk's launch values).

    The kernels bake no extent (the shape-invariance tests), so the one cached
    binary serves every chunk; the images are independent, so the batch is
    split into the fewest launches whose own spec validates, balanced rather
    than greedy. The tensors a chunk sees are the image windows of the same
    buffers (``DirectStep.views``).
    """
    if (
        "tensors must fit"
        not in direct_spec_for_problem(variant, problem, knobs, arch, wave_size)[1]
        or nchw_batch_chunk_refusal(variant, knobs) is not None
    ):
        return None
    in_img, out_img = _image_bytes(problem)
    from kernels.common.conv_direct_nchw_fwd import _OOB_BASE

    per_launch = min(problem.N - 1, _OOB_BASE // max(in_img, out_img))
    while per_launch >= 1:
        spec, _ = direct_spec_for_problem(
            variant, replace(problem, N=per_launch), knobs, arch, wave_size
        )
        if spec is not None:
            break
        per_launch -= 1
    if per_launch < 1:
        return None
    n_steps = -(-problem.N // per_launch)
    base, extra = divmod(problem.N, n_steps)
    return [base + (i < extra) for i in range(n_steps)]


def nchw_wgrad_chunk_launches(
    problem,
    knobs: dict,
    arch: str,
    wave_size: int,
    dY_ptr: int,
    X_ptr: int,
    dW_ptr: int,
    split: int,
) -> Optional[List[Tuple[object, dict]]]:
    """The launches of a native-NCHW wgrad problem run as batch chunks (see
    :func:`nchw_batch_chunks`), or None when it has no chunking.

    The wgrad binary takes its own kernargs, not the direct-conv block a
    :class:`DirectStep` binds, so a chunk is ``(spec, values)``: the spec of
    the chunk's problem and its launch values
    (:func:`~kernels.common.conv_direct_nchw_wgrad.direct_nchw_wgrad_launch_values`),
    the ``dY`` and ``X`` pointers and sizes being the chunk's image window of
    the whole tensors. Every chunk adds its partial sums into the one dW at
    ``dW_ptr``, which the caller zeroes once; launch each with
    ``spec.launch_grid(split)``.
    """
    from kernels.common.conv_direct_nchw_wgrad import direct_nchw_wgrad_launch_values

    chunks = nchw_batch_chunks(DIRECT_NCHW_WGRAD, problem, knobs, arch, wave_size)
    if chunks is None:
        return None
    x_img, dy_img = _image_bytes(problem)
    launches = []
    n0 = 0
    for n in chunks:
        spec, why = direct_spec_for_problem(
            DIRECT_NCHW_WGRAD, replace(problem, N=n), knobs, arch, wave_size
        )
        if spec is None:  # nchw_batch_chunks validated every chunk size
            raise ValueError(why)
        values = direct_nchw_wgrad_launch_values(
            spec,
            dY_ptr + n0 * dy_img,
            X_ptr + n0 * x_img,
            dW_ptr,
            n * dy_img,
            n * x_img,
            split,
        )
        launches.append((spec, values))
        n0 += n
    return launches


def _nchw_batch_split_plan(
    identity, hsaco_path, meta, problem, arch, knobs, chunks
) -> Tuple[Optional[DirectPlan], str]:
    """One native-NCHW launch per batch chunk (see :func:`nchw_batch_chunks`).

    Forward: x / y are windowed by image; dgrad: dy / dx (``problem`` is the
    forward problem, so an image of x is an image of dx; its kernarg block is
    the forward one).
    """
    fwd = identity.direction == "direct_fwd"
    in_img, out_img = _image_bytes(problem)
    steps = []
    n0 = 0
    for n in chunks:
        sub = replace(problem, N=n)
        spec, why = direct_spec_for_problem(
            identity.algorithm, sub, knobs, arch, identity.wave_size
        )
        if spec is None:
            return None, why
        if fwd:
            step = _conv_step(
                identity, hsaco_path, meta, spec, sub, "fwd", ("x", "w", "y")
            )
            views = ((n0 * in_img, n * in_img), None, (n0 * out_img, n * out_img))
        else:
            # The dgrad through the forward: kernargs of the transposed chunk.
            kp = spec.problem if identity.algorithm == DIRECT_NCHW_DGRAD_FPROP else sub
            step = _conv_step(
                identity, hsaco_path, meta, spec, kp, "fwd", ("dy", "w", "dx")
            )
            views = ((n0 * out_img, n * out_img), None, (n0 * in_img, n * in_img))
        steps.append(replace(step, views=views))
        n0 += n
    return DirectPlan(identity, tuple(steps)), "ok"


def _dgrad_flex_plan(cache, identity, hsaco_path, meta, spec, problem):
    """WIP: a strided dgrad on direct_dgrad_flex_mfma: [the runtime-channel
    filter transpose into ws_t (wt off)], the phase kernel (dgrad ABI) into dx
    or, with split_c > 1, into fp32 slabs [split_c, N, H, W, C] that the
    forward split-C fold sums over a 1x1 problem of dX's extents."""
    from kernels.common import conv_direct_grouped as dc
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs

    steps, ws = [], {}
    weights = "w"
    if not spec.wt:
        dtype = identity.dtype_a
        tkn = {"tiled": True}
        hid = _helper_identity(
            identity.arch,
            64,
            _TRANSPOSE_RTC,
            transpose_rtc_caps(problem),
            tkn,
            dtype,
            llvm_flavor=identity.llvm_flavor,
        )
        entry = cache.entry_meta(hid)
        if entry is None:
            return None, "missing cached filter transpose (rebuild the cache)"
        grid, block = dc.direct_launch_geometry(make_spec(_TRANSPOSE_RTC, problem, tkn))
        steps.append(
            DirectStep(
                kernel_name=entry["kernel_name"],
                hsaco_path=cache.hsaco_path(hid),
                signature=conv_direct_transform_signature(dtype, True),
                grid=grid,
                block=block,
                buffers=("w", None, "ws_t"),
                scalars=tuple(
                    zip(dc.DIRECT_WEIGHT_TRANSFORM_RTC_ARGS, (problem.cpg, problem.kpg))
                ),
            )
        )
        ws["ws_t"] = dc.direct_dgrad_workspace_bytes(problem)
        weights = "ws_t"
    if spec.split_c == 1:
        steps.append(
            _conv_step(
                identity,
                hsaco_path,
                meta,
                spec,
                problem,
                "dgrad",
                ("dy", weights, "dx"),
            )
        )
        return DirectPlan(identity, tuple(steps), ws), "ok"
    reduce_id = _split_reduce_identity(
        identity.arch,
        identity.wave_size,
        spec.split_c,
        identity.dtype_a,
        llvm_flavor=identity.llvm_flavor,
    )
    entry = cache.entry_meta(reduce_id)
    if entry is None:
        return None, f"missing cached {_SPLIT_REDUCE} helper (rebuild the cache)"
    fp = replace(problem, kpg=problem.cpg, KH=1, KW=1, PAD=0, stride=1, pad_w=-1)
    reduce_spec = make_spec(_SPLIT_REDUCE, fp, {"split_c": spec.split_c})
    steps.append(
        _conv_step(
            identity,
            hsaco_path,
            meta,
            spec,
            problem,
            "dgrad",
            ("dy", weights, "ws_split"),
        )
    )
    steps.append(
        DirectStep(
            kernel_name=entry["kernel_name"],
            hsaco_path=cache.hsaco_path(reduce_id),
            signature=conv_direct_args_signature(
                direct_storage_dtype(identity.dtype_a), direction="fwd"
            ),
            grid=reduce_spec.grid(fp),
            block=(reduce_spec.threads, 1, 1),
            buffers=("ws_split", "w", "dx"),
            conv_args=ConvArgs.from_problem(fp, direction="fwd"),
        )
    )
    ws["ws_split"] = spec.workspace_bytes
    return DirectPlan(identity, tuple(steps), ws), "ok"


def _reads_krsc_dgrad_filter(identity) -> bool:
    """WIP: a forward kernel that takes a dgrad's own filter (flex ``wt``):
    only a dgrad via forward may run it."""
    return identity.algorithm == "direct_fwd_flex_mfma" and bool(
        json.loads(identity.knobs).get("wt") if identity.knobs else False
    )


def direct_plans(
    cache: KernelCache,
    problem,
    direction: str,
    arch: str,
    dgrad_filter: bool = False,
    options: PlanOptions = DEFAULT_PLAN_OPTIONS,
) -> Tuple[List[DirectPlan], List[Tuple[KernelIdentity, str]]]:
    """Launch plans for every cached kernel that can run ``problem``, and the
    extra plans ``options`` turns on.

    Returns ``(plans, rejected)``; ``rejected`` pairs each capability-matching
    kernel that failed the per-shape re-validation with the reason, so an
    empty plan list is diagnosable.
    """
    plans: List[DirectPlan] = []
    rejected: List[Tuple[KernelIdentity, str]] = []
    for identity, hsaco_path, meta in cache.compatible(
        problem, direction=f"direct_{direction}"
    ):
        # A binary only serves the operand dtype it was built for.
        if identity.dtype_a != getattr(problem, "dtype", DIRECT_DTYPE):
            continue
        # The plans below are NHWC launches; a native-NCHW binary (only cached
        # by an explicit layout="NCHW" sweep) has no NHWC launch geometry.
        if variant_layout(identity.algorithm) != "NHWC":
            continue
        # The non-grouped family only exists for one group; offering it to a
        # grouped problem would bury the grouped kernels' reasons in noise.
        if identity.algorithm == "direct_nongrouped" and problem.groups != 1:
            continue
        # ... and the grouped LDS-halo kernel only for more than one; on a
        # dense problem it is the non-grouped kernel with extra divides.
        if identity.algorithm == "direct_grouped_halo" and problem.groups == 1:
            continue
        if _reads_krsc_dgrad_filter(identity) != dgrad_filter:
            continue
        plan, why = plan_for(cache, identity, hsaco_path, meta, problem, arch, options)
        if plan is None:
            rejected.append((identity, why))
        else:
            plans.append(plan)
    if direction == "dgrad" and options.dgrad_via_fwd and arch == "gfx950":
        via, via_rejected = dgrad_via_fwd_plans(cache, problem, arch, options)
        plans += via
        rejected += via_rejected
    if direction == "fwd" and options.fold_1d:
        fp = folded_1d_problem(problem)
        if fp is not None:
            fplans, _ = direct_plans(cache, fp, "fwd", arch, options=options)
            plans += [p for p in fplans if p.identity.algorithm in FOLD_1D_FAMILIES]
    xp = exchanged_hw_problem(problem) if options.wgrad_exchange_hw else None
    if direction == "wgrad" and xp is not None:
        via, via_rejected = direct_plans(cache, xp, "wgrad", arch, options=options)
        plans += via
        rejected += via_rejected
    fn = folded_n_wgrad_problem(problem) if options.wgrad_fold_n else None
    if direction == "wgrad" and fn is not None:
        via, via_rejected = direct_plans(cache, fn, "wgrad", arch, options=options)
        plans += via
        rejected += via_rejected
    return plans, rejected


def folded_n_wgrad_problem(problem):
    """``problem`` with the batch folded into the rows, when that is the same
    bytes and the same dW: a one-row filter with no row padding, stride and
    dilation 1 never mixes rows, so [N, H, W, C] is [1, N*H, W, C]. None
    otherwise (or for a single image)."""
    p = problem
    # One-row images only: the folded plan keeps the kernel's label, so on a
    # taller image it would shadow the unfolded plan of the same binary.
    if (
        p.N < 2
        or p.H != 1
        or p.KH != 1
        or p.PAD != 0
        or p.stride != 1
        or p.dil_h != 1
        or p.dil_w != 1
        or getattr(p, "is_3d", False)
        or p.N * p.H > 2**31 - 64
    ):
        return None
    return replace(p, N=1, H=p.N * p.H)


FOLD_1D_FAMILIES = ("direct_fwd_rr_mfma",)


def folded_1d_problem(problem):
    """The Sx1 layer over ``[N*H, W, 1, C]`` equal to the 1xS ``problem``, or None."""
    from dataclasses import replace as dc_replace

    p = problem
    if (
        p.KH != 1
        or p.KW < 2
        or p.PAD != 0
        or p.stride != 1
        or p.dil_h != 1
        or p.dil_w != 1
        or p.groups != 1
        or getattr(p, "is_3d", False)
        or p.N * p.H > 2**31 - 64
    ):
        return None
    pw = p.PAD_W
    return dc_replace(
        p, N=p.N * p.H, H=p.W, W=1, KH=p.KW, KW=1, PAD=pw, pad_w=-1 if pw == 0 else 0
    )


def exchanged_hw_problem(problem):
    """``problem`` with H and W (and the filter's and padding's axes) swapped,
    when that is the same bytes: one input row (H = 1) under a 1xN filter
    without row padding, stride and dilation 1. Packed NHWC [N, 1, W, C] is
    [N, W, 1, C], and the [K, 1, N, C] filter is [K, N, 1, C]. None otherwise."""
    p = problem
    if (
        p.H != 1
        or p.KH != 1
        or p.KW < 2
        or p.PAD != 0
        or p.stride != 1
        or p.dil_h != 1
        or p.dil_w != 1
    ):
        return None
    pw = p.PAD_W
    return replace(p, H=p.W, W=1, KH=p.KW, KW=1, PAD=pw, pad_w=-1 if pw == 0 else 0)


def transpose_rtc_caps(problem) -> DirectCaps:
    """The caps the runtime-channel weight transpose of ``problem``'s filter
    is cached under (it bakes the filter alone; the flip ignores dilation)."""
    from kernels.conv.direct_aot_jobs import dgrad_transpose_rtc_caps

    return dgrad_transpose_rtc_caps(problem)


def dgrad_via_fwd_plans(
    cache: KernelCache,
    problem,
    arch: str,
    options: PlanOptions = DEFAULT_PLAN_OPTIONS,
) -> Tuple[List[DirectPlan], List[Tuple[KernelIdentity, str]]]:
    """A stride-1 dgrad (dense, grouped or depthwise) as a forward over dY: the runtime-channel
    transpose writes the flipped, C/K-swapped filter into ``ws_t``, then any
    cached forward plan of the transposed problem
    (``dgrad_4c_transposed_problem``) runs with ``dy`` / ``ws_t`` / ``dx`` as
    its ``x`` / ``w`` / ``y``. The plans keep the forward kernel's identity
    (and label)."""
    from kernels.common import conv_direct_grouped as dc

    if problem.stride != 1:
        return [], []
    tp = dc.dgrad_4c_transposed_problem(problem)
    if tp.PAD < 0 or tp.pad_w < -1:
        return [], []
    dtype = getattr(problem, "dtype", DIRECT_DTYPE)
    fplans, rejected = direct_plans(cache, tp, "fwd", arch, options=options)
    out = []
    # WIP: forward kernels that read the dgrad's own filter need no transpose
    # (served also when no filter transpose is cached)
    wplans, _ = direct_plans(cache, tp, "fwd", arch, dgrad_filter=True, options=options)
    for fp in wplans:
        if "ws_t" in fp.workspaces:
            continue
        rw = {"x": "dy", "y": "dx"}
        steps = tuple(
            replace(st, buffers=tuple(rw.get(n, n) if n else n for n in st.buffers))
            for st in fp.steps
        )
        out.append(DirectPlan(fp.identity, steps, dict(fp.workspaces), fp.zeroed))
    # WIP: the tiled (LDS, 16-byte) transpose where it is cached and the
    # channel counts take it, else the per-element one
    tkn = (
        {"tiled": True}
        if options.tiled_transpose
        and problem.cpg % 8 == 0
        and problem.kpg % 8 == 0
        and dtype in ("fp16", "bf16")
        else {}
    )
    caps = transpose_rtc_caps(problem)
    transpose_steps = {}

    def transpose_step(llvm_flavor):
        """The transpose step at the LLVM flavor of the forward plan it feeds
        (a helper is built alongside its pipeline), or None when not cached."""
        if llvm_flavor in transpose_steps:
            return transpose_steps[llvm_flavor]
        knobs = tkn
        hid = _helper_identity(
            arch, 64, _TRANSPOSE_RTC, caps, knobs, dtype, llvm_flavor=llvm_flavor
        )
        entry = cache.entry_meta(hid)
        if entry is None and knobs:
            knobs = {}
            hid = _helper_identity(
                arch, 64, _TRANSPOSE_RTC, caps, knobs, dtype, llvm_flavor=llvm_flavor
            )
            entry = cache.entry_meta(hid)
        step = None
        if entry is not None:
            tspec = make_spec(_TRANSPOSE_RTC, problem, knobs)
            grid, block = dc.direct_launch_geometry(tspec)
            step = DirectStep(
                kernel_name=entry["kernel_name"],
                hsaco_path=cache.hsaco_path(hid),
                signature=conv_direct_transform_signature(dtype, True),
                grid=grid,
                block=block,
                buffers=("w", None, "ws_t"),
                scalars=tuple(
                    zip(dc.DIRECT_WEIGHT_TRANSFORM_RTC_ARGS, (problem.cpg, problem.kpg))
                ),
            )
        transpose_steps[llvm_flavor] = step
        return step

    ren = {"x": "dy", "w": "ws_t", "y": "dx"}
    for fp in fplans:
        if "ws_t" in fp.workspaces:
            continue
        dgp = _rr_dg_plan(cache, fp, tp, options)
        if dgp is not None:
            out.append(dgp)
            continue
        tstep = transpose_step(fp.identity.llvm_flavor)
        if tstep is None:
            rejected.append(
                (
                    fp.identity,
                    "dgrad via forward: no cached filter transpose at the forward "
                    f"kernel's LLVM flavor ({fp.identity.llvm_flavor})",
                )
            )
            continue
        steps = (tstep,) + tuple(
            replace(st, buffers=tuple(ren.get(n, n) if n else n for n in st.buffers))
            for st in fp.steps
        )
        ws = dict(fp.workspaces, ws_t=dc.direct_dgrad_workspace_bytes(problem))
        out.append(DirectPlan(fp.identity, steps, ws, fp.zeroed))
    return out, rejected


def _rr_dg_plan(
    cache: KernelCache, fp: DirectPlan, tp, options: PlanOptions
) -> Optional[DirectPlan]:
    """WIP: an rr forward plan of the dgrad-transposed problem ``tp`` with its
    weight format swapped for the ``dg`` form, which reads the dgrad's own
    filter: two launches, no filter transpose. None when that is not cached."""
    if (
        fp.identity.algorithm != _FWD_RR_MFMA
        or not options.rr_wfmt_dg
        or tp.groups != 1
    ):
        return None  # (the dg format reads a dense filter)
    fmt, conv = fp.steps
    launching = fp.identity
    kn = json.loads(launching.knobs or "{}")
    did = rr_wfmt_identity(
        launching.arch,
        launching.wave_size,
        launching.dtype_a,
        kn.get("kw16", 4),
        # a 1xS ``tp`` runs folded to Sx1 (``folded_1d_problem``): one column
        tp.KW if tp.KH > 1 else 1,
        4 if kn.get("k4w") else 2,
        True,
        llvm_flavor=launching.llvm_flavor,
    )
    entry = cache.entry_meta(did)
    if entry is None:
        return None
    fmt = replace(
        fmt, kernel_name=entry["kernel_name"], hsaco_path=cache.hsaco_path(did)
    )
    conv = replace(
        conv,
        buffers=tuple(
            {"x": "dy", "y": "dx"}.get(n, n) if n else n for n in conv.buffers
        ),
    )
    return DirectPlan(fp.identity, (fmt, conv), dict(fp.workspaces), fp.zeroed)


def launch_values(
    step: DirectStep, ptrs: Dict[str, int], sizes: Dict[str, int]
) -> dict:
    """Kernarg values of ``step`` with its buffers bound to ``ptrs``/``sizes``."""
    a, b, d = step.buffers

    def bind(slot: int, name: str) -> Tuple[int, int]:
        view = step.views[slot] if step.views else None
        if view is None:
            return ptrs[name], sizes[name]
        return ptrs[name] + view[0], view[1]

    (a_ptr, a_bytes), (d_ptr, d_bytes) = bind(0, a), bind(2, d)
    if step.conv_args is None:
        a_key, d_key, a_bytes_key, d_bytes_key = step.operand_args
        return {
            a_key: a_ptr,
            d_key: d_ptr,
            a_bytes_key: a_bytes,
            d_bytes_key: d_bytes,
            **dict(step.scalars),
        }
    b_ptr, b_bytes = bind(1, b)
    return step.conv_args.to_launch_values(
        a_ptr, b_ptr, d_ptr, a_bytes, b_bytes, d_bytes
    )
