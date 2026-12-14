# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 FP8 block-scale GEMM: ``C[M, N] = sum_kb sa[m, kb] sb[n / 128, kb] (A[m, kb] . B[n, kb])``.

A is ``[M, K]`` fp8 e4m3 (row major), B is ``[N, K]`` fp8 e4m3, either row major ("plain") or in aiter's
``shuffle_weight(layout=(16, 16))`` order ("preshuffled", ``preshuffle_b``). ``sa`` holds one fp32 scale per
row and 128-K block, ``sb`` one per 128 x 128 block of B (``[ceil(N / 128), K / 128]``, row major); the output is
bf16 (or f16), fp32 accumulation.

Body ``pipeline="pp8"`` (the structure of aiter PR #8388's FlyDSL 8-wave kernel, ported for parity): a 256 x 256
output tile per work-group, 128-K tiles, eight waves in two groups that run one barrier phase apart (ping-pong:
while one group's waves issue MFMAs, the other group's waves read LDS and issue the DMAs). Each wave owns a
64 (M) x 32 (N) piece of each of the four 128 x 128 quadrants. MFMA ``v_mfma_f32_16x16x128_f8f6f4`` computes the
transposed product (B as source A, so a lane's four results share one M row and one scale); every MFMA starts from
a zero accumulator and its partial is retired into the accumulators one phase later with fp32 FMAs scaled by
``sa * sb``. LDS: double-buffered A top / A bottom / B left / B right 128 x 128 tiles (dual row padding, filled by
``buffer_load_dwordx4 ... lds``), a double-buffered A-scale row; B scales come through scalar buffer loads.

Every performance-relevant choice is a :class:`Fp8BsSpec` field (see :data:`KNOBS`, default = the PR's choice
with the bundle's patches 0001-0006). Python engine only.

Kernel arguments: ``a`` (i8), ``b`` (i8), ``c`` (bf16/f16), ``sa`` (f32), ``sb`` (f32), ``M`` (i32).
Grid ``ceil(M / 256) * ceil(N / 256)`` work-groups of 512 threads.

Runtime shape (``rt=1``, ``spec.n = spec.k = 0``): nothing shape-specific is compiled in. Arguments
``a, b, c, sa, sb, M, N, K`` (``N``, ``K`` i32 right after ``M``; then the split-K ``ws, cnt`` where supported);
launch geometry from ``grid_of(spec, M, N)``. ``half_n`` is a spec choice (-1 = 0: the dispatcher picks the
half-N kernel for N <= 128); the other N / K rules (``past_k_zero``, ``nt_a``, ``nt_c``, ``group_m``) take their
explicit values, -1 meaning off / the large-K default (``past_k_zero`` is a no-op in the persistent loop).
Dispatch constraints on the runtime shape (the caller's rule; the kernel does not check): ``pipeline="pp8"``:
:func:`rt_applicable` (N a multiple of 8, 16 with preshuffled B; K a multiple of 256, at least 256, 768 with
``persist_mode="loop"``: the K loops are built to run at least once; N <= 128 with ``half_n``; i32 descriptor
spans). ``pipeline="pp8"`` with ``persist_mode="stream"`` / ``"tile"`` (K branches): one uniform SALU branch on the
K argument at the kernel's top level picks the persistent body: K = 256: the spec's K = 256 body (stream / tile, K
compiled in), K = 512: the loop body with K compiled in (no looped trip), K >= 768: the runtime-K loop body (the
``persist_mode="loop"`` rt kernel's body); every K >= 256 runs, and the spec must be valid in both modes (full
tiles, LDS epilogue, no merge). ``pipeline="pp8n"``: see :mod:`.gemm_pp8n`. Not supported with rt: split-K,
``tail``, ``epi_op``, ``warm``.

Mixed-tile grid (``mixed=1``, pp8, no split-K): one launch computes C with 256 x 256 tiles where they fill whole rounds
of work-groups and narrow tiles (``mixed_narrow``: 256 x 128 half-N body, 128 x 256 half-M body or 128 x 128) on the
rest, so the last partial round runs smaller tiles. Parts in linear tile order (:func:`mixed_parts`): "full" = M-tile
rows [0, r1) x 256-column strips [0, cF); "strip" (``mixed_cols=1``, cF = N // 256) = narrow tiles over rows [0, r1)
past column 256 cF (the partial last strip); "rows" = narrow tiles over the rows from 256 r1, all columns. r1 is
computed at the kernel's top with SALU from the M argument (and N with rt=1; no extra kernel argument): rule
``mixed_rows`` ("rounds": r1 = (mt ntf // cus cus) // ntf with mt = ceil(M / 256), ntf = ceil(N / 256), cus =
``mixed_cus``; "fit": mt - cus // (narrow tiles per M-tile row); "all": mt) plus ``mixed_off``, clamped to [0, mt].
Each part has its own tile order (XCD remap and group_m over the part's tiles; ``mixed_gm`` for the narrow parts).
persist=0: grid = all tiles, each work-group branches into the full or the narrow body; persist=G (loop mode): grid =
min(G, tiles), the work-groups walk the full tiles with the loop pipeline, then the narrow tiles (one non-persistent
body each, work-group w at the positions F + j = w (mod G), so the ones with a full tile fewer start first). Every
element is computed by one tile with the plain kernel's per-K-block retire order (the same bits as the plain kernel
by construction). Composes with rt=0 and rt=1 (:func:`grid_of` gives the launch).

Runtime tuning arguments (``rtp=1``, rt=1 only): four more i32 arguments right after K, ``G, GM, R1, KR`` (then the
split-K ``ws, cnt`` at the next 8-byte boundary). Each kernel reads the ones that apply and ignores the rest; they
become SGPRs at the kernel's top level (one select each against the compiled value; tile-order multipliers hoisted
there too), the K loops are unchanged. ``G`` > 0: the persistent grid stride (pp8 loop mode, the K-branch kernels,
mixed persistent, pp8n persistent; the host launches min(tiles, G)); G <= 0 or a non-persistent kernel: ``persist``.
``GM`` > 0: group_m of the tile order (mixed: the full part; ``mixed_gm`` stays compile-time), the general group
formula (any GM >= 1 covers the tiles; the searched values are 1, 2, 4, 8, 16); GM <= 0: the compiled group_m.
``R1`` >= 0 (mixed): the split row instead of the ``mixed_rows`` rule, clamped to [0, mt]; R1 < 0: the rule. ``KR``
(pp8n built with krot != 0): the K rotation mode chosen per tile (1: by N tile, 2: by XCD, other values >= 0: none);
KR < 0: ``krot``; krot=0 builds ignore it (their K loop has no rotation). Host side: :func:`rtp_pack` (the four
argument values, -1 = compiled), :func:`rtp_effective`, ``grid_of(spec, m, n, rtp_args)``. Split-K stays compile-time.

Runtime-shape trims (``rt_lean``, pp8 rt=1, bit mask, the same results bit for bit): 1 = half-N kernels compile the
one N tile of the rt half-N rule (N <= 128), so the tile order is the linear one (no N-tile division, GM not read);
2 = the non-persistent LDS epilogue predicates the N tail by an out-of-range offset with SGPR row offsets (no branch
per store, the staged rows read back in one batch); 4 = the prologue's K tiles 0 / 1 skip the past_k_zero select.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from rocke.core.ir import BF16, F16, F32, I8, I32, I64, IRBuilder, KernelDef, PtrType, Value, VectorType

ARCH = "gfx950"
TILE_M = 256
TILE_N = 256
TILE_K = 128
BLOCK_M = TILE_M // 2
BLOCK_N = TILE_N // 2
#: Bytes of one padded 128 x 128 fp8 tile in LDS: each 8 rows padded by 16 B, each 16 rows by another 32 B.
A_GROUP = 8 * TILE_K + 16  # 1040
ROW16 = 2 * A_GROUP + 32  # 2112
TILE_BYTES = (BLOCK_M // 16) * ROW16  # 16896
C_PITCH = TILE_N * 2 + 16  # 528: staged bf16 C row pitch
C_ROWS_PER_TILE = 32
CACHE_NT = 2  # slc / nt aux bit of buffer loads and stores
CP_WT = 1 | 16  # sc0 | sc1: write-through stores / coherent loads (split-K partials across XCDs)

#: Must-fail variants (each breaks the result a different way; never in presets).
MUTANTS = ("none", "drop_retire", "scale_b_swap", "k_skip_last", "c_col_swap", "race_nowait", "sk_order",
           "sk_noreset", "no_lgkm", "acc_noscale", "no_store", "same_tile")
# timing probes (not must-fail checks): no_lgkm drops the phase-start LDS waits; acc_noscale (with scale_mode="pow2")
# accumulates with the unscaled MFMA (the MFMA work of the kernel without any scale arithmetic: wrong results)


@dataclass(frozen=True)
class Fp8BsSpec:
    """One FP8 block-scale GEMM kernel. ``n`` and ``k`` are compile-time (as in the PR), M is a kernel argument."""

    n: int
    k: int
    preshuffle_b: bool = False
    out_dtype: str = "bf16"  # "bf16" | "f16"
    pipeline: str = "pp8"
    # --- block order ---
    xcd_remap: bool = True  # PR: 8-XCD contiguous-chunk remap of the work-group id
    group_m: int = -1  # GROUP_SIZE_M; -1 = PR rule (1 at K = 256, 4 otherwise)
    # --- operand / scale handling ---
    sa_layout: str = "km"  # "km": [K/128, M] (the PR's physical layout) | "mk": [M, K/128] (aiter's plain contract)
    past_k_zero: int = -1  # zero-size descriptors for the last trip's prefetch past K; -1 = PR rule (K <= 2048)
    nt_a: int = -1  # non-temporal A loads; -1 = PR rule (preshuffled B and N <= 256)
    nt_b: int = 0  # non-temporal B loads
    nt_c: int = -1  # non-temporal C stores; -1 = PR rule (preshuffled B or K = 256)
    half_n: int = -1  # N <= 128 half-tile body; -1 = auto (N <= 128)
    half_m: int = 0  # M <= 128 half-tile body (bottom quadrants dropped; M is a kernel argument, so opt-in)
    merge: str = "none"  # barrier merging of consecutive compute phases: "none" | "pairs" (TL+TR, BL+BR: 8 MFMAs)
    # --- retire arithmetic ---
    fma: str = "scalar"  # "scalar": v_mul + 4 v_fmac per MFMA (PR) | "packed": let the compiler pair them
    smax: int = 0  # descriptor bounds max(x, 0) as s_max_i32 instead of compare + select
    sb_load: str = "rebase"  # B-scale SMEM loads: "rebase" (a descriptor per K tile, immediate offsets) | "soff" (one
    #   descriptor per tile row, SGPR offset: needs the extended direct compiler or LLVM)
    scale_mode: str = "fp32"  # "fp32": any fp32 scales (retire FMAs) | "pow2" (ue8m0 contract: every scale an exact
    #   power of two; the scaled MFMA applies 2^(ea + eb) in the instruction, accumulating straight into C)
    retire_form: str = "elems"  # retire IR: "elems" (4 scalar fma + pack) | "vector" (one vector.fma on the splat scale)
    # --- synchronisation ---
    race_wait: bool = True  # bundle 0001: lgkmcnt(0) after the pre-loop TL s0 loads (SMEM scale B)
    k256: str = "loop"  # K = 256: "loop" (opaque one-trip loop, PR) | "straight"
    # rt=1 non-persistent pp8: a top-level uniform branch on K picks a body with K compiled in (bit 1: K = 256, the
    #   k256 body; bit 2: K = 512); every other K runs the runtime-K loop body. Bit 4 (with bit 1): the K = 256 body
    #   is one trip without the past-K DMAs (no k + 2 loads, no next-trip reads; one vmcnt(0) wait). Bit 8 (rtp=1):
    #   the K = 256 / 512 bodies use the compiled group_m (GM is honoured by the runtime-K body only), so their tile
    #   order needs no runtime group multipliers
    rt_kb: int = 0
    setprio: int = 0  # s_setprio level around a compute phase's MFMAs (0 = none)
    # --- LDS ---
    lds_kib_align: bool = False  # pad each tile allocation to whole KiB (direct-compiler LDS-DMA tags are KiB ranges)
    # --- epilogue ---
    epi: str = "lds"  # "lds": staged through LDS, whole 512-byte C rows per store (PR) | "direct"
    epi_pred: str = "exec"  # N-tail predicate of the C stores: "exec" (branch) | "oob" (out-of-range offset)
    c_cp: int = -1  # raw cache-policy bits of the C stores (sc0 = 1, nt = 2, sc1 = 16); -1 = the nt_c rule
    # fused epilogue contract (LDS epilogue, non-persistent): applied to the bf16-rounded C, as the unfused chain would
    #   "bias": + bias[n] (bf16 [N]); "res": + res[m, n] (bf16 [M, N]); "silu" / "gelu_tanh": activation;
    #   "swiglu": B rows interleaved in 128-row blocks (gate, up, gate, up, ...): out[m, j] = silu(gate) * up, [M, N / 2];
    #   "fp8q": per-(row, 128 columns) e4m3 quant of C: fp8 [M, N] + fp32 scales cs[M, N / 128] (amax / 448)
    #   "*_fast": the activation with the hardware v_exp_f32 / v_rcp_f32 (not bitwise vs torch's expf / division)
    epi_op: str = "none"
    # cache warm-up: right after setup every lane issues dword loads, one per 128-byte line of the tile's A rows and B
    # rows over the whole K range (at most warm_cap per lane), kept live to the end (OR-ed into one dropped store), so
    # the cold misses of the K loop overlap in one batch (1: A and B, 2: B, 3: A; non-persistent, no split-K / tail)
    warm: int = 0
    warm_cap: int = 16
    warm_stride: int = 128  # 128: every line | 65536: one touch per 64 KiB page (TLB warm-up, no bandwidth)
    nstore: int = 0  # half_n LDS epilogue: four 128-column rows per store instruction (16 lanes per row), not two
    live: int = 0  # LDS epilogue: skip the staging and the stores of 32-row groups past M (uniform scalar branch)
    nstages: int = 2  # pipeline="pp8n" (gemm_pp8n.py): K tiles in the LDS ring (128 x 128 tiles: 2-4; 256 x 128: 2)
    nord: int = 0  # pipeline="pp8n": 1 = each memory interval issues its LDS reads before its DMAs
    mrows: int = 0  # pipeline="pp8n", 128-row tiles: 64 = only rows 0..63 are computed (launch only with M <= 64)
    nsoff: int = 0  # pipeline="pp8n": A / B DMAs from one tile descriptor with the K offset in SOFFSET (no per-tile
    #   descriptor arithmetic)
    nspread: int = 0  # pipeline="pp8n": each phase issues the next DMAs between its M-slice MFMA groups (distance
    #   nstages - 1) instead of in the memory interval after it
    rt: int = 0  # runtime shape: N and K are kernel arguments (after M; spec.n / spec.k are 0). pp8n: K a multiple of
    #   128 x splitk x nstages; pp8: see the module docstring (the dispatcher's rule; persist_mode "stream" / "tile":
    #   a top-level K branch, K = 256 that body, K >= 512 the loop body)
    rtp: int = 0  # rt: four runtime tuning arguments G, GM, R1, KR (i32, right after K; see RTP_PARAMS and the module
    #   docstring): the persistent grid stride, group_m, the mixed split row, the pp8n K rotation (<0 / <=0: compiled)
    rt_res: int = 0  # pipeline="pp8n", rt: one K loop + static rest per residue of the K-tile count mod nstages
    #   (a uniform branch after the prologue): any K tile count n >= R_(n mod nstages), not only n = R (mod nstages)
    rt_lean: int = 0  # pipeline="pp8" rt=1 setup / epilogue trims (bit mask, same results): 1 = half_n: one N tile
    #   (the rt half-N rule N <= 128), so pid_n = 0 and the tile order is the (XCD-remapped) linear id for any group
    #   order (no N-tile division; GM is not read); 2 = non-persistent LDS epilogue: the N tail as an out-of-range
    #   offset and the row offset row0 N 2 from an SGPR (no exec branch per store, no per-row multiply); 4 =
    #   non-persistent: the prologue's K tiles 0 / 1 load without the past_k_zero select (K >= 256: always in range)
    epi_il: int = 0  # LDS epilogue: stage and store C one 32-row group at a time, the next group staged while this
    #   group's stores issue (no epi_op / persist / tail)
    krot: int = 0  # pipeline="pp8n": K rotation, each work-group starts its K walk at an offset (1: its N tile; 2: its XCD)
    nocc: int = 1  # pipeline="pp8n": work-groups per CU the kernel is built for (2: 128 x 128, 2 stages, C staged in the
    #   ring slots, <= 128 VGPRs)
    # pipeline="pp8n" schedule knobs (see gemm_pp8n's module docstring): ndist = prefetch distance nstages - 1 in the
    #   memory interval; nbarl = barrier, then lgkmcnt(0) at a phase's start; nwend = vmcnt waits after the previous
    #   phase's MFMAs; nsb0 = tile 0's B scales with tile 0's DMAs
    ndist: int = 0
    nbarl: int = 0
    nwend: int = 0
    nsb0: int = 0
    # --- persistent (K = 256 only): grid = min(tiles, persist) work-groups walk the tiles; each issues the next
    #     tile's DMAs before its own C stores, so the stores drain under the next tile (0 = off) ---
    persist: int = 0
    persist_mode: str = "tile"  # "tile": next tile's DMAs after this tile's staging | "stream": k0 under this tile's
    #   second K tile, k1 after the staging (through the k1 slots), computed vmcnt counts | "loop" (any K >= 512): the
    #   K loop runs on into the next tile: the last trip's prefetch DMAs fill the next tile's k0, its k1 follows the
    #   staging (k1 slots), the C stores drain under the next tile's first K tiles; with epi="direct" the pipeline never
    #   breaks: the last trip is a PR trip into the next tile, C goes straight from the registers (no staging)
    # cross-tile epilogue (persist_mode="loop", epi="lds"; 0 = off): the staged C rows of tile t stay in registers
    #   (carried across the tile loop) and their stores issue in the memory intervals of tile t + 1's first trip, under
    #   the other wave group's MFMAs, instead of before t + 1's open: the open barriers no longer wait for every wave's
    #   VMEM issue (the two groups' store-issue skew). Same stores, same values: bitwise equal to xtile=0. 2: also
    #   the next tile's (pid_m, pid_n), computed in the last trip for its k0 DMAs, ride the loop (the open skips the
    #   tile-order SALU chain: XCD remap, group order divisions)
    xtile: int = 0
    xt_spread: int = 8  # xtile: consecutive memory intervals the 16 stores per wave are spread over, 16 / S each:
    #   before phases 1 .. S of the first trip (tick 0: the rows are dead before the accumulators fill; spread into
    #   tick 1, they spilled)
    xt_dma: int = 0  # xtile: 0 = the next tile's K-tile-1 DMAs stay after the C staging (before the open); p = they
    #   issue before phase p of the next tile's first trip (ahead of that interval's stores), and the staging's closing
    #   barrier goes (phase 0's begin barrier orders the staging reads before them)
    # --- split-K (workspace + deterministic last-CTA fix-up; 1 = off) ---
    splitk: int = 1
    sk_mode: str = "last"  # "last": every split stores its partial, the last arriver (counter) loads all S and folds |
    #   "ticket": a ticket at the end of the K loop picks the folder (the last to finish its K loop); only the other
    #   S - 1 splits store (and signal a second counter); the folder polls it, loads S - 1 partials and folds in split
    #   order with its own from registers (bitwise equal to "last"; the poll only waits on splits already past their
    #   ticket, so it cannot deadlock)
    skx: int = 0  # split-K partial protocol (bit mask, same results; 0 = off): 1 = device-scope partial stores and fold
    #   loads (sc1 only, not sc0 sc1: coherent across XCDs at agent scope, the counter atomic is agent scope too);
    #   2 = bulk fold ("last"): every partial load of a group of accumulators (at most 16 loads) issued before any fold
    #   arithmetic, so their latencies overlap; 4 = the folder's own slot is not loaded ("last"; out-of-range offset,
    #   its value comes from the registers as before); 8 = one split-K counter per 128-byte line ("last"; counter
    #   index 32 tile, workspace_bytes counts 128 bytes a tile): the S splits of a tile still meet on one word, but
    #   neighbouring tiles' atomics no longer share an L2 line
    # --- direct-compiler levers carried by the kernel (default off) ---
    order: str = "m"  # tile order inside a group: "m" (GROUP_SIZE_M rows, columns sweep; PR) | "n" (group_m columns,
    #   rows sweep: the roles of M and N swapped)
    mfma_order: str = "rows"  # MFMA order of a phase: "rows" (PR: (n0,m0) = 00 10 01 11) | "snake" (00 10 11 01:
    #   one operand changes per MFMA, ~1 % less MFMA energy in the operand-toggle probe)
    sa_pack: int = 0  # 1: A scales staged so a lane's two scales of an M slice are adjacent: one ds_read_b64 per slice
    #   2: slice 0 loads both slices (ds_read_b128) in rdA; 3: deferred ds_read_b128 (top after tl s0, bottom after bl
    #   s0 in the zero-ds_read interval); 4: top split into two ds_read_b64 (after tl s0 and tl s1) + bottom ds_read_b128
    #   2: the same layout, one ds_read_b128 per (K tile, half) for both M slices (slice 1's pair kept in VGPRs)
    tail: str = "none"  # "halfm": the tiles of the last, partly empty wave of work-groups run as two 128-row half
    #   tiles each (heterogeneous grid: full tiles first, then half-M work-groups), which fills the last wave
    tail_cus: int = 256  # work-groups that run concurrently (one per CU): the wave size the tail is cut at
    # --- mixed-tile grid (one launch, no split-K; see the module docstring and mixed_parts) ---
    mixed: int = 0  # 1: full 256 x 256 tiles over M-tile rows [0, r1) (x 256-column strips [0, cF)), narrow tiles over
    #   the rest; persist=0: each work-group branches into the full or the narrow body; persist=G (loop mode): the
    #   persistent work-groups walk the full tiles (loop pipeline), then the narrow tiles one non-persistent body each
    mixed_narrow: str = "hn"  # narrow tile: "hn" 256 x 128 (half_n body) | "hm" 128 x 256 (half_m) | "q" 128 x 128
    mixed_rows: str = "rounds"  # r1 rule: "rounds" (the full tiles fill whole rounds of mixed_cus work-groups:
    #   r1 = (mt ntf // cus cus) // ntf) | "fit" (the narrow rows fill one round:
    #   r1 = mt - cus // (narrow tiles per M-tile row)) | "all" (r1 = mt)
    mixed_off: int = 0  # added to r1 (then clamped to [0, mt])
    mixed_cols: int = 0  # 1: full tiles only on the whole 256-column strips (cF = N // 256): the partial last strip of
    #   rows [0, r1) runs as narrow tiles too (hn / q)
    mixed_cus: int = 256  # round size of the r1 rules (concurrent work-groups)
    mixed_gm: int = -1  # group_m of the narrow parts (-1: the spec's)
    dlevers: str = ""
    mutant: str = "none"


#: knob -> legal values (default first where the default is a value).
KNOBS: Dict[str, Tuple] = {
    "xcd_remap": (True, False),
    "group_m": (-1, 1, 2, 4, 8, 16),
    "sa_layout": ("km", "mk"),
    "past_k_zero": (-1, 0, 1),
    "nt_a": (-1, 0, 1),
    "nt_b": (0, 1),
    "nt_c": (-1, 0, 1),
    "half_n": (-1, 0, 1),
    "half_m": (0, 1),
    "merge": ("none", "pairs"),
    "fma": ("scalar", "packed"),
    "retire_form": ("elems", "vector"),
    "scale_mode": ("fp32", "pow2"),
    "sb_load": ("rebase", "soff"),
    "smax": (0, 1),
    "race_wait": (True, False),
    "k256": ("loop", "straight"),
    "rt_kb": (0, 1, 2, 3, 5, 7, 9, 10, 11, 13, 15),
    "setprio": (0, 1, 2, 3),
    "lds_kib_align": (False, True),
    "epi": ("lds", "direct"),
    "epi_pred": ("exec", "oob"),
    "splitk": tuple(range(1, 33)),
    "persist": (0, 256, 512, 1024),
    "persist_mode": ("tile", "stream", "loop"),
    "tail": ("none", "halfm"),
    "sa_pack": (0, 1, 2, 3, 4),
    "mfma_order": ("rows", "snake"),
    "order": ("m", "n"),
    "c_cp": (-1, 0, 1, 2, 3, 16, 17, 18, 19),
    "epi_op": ("none", "bias", "res", "silu", "gelu_tanh", "swiglu", "fp8q", "silu_fast", "gelu_tanh_fast",
               "swiglu_fast"),
    "warm": (0, 1, 2, 3),
    "warm_cap": (4, 8, 16, 24),
    "warm_stride": (128, 65536),
    "nstore": (0, 1),
    "live": (0, 1),
    "nstages": (2, 3, 4),
    "sk_mode": ("last", "ticket"),
    "skx": tuple(range(16)),
    "nord": (0, 1),
    "mrows": (0, 64),
    "nsoff": (0, 1),
    "nspread": (0, 1),
    "nocc": (1, 2),
    "ndist": (0, 1),
    "nbarl": (0, 1),
    "nwend": (0, 1),
    "nsb0": (0, 1),
    "krot": (0, 1, 2),
    "epi_il": (0, 1),
    "rt": (0, 1),
    "rt_res": (0, 1),
    "rt_lean": tuple(range(8)),
    "rtp": (0, 1),
    "mixed": (0, 1),
    "mixed_narrow": ("hn", "hm", "q"),
    "mixed_rows": ("rounds", "fit", "all"),
    "mixed_off": (0,) + tuple(x for x in range(-8, 9) if x),
    "mixed_cols": (0, 1),
    "mixed_cus": (256, 240, 224, 128, 512),
    "mixed_gm": (-1, 1, 2, 4, 8, 16),
    "xtile": (0, 1, 2),
    "xt_spread": (8, 1, 2, 4),
    "xt_dma": (0, 1, 2, 3),
}
# fields added after names were published: left out of the name hash at their default (names stay stable)
_NAME_DEFAULT_SKIP = {"rtp": 0, "rt_res": 0, "rt_lean": 0,"c_cp": -1, "epi_op": "none", "warm": 0, "warm_cap": 16, "warm_stride": 128, "nstore": 0,
                     "live": 0, "nstages": 2, "sk_mode": "last", "skx": 0, "nord": 0, "mrows": 0, "nsoff": 0, "nspread": 0, "nocc": 1, "ndist": 0,
                     "nbarl": 0, "nwend": 0, "nsb0": 0, "krot": 0, "epi_il": 0, "rt": 0,
                     "mixed": 0, "mixed_narrow": "hn", "mixed_rows": "rounds", "mixed_off": 0, "mixed_cols": 0,
                     "mixed_cus": 256, "mixed_gm": -1, "xtile": 0, "xt_spread": 8, "xt_dma": 0,
                     "rt_kb": 0}
#: knobs whose every value in [lo, hi] is legal (KNOBS holds the values a search tries): the persistent grid stride
#: (any G: work-group w walks tiles w, w + G, ...) and the mixed r1 offset (clamped to [0, mt] in the kernel)
_KNOB_RANGE = {"persist": (0, 65536), "mixed_off": (-65536, 65536)}
#: rtp=1 runtime tuning arguments (i32, in this order right after K): name -> what the kernel does with a value
RTP_PARAMS = ("G", "GM", "R1", "KR")
#: the cross-tile epilogue knobs at their off values (bodies it does not apply to: K = 256 K branch, mixed narrow)
_XT_OFF = {"xtile": 0, "xt_spread": 8, "xt_dma": 0}
#: mixed_narrow -> (rows, columns) of the narrow tile
MIXED_TILE = {"hn": (TILE_M, BLOCK_N), "hm": (BLOCK_M, TILE_N), "q": (BLOCK_M, BLOCK_N)}


def validate_spec(spec: Fp8BsSpec) -> Tuple[bool, str]:
    if spec.pipeline not in ("pp8", "pp8n"):
        return False, f"pipeline {spec.pipeline!r} not implemented"
    if spec.rtp not in (0, 1) or (spec.rtp and not spec.rt):
        return False, "rtp: 0 | 1, with rt=1 only (the runtime tuning arguments of a runtime-shape kernel)"
    if spec.skx:
        if spec.skx not in KNOBS["skx"] or spec.splitk == 1:
            return False, "skx: 1..15, split-K only (the partial protocol)"
        if spec.skx & 14 and spec.sk_mode != "last":
            return False, "skx bits 2 / 4 / 8 (bulk fold, own slot skipped, counter per line): sk_mode last"
    if (spec.xtile, spec.xt_spread, spec.xt_dma) != (0, 8, 0):
        if not spec.xtile:
            return False, "xt_spread / xt_dma: with xtile only"
        if (spec.pipeline != "pp8" or not spec.persist or spec.epi != "lds"
                or (spec.persist_mode != "loop" and not spec.rt)):
            return False, "xtile: pp8 persistent loop mode (rt: also the K-branch kernels' loop bodies), LDS epilogue"
    if spec.rt_kb:  # rt non-persistent K branches (see _build_rt_kb_np)
        if spec.rt_kb not in KNOBS["rt_kb"]:
            return False, ("rt_kb: bit 1 (K = 256 body), bit 2 (K = 512 body), bit 4 (K = 256 one trip: needs bit 1), "
                           "bit 8 (the K bodies use the compiled group_m: needs bit 1 or 2)")
        if spec.rt_kb & 8 and not spec.rtp:
            return False, "rt_kb bit 8: rtp=1 only (without rtp every body uses the compiled group_m)"
        if (not spec.rt or spec.pipeline != "pp8" or spec.persist or spec.mixed or spec.splitk != 1
                or spec.merge != "none" or spec.scale_mode != "fp32"):
            return False, "rt_kb: pp8 rt=1, non-persistent, not mixed, no split-K / merge, fp32 scales"
        if not spec.rt_kb & 1 and spec.k256 != "loop":
            return False, "rt_kb without the K = 256 body: k256 has no effect (leave it 'loop')"
    if spec.rt_lean:
        if spec.rt_lean not in KNOBS["rt_lean"] or not spec.rt or spec.pipeline != "pp8":
            return False, "rt_lean: 1..7, pipeline pp8 with rt=1 only"
        if spec.rt_lean & 1 and (spec.half_n <= 0 or spec.mixed):
            return False, "rt_lean bit 1: half_n=1 (one 128-column N tile), not mixed"
    if spec.rt:
        if spec.n or spec.k:
            return False, "rt: n = k = 0 (N and K are kernel arguments)"
        if spec.epi_op != "none" or spec.warm:
            return False, "rt: no fused epilogue op / warm"
        if spec.pipeline == "pp8n":
            from .gemm_pp8n import validate_pp8n
            return validate_pp8n(spec)
        if spec.splitk != 1 or spec.tail != "none":
            return False, "rt pp8: no split-K / tail"
        # the shape-free rules on a representative shape (N <= 128 exactly when half_n)
        hn = int(spec.half_n > 0)
        rep = replace(spec, rt=0, rtp=0, rt_lean=0, rt_kb=0, n=BLOCK_N if hn else 2 * TILE_N, k=8 * TILE_K,
                      half_n=hn)
        if spec.rt_kb & 1:  # the K = 256 body's rules too
            ok, why = validate_spec(replace(rep, k=2 * TILE_K))
            if not ok:
                return False, f"rt_kb K = 256 body: {why}"
        if spec.persist and spec.persist_mode != "loop":  # K branches: the K = 256 body and the loop body (K >= 512)
            for sub in (replace(rep, k=2 * TILE_K, **_XT_OFF), replace(rep, persist_mode="loop")):
                ok, why = validate_spec(sub)
                if not ok:
                    return False, f"rt {spec.persist_mode} (K = 256 body + loop body for K >= 512): {why}"
            return True, ""
        return validate_spec(rep)
    if spec.pipeline == "pp8" and (spec.nstages != 2 or spec.nord or spec.mrows or spec.nsoff or spec.nspread
                                   or spec.nocc != 1 or spec.krot or spec.ndist or spec.nbarl or spec.nwend
                                   or spec.nsb0):
        return False, "nstages / nord / mrows / nsoff / nspread / ndist / nbarl / nwend / nsb0: pipeline pp8n only"
    if spec.k < 256 or spec.k % 256:
        return False, "K must be a positive multiple of 256"
    if spec.n % (16 if spec.preshuffle_b else 8):
        return False, "N must be a multiple of 8 (16 with preshuffled B)"
    if spec.out_dtype not in ("bf16", "f16"):
        return False, "out_dtype bf16 | f16"
    for f, vals in KNOBS.items():
        v = getattr(spec, f)
        if f in _KNOB_RANGE and isinstance(v, int) and _KNOB_RANGE[f][0] <= v <= _KNOB_RANGE[f][1]:
            continue  # KNOBS lists the searched values; any value in the range builds a correct kernel
        if v not in vals:
            return False, f"{f}={v!r} not in {vals}"
    if spec.mutant not in MUTANTS:
        return False, f"mutant {spec.mutant!r}"
    if spec.mixed:
        if (spec.pipeline != "pp8" or spec.splitk != 1 or spec.tail != "none" or spec.merge != "none"
                or spec.epi_op != "none" or spec.warm or spec.nstore or spec.half_n > 0 or spec.half_m
                or (spec.persist and spec.persist_mode != "loop")):
            return False, "mixed: pp8 full-tile spec (no split-K / tail / merge / epi_op / warm / nstore / half tiles); " \
                          "persistent only in loop mode"
        if spec.mixed_cols and spec.mixed_narrow == "hm":
            return False, "mixed_cols: the narrow tile must be 128 columns wide (hn / q)"
        for part in ("full", "narrow"):
            ok, why = validate_spec(_mixed_sub(spec, part))
            if not ok:
                return False, f"mixed {part} body: {why}"
    if TILE_N * spec.k + 2 * TILE_K * (16 if spec.preshuffle_b else 1) >= 2 ** 31 or TILE_M * spec.k >= 2 ** 31:
        return False, "descriptor-relative tile span must fit i32"
    if spec.half_m and spec.merge != "none":
        return False, "half_m with merge: no hazard-free schedule yet"
    pp8_persist = spec.persist and spec.pipeline == "pp8"  # pp8n's persistent tile loop is validated in gemm_pp8n
    if pp8_persist and spec.persist_mode == "loop":
        if (spec.k < 4 * TILE_K or spec.splitk != 1 or spec.merge != "none" or spec.half_m
                or _props(spec)["half_n"] or spec.tail != "none" or spec.mutant in ("race_nowait", "sk_order",
                                                                                   "sk_noreset")):
            return False, "persist loop: K >= 512, full tiles, no split-K / merge / tail"
    elif pp8_persist and (spec.k != 2 * TILE_K or spec.splitk != 1 or spec.epi != "lds" or spec.merge != "none"):
        return False, "persist: K = 256, no split-K, LDS epilogue, no merge"
    if spec.tail != "none" and (spec.splitk != 1 or spec.persist or spec.half_m or spec.merge != "none"
                                or spec.epi != "lds"):
        return False, "tail: full tiles only (no split-K, persist, half_m, merge), LDS epilogue"
    if spec.tail != "none" and _props(spec)["half_n"]:
        return False, "tail: full-width tiles only (half_n + tail wrote past C / faulted on hardware, M=128 search)"
    kt = spec.k // TILE_K
    if spec.nstore and (not _props(spec)["half_n"] or spec.epi != "lds" or spec.epi_op != "none" or pp8_persist
                        or spec.tail != "none"):
        return False, "nstore: half_n tiles, LDS epilogue, no epi_op / persist / tail"
    if spec.epi_il and (spec.epi != "lds" or spec.epi_op != "none" or pp8_persist or spec.tail != "none"):
        return False, "epi_il: LDS epilogue, no epi_op / pp8 persist / tail"
    if spec.live and (spec.epi != "lds" or spec.epi_op != "none" or pp8_persist or spec.tail != "none"):
        return False, "live: LDS epilogue, no epi_op / persist / tail"
    if spec.warm and (spec.persist or spec.splitk != 1 or spec.tail != "none"):
        return False, "warm: non-persistent, no split-K / tail (one contiguous A / B region per work-group)"
    if spec.epi_op != "none":
        if (spec.persist or spec.splitk != 1 or spec.merge != "none" or spec.epi != "lds" or spec.tail != "none"
                or spec.out_dtype != "bf16"):
            return False, "epi_op: non-persistent LDS epilogue (no persist / split-K / merge / tail), bf16 C"
        if spec.epi_op.startswith("swiglu") and (spec.n % TILE_N or _props(spec)["half_n"]):
            return False, "epi_op swiglu: N a multiple of 256 (128-row gate / up blocks), full-width tiles"
        if spec.epi_op == "fp8q" and spec.n % 128:
            return False, "epi_op fp8q: N a multiple of 128 (one scale per 128 columns)"
    if spec.epi_pred == "oob" and (spec.epi == "direct" or (spec.persist and spec.persist_mode == "loop")):
        return False, "epi_pred: the direct and persist-loop epilogues always predicate the N tail by offset (leave exec)"
    if spec.splitk != 1 and spec.past_k_zero == 1:
        return False, "past_k_zero: split-K already zeroes the prefetch past each split (set -1)"
    if spec.sa_pack in (3, 4):
        if (spec.pipeline != "pp8" or spec.scale_mode != "fp32" or spec.merge != "none" or spec.half_m
                or _props(spec)["half_n"] or (spec.persist and spec.persist_mode != "loop") or (spec.rt_kb & 4)):
            return False, "sa_pack 3 / 4: pp8 full-tile fp32, no merge / persist stream-tile / rt_kb bit 4"
    if spec.pipeline == "pp8n":
        from .gemm_pp8n import validate_pp8n
        return validate_pp8n(spec)
    if kt % (2 * spec.splitk):
        return False, "splitk: every split needs an even number of 128-K tiles"
    return True, ""


def _mixed_sub(spec: Fp8BsSpec, part: str) -> Fp8BsSpec:
    """The spec of a mixed kernel's full ("full") or narrow ("narrow": non-persistent) body."""
    off = dict(mixed=0, mixed_narrow="hn", mixed_rows="rounds", mixed_off=0, mixed_cols=0, mixed_cus=256, mixed_gm=-1)
    if part == "full":
        return replace(spec, **off)
    tm, tn = MIXED_TILE[spec.mixed_narrow]
    return replace(spec, **off, **_XT_OFF, rtp=0, persist=0, persist_mode="tile", half_n=int(tn == BLOCK_N),
                   half_m=int(tm == BLOCK_M), sa_pack=min(spec.sa_pack, 2),
                   group_m=spec.group_m if spec.mixed_gm < 0 else spec.mixed_gm)


def mixed_parts(spec: Fp8BsSpec, m: int, n: Optional[int] = None, r1: Optional[int] = None) -> List[Dict[str, object]]:
    """The tile parts of a ``mixed`` launch for M = m (rt: N = n), in linear tile order (the kernel computes the same
    with SALU from M, N at its top): "full" = 256 x 256 tiles over M-tile rows [0, r1) x 256-column strips [0, cF);
    "strip" (mixed_cols) = narrow tiles over rows [0, r1) x the columns from 256 cF; "rows" = narrow tiles over the rows
    from 256 r1, every column. Per part: rows / cols (tile counts), m0 / n0 (first tile, in the part's tile units),
    tiles, the tile shape and r1. ``r1`` (rtp: the R1 argument, >= 0): the split row instead of the rule (clamped to
    [0, mt])."""
    n = spec.n if not spec.rt else n
    tmn, tnn = MIXED_TILE[spec.mixed_narrow]
    mt, ntf, ntn = -(-m // TILE_M), -(-n // TILE_N), -(-n // tnn)
    cus = spec.mixed_cus
    sr = TILE_M // tmn  # narrow tile rows per 256-row M tile
    if r1 is not None and r1 >= 0:
        r1 = min(r1, mt)
    else:
        r1 = {"rounds": (mt * ntf // cus * cus) // ntf, "fit": max(mt - cus // (sr * ntn), 0),
              "all": mt}[spec.mixed_rows]
        r1 = min(max(r1 + spec.mixed_off, 0), mt)
    cf = n // TILE_N if spec.mixed_cols else ntf
    parts = [dict(part="full", tm=TILE_M, tn=TILE_N, m0=0, n0=0, rows=r1, cols=cf)]
    if spec.mixed_cols:
        parts.append(dict(part="strip", tm=tmn, tn=tnn, m0=0, n0=2 * cf, rows=r1 * sr, cols=ntn - 2 * cf))
    parts.append(dict(part="rows", tm=tmn, tn=tnn, m0=r1 * sr, n0=0, rows=-(-m // tmn) - r1 * sr, cols=ntn))
    for p in parts:
        p["tiles"], p["r1"] = p["rows"] * p["cols"], r1
    return parts


def _rule(v: int, default: bool) -> bool:
    return default if v < 0 else bool(v)


def _props(spec: Fp8BsSpec) -> Dict[str, object]:
    if spec.rt and spec.pipeline == "pp8":  # no shape: explicit values, -1 = off / the large-K default
        # past_k_zero: a no-op in loop mode (the prefetches past K go to the next tile; with a compile-time K the
        # compiler proves the selects away, with a runtime K they would stay in the K loop)
        return {"group_m": 4 if spec.group_m < 0 else spec.group_m,
                "past_k_zero": spec.past_k_zero > 0 and not spec.persist,
                "nt_a": spec.nt_a > 0, "nt_c": _rule(spec.nt_c, spec.preshuffle_b), "half_n": spec.half_n > 0}
    k256 = spec.k == 2 * TILE_K
    return {
        "group_m": (1 if k256 else 4) if spec.group_m < 0 else spec.group_m,
        "past_k_zero": _rule(spec.past_k_zero, spec.k <= 2048),
        "nt_a": _rule(spec.nt_a, spec.preshuffle_b and spec.n <= TILE_N),
        "nt_c": _rule(spec.nt_c, spec.preshuffle_b or k256),
        "half_n": _rule(spec.half_n, spec.n <= BLOCK_N),
    } if not spec.rt else {"group_m": 4 if spec.group_m < 0 else spec.group_m, "past_k_zero": False,
                           "nt_a": bool(spec.nt_a > 0), "nt_c": bool(spec.nt_c > 0) if spec.nt_c >= 0 else True,
                           "half_n": True}


def lds_bytes(spec: Fp8BsSpec) -> int:
    tile = -(-TILE_BYTES // 1024) * 1024 if spec.lds_kib_align else TILE_BYTES
    return 8 * tile + 2 * 512 * 4


def tail_split(spec: Fp8BsSpec, m: int) -> Tuple[int, int]:
    """tail="halfm": (full-tile work-groups, tiles run as half-M pairs) for M rows."""
    tn = BLOCK_N if _props(spec)["half_n"] else TILE_N
    t = (-(-m // TILE_M)) * (-(-spec.n // tn))
    dp = (t // spec.tail_cus) * spec.tail_cus
    return dp, t - dp


def rtp_pack(rtp_args: Optional[Dict[str, object]] = None) -> Tuple[int, int, int, int]:
    """The i32 kernel arguments (G, GM, R1, KR) of an rtp=1 kernel from ``{"G", "GM", "R1", "KR"}`` (a missing key,
    None or "compiled": -1 = the compiled value / rule). Legal: G <= 65536 (> 0: the persistent grid stride), GM <= 256
    (> 0: group_m), R1 any (>= 0: the mixed split row, clamped to [0, mt]), KR <= 2 (>= 0: the pp8n K rotation mode)."""
    a = rtp_args or {}
    bad = set(a) - set(RTP_PARAMS)
    if bad:
        raise ValueError(f"rtp: unknown runtime parameters {sorted(bad)}")
    out = []
    for nm, hi in zip(RTP_PARAMS, (65536, 256, 2 ** 31 - 1, 2)):
        v = a.get(nm)
        v = -1 if v is None or v == "compiled" else int(v)
        if not -2 ** 31 <= v <= hi:
            raise ValueError(f"rtp: {nm}={v} out of range (<= {hi})")
        out.append(v)
    return tuple(out)


def rtp_effective(spec: Fp8BsSpec, rtp_args: Optional[Dict[str, object]] = None) -> Dict[str, Optional[int]]:
    """The values an rtp=1 kernel runs with for ``rtp_args`` (rtp=0: the compiled ones): "persist" (grid stride; 0 =
    non-persistent, which ignores G), "group_m" (the full tiles' group_m), "r1" (mixed: the split row override, None =
    the in-kernel rule), "krot" (pp8n kernels built with krot != 0: the rotation mode; krot=0 kernels ignore KR)."""
    g, gm, r1, kr = rtp_pack(rtp_args) if spec.rtp else (-1, -1, -1, -1)
    kr = spec.krot if kr < 0 else kr
    return {"persist": g if spec.persist and g > 0 else spec.persist,
            "group_m": gm if gm > 0 else int(_props(spec)["group_m"]),
            "r1": r1 if spec.mixed and r1 >= 0 else None,
            "krot": (kr if kr in (1, 2) else 0) if spec.krot else 0}


def grid_of(spec: Fp8BsSpec, m: int, n: Optional[int] = None,
            rtp_args: Optional[Dict[str, object]] = None) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Launch (grid, block) for M = m (rt: N = n; rtp: the runtime tuning arguments ``rtp_args``, see rtp_pack)."""
    if spec.rtp:
        eff = rtp_effective(spec, rtp_args)
        persist, r1 = eff["persist"], eff["r1"]
    else:
        persist, r1 = spec.persist, None
    if spec.mixed:
        tiles = sum(p["tiles"] for p in mixed_parts(spec, m, n, r1))
        return (min(tiles, persist) if persist else tiles, 1, 1), (512, 1, 1)
    if spec.rt:
        spec = replace(spec, n=n, rt=0, half_n=int(_props(spec)["half_n"]))
    tm = BLOCK_M if spec.half_m else TILE_M
    tn = BLOCK_N if _props(spec)["half_n"] else TILE_N
    if spec.tail == "halfm":
        dp, tl = tail_split(spec, m)
        return (dp + 2 * tl, 1, 1), (512, 1, 1)
    tiles = (-(-m // tm)) * (-(-spec.n // tn)) * spec.splitk
    if persist:
        tiles = min(tiles, persist)
    return (tiles, 1, 1), (512, 1, 1)


def workspace_bytes(spec: Fp8BsSpec, m: int, n: Optional[int] = None,
                    rtp_args: Optional[Dict[str, object]] = None) -> Tuple[int, int]:
    """(fp32 partial workspace bytes, int32 counter bytes) of a split-K launch (0, 0 without split-K). The counters
    must be zero before the first launch; the fix-up resets them. ``rtp_args``: accepted for symmetry with grid_of
    (no runtime tuning argument changes the workspace: split-K stays compile-time)."""
    if rtp_args is not None:
        rtp_pack(rtp_args)
    if spec.rt:
        spec = replace(spec, n=n, rt=0, half_n=int(_props(spec)["half_n"]))
    if spec.splitk == 1:
        return 0, 0
    tm = BLOCK_M if spec.half_m else TILE_M
    tn = BLOCK_N if _props(spec)["half_n"] else TILE_N
    tiles = (-(-m // tm)) * (-(-spec.n // tn))
    if spec.skx & 8:  # one counter per 128-byte line
        return tiles * spec.splitk * TILE_M * TILE_N * 4, tiles * 128
    return tiles * spec.splitk * TILE_M * TILE_N * 4, tiles * (8 if spec.sk_mode == "ticket" else 4)


def rt_applicable(spec: Fp8BsSpec, m: int, n: int, k: int) -> bool:
    """Whether the ``rt=1`` ``pipeline="pp8"`` kernel ``spec`` computes C for the runtime shape (M, N, K): the
    dispatcher's rule (see the module docstring); the kernel itself does not check its arguments."""
    if not spec.rt or spec.pipeline != "pp8" or not validate_spec(spec)[0]:
        return False
    # the K loops run at least once: loop mode K >= 768; the K-branch kernels (persist_mode "stream" / "tile") and
    # persist=0 K >= 256
    kmin = (6 if spec.persist and spec.persist_mode == "loop" else 2) * TILE_K
    if m < 1 or n < 1 or n % (16 if spec.preshuffle_b else 8) or k % (2 * TILE_K) or k < kmin:
        return False
    if spec.half_n > 0 and n > BLOCK_N:  # the half-N body computes 128 columns per tile
        return False
    # i32 descriptor spans: a tile's A / B rows, the A scales, a tile's C bytes below the out-of-range C offset
    return TILE_N * k + 2 * TILE_K * 16 < 2 ** 31 and m * (k // TILE_K) * 4 < 2 ** 31 and 2 * TILE_M * n < 2 ** 30


def kernarg_layout(spec: Fp8BsSpec) -> List[Tuple[str, str]]:
    """(name, kind) in argument order: kind "ptr" (8 bytes) or "i32"."""
    base = [("a", "ptr"), ("b", "ptr"), ("c", "ptr"), ("sa", "ptr"), ("sb", "ptr"), ("M", "i32")]
    if spec.rt:
        base += [("N", "i32"), ("K", "i32")]
    if spec.rtp:
        base += [(nm, "i32") for nm in RTP_PARAMS]
    if spec.splitk > 1:
        base += [("ws", "ptr"), ("cnt", "ptr")]
    return base


def kernel_name(spec: Fp8BsSpec) -> str:
    d = {f.name: getattr(spec, f.name) for f in fields(spec)
         if not (f.name in _NAME_DEFAULT_SKIP and getattr(spec, f.name) == _NAME_DEFAULT_SKIP[f.name])}
    h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]
    return f"rocke_fp8bs_{spec.pipeline}_n{spec.n}_k{spec.k}_{'ps' if spec.preshuffle_b else 'pl'}_{h}"


def build_fp8bs_gemm(spec: Fp8BsSpec, *, arch: str = ARCH) -> KernelDef:
    if arch != ARCH:
        raise ValueError(f"fp8 blockscale GEMM is gfx950-only, got {arch!r}")
    ok, why = validate_spec(spec)
    if not ok:
        raise ValueError(f"invalid Fp8BsSpec: {why}")
    if spec.pipeline == "pp8n":
        from .gemm_pp8n import _PP8N
        return _PP8N(spec).build()
    return _PP8(spec).build()


_LDS_NAMES = ("a_t0", "a_b0", "a_t1", "a_b1", "b_l0", "b_l1", "b_r0", "b_r1")


class _PP8:
    """The ping-pong 8-wave body (see the module docstring)."""

    #: rtp=1: the runtime tuning arguments this build honours (all; a census may narrow it to price one argument)
    _RTP_USE: Tuple[str, ...] = RTP_PARAMS

    def __init__(self, spec: Fp8BsSpec):
        self.spec = spec
        self.p = _props(spec)
        self.b = IRBuilder(kernel_name(spec))
        self.N, self.K = spec.n, spec.k
        self.KB = spec.k // TILE_K
        self.S = spec.splitk
        self.num_tiles = self.KB // spec.splitk  # rt: N, K, KB and num_tiles become kernel-argument values in build
        self.half_n = bool(self.p["half_n"])
        self.half_m = bool(spec.half_m)
        self.dropped = set(["tr", "br"] if self.half_n else []) | set(["bl", "br"] if self.half_m else [])
        self.tm = BLOCK_M if self.half_m else TILE_M  # M rows per work-group (half_m: 128-row M tiles)
        self.tn = BLOCK_N if self.half_n else TILE_N  # N columns per work-group (half_n: 128-column N tiles)
        self.out_t = BF16 if spec.out_dtype == "bf16" else F16
        self._inv: Dict[tuple, Value] = {}
        self._hoisting = False
        self.rt_rows = bool(spec.rt) and spec.pipeline == "pp8"  # persist loop C rows: see _rt_store_row
        self.hn1 = bool(spec.rt_lean & 1) and self.half_n  # rt_lean 1: one N tile (pid_n = 0)
        self._in_k = False  # rt, persist loop: the DMA is of a K tile of this (valid) tile, byte_off < K f <= nbytes

    # ---------------------------------------------------------------- helpers
    def c32(self, v) -> Value:
        if isinstance(v, Value):  # rt: a runtime shape quantity is already a value
            return v
        return self.b.const_i32(int(v))

    def _memo(self, key, fn):
        """rt: a shape-derived SGPR. The quantities :meth:`_rt_params` computes at the kernel's top level are reused
        (no SALU math in the K loop); anything else is emitted at the use."""
        v = self._inv.get(key)
        if v is None:
            v = fn()
            if self._hoisting:
                self._inv[key] = v
        return v

    def mulc(self, x, k: int):
        """x * k for an int (compile time) or a runtime value (rt)."""
        if isinstance(x, int):
            return x * k
        return self._memo(("mul", id(x), k), lambda: self.s(self.b.mul(x, self.c32(k))))

    def mulv(self, x, y):
        if isinstance(x, int) and isinstance(y, int):
            return x * y
        return self._memo(("mulv", id(x), id(y)), lambda: self.s(self.b.mul(self.c32(x), self.c32(y))))

    def ceil_div(self, x, d: int):
        """ceil(x / d), d a power of two for runtime x."""
        if isinstance(x, int):
            return -(-x // d)
        return self._memo(("cdiv", id(x), d), lambda: self.s(self.b.lshr(self.b.add(x, self.c32(d - 1)),
                                                                         self.c32(d.bit_length() - 1))))

    def _n_tail(self) -> bool:
        """C stores predicated on the N tail (always with a runtime N)."""
        return self.half_n or not isinstance(self.N, int) or self.N % TILE_N != 0

    def _one_sb(self) -> bool:
        """One B scale per K tile (no right 128 columns)."""
        return self.half_n or (isinstance(self.N, int) and self.N <= BLOCK_N)

    def s(self, v: Value) -> Value:
        """Wave-uniform value -> SGPR."""
        return self.b.to_sgpr_u32(v)

    def smax0(self, v: Value) -> Value:
        b = self.b
        if self.spec.smax:
            return b.smax(v, self.c32(0))
        return b.select(b.cmp_gt(v, self.c32(0)), v, self.c32(0))

    def smin(self, a: Value, c: int) -> Value:
        b = self.b
        return b.select(b.cmp_lt(a, self.c32(c)), a, self.c32(c))

    def sched(self) -> None:
        self.b.sched_barrier(0)

    # ---------------------------------------------------------------- build
    def build(self) -> KernelDef:
        b, spec = self.b, self.spec
        k = b.kernel
        k.attrs["max_workgroup_size"] = 512
        k.attrs["waves_per_eu"] = 2
        if spec.dlevers:
            k.attrs["dlevers"] = spec.dlevers
        self.pa = b.param("a", PtrType(I8, "global"))
        self.pb = b.param("b", PtrType(I8, "global"))
        self.pc = b.param("c", PtrType(I8 if spec.epi_op == "fp8q" else self.out_t, "global"))
        self.psa = b.param("sa", PtrType(F32, "global"))
        self.psb = b.param("sb", PtrType(F32, "global"))
        self.M = b.param("M", I32)
        if spec.rt:
            self._rt_params()
        if spec.splitk > 1:
            self.p_ws = b.param("ws", PtrType(F32, "global"))
            self.p_cnt = b.param("cnt", PtrType(I32, "global"))
        if spec.epi_op == "bias":
            self.p_bias = b.param("bias", PtrType(BF16, "global"))
        elif spec.epi_op == "res":
            self.p_res = b.param("res", PtrType(BF16, "global"))
        elif spec.epi_op == "fp8q":
            self.p_cs = b.param("cs", PtrType(F32, "global"))
        if spec.tail == "halfm":
            self._build_tail()
            b.ret()
            return k
        if spec.mixed:
            self._build_mixed()
            b.ret()
            return k
        if self._rt_kbranch():
            self._build_rt_kbranch()
            b.ret()
            return k
        self._setup()
        if spec.persist:
            if spec.persist_mode == "stream":
                self._persist_stream()
            elif spec.persist_mode == "loop":
                self._persist_loop()
            else:
                self._persist()
            b.ret()
            return k
        self._prologue()
        self._mainloop()
        self._drain()
        if spec.splitk > 1:
            last = self._splitk_fixup()
            with b.scf_if(last):
                self._splitk_reduce()
                self._epilogue()
        else:
            self._epilogue()
        self._warm_consume()
        b.ret()
        return k

    def _rt_params(self) -> None:
        """rt: the N and K kernel arguments (after M; split-K is not supported, so num_tiles = KB = K / 128) and
        every shape-derived SGPR the body uses, computed once at the top level (the K loop does no shape math)."""
        self.N = self.b.param("N", I32)
        self.K = self.b.param("K", I32)
        if self.spec.rtp:
            self._rtp_params()
        if not self._rt_kbranch():  # K branches: each body derives its own (inside its branch)
            self._rt_derive()

    def _rtp_params(self) -> None:
        """rtp=1: the four i32 runtime tuning arguments (right after K) and, at the kernel's top level, the SGPRs the
        body uses (selected against the compiled values; unused arguments are ignored): _rtG = G > 0 ? G : persist
        (persistent kernels), _rtGM = GM > 0 ? GM : group_m, _rtR1 = R1 (mixed; < 0: the rule), _rtKR = KR < 0 ? krot :
        KR (pp8n built with krot != 0)."""
        b, c, spec = self.b, self.c32, self.spec
        arg = {nm: b.param(nm, I32) for nm in RTP_PARAMS}
        use = self._RTP_USE
        if "G" in use and spec.persist:
            self._rtG = self.s(b.select(b.cmp_gt(arg["G"], c(0)), arg["G"], c(spec.persist)))
        if "GM" in use and not self.hn1 and not spec.rt_kb & 8:  # rt_lean 1: one N tile, every group order is the
            # linear order; rt_kb bit 8: only the runtime-K body reads GM, it selects it inside its K branch
            self._rtGM = self.s(b.select(b.cmp_gt(arg["GM"], c(0)), arg["GM"], c(int(self.p["group_m"]))))
        if "R1" in use and spec.mixed:
            self._rtR1 = arg["R1"]
        if "KR" in use and spec.pipeline == "pp8n" and spec.krot:
            self._rtKR = self.s(b.select(b.cmp_lt(arg["KR"], c(0)), c(spec.krot), arg["KR"]))

    def _gstride(self) -> Value:
        """The persistent grid stride: the compiled persist, or (rtp) the G argument's SGPR."""
        g = getattr(self, "_rtG", None)
        return g if g is not None else self.c32(self.spec.persist)

    def _gm(self):
        """group_m of the tile order: the compiled int, or (rtp) the GM argument's SGPR."""
        g = getattr(self, "_rtGM", None)
        return g if g is not None else int(self.p["group_m"])

    def _rt_kbranch(self) -> bool:
        """rt pp8 with persist_mode "stream" / "tile", or non-persistent with rt_kb: a top-level K branch picks the
        body (see _build_rt_kbranch / _build_rt_kb_np)."""
        s = self.spec
        if bool(s.rt) and s.pipeline == "pp8" and not s.persist and s.rt_kb:
            return True
        return bool(s.rt) and s.pipeline == "pp8" and bool(s.persist) and s.persist_mode != "loop" and not s.mixed

    def _build_rt_kb_np(self) -> None:
        """rt, non-persistent, rt_kb: one uniform SALU branch on the K argument at the top level selects the body:
        K = 256 (bit 1): the spec's K = 256 body (k256 "straight": one straight trip; bit 4: without the past-K DMAs,
        the next trip's reads and with one vmcnt(0) wait) with K compiled in; K = 512 (bit 2): the body with K
        compiled in; any other K: the runtime-K body of the rt=1 kernel. N stays a runtime argument; the bodies share
        the LDS allocation and the launch geometry (one work-group per tile)."""
        b, c, spec = self.b, self.c32, self.spec
        self._lds_pre = self._alloc_lds()

        # bit 8: the K bodies are built without the GM SGPR (the compiled group order; _rtp_params selects none);
        # the runtime-K body selects GM inside its branch, so no GM kernarg load precedes the K test
        gm_np = spec.rtp and spec.rt_kb & 8 and "GM" in self._RTP_USE and not self.hn1

        def body(k):
            if gm_np and k is None:
                gm = b._param_values["GM"]
                self._rtGM = self.s(b.select(b.cmp_gt(gm, c(0)), gm, c(int(self.p["group_m"]))))
            o = self._sub(spec, k=k)
            if gm_np:
                self.__dict__.pop("_rtGM", None)
            o._setup()
            if k is not None:
                o._full_offsets()
                if k == 2 * TILE_K and spec.rt_kb & 4:
                    o._ev_override = o._one_trip_events()
                    o._vtrips = 1
            o._prologue()
            o._mainloop()
            o._drain()
            o._epilogue()

        small = [k for bit, k in ((1, 2 * TILE_K), (2, 4 * TILE_K)) if spec.rt_kb & bit]

        def chain(ks):
            if not ks:
                body(None)
                return
            br = b.scf_if_else(b.cmp_eq(self.K, c(ks[0])))
            with br as (then_ctx, else_ctx):
                with then_ctx:
                    body(ks[0])
                with else_ctx:
                    chain(ks[1:])

        chain(small)

    def _one_trip_events(self) -> List[tuple]:
        """rt_kb bit 4: the K = 256 trip without anything of K tiles >= 2: no k + 2 DMAs (nor the A-bottom DMA of tile
        2, nor its preshuffled-B descriptor), no B-left read of tile 2; tick 0's wait waits for every load, tick 1 has
        none (verified with one trip)."""
        out = []
        for e in self._trip_events_base():
            k = e[0]
            if k == "dma" and e[4] + e[3] >= 2 or k == "brsrc" or (k == "rdB" and e[3] + e[2] >= 2):
                continue
            if k == "wait":
                if e[2] == 0:
                    out.append(("wait", 0, 0))
                continue
            out.append(e)
        return out

    def _build_rt_kbranch(self) -> None:
        """rt, persist_mode "stream" / "tile": one uniform SALU branch on the K argument at the top level (outside
        every loop) selects the persistent body: K > 512: the runtime-K loop body (persist_mode="loop", the same body
        as the rt loop kernel); K = 256: the spec's K = 256 body (stream / tile) with K compiled in; K = 512: the loop
        body with K compiled in (no looped trip). N stays a runtime argument in every body; the bodies share the LDS
        allocation and the launch geometry (grid min(tiles, persist))."""
        b, c, spec = self.b, self.c32, self.spec
        if not spec.persist:
            self._build_rt_kb_np()
            return
        self._lds_pre = self._alloc_lds()
        loop = replace(spec, persist_mode="loop")
        big = b.scf_if_else(b.cmp_gt(self.K, c(4 * TILE_K)))
        with big as (then_ctx, else_ctx):
            with then_ctx:
                o = self._sub(loop)
                o._setup()
                o._persist_loop()
            with else_ctx:
                small = b.scf_if_else(b.cmp_eq(self.K, c(2 * TILE_K)))
                with small as (k256_ctx, k512_ctx):
                    with k256_ctx:
                        o = self._sub(spec, k=2 * TILE_K)
                        o._setup()
                        o._full_offsets()
                        if spec.persist_mode == "stream":
                            o._persist_stream()
                        else:
                            o._persist()
                    with k512_ctx:
                        o = self._sub(loop, k=4 * TILE_K)
                        o._setup()
                        o._full_offsets()
                        o._persist_loop()

    def _rt_derive(self) -> None:
        """rt: the shape-derived SGPRs of this body from ``self.N`` / ``self.K`` (at the current insertion point)."""
        b, c = self.b, self.c32
        if isinstance(self.K, int):  # a K = 256 / 512 branch of the rt kernel: K compiled in, N runtime
            self.KB = self.num_tiles = self.K // TILE_K
            self._kbr = True
            self._hoisting = True
            self.mulv(self.ceil_div(self.N, 128), self.KB * 4)  # B-scale bytes
            if self.hn1:  # one N tile: no tile-order division
                self._magic = {}
                self._hoisting = False
                return
            npn = self.ceil_div(self.N, self.tn)
            if not isinstance(self._gm(), int):  # rtp: the general group order's multipliers (see _rtp_group_hoist)
                self._magic = {}
                self._rtp_group_hoist()
                self._hoisting = False
                return
            self._magic = {id(npn): self._magic_of(npn)}  # the tile order's divisions by the runtime N-tile count
            if int(self.p["group_m"]) > 1 and self.spec.order == "m":
                nig = self.mulc(npn, int(self.p["group_m"]))
                self._magic[id(nig)] = self._magic_of(nig)
            self._hoisting = False
            return
        self.KB = self.num_tiles = self.s(b.lshr(self.K, c(7)))
        self._hoisting = True
        self._inv[("mul", id(self.K), 1)] = self.K
        self.mulc(self.K, 16 if self.spec.preshuffle_b else 1)  # B descriptor bound (past_k_zero)
        self.mulv(self.ceil_div(self.N, 128), self.mulc(self.KB, 4))  # B-scale bytes; right-half scale offset
        self.mulc(self.KB, (self.tn // 128) * 4)  # B-scale row base (sb_load="soff")
        self.mulc(self.KB, self.tn // 128)  # (sb_load="rebase")
        npn = self.ceil_div(self.N, self.tn)
        if self.hn1:  # one N tile: no tile-order multipliers
            pass
        elif not isinstance(self._gm(), int):  # rtp: the general group order's multipliers (see _rtp_group_hoist)
            self._rtp_group_hoist()
        elif int(self.p["group_m"]) > 1 and self.spec.order == "m":
            self.mulc(npn, int(self.p["group_m"]))
        # K-loop bounds: max() with the least valid trip count, so the compiler sees a loop that runs at least once
        # (no zero-trip test in front of it; a do-while loop keeps its invariant constants out of the body)
        if self.spec.persist:  # loop mode (K >= 768): the mid loop c(2) .. KB - 2, the last trip at KB - 2
            self.nt_m2 = self.s(b.sub(self.num_tiles, c(2)))
            self.k_ub = self.s(b.smax(self.nt_m2, c(4)))
        else:  # K >= 256
            self.k_ub = self.s(b.smax(self.num_tiles, c(2)))
        self._hoisting = False

    def _full_offsets(self) -> None:
        """rt K branch, whole-tile C stores: the lane offset (rit N + lane_col) 2 of the staged rows of pair 0 / 1
        (rit = 4 wave + 2 pair + lane / 32, lane_col = 8 (lane % 32)) and the row offsets row0 N 2 (SGPRs), at the
        body's top level (outside the tile loop)."""
        b, c = self.b, self.c32
        lane_col = b.mul(b.land(self.lane, c(31)), c(8))
        self._full_base = []
        for pair in range(2):
            rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), b.lshr(self.lane, c(5)))
            self._full_base.append(b.mul(b.add(b.mul(rit, self.N), lane_col), c(2)))
        self._full_soff = {row0: self.s(b.mul(self.N, c(row0 * 2))) if row0 else c(0)
                           for row0 in range(0, self.tm, C_ROWS_PER_TILE)}

    def _magic_of(self, d: Value) -> Value:
        """rt K branch: the multiplier m = (2^31 - 1) // d + 1 of the uniform division by ``d`` >= 1 (once, at the
        body's top level)."""
        b, c = self.b, self.c32
        return self.s(b.add(b.div(c(0x7FFFFFFF), d), c(1)))

    def _divmod(self, n: Value, d: Value) -> Optional[Tuple[Value, Value]]:
        """rt K branch: (n // d, n % d) for 0 <= n < 2^31 with SALU ops from the hoisted multiplier of ``d`` (None:
        no multiplier, the caller divides): q = mulhi(2 n, m) is n // d or one more (m d - 2^31 in [0, d)), fixed
        by the sign of n - q d."""
        m = getattr(self, "_magic", {}).get(id(d))
        if m is None:
            return None
        return self._divmod_m(n, d, m)

    def _rtp_group_hoist(self) -> None:
        """rtp, runtime GM (spec.order "m", not mixed: the part maps divide per tile): the group order's divisions as
        multiplies by multipliers computed once here (top level of the body, _hoisting): npn GM (a group's tiles),
        GM and the last group's row count last = (npm - 1) % GM + 1 (npm = ceil(M / tm), kept as the SGPR _npm_h that
        _pids then uses): every group but the last has GM rows, so the per-tile divisor of the group's row count is
        GM or last, and its multiplier one select."""
        if self.spec.order != "m" or self.spec.mixed or getattr(self, "_mixed_body", False):
            return
        b, c = self.b, self.c32
        gm = self._gm()
        if not hasattr(self, "_magic"):
            self._magic = {}
        nig = self.mulv(self.ceil_div(self.N, self.tn), gm)
        self._magic[id(nig)] = self._magic_of(nig)
        self._npm_h = self.s(b.lshr(b.add(self.M, c(self.tm - 1)), c(self.tm.bit_length() - 1)))
        m_gm = self._magic_of(gm)
        last = self.s(b.add(self._divmod_m(self.s(b.sub(self._npm_h, c(1))), gm, m_gm)[1], c(1)))
        self._gsm_magic = (m_gm, self._magic_of(last))

    def _divmod_m(self, n: Value, d: Value, m: Value) -> Tuple[Value, Value]:
        """(n // d, n % d) for 0 <= n < 2^31, d >= 1 from the multiplier m = (2^31 - 1) // d + 1 (see _divmod)."""
        b, c = self.b, self.c32
        q = self.s(b.umul_hi_i32(b.shl(n, c(1)), m))
        r = self.s(b.sub(n, b.mul(q, d)))
        neg = b.cmp_lt(r, c(0))
        return self.s(b.select(neg, b.sub(q, c(1)), q)), self.s(b.select(neg, b.add(r, d), r))

    def _body(self) -> None:
        self._setup()
        self._prologue()
        self._mainloop()
        self._drain()
        self._epilogue()

    def _build_tail(self) -> None:
        """tail="halfm": work-groups [0, dp) run full 256 x 256 tiles in the usual order (dp = the whole waves of
        tiles); the rest run the remaining tiles as 128-row halves (work-group dp + 2 j + h: half h of tile dp + j),
        the bottom-quadrant-free body. Both bodies share the kernel arguments; their LDS lifetimes do not overlap."""
        b, spec, c = self.b, self.spec, self.c32
        tm = TILE_M
        npm = self.s(b.div(b.add(self.M, c(tm - 1)), c(tm)))
        npn_i = -(-self.N // self.tn)
        t = self.s(b.mul(npm, c(npn_i)))
        dp = self.s(b.mul(b.div(t, c(spec.tail_cus)), c(spec.tail_cus)))
        bid = self.s(b.block_id_x())
        shared = ("pa", "pb", "pc", "psa", "psb", "M")
        with b.scf_if(b.cmp_lt(bid, dp)):
            full = _PP8(replace(spec, tail="none"))
            full.b = b
            for nm in shared:
                setattr(full, nm, getattr(self, nm))
            full.grid_override = dp
            full._body()
        with b.scf_if(b.cmp_ge(bid, dp)):
            half = _PP8(replace(spec, tail="none", half_m=1))
            half.b = b
            for nm in shared:
                setattr(half, nm, getattr(self, nm))
            j = self.s(b.sub(bid, dp))
            tile = self.s(b.add(dp, b.lshr(j, c(1))))
            # the tile's (pid_m, pid_n) in the full-tile order (group_m as for the full tiles, no XCD remap)
            g = int(self.p["group_m"])
            if g == 1:
                pm = self.s(b.div(tile, c(npn_i)))
                pn = self.s(b.mod(tile, c(npn_i)))
            else:
                nig = c(g * npn_i)
                gid = self.s(b.div(tile, nig))
                first = self.s(b.mul(gid, c(g)))
                rem = self.s(b.sub(npm, first))
                gsm = self.s(b.select(b.cmp_lt(rem, c(g)), rem, c(g)))
                r = self.s(b.mod(tile, nig))
                pm = self.s(b.add(first, b.mod(r, gsm)))
                pn = self.s(b.div(r, gsm))
            half.pid_override = (self.s(b.add(b.mul(pm, c(2)), b.land(j, c(1)))), pn)
            half._body()

    # ---------------------------------------------------------------- mixed-tile grid
    def _build_mixed(self) -> None:
        """mixed: the parts of :func:`mixed_parts` in one launch. persist=0: work-group ids [0, F) run the full body
        (part "full"), the rest the narrow body (parts "strip", "rows"). persist=G (loop mode): work-groups with an id
        below F walk the full tiles (the loop pipeline; the next tile past F gets zero-size descriptors), then every
        work-group walks the narrow tiles at linear positions F + j: work-group w takes the positions p = w (mod G)
        past F, so the work-groups with one full tile fewer take the first narrow tiles. One non-persistent narrow
        body per tile (the pipeline does not cross a body change). Both bodies share the LDS allocation."""
        b, c, spec = self.b, self.c32, self.spec
        self._lds_pre = self._alloc_lds()
        parts, nf, total = self._mixed_geo()
        bid = self.s(b.block_id_x())
        if not spec.persist:
            with b.scf_if(b.cmp_lt(bid, nf)):
                full = self._sub(_mixed_sub(spec, "full"))
                full.part_map = full._part_map(parts[:1], 0)
                full._body()
            with b.scf_if(b.cmp_ge(bid, nf)):
                nar = self._sub(_mixed_sub(spec, "narrow"))
                nar.part_map = nar._part_map(parts[1:], nf)
                nar._body()
            return
        self.part_map = self._part_map(parts[:1], 0)
        with b.scf_if(b.cmp_lt(bid, nf)):
            self._setup()
            self._persist_loop()
        g = spec.persist
        # the first position past the full tiles that this work-group owns: bid + G ceil(max(F - bid, 0) / G)
        if getattr(self, "_rtG", None) is not None or g & (g - 1):  # rtp G / not a power of two: one division
            G = self._gstride()
            nfull = self.s(b.div(b.add(self.smax0(b.sub(nf, bid)), b.sub(G, c(1))), G))
            start = self.s(b.add(bid, b.mul(nfull, G)))
        else:
            lg = g.bit_length() - 1
            nfull = b.lshr(b.add(self.smax0(b.sub(nf, bid)), c(g - 1)), c(lg))
            start = self.s(b.add(bid, b.shl(nfull, c(lg))))
            G = None
        nar = self._sub(_mixed_sub(spec, "narrow"))
        nar.part_map = nar._part_map(parts[1:], nf)
        nar._setup_lanes()
        nar.pid_m = c(0)  # sa_layout="mk": the lane's scale offset is rebuilt per tile (_tile_vals)
        nar._setup_rsrc()
        nar._setup_static()
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)  # the full part's zero-size next-tile DMAs and C stores
        with b.scf_for(start, total, c(g) if G is None else G, iv_name="nt") as p:
            b.s_waitcnt(lgkmcnt=0)  # every wave's LDS reads of the previous tile done before this tile's DMAs
            b.s_barrier_bare()
            nar._tile_vals(nar.s(b.sub(p, nf)))
            nar._prologue()
            nar._mainloop()
            nar._drain()
            nar._epilogue()

    def _sub(self, spec: Fp8BsSpec, k: Optional[int] = None) -> "_PP8":
        """A body of this (mixed / rt K-branch) kernel: shared builder, kernel arguments and LDS; rt: its shape SGPRs
        are derived at the current insertion point (outside its K loops); ``k``: K compiled into the body (a K
        branch of an rt kernel)."""
        o = _PP8(spec)
        o.b = self.b
        for nm in ("pa", "pb", "pc", "psa", "psb", "M", "_lds_pre"):
            setattr(o, nm, getattr(self, nm))
        if spec.rtp:  # the runtime tuning SGPRs (a mixed narrow body is rtp=0: compiled group order, non-persistent)
            for nm in ("_rtG", "_rtGM"):
                if hasattr(self, nm):
                    setattr(o, nm, getattr(self, nm))
            o._mixed_body = bool(self.spec.mixed)  # a mixed body's tile order runs over its parts (no hoisted npm)
        if spec.rt:
            o.N, o.K = self.N, (self.K if k is None else k)
            o._rt_derive()
        return o

    def _mixed_geo(self) -> Tuple[List[Dict[str, object]], Value, Value]:
        """mixed: the parts of :func:`mixed_parts` as SGPRs (int where compile-time) at the kernel's top level:
        ([{rows, cols, tiles, m0, n0}], full tiles F, all tiles)."""
        b, c, spec = self.b, self.c32, self.spec
        tmn, tnn = MIXED_TILE[spec.mixed_narrow]
        sr = TILE_M // tmn
        N = self.N
        rt = not isinstance(N, int)

        def sub(x, y):
            return x - y if isinstance(x, int) and isinstance(y, int) else self.s(b.sub(c(x), c(y)))

        mt = self.s(b.lshr(b.add(self.M, c(TILE_M - 1)), c(8)))
        ntf, ntn = self.ceil_div(N, TILE_N), self.ceil_div(N, tnn)
        cus = spec.mixed_cus
        if spec.mixed_rows == "rounds":
            r1 = self.s(b.div(b.mul(b.div(b.mul(mt, c(ntf)), c(cus)), c(cus)), c(ntf)))
        elif spec.mixed_rows == "fit":
            nr = self.s(b.div(c(cus), b.mul(ntn, c(sr)))) if rt else cus // (sr * ntn)
            r1 = self.s(b.smax(b.sub(mt, c(nr)), c(0)))
        else:
            r1 = mt
        if spec.mixed_off:
            r1 = self.s(b.smax(b.add(r1, c(spec.mixed_off)), c(0)))
            if spec.mixed_off > 0:
                r1 = self.s(b.smin(r1, mt))
        if getattr(self, "_rtR1", None) is not None:  # rtp: R1 >= 0 overrides the rule (clamped to [0, mt])
            r1 = self.s(b.select(b.cmp_lt(self._rtR1, c(0)), c(r1), b.smin(self._rtR1, mt)))
        cf = (self.s(b.lshr(N, c(8))) if rt else N // TILE_N) if spec.mixed_cols else ntf
        r1n = r1 if sr == 1 else self.s(b.shl(r1, c(1)))  # r1 in narrow tile rows
        rows_n = self.s(b.lshr(b.add(self.M, c(tmn - 1)), c(tmn.bit_length() - 1)))
        parts = [dict(rows=r1, cols=cf, m0=0, n0=0)]
        if spec.mixed_cols:
            cf2 = self.s(b.shl(cf, c(1))) if rt else 2 * cf  # the strip's first column in 128-column tiles
            parts.append(dict(rows=r1n, cols=sub(ntn, cf2), m0=0, n0=cf2))
        parts.append(dict(rows=sub(rows_n, r1n), cols=ntn, m0=r1n, n0=0))
        total = None
        for p in parts:
            p["tiles"] = self.mulv(p["rows"], p["cols"])
            total = p["tiles"] if total is None else self.s(b.add(c(total), c(p["tiles"])))
        return parts, c(parts[0]["tiles"]), total

    def _part_map(self, parts: List[Dict[str, object]], base) -> Callable[[Optional[Value]], Tuple[Value, Value]]:
        """mixed: the pid map of this body's parts (consecutive in the linear order; ``base`` = the id of the first
        part's first tile): ``lin`` (the index within this body's tiles; None: block id - base) -> (pid_m, pid_n) in
        this body's tile units. The part is selected without a branch, then the part's own XCD remap and group order
        run over its tiles."""
        b, c = self.b, self.c32
        g = self._gm()
        self.ntiles = c(parts[0]["tiles"]) if len(parts) == 1 else self.s(b.add(c(parts[0]["tiles"]),
                                                                               c(parts[1]["tiles"])))

        def pos(v):  # an empty part's grid is clamped to 1 (its map is never used)
            return max(v, 1) if isinstance(v, int) else self.s(b.smax(v, c(1)))

        def fn(lin):
            j = lin if lin is not None else (b.block_id_x() if isinstance(base, int) and base == 0 else
                                             self.s(b.sub(b.block_id_x(), base)))
            p0 = parts[0]
            q = dict(p0)
            if len(parts) == 2:
                p1 = parts[1]
                second = b.cmp_ge(j, c(p0["tiles"]))
                j = self.s(b.select(second, b.sub(j, c(p0["tiles"])), j))
                for k in ("rows", "cols", "tiles", "m0", "n0"):
                    if not (isinstance(p0[k], int) and isinstance(p1[k], int) and p0[k] == p1[k]):
                        q[k] = self.s(b.select(second, c(p1[k]), c(p0[k])))
            npm, npn = pos(q["rows"]), pos(q["cols"])
            pid = self._xcd(j, c(q["tiles"])) if self.spec.xcd_remap else j
            pm, pn = self._group(pid, c(npm), c(npn), npn, g)
            if not (isinstance(q["m0"], int) and q["m0"] == 0):
                pm = self.s(b.add(pm, c(q["m0"])))
            if not (isinstance(q["n0"], int) and q["n0"] == 0):
                pn = self.s(b.add(pn, c(q["n0"])))
            return pm, pn

        return fn

    # ---------------------------------------------------------------- setup
    def _pids(self, lin: Optional[Value] = None) -> Tuple[Value, Value]:
        b, spec = self.b, self.spec
        c = self.c32
        if getattr(self, "pid_override", None) is not None:
            return self.pid_override
        if getattr(self, "part_map", None) is not None:  # mixed: the part's own map
            return self.part_map(lin)
        npm = getattr(self, "_npm_h", None)  # rtp runtime GM: hoisted (_rtp_group_hoist)
        if npm is None:
            npm = self.s(b.div(b.add(self.M, c(self.tm - 1)), c(self.tm)))
        npn_i = 1 if self.hn1 else self.ceil_div(self.N, self.tn)
        npn = c(npn_i)
        grid = npm if self.hn1 else self.s(b.mul(npm, npn))
        if self.S > 1:
            grid = self.s(b.mul(grid, c(self.S)))
        if getattr(self, "grid_override", None) is not None:
            grid = self.grid_override
        self.ntiles = grid
        pid = b.block_id_x() if lin is None else lin
        if spec.xcd_remap:
            pid = self._xcd(pid, grid)
        if self.S > 1:  # the S splits of a tile are consecutive linear ids (same XCD chunk where possible)
            self.split = self.s(b.mod(pid, c(self.S)))
            pid = self.s(b.div(pid, c(self.S)))
            self.tile_id = pid
        return self._group(pid, npm, npn, npn_i, self._gm())

    def _xcd(self, pid: Value, grid: Value) -> Value:
        """The 8-XCD contiguous-chunk remap of linear id ``pid`` over ``grid`` ids."""
        b, c = self.b, self.c32
        ppx = self.s(b.div(b.add(grid, c(7)), c(8)))
        tall = self.s(b.mod(grid, c(8)))
        tall = self.s(b.select(b.cmp_eq(tall, c(0)), c(8), tall))
        xcd = self.s(b.mod(pid, c(8)))
        loc = self.s(b.div(pid, c(8)))
        p_tall = b.add(b.mul(xcd, ppx), loc)
        p_short = b.add(b.add(b.mul(tall, ppx), b.mul(b.sub(xcd, tall), b.sub(ppx, c(1)))), loc)
        return self.s(b.select(b.cmp_lt(xcd, tall), p_tall, p_short))

    def _group(self, pid: Value, npm: Value, npn: Value, npn_i, g) -> Tuple[Value, Value]:
        """(pid_m, pid_n) of linear id ``pid`` on an npm x npn tile grid in the group order (group_m g, spec.order;
        ``npn_i``: npn as an int when compile-time; g: an int, or (rtp) an SGPR >= 1: the general group formula,
        a correct cover for any g >= 1)."""
        b, spec, c = self.b, self.spec, self.c32
        if self.hn1:  # one N tile: every group order (any g, either order) maps pid to (pid, 0)
            return pid, c(0)
        if spec.order == "n":  # groups of g columns; rows sweep (npm is runtime, so the group width is static)
            nig = self.s(b.mul(npm, c(g)))
            gid = self.s(b.div(pid, nig))
            first = self.s(b.mul(gid, c(g)))
            gsn = self.s(b.select(b.cmp_lt(b.sub(npn, first), c(g)), b.sub(npn, first), c(g)))
            r = self.s(b.mod(pid, nig))
            return self.s(b.div(r, gsn)), self.s(b.add(first, b.mod(r, gsn)))
        if isinstance(g, int) and g == 1:
            qr = self._divmod(pid, npn)
            if qr is not None:  # rt K branch
                return qr
            pid_m = self.s(b.div(pid, npn))
            pid_n = self.s(b.mod(pid, npn))
        else:
            nig = c(self.mulc(npn_i, g) if isinstance(g, int) else self.mulv(npn_i, g))
            qr = self._divmod(pid, nig)
            gid = self.s(b.div(pid, nig)) if qr is None else qr[0]
            first = self.s(b.mul(gid, c(g)))
            rem = self.s(b.sub(npm, first))
            gm_magic = getattr(self, "_gsm_magic", None)
            if gm_magic is not None and not isinstance(g, int) and npm is getattr(self, "_npm_h", None):
                # rtp: the group's row count is GM or (last group) last = rem: its hoisted multiplier by one select
                part = b.cmp_lt(rem, g)
                gsm = self.s(b.select(part, rem, g))
                r = self.s(b.mod(pid, nig)) if qr is None else qr[1]
                q, rr = self._divmod_m(r, gsm, self.s(b.select(part, gm_magic[1], gm_magic[0])))
                return self.s(b.add(first, rr)), q
            gsm = self.s(b.select(b.cmp_lt(rem, c(g)), rem, c(g)))
            r = self.s(b.mod(pid, nig)) if qr is None else qr[1]
            pid_m = self.s(b.add(first, b.mod(r, gsm)))
            pid_n = self.s(b.div(r, gsm))
        return pid_m, pid_n

    def _setup(self) -> None:
        self._setup_lanes()
        self._tile_vals(None)
        self._setup_rsrc()
        self._setup_static()
        self._warm_touch()

    def _setup_lanes(self) -> None:
        b, c = self.b, self.c32
        self.tid = b.thread_id_x()
        self.wave = self.s(b.lshr(self.tid, c(6)))
        self.lane = b.land(self.tid, c(63))
        self.wave_m = self.s(b.lshr(self.wave, c(2)))
        self.wave_n = self.s(b.land(self.wave, c(3)))

    def _setup_rsrc(self) -> None:
        """The whole-tensor scale descriptors."""
        b, c = self.b, self.c32
        self.sa_rsrc = b.buffer_rsrc(self.psa, self.s(b.mul(b.mul(self.M, c(self.KB)), c(4))))
        self.sb_rsrc = b.buffer_rsrc(self.psb, c(self.mulv(self.ceil_div(self.N, 128), self.mulc(self.KB, 4))))

    def _alloc_lds(self) -> Tuple[Dict[str, Value], List[Value]]:
        b = self.b
        tile = (lds_bytes(self.spec) - 4096) // 8
        return ({nm: b.smem_alloc(I32, [tile // 4], name_hint=nm) for nm in _LDS_NAMES},
                [b.smem_alloc(F32, [512], name_hint=f"sa{i}") for i in range(2)])

    def _warm_touch(self) -> None:
        """``warm``: one dword load per 128-byte line of the tile's A / B rows (whole K), live until the end."""
        spec = self.spec
        self._touch = []
        if not spec.warm:
            return
        b, c = self.b, self.c32
        off = b.mul(self.tid, c(spec.warm_stride))
        step = 512 * spec.warm_stride
        left = spec.warm_cap
        regions = []
        if spec.warm in (1, 3):
            regions.append((self.a_tile, self.a_nbytes, self.tm * self.K))
        if spec.warm in (1, 2):
            regions.append((self.b_tile, self.b_nbytes, self.tn * self.K))
        for base, nbytes, size in regions:
            rs = b.buffer_rsrc(base, nbytes)
            n = min(-(-size // step), left)
            for i in range(n):
                self._touch.append(b.buffer_load_vN(rs, b.add(off, c(i * step)), c(0), I32, 1))
            left -= n

    def _warm_consume(self) -> None:
        if not getattr(self, "_touch", None):
            return
        b = self.b
        acc = b.vec_extract(self._touch[0], 0)
        for v in self._touch[1:]:
            acc = b.lor(acc, b.vec_extract(v, 0))
        rs = b.buffer_rsrc(self.pa, self.c32(0))
        b.buffer_store_vN(rs, self.c32(0x7FFFFFF0), self.c32(0), b.vec_pack([acc], I32))

    def _tile_vals(self, lin: Optional[Value], pids: Optional[Tuple[Value, Value]] = None) -> None:
        """Every tile-dependent value: the tile's (pid_m, pid_n) from the linear id ``lin`` (None: the block id; or
        ``pids``, already computed) and its A / B / C bases, row counts and descriptor sizes."""
        b, spec = self.b, self.spec
        c = self.c32
        K, N = self.K, self.N
        self.__dict__.pop("_sb_row_rsrc", None)  # sb_load="soff": the tile row's descriptor is rebuilt per tile
        self.pid_m, self.pid_n = self._pids(lin) if pids is None else pids
        if self.S > 1:
            self.k0 = self.s(b.mul(self.split, c(self.num_tiles)))
            self.k_end = self.s(b.mul(b.add(self.k0, c(self.num_tiles)), c(TILE_K)))
        self.a_rows_left = self.s(b.sub(self.M, b.mul(self.pid_m, c(self.tm))))
        self.b_rows_left = N if self.hn1 else self.s(b.sub(c(N), b.mul(self.pid_n, c(self.tn))))
        a_rows = self.s(self.smin(self.a_rows_left, self.tm))
        b_rows = self.s(self.smin(self.b_rows_left, self.tn))
        self.a_rows, self.b_rows = a_rows, b_rows
        self.a_nbytes = self.s(b.mul(a_rows, c(K)))
        self.b_nbytes = self.s(b.mul(b_rows, c(K)))
        if isinstance(K, int):
            self.a_tile = b.global_ptr_add(self.pa, b.mul(b.zext(self.pid_m, I64), b.const_i64(self.tm * K)))
            self.b_tile = b.global_ptr_add(self.pb, b.mul(b.zext(self.pid_n, I64), b.const_i64(self.tn * K)))
        else:  # rt: 64-bit row offsets from the runtime K
            self.a_tile = b.global_ptr_add(self.pa, b.mul(b.zext(self.s(b.mul(self.pid_m, c(self.tm))), I64),
                                                          b.zext(K, I64)))
            self.b_tile = self.pb if self.hn1 else b.global_ptr_add(
                self.pb, b.mul(b.zext(self.s(b.mul(self.pid_n, c(self.tn))), I64), b.zext(K, I64)))
        if spec.mutant == "same_tile":  # energy probe: every work-group reads tile (0, 0) of A and B (L2-resident)
            self.a_tile, self.b_tile = self.pa, self.pb
        csz = 2
        if isinstance(N, int):
            c_off = b.add(b.mul(b.zext(self.pid_m, I64), b.const_i64(self.tm * N * csz)),
                          b.mul(b.zext(self.pid_n, I64), b.const_i64(self.tn * csz)))
        else:
            c_off = b.mul(b.zext(self.s(b.mul(self.pid_m, c(self.tm * csz))), I64), b.zext(N, I64))
            if not self.hn1:
                c_off = b.add(c_off, b.mul(b.zext(self.pid_n, I64), b.const_i64(self.tn * csz)))
        self.c_tile = b.global_ptr_add(self.pc, c_off)
        self.c_nbytes = self.s(b.mul(b.add(b.mul(b.sub(a_rows, c(1)), c(N)), b_rows), c(csz)))
        if lin is not None and spec.sa_layout == "mk":
            srow = b.land(self.tid, c(TILE_M - 1))
            if spec.sa_pack:
                srow = b.add(b.add(b.lshr(srow, c(3)), b.mul(b.land(srow, c(3)), c(32))),
                             b.mul(b.lshr(b.land(srow, c(7)), c(2)), c(128)))
            self.sa_lane_off = b.mul(b.add(b.mul(self.pid_m, c(self.tm)), srow), c(self.mulc(self.KB, 4)))

    def _setup_static(self) -> None:
        b, spec = self.b, self.spec
        c = self.c32
        K, N = self.K, self.N
        # --- LDS (mixed: allocated once at the kernel's top level, shared by both bodies) ---
        self.lds, self.lds_sa = getattr(self, "_lds_pre", None) or self._alloc_lds()
        names = _LDS_NAMES
        self.a_t = [self.lds["a_t0"], self.lds["a_t1"]]
        self.a_b = [self.lds["a_b0"], self.lds["a_b1"]]
        self.b_l = [self.lds["b_l0"], self.lds["b_l1"]]
        self.b_r = [self.lds["b_r0"], self.lds["b_r1"]]
        self.c_slots = [self.lds[nm] for nm in names]
        # --- per-lane DMA source offsets (plain layout: A and B) ---
        lane_row = b.lshr(self.tid, c(3))  # 0..63
        lane_k = b.mul(b.land(self.tid, c(7)), c(16))
        local_row = b.add(b.mul(b.land(lane_row, c(7)), c(BLOCK_M // 8)), b.lshr(lane_row, c(3)))
        lane_src = b.add(b.mul(local_row, c(K)), lane_k)
        self.src_off = [[b.add(lane_src, c(self.mulc(K, half * BLOCK_M + chunk * 8))) for chunk in range(2)]
                        for half in range(2)]
        self.dst_stride = 4 * ROW16  # rows + 64 in the write layout
        w = self.wave
        self.a_wave_off = self.s(b.add(b.mul(b.land(w, c(1)), c(A_GROUP)), b.mul(b.lshr(w, c(1)), c(ROW16))))
        if spec.preshuffle_b:
            sv = b.add(b.add(b.mul(b.lshr(w, c(1)), c(self.mulc(K, 16))), b.mul(b.land(w, c(1)), c(1024))),
                       b.mul(self.lane, c(16)))
            self.ps_src = [[b.add(sv, c(self.mulc(K, q * BLOCK_N + ch * 64))) for ch in range(2)] for q in range(2)]
            self.ps_lds_off = self.s(b.mul(w, c(1024)))
        # scale A source / destination
        self.sa_dst_off = self.s(b.mul(self.wave, c(256)))  # tid * 4, wave-uniform base
        srow = b.land(self.tid, c(TILE_M - 1))
        if spec.sa_pack:  # LDS position p holds row (p // 8) + 32 (p % 4) + 128 ((p % 8) // 4)
            srow = b.add(b.add(b.lshr(srow, c(3)), b.mul(b.land(srow, c(3)), c(32))),
                         b.mul(b.lshr(b.land(srow, c(7)), c(2)), c(128)))
        if spec.sa_layout == "km":
            self.sa_lane_off = b.mul(srow, c(4))
        else:  # [M, KB]: row-major, one dword per row per K tile
            self.sa_lane_off = b.mul(b.add(b.mul(self.pid_m, c(self.tm)), srow), c(self.mulc(self.KB, 4)))
        # --- LDS read offsets for this lane (dword indices; per-tile constants fold into the ds_read offset) ---
        lane = self.lane
        l16 = b.land(lane, c(15))
        lg = b.lshr(lane, c(4))
        # padded layout: row g, byte k -> (g//16)*128 + (g%2)*1040 + ((g%16)//2)*2112 + k
        rd_row = b.add(b.add(b.mul(b.land(l16, c(1)), c(A_GROUP)), b.mul(b.lshr(l16, c(1)), c(ROW16))),
                       b.mul(lg, c(32)))
        self.a_rd = b.lshr(b.add(rd_row, b.mul(self.wave_m, c(128))), c(2))
        if spec.preshuffle_b:  # n, k -> (n%16)*16 + (n//16)*2048 + (k%16) + (k//16)*256
            self.b_rd = b.lshr(b.add(b.add(b.mul(l16, c(16)), b.mul(lg, c(512))), b.mul(self.wave_n, c(2048))), c(2))
        else:
            self.b_rd = b.lshr(b.add(rd_row, b.mul(self.wave_n, c(128))), c(2))
        # scale A LDS read index (floats): copy wave_m, rows wave_m*16 + l16 (+ 32 j, + 128 bottom)
        self.sa_rd_base = b.add(b.mul(self.wave_m, c(TILE_M + 16)), l16)
        if spec.sa_pack:  # copy wave_m at wave_m * 256, the lane's 8 scales at (wave_m * 16 + l16) * 8
            self.sa_rd_base = b.add(b.mul(self.wave_m, c(TILE_M + 128)), b.mul(l16, c(8)))

    # ---------------------------------------------------------------- DMA
    def _kk(self, ki: Value) -> Value:
        """The absolute K tile of this split's tile ``ki``."""
        return self.s(self.b.add(ki, self.k0)) if self.S > 1 else ki

    def _dma_rsrc(self, base: Value, nbytes: Value, byte_off: Value, k_end) -> Value:
        b = self.b
        ptr = b.global_ptr_add(base, b.zext(byte_off, I64))
        if self.spec.rt and self.p["past_k_zero"]:  # (non-persistent) below k_end, nbytes = rows x K > byte_off
            if self.spec.rt_lean & 4 and getattr(self, "_kpro", False):  # prologue K tiles 0 / 1: K >= 256
                return b.buffer_rsrc(ptr, self.s(b.sub(nbytes, byte_off)))
            return b.buffer_rsrc(ptr, self.s(b.select(b.cmp_lt(byte_off, self.c32(k_end)), b.sub(nbytes, byte_off),
                                                      self.c32(0))))
        rem = self.s(b.sub(nbytes, byte_off) if self._in_k else self.smax0(b.sub(nbytes, byte_off)))
        if self.S > 1:  # split-K: the prefetch past the split's last tile reads nothing
            rem = self.s(b.select(b.cmp_lt(byte_off, k_end), rem, self.c32(0)))
        elif k_end is not None and self.p["past_k_zero"]:
            rem = self.s(b.select(b.cmp_lt(byte_off, self.c32(k_end)), rem, self.c32(0)))
        return b.buffer_rsrc(ptr, rem)

    def _a_rsrc(self, ki: Value) -> Value:
        off = self.s(self.b.mul(self._kk(ki), self.c32(TILE_K)))
        return self._dma_rsrc(self.a_tile, self.a_nbytes, off, self.k_end if self.S > 1 else self.K)

    def _b_rsrc(self, ki: Value) -> Value:
        f = 16 if self.spec.preshuffle_b else 1
        off = self.s(self.b.mul(self._kk(ki), self.c32(TILE_K * f)))
        k_end = self.s(self.b.mul(self.k_end, self.c32(f))) if self.S > 1 else self.mulc(self.K, f)
        return self._dma_rsrc(self.b_tile, self.b_nbytes, off, k_end)

    def _raw_g2s(self, rsrc: Value, smem: Value, half: int, aux: int) -> None:
        b = self.b
        base = b.smem_ptr_add(b.smem_addr_of(smem), b.zext(self.a_wave_off, I64))
        for chunk in range(2):
            dst = b.smem_ptr_add(base, b.const_i64(chunk * self.dst_stride)) if chunk else base
            b.async_buffer_load_lds_addr(rsrc, dst, self.src_off[half][chunk], self.c32(0), 4, aux)

    def _ps_g2s(self, rsrc: Value, smem: Value, quadrant: int, aux: int) -> None:
        b = self.b
        base = b.smem_ptr_add(b.smem_addr_of(smem), b.zext(self.ps_lds_off, I64))
        for ch in range(2):
            dst = b.smem_ptr_add(base, b.const_i64(ch * 8192)) if ch else base
            b.async_buffer_load_lds_addr(rsrc, dst, self.ps_src[quadrant][ch], self.c32(0), 4, aux)

    def _aux_a(self) -> int:
        return CACHE_NT if self.p["nt_a"] else 0

    def _aux_b(self) -> int:
        return CACHE_NT if self.spec.nt_b else 0

    def copy_at(self, idx: int, ki: Value) -> None:
        self._raw_g2s(self._a_rsrc(ki), self.a_t[idx], 0, self._aux_a())

    def copy_ab(self, idx: int, ki: Value) -> None:
        self._raw_g2s(self._a_rsrc(ki), self.a_b[idx], 1, self._aux_a())

    def copy_bl(self, idx: int, ki: Value, rsrc: Optional[Value] = None) -> None:
        rsrc = self._b_rsrc(ki) if rsrc is None else rsrc
        if self.spec.preshuffle_b:
            self._ps_g2s(rsrc, self.b_l[idx], 0, self._aux_b())
        else:
            self._raw_g2s(rsrc, self.b_l[idx], 0, self._aux_b())

    def copy_br(self, idx: int, ki: Value, rsrc: Optional[Value] = None) -> None:
        rsrc = self._b_rsrc(ki) if rsrc is None else rsrc
        if self.spec.preshuffle_b:
            self._ps_g2s(rsrc, self.b_r[idx], 1, self._aux_b())
        else:
            self._raw_g2s(rsrc, self.b_r[idx], 1, self._aux_b())

    def copy_sa(self, idx: int, ki: Value) -> None:
        b, c = self.b, self.c32
        ki = self._kk(ki)
        valid = getattr(self, "tile_valid", None)
        if self.spec.sa_layout == "km":
            off = self.s(b.add(b.mul(self.pid_m, c(self.tm * 4)), b.mul(ki, b.mul(self.M, c(4)))))
            total = self.s(b.mul(b.mul(self.M, c(self.KB)), c(4)))
            ptr = b.global_ptr_add(self.psa, b.zext(off, I64))
            nrec = self.smax0(b.sub(total, off))
            if valid is not None:
                nrec = b.select(valid, nrec, c(0))
            rsrc = b.buffer_rsrc(ptr, self.s(nrec))
            voff = self.sa_lane_off
        else:
            rsrc = self.sa_rsrc
            if valid is not None:
                rsrc = b.buffer_rsrc(self.psa, self.s(b.select(valid, b.mul(b.mul(self.M, c(self.KB)), c(4)), c(0))))
            voff = b.add(self.sa_lane_off, b.mul(ki, c(4)))
        dst = b.smem_ptr_add(b.smem_addr_of(self.lds_sa[idx]), b.zext(self.sa_dst_off, I64))
        b.async_buffer_load_lds_addr(rsrc, dst, voff, c(0), 1, 0)

    # ---------------------------------------------------------------- LDS reads
    def rd_a(self, smem: Value, m_slice: int) -> List[Value]:
        """A fragments of one M slice: two 16-row tiles m = wave_m + 2 (2 m_slice + m0), 8 dwords each."""
        b, c = self.b, self.c32
        out = []
        for m0 in range(2):
            d = (2 * (2 * m_slice + m0)) * 128 // 4
            lo = b.smem_load_vN(smem, b.add(self.a_rd, c(d)), dtype=I32, n=4)
            hi = b.smem_load_vN(smem, b.add(self.a_rd, c(d + 4)), dtype=I32, n=4)
            out.append(b.vec_concat(lo, hi))
        return out

    def rd_b(self, smem: Value) -> List[Value]:
        """B fragments of one N half: two 16-column tiles t = wave_n + 4 n0."""
        b, c = self.b, self.c32
        out = []
        for n0 in range(2):
            if self.spec.preshuffle_b:
                d, h = 4 * n0 * 2048 // 4, 256 // 4
            else:
                d, h = 4 * n0 * 128 // 4, 16 // 4
            lo = b.smem_load_vN(smem, b.add(self.b_rd, c(d)), dtype=I32, n=4)
            hi = b.smem_load_vN(smem, b.add(self.b_rd, c(d + h)), dtype=I32, n=4)
            out.append(b.vec_concat(lo, hi))
        return out

    def rd_sa(self, buf: int, bottom: int, m_slice: int, cache: bool = True) -> List[Value]:
        """The two A scales (m0 = 0, 1) of an M slice, from copy wave_m of the scale row. sa_pack=2: slice 0 reads
        both slices (b128) and keeps slice 1's pair for the slice-1 read of the same buffer and half in the same
        region (else that read loads its own pair)."""
        b, c = self.b, self.c32
        out = []
        if self.spec.sa_pack == 2:
            sa_cache = self.__dict__.setdefault("_sa_cache", {})
            key = (buf, bottom, id(b._region_stack[-1]))
            if m_slice == 0 and cache:
                v = b.smem_load_vN(self.lds_sa[buf], b.add(self.sa_rd_base, c(bottom * 4)), dtype=F32, n=4)
                sa_cache[key] = (b.vec_extract(v, 2), b.vec_extract(v, 3))
                return [b.vec_extract(v, 0), b.vec_extract(v, 1)]
            if m_slice == 1 and key in sa_cache:
                return list(sa_cache.pop(key))
        if self.spec.sa_pack:
            v = b.smem_load_vN(self.lds_sa[buf], b.add(self.sa_rd_base, c(bottom * 4 + 2 * m_slice)), dtype=F32, n=2)
            return [b.vec_extract(v, 0), b.vec_extract(v, 1)]
        for m0 in range(2):
            idx = b.add(self.sa_rd_base, c(bottom * BLOCK_M + (2 * m_slice + m0) * 32))
            out.append(b.vec_extract(b.smem_load_vN(self.lds_sa[buf], idx, dtype=F32, n=1), 0))
        return out

    def _rd_sa_def(self, bottom: int, sl: int, u: int, sa_buf: Dict[Tuple[int, int], List[Value]]) -> None:
        """sa_pack 3 / 4 deferred A-scale read: load from lds_sa[u] into sa_buf and fill the waiting self.fifo1."""
        b, c = self.b, self.c32
        if self.spec.sa_pack == 3 or bottom == 1:
            v = b.smem_load_vN(self.lds_sa[u], b.add(self.sa_rd_base, c(bottom * 4)), dtype=F32, n=4)
            sa_buf[(bottom, 0)] = [b.vec_extract(v, 0), b.vec_extract(v, 1)]
            sa_buf[(bottom, 1)] = [b.vec_extract(v, 2), b.vec_extract(v, 3)]
        else:  # sa_pack == 4, bottom == 0: one b64 read per slice
            v = b.smem_load_vN(self.lds_sa[u], b.add(self.sa_rd_base, c(2 * sl)), dtype=F32, n=2)
            sa_buf[(0, sl)] = [b.vec_extract(v, 0), b.vec_extract(v, 1)]
        self.fifo1 = (sa_buf[(bottom, sl)], self.fifo1[1])

    def _sa_next_def(self, q: str, sl: int, sa_buf: Dict[Tuple[int, int], List[Value]]) -> Optional[List[Value]]:
        """sa_pack 3 / 4: A-scale pair for the phase just computed, or None when an immediately following rdSA fills it."""
        if (q, sl) in (("tl", 0), ("bl", 0)) or (self.spec.sa_pack == 4 and (q, sl) == ("tl", 1)):
            return None
        return sa_buf[(0 if q in ("tl", "tr") else 1, sl)]

    def ld_sb(self, ki: Value) -> List[Value]:
        """The B scales of this tile's left / right 128 columns for K tile ``ki``: scalar buffer loads from a
        descriptor based at ``sb[2 pid_n][ki]`` (the right half at the immediate offset ``KB * 4``)."""
        b, c = self.b, self.c32
        ki = self._kk(ki)
        if self.spec.sb_load == "soff":
            if not hasattr(self, "_sb_row_rsrc"):
                base = self.s(b.mul(self.pid_n, c(self.mulc(self.KB, (self.tn // 128) * 4))))
                tot = self.mulv(self.ceil_div(self.N, 128), self.mulc(self.KB, 4))
                self._sb_row_rsrc = b.buffer_rsrc(b.global_ptr_add(self.psb, b.zext(base, I64)),
                                                  self.s(self.smax0(b.sub(c(tot), base))))
            o0 = self.s(b.mul(ki, c(4)))

            def sldr(o):
                return b.inline_asm("s_buffer_load_dword $0, $1, $2", "=&s,s,s", [self._sb_row_rsrc, o], F32)

            if self._one_sb():
                # must-fail mutant: the next 128-column block's scales (a half-N tile has no right half to swap with)
                one = sldr(self.s(b.add(o0, c(self.mulc(self.KB, 4)))) if self.spec.mutant == "scale_b_swap" else o0)
                return [one, one]
            o1 = self.s(b.add(o0, c(self.mulc(self.KB, 4))))
            if self.spec.mutant == "scale_b_swap":
                return [sldr(o1), sldr(o0)]
            return [sldr(o0), sldr(o1)]
        off = self.s(b.mul(b.add(b.mul(self.pid_n, c(self.mulc(self.KB, self.tn // 128))), ki), c(4)))
        total = self.mulv(self.ceil_div(self.N, 128), self.mulc(self.KB, 4))
        rsrc = b.buffer_rsrc(b.global_ptr_add(self.psb, b.zext(off, I64)), self.s(self.smax0(b.sub(c(total), off))))

        def sld(imm) -> Value:  # imm: the byte offset (int: immediate; rt: KB * 4 in an SGPR)
            if isinstance(imm, int):
                return b.inline_asm(f"s_buffer_load_dword $0, $1, {imm}", "=&s,s", [rsrc], F32)
            return b.inline_asm("s_buffer_load_dword $0, $1, $2", "=&s,s,s", [rsrc, imm], F32)

        if self._one_sb():
            one = sld(self.mulc(self.KB, 4) if self.spec.mutant == "scale_b_swap" else 0)
            return [one, one]
        if self.spec.mutant == "scale_b_swap":
            return [sld(self.mulc(self.KB, 4)), sld(0)]
        return [sld(0), sld(self.mulc(self.KB, 4))]

    # ---------------------------------------------------------------- compute
    def do_gemm(self, C: List[Value], Bf: List[Value], Af: List[Value], dq_a: List[Value], dq_b: Value,
                dq_slice: int) -> None:
        """Retire the pending partials P (scales dq_a x dq_b) into C slice ``dq_slice``, then P = Bf x Af."""
        b = self.b
        zero = b.zero_vec_f32(4)
        if self.spec.mfma_order == "snake":
            dqs = [b.fmul(dq_a[m0], dq_b) for m0 in range(2)]
            self.sched()
            for m0, n0 in ((0, 0), (0, 1), (1, 1), (1, 0)):
                ci = n0 * 4 + dq_slice * 2 + m0
                acc, part = C[ci], self.P[n0 * 2 + m0]
                if self.spec.mutant != "drop_retire":
                    if self.spec.retire_form == "vector":
                        C[ci] = b.vector_fma(part, b.vector_splat(dqs[m0], 4), acc)
                    else:
                        C[ci] = b.vec_pack([b.fma(b.vec_extract(part, e), dqs[m0], b.vec_extract(acc, e))
                                            for e in range(4)], F32)
                self.sched()
                if self.spec.setprio and m0 == 0 and n0 == 0:
                    b.s_setprio(self.spec.setprio)
                self.P[n0 * 2 + m0] = b.mma("mfma_f32_16x16x128_fp8", Bf[n0], Af[m0], zero)
                self.sched()
            if self.spec.setprio:
                b.s_setprio(0)
            return
        for m0 in range(2):
            dq = b.fmul(dq_a[m0], dq_b)
            self.sched()
            for n0 in range(2):
                ci = n0 * 4 + dq_slice * 2 + m0
                acc, part = C[ci], self.P[n0 * 2 + m0]
                if self.spec.mutant != "drop_retire":
                    if self.spec.retire_form == "vector":
                        C[ci] = b.vector_fma(part, b.vector_splat(dq, 4), acc)
                    else:
                        C[ci] = b.vec_pack([b.fma(b.vec_extract(part, e), dq, b.vec_extract(acc, e))
                                            for e in range(4)], F32)
                self.sched()
                if self.spec.setprio and m0 == 0 and n0 == 0:
                    b.s_setprio(self.spec.setprio)
                self.P[n0 * 2 + m0] = b.mma("mfma_f32_16x16x128_fp8", Bf[n0], Af[m0], zero)
                self.sched()
        if self.spec.setprio:
            b.s_setprio(0)

    def _e8(self, x: Value) -> Value:
        """The E8M0 byte of a power-of-two fp32 scale: its exponent field (exact for every normal power of two)."""
        b = self.b
        return b.land(b.lshr(b.bitcast(x, I32), self.c32(23)), self.c32(255))

    def do_gemm_pow2(self, C: List[Value], Bf: List[Value], Af: List[Value], sa: List[Value], sb: Value,
                     sl: int) -> None:
        """ue8m0 contract: C slice ``sl`` += 2^(e(sa) + e(sb)) Bf x Af with the scaled MFMA (no partials, no FMAs)."""
        b = self.b
        eb = self._e8(sb)
        if self.spec.mfma_order == "snake":
            eas = [self._e8(sa[m0]) for m0 in range(2)]
            self.sched()
            for m0, n0 in ((0, 0), (0, 1), (1, 1), (1, 0)):
                ci = n0 * 4 + sl * 2 + m0
                if self.spec.mutant == "acc_noscale":
                    C[ci] = b.mma("mfma_f32_16x16x128_fp8", Bf[n0], Af[m0], C[ci])
                else:
                    C[ci] = b.mfma_scale_mx(Bf[n0], Af[m0], C[ci], eb, eas[m0], shape="16x16x128", fmt_a="fp8",
                                            fmt_b="fp8")
                self.sched()
            return
        for m0 in range(2):
            ea = self._e8(sa[m0])
            self.sched()
            for n0 in range(2):
                ci = n0 * 4 + sl * 2 + m0
                if self.spec.mutant == "acc_noscale":
                    C[ci] = b.mma("mfma_f32_16x16x128_fp8", Bf[n0], Af[m0], C[ci])
                else:
                    C[ci] = b.mfma_scale_mx(Bf[n0], Af[m0], C[ci], eb, ea, shape="16x16x128", fmt_a="fp8",
                                            fmt_b="fp8")
                self.sched()

    def begin_phase(self) -> None:
        b = self.b
        self.sched()
        if self.spec.mutant != "no_lgkm":
            b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        self.sched()

    def end_phase(self) -> None:
        b = self.b
        self.sched()
        b.s_barrier_bare()
        self.sched()

    # ---------------------------------------------------------------- pipeline
    def _prologue(self) -> None:
        b, c = self.b, self.c32
        zero_i = c(0)
        self._kpro = True  # rt_lean 4: the DMAs below are of K tiles 0 / 1
        self.sched()
        self.copy_sa(0, zero_i)
        self.sched()
        self.copy_bl(0, zero_i)
        self.sched()
        self.copy_at(0, zero_i)
        self.sched()
        self.copy_br(0, zero_i)
        self.sched()
        self.copy_ab(0, zero_i)
        self.sched()
        # offset the two wave groups by one barrier phase (the lower group closes it after the drain)
        with b.scf_if(b.cmp_ge(self.wave, c(4))):
            b.s_barrier_bare()
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        b.s_waitcnt(vmcnt=4)
        b.s_barrier_bare()
        self.sched()
        one = c(1)
        self.copy_sa(1, one)
        self.sched()
        self.copy_at(1, one)
        self.sched()
        self.copy_bl(1, one)
        self.sched()
        self.copy_br(1, one)
        self.sched()
        b.s_waitcnt(vmcnt=2 + 4 + 1)
        b.s_barrier_bare()
        if self.spec.merge != "none":  # hoisted tile-0 reads need the lagging group's waits behind one more barrier
            b.s_barrier_bare()
        self.sched()
        self.Bl = self.rd_b(self.b_l[0])
        self.Br = None
        self.P = [zero] * 4
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        self.pre = self._prefetch_first(zero_i)
        self._kpro = False
        last_q = [e for e in self.trip_events() if e[0] == "phase"][-1][1]
        self._pend_target = (last_q, 1)
        try:
            self.verify_schedule()
        except ValueError:
            if not self.dropped or not self._search_wait():  # the wait search is for dropped-quadrant bodies only
                raise
        if self.spec.race_wait and self.spec.mutant != "race_nowait":
            b.s_waitcnt(lgkmcnt=0)

    def _prefetch_first(self, ki: Value):
        """TL s0 loads of even tile ki: A top slice 0 + its scales (LDS), the B scales (SMEM), A bottom DMA of ki+1."""
        self.At = self.rd_a(self.a_t[0], 0)
        sa = [self.b.const_f32(0.0)] * 2 if self.spec.sa_pack >= 3 else self.rd_sa(0, 0, 0, cache=False)
        self.sched()
        sb = self.ld_sb(ki)
        if not self.spec.persist:
            self.copy_ab(1, self.s(self.b.add(ki, self.c32(1))))
        return sa, sb

    # ------------------------------------------------------------------ trip schedule (events)
    def trip_events(self) -> List[tuple]:
        if getattr(self, "_ev_override", None) is not None:
            return list(self._ev_override)
        return self._trip_events_base()

    def _trip_events_base(self) -> List[tuple]:
        """The events of one loop trip (two K tiles, tick u = 0, 1) in program order, in the PR's order:
        ("rdA", half, u, s) A fragments + scales of slice s; ("rdB", side, idx_rel) B fragments (idx_rel 0 = tick,
        1 = tock); ("sb", u) B scales; ("dma", op, idx_rel, kd) DMA of op into slot tick/tock for K tile ki + kd;
        ("brsrc", u) preshuffled-B descriptor of ki + 2; ("wait", n) s_waitcnt vmcnt(n); ("sched",);
        ("phase", q, s) a compute phase; ("pre",) the next trip's TL s0 loads (dropped on a static last trip)."""
        ps = self.spec.preshuffle_b
        ev: List[tuple] = []
        for u in range(2):
            for sl in range(2):
                if not (u == 0 and sl == 0):
                    ev.append(("rdA", "t", sl, u))
                if sl == 0 and u == 1:
                    ev += [("sb", u), ("dma", "ab", 1, 1, u)]
                ev += [("sched", u), ("phase", "tl", sl, u)]
                if sl == 0:
                    if "tr" not in self.dropped or "br" not in self.dropped:
                        ev.append(("rdB", "r", 0, u))
                    if self.spec.sa_pack >= 3:
                        ev.append(("rdSA", 0, 0, u))
                    if ps:
                        ev.append(("brsrc", u))
                else:
                    ev.append(("dma", "at", 0, 2, u))
                    if self.spec.sa_pack == 4:
                        ev.append(("rdSA", 0, 1, u))
                    if "bl" in self.dropped:  # no BL phase after the wait: it moves before TR s1 (same count)
                        ev.append(("wait", 6, u))
                ev.append(("phase", "tr", sl, u))
                if "bl" not in self.dropped or "br" not in self.dropped:
                    ev.append(("rdA", "b", sl, u))
                ev.append(("sched", u))
                if sl == 0:
                    ev.append(("dma", "bl", 0, 2, u))
                elif "bl" not in self.dropped:
                    ev.append(("wait", 6, u))
                ev.append(("phase", "bl", sl, u))
                if sl == 0:
                    ev.append(("dma", "br", 0, 2, u))  # half_n keeps the (out-of-range) B-right DMAs: vmcnt counts
                    if self.spec.sa_pack >= 3:
                        ev.append(("rdSA", 1, 0, u))
                else:
                    ev += [("rdB", "l", 1, u), ("sched", u), ("dma", "sa", 0, 2, u)]
                ev.append(("phase", "br", sl, u))
        ev.append(("pre",))
        ev = [e for e in ev if not (e[0] == "phase" and e[1] in self.dropped)]
        if self.spec.persist and self.spec.persist_mode == "tile":
            ev = [e for e in ev if e[0] not in ("dma", "wait", "brsrc")]
        if self.spec.merge == "pairs":
            ev = self._merge_pairs(ev)
        return ev

    def _merge_pairs(self, ev: List[tuple]) -> List[tuple]:
        """merge="pairs": TL+TR and BL+BR of a slice become one compute interval (8 MFMAs, one barrier pair): the
        LDS reads between them hoist before the first phase, the DMAs and waits sink after the second."""
        out = list(ev)
        i = 0
        while i < len(out):
            e = out[i]
            if e[0] == "phase" and e[1] in ("tl", "bl"):
                q2 = "tr" if e[1] == "tl" else "br"
                j = next((j for j in range(i + 1, len(out)) if out[j][0] == "phase"), None)
                if j is not None and out[j][1] == q2 and out[j][2] == e[2]:
                    mid = out[i + 1:j]
                    # reads the second phase needs hoist; reads of a later tile (rdB of the tock slot), DMAs and waits sink
                    early = lambda x: x[0] in ("rdA", "brsrc", "sb") or (x[0] == "rdB" and x[2] == 0)  # noqa: E731
                    reads = [x for x in mid if early(x)]
                    late = [x for x in mid if not early(x) and x[0] != "sched"]
                    out = out[:i] + reads + [e, out[j]] + late + out[j + 1:]
                    i = i + len(reads) + 2
                    continue
            i += 1
        return out

    def phase_barriers(self, ev: List[tuple]) -> List[Tuple[bool, bool]]:
        """(begin barrier, end barrier) per phase event. merge="pairs": TL+TR and BL+BR of a slice share one
        barrier interval (the end of the first and the begin of the second are dropped when they are adjacent)."""
        idx = [i for i, e in enumerate(ev) if e[0] == "phase"]
        out = {i: [True, True] for i in idx}
        if self.spec.merge == "pairs":
            for a, b_ in zip(idx, idx[1:]):
                qa, qb = ev[a][1], ev[b_][1]
                pair = (qa, qb) in (("tl", "tr"), ("bl", "br")) and ev[a][2] == ev[b_][2]
                between = [ev[j][0] for j in range(a + 1, b_)]
                if pair and all(k == "sched" for k in between):
                    out[a][1] = False
                    out[b_][0] = False
        return [tuple(out[i]) for i in idx]

    def _iteration(self, kiter: Value, last_static: bool) -> None:
        """One loop trip: two K tiles (tick 0 and 1), emitted from :meth:`trip_events`."""
        b, c, spec = self.b, self.c32, self.spec
        ev = self.trip_events()
        bars = iter(self.phase_barriers(ev))
        sA, sB = None, None
        sa_def = spec.sa_pack >= 3
        sa_buf: Dict[Tuple[int, int], List[Value]] = {}
        b_rsrc_k2 = {}
        kis = {}
        for e in ev:
            kind = e[0]
            u_e = e[-1] if kind != "pre" else None
            if u_e is not None and u_e not in kis:  # the tick's K tiles ki and ki + 2, computed where the PR does
                ki_ = self.s(b.add(kiter, c(u_e))) if u_e else kiter
                kis[u_e] = (ki_, self.s(b.add(ki_, c(2))))
            if kind == "rdA":
                half, sl, u = e[1], e[2], e[3]
                self.At = self.rd_a((self.a_t if half == "t" else self.a_b)[u], sl)
                if not sa_def:
                    sA = self.rd_sa(u, 0 if half == "t" else 1, sl)
            elif kind == "rdSA":
                self._rd_sa_def(e[1], e[2], e[3], sa_buf)
            elif kind == "sb":
                sB = self.ld_sb(kis[e[1]][0])
            elif kind == "dma":
                op, rel, kd, u = e[1], e[2], e[3], e[4]
                ki, ki2 = kis[u]
                idx = u if rel == 0 else 1 - u
                kk = ki2 if kd == 2 else self.s(b.add(ki, c(kd)))
                fn = {"at": self.copy_at, "ab": self.copy_ab, "sa": self.copy_sa}.get(op)
                if fn is not None:
                    fn(idx, kk)
                elif op == "bl":
                    self.copy_bl(idx, kk, b_rsrc_k2.get(u))
                else:
                    self.copy_br(idx, kk, b_rsrc_k2.get(u))
            elif kind == "brsrc":
                b_rsrc_k2[e[1]] = self._b_rsrc(kis[e[1]][1])
            elif kind == "rdB":
                side, rel, u = e[1], e[2], e[3]
                idx = u if rel == 0 else 1 - u
                frag = self.rd_b((self.b_l if side == "l" else self.b_r)[idx])
                if side == "l":
                    self.Bl = frag
                else:
                    self.Br = frag
            elif kind == "wait":
                b.s_waitcnt(vmcnt=e[1])
            elif kind == "sched":
                self.sched()
            elif kind == "phase":
                q, sl, u = e[1], e[2], e[3]
                if (sB if sa_def else sA) is None:  # TL s0 of the trip: the loads issued by the previous trip's "pre"
                    sA, sB = self.pre
                begin, end = next(bars)
                if begin:
                    self.begin_phase()
                left = q in ("tl", "bl")
                if self.spec.scale_mode == "pow2":
                    self.do_gemm_pow2(self.C[q], self.Bl if left else self.Br, self.At, sA, sB[0] if left else sB[1], sl)
                else:
                    tgt, tsl = self._pend_target
                    self.do_gemm(self.C[tgt], self.Bl if left else self.Br, self.At, self.fifo1[0], self.fifo1[1],
                                 tsl)
                    self.fifo1 = (self._sa_next_def(q, sl, sa_buf) if sa_def else sA, sB[0] if left else sB[1])
                    self._pend_target = (q, sl)
                if end:
                    self.end_phase()
            elif kind == "pre":
                if not last_static:
                    self.pre = self._prefetch_first(self.s(b.add(kiter, c(2))))

    def _search_wait(self) -> bool:
        """Dropped-quadrant schedules whose PR wait placement is unsafe: one vmcnt wait per tick, at the same
        position of each tick's half of the trip, moved to the latest position / loosest count that verifies
        (build-time search over the event list; the verifier is the oracle)."""
        base = [e for e in self._trip_events_base() if e[0] != "wait"]
        halves = [[i for i, e in enumerate(base) if e[0] != "pre" and e[-1] == u] for u in (0, 1)]
        L = min(len(h) for h in halves)
        best = None
        for rel in range(L, 0, -1):
            for n in range(12, -1, -1):
                cand = []
                ins = {halves[u][rel - 1]: ("wait", n, u) for u in (0, 1)}
                for i, e in enumerate(base):
                    cand.append(e)
                    if i in ins:
                        cand.append(ins[i])
                self._ev_override = cand
                try:
                    self.verify_schedule()
                except ValueError:
                    continue
                best = cand
                break
            if best is not None:
                break
        self._ev_override = best
        return best is not None

    def verify_schedule(self, trips: Optional[int] = None) -> None:
        """Build-time LDS hazard check of the whole program (prologue, ``trips`` loop trips, epilogue) for both wave
        groups (group 1 runs one barrier phase behind group 0): every LDS read of (slot, K tile) is preceded, in global
        barrier order, by a barrier that follows each wave's vmcnt wait completing the DMAs that filled it (RAW), and
        every DMA into a slot follows a barrier preceded by the completion (lgkmcnt(0)) of every read of the slot's
        older tile (WAR). Raises on a violation. ``trips`` defaults to 3 (a one-trip body: 1, ``_vtrips``)."""
        trips = getattr(self, "_vtrips", 3) if trips is None else trips
        ev = self.trip_events()
        bars = self.phase_barriers(ev)
        nbytes_dma = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}
        progs = {}
        for grp in (0, 1):
            prog = []  # (kind, ...) with kinds: dma(slot, k, ninst) / wait(n) / bar(lgkm) / rd(slot, k)
            for op, k in (("sa", 0), ("bl", 0), ("at", 0), ("br", 0), ("ab", 0)):
                prog.append(("dma", (op, k % 2), k, nbytes_dma[op]))
            if grp == 1:
                prog.append(("bar", False))
            prog += [("wait", 4), ("bar", False)]
            for op, k in (("sa", 1), ("at", 1), ("bl", 1), ("br", 1)):
                prog.append(("dma", (op, k % 2), k, nbytes_dma[op]))
            prog += [("wait", 7), ("bar", False)]
            if self.spec.merge != "none":
                prog.append(("bar", False))
            prog.append(("rd", ("bl", 0), 0))
            sa_def = self.spec.sa_pack >= 3
            prog += [("rd", ("at", 0), 0)] + ([] if sa_def else [("rd", ("sa", 0), 0)]) + [("dma", ("ab", 1), 1, 2), ("lgkm",)]
            for t in range(trips):
                kiter = 2 * t
                last = t == trips - 1
                bi = iter(bars)
                for e in ev:
                    kind = e[0]
                    if kind == "rdA":
                        half, sl, u = e[1], e[2], e[3]
                        k = kiter + u
                        prog += [("rd", ("at" if half == "t" else "ab", k % 2), k)] + ([] if sa_def else [("rd", ("sa", k % 2), k)])
                    elif kind == "rdSA":
                        k = kiter + e[3]
                        prog.append(("rd", ("sa", k % 2), k))
                    elif kind == "dma":
                        op, rel, kd, u = e[1], e[2], e[3], e[4]
                        k = kiter + u + kd
                        prog.append(("dma", (op, k % 2), k, nbytes_dma[op]))
                    elif kind == "rdB":
                        side, rel, u = e[1], e[2], e[3]
                        k = kiter + u + rel
                        prog.append(("rd", ("bl" if side == "l" else "br", k % 2), k))
                    elif kind == "wait":
                        prog.append(("wait", e[1]))
                    elif kind == "phase":
                        begin, end = next(bi)
                        if begin:
                            prog += [("lgkm",), ("bar", True)]
                        if end:
                            prog.append(("bar", False))
                    elif kind == "pre" and not last:
                        k = kiter + 2
                        prog += [("rd", ("at", 0), k)] + ([] if sa_def else [("rd", ("sa", 0), k)]) + [("dma", ("ab", 1), k + 1, 2)]
            if grp == 0:
                prog.append(("bar", False))
            prog += [("wait", 0), ("lgkm",), ("bar", True)]
            progs[grp] = [e for e in prog if not (e[0] == "rd" and e[2] > 2 * trips - 1)]

        def annotate(prog):
            """Per event: barriers before it; per DMA instruction group: the global barrier after the wait that
            completes it; per read: the first lgkm-barrier after it."""
            nbar, issued = 0, 0
            dmas = []  # (slot, k, last_inst_seq, pos)
            reads = []  # (slot, k, nbar_before, pos)
            info = []
            for pos, e in enumerate(prog):
                if e[0] == "dma":
                    issued += e[3]
                    dmas.append([e[1], e[2], issued, pos, None, nbar])
                elif e[0] == "wait":
                    done = issued - e[1]
                    for d in dmas:
                        if d[4] is None and d[2] <= done:
                            d[4] = ("pending", pos)
                elif e[0] == "bar":
                    for d in dmas:
                        if d[4] is not None and d[4][0] == "pending":
                            d[4] = ("bar", nbar)
                    nbar += 1
                elif e[0] == "rd":
                    reads.append([e[1], e[2], nbar, pos, None])
                info.append(nbar)
            # read completion: the first barrier preceded by an lgkm wait after the read
            lg_after = []
            seen_lgkm = False
            nb = 0
            for pos, e in enumerate(prog):
                if e[0] == "lgkm":
                    seen_lgkm = True
                if e[0] == "bar":
                    lg_after.append((pos, nb, seen_lgkm))
                    nb += 1
                    seen_lgkm = False
            for r in reads:
                for pos, nbi, lg in lg_after:
                    if pos > r[3] and lg:
                        # every lgkm wait between the read and this barrier completes the read
                        r[4] = nbi
                        break
            return dmas, reads

        self.verify_program(progs)

    @staticmethod
    def verify_program(progs: Dict[int, List[tuple]]) -> None:
        """Generic LDS hazard check of per-group programs (group 1 runs one barrier phase behind group 0; global
        barrier g = the g-th s_barrier of each program). Events: ("dma", slot, gen, n) LDS DMA of n VMEM
        instructions (complete by vmcnt), ("st", n) n other VMEM instructions (stores, counted by vmcnt),
        ("wait", n) s_waitcnt vmcnt(n), ("lgkm",) s_waitcnt lgkmcnt(0), ("bar", _) s_barrier, ("rd", slot, gen) LDS
        read, ("ldsw", slot, gen) LDS write (complete by lgkm), ("ldsr", slot, gen) read of LDS-written data.
        Generations of a slot are ordered by first appearance in group 0's program. RAW: every write of the read
        generation (any group) completed, then a barrier the reader passed. WAR / WAW: every read / write of an
        older generation (any group) completed, then a barrier the writer passed before writing."""

        def annotate(prog):
            nbar, issued = 0, 0
            writes, reads = [], []
            lgkm_pos, bar_pos = [], []
            for pos, e in enumerate(prog):
                k = e[0]
                if k == "dma":
                    issued += e[3]
                    writes.append({"slot": e[1], "gen": e[2], "seq": issued, "pos": pos, "nb": nbar, "kind": "vm",
                                   "done": None})
                elif k == "st":
                    issued += e[1]
                elif k == "wait":
                    lim = issued - e[1]
                    for w in writes:
                        if w["kind"] == "vm" and w["done"] is None and w["seq"] <= lim:
                            w["done"] = pos
                elif k == "lgkm":
                    lgkm_pos.append(pos)
                elif k == "bar":
                    bar_pos.append(pos)
                    nbar += 1
                elif k in ("rd", "ldsr"):
                    reads.append({"slot": e[1], "gen": e[2], "pos": pos, "nb": nbar})
                elif k == "ldsw":
                    writes.append({"slot": e[1], "gen": e[2], "seq": None, "pos": pos, "nb": nbar, "kind": "lg",
                                   "done": None})
            for w in writes:
                if w["kind"] == "lg":
                    w["done"] = next((q for q in lgkm_pos if q > w["pos"]), None)

            def bar_after(pos):
                for i, bp in enumerate(bar_pos):
                    if bp > pos:
                        return i
                return None

            for w in writes:
                w["gbar"] = None if w["done"] is None else bar_after(w["done"])
            for r in reads:
                q = next((q for q in lgkm_pos if q > r["pos"]), None)
                r["gbar"] = None if q is None else bar_after(q)
            return writes, reads

        ann = {g: annotate(progs[g]) for g in progs}
        order = {}
        for e in progs[0]:
            if e[0] in ("dma", "ldsw", "rd", "ldsr"):
                lst = order.setdefault(e[1], [])
                if e[2] not in lst:
                    lst.append(e[2])
        errs = []
        for gr in progs:
            _, reads = ann[gr]
            for r in reads:
                for gw in progs:
                    ws = [w for w in ann[gw][0] if w["slot"] == r["slot"] and w["gen"] == r["gen"]]
                    if not ws and gw == gr:
                        errs.append(f"RAW: read of {r['slot']} {r['gen']} (group {gr}) has no writer")
                    for w in ws:
                        if w["gbar"] is None or w["gbar"] >= r["nb"]:
                            errs.append(f"RAW: read of {r['slot']} {r['gen']} (group {gr}, after barrier {r['nb']}) "
                                        f"before group {gw}'s write completes and passes a barrier ({w['gbar']})")
        for gw in progs:
            for w in ann[gw][0]:
                gens = order.get(w["slot"], [])
                older = gens[:gens.index(w["gen"])] if w["gen"] in gens else []
                for gr in progs:
                    ws2, rs2 = ann[gr]
                    for r in rs2:
                        if r["slot"] == w["slot"] and r["gen"] in older:
                            if r["gbar"] is None or r["gbar"] >= w["nb"]:
                                errs.append(f"WAR: write of {w['slot']} {w['gen']} (group {gw}, after barrier "
                                            f"{w['nb']}) before group {gr}'s read of {r['gen']} completed ({r['gbar']})")
                    for w2 in ws2:
                        if w2["slot"] == w["slot"] and w2["gen"] in older:
                            if w2["gbar"] is None or w2["gbar"] >= w["nb"]:
                                errs.append(f"WAW: write of {w['slot']} {w['gen']} (group {gw}, after barrier "
                                            f"{w['nb']}) before group {gr}'s write of {w2['gen']} completed "
                                            f"({w2['gbar']})")
        if errs:
            uniq = list(dict.fromkeys(errs))
            raise ValueError("pp8 schedule hazards:\n  " + "\n  ".join(uniq[:12]))

    def _state(self) -> List[Value]:
        st = []
        for q in ("tl", "tr", "bl", "br"):
            st += self.C[q]
        st += self.P + self.Bl + self.At + list(self.fifo1[0]) + [self.fifo1[1]] + list(self.pre[0]) + list(self.pre[1])
        return st

    def _set_state(self, st: Sequence[Value]) -> None:
        st = list(st)
        i = 0
        for q in ("tl", "tr", "bl", "br"):
            self.C[q] = st[i:i + 8]
            i += 8
        self.P = st[i:i + 4]
        i += 4
        self.Bl = st[i:i + 2]
        i += 2
        self.At = st[i:i + 2]
        i += 2
        self.fifo1 = (st[i:i + 2], st[i + 2])
        i += 3
        self.pre = (st[i:i + 2], st[i + 2:i + 4])

    def _mainloop(self) -> None:
        b, c, spec = self.b, self.c32, self.spec
        nt = self.num_tiles
        one_trip = isinstance(nt, int) and nt == 2  # rt: a runtime trip count (K >= 256), never static
        if one_trip and spec.k256 == "straight":
            self._iteration(c(0), last_static=True)
            return
        if one_trip:  # PR: hide the one-trip bound so LLVM cannot flatten the loop
            upper = b.inline_asm("s_mov_b32 $0, 2", "=s", [], I32, sideeffect=False)
        else:
            upper = c(nt) if isinstance(nt, int) else self.k_ub
        init = self._state()
        names = [f"st{i}" for i in range(len(init))]
        loop = b.scf_for_iter(c(0), upper, c(2), list(zip(names, init)), iv_name="kt", elide_trailing_barrier=False)
        with loop as (kt, carried):
            self._set_state(carried)
            self._iteration(kt, last_static=one_trip)
            b.scf_yield(*self._state())
        self._set_state(loop.results)

    def _drain(self) -> None:
        b, c = self.b, self.c32
        if self.spec.scale_mode == "pow2":  # no pending partial
            with b.scf_if(b.cmp_lt(self.wave, c(4))):
                b.s_barrier_bare()
            return
        q, sl = self._pend_target
        last = self.C[q]
        if self.spec.mutant == "k_skip_last":  # must-fail: the last K tile's last partials are never retired
            with b.scf_if(b.cmp_lt(self.wave, c(4))):
                b.s_barrier_bare()
            return
        for m0 in range(2):
            for n0 in range(2):
                ci = n0 * 4 + sl * 2 + m0
                sc = b.fmul(self.fifo1[0][m0], self.fifo1[1])
                part, acc = self.P[n0 * 2 + m0], last[ci]
                last[ci] = b.vec_pack([b.fma(b.vec_extract(part, e), sc, b.vec_extract(acc, e)) for e in range(4)],
                                      F32)
        with b.scf_if(b.cmp_lt(self.wave, c(4))):
            b.s_barrier_bare()

    # ------------------------------------------------------------------ persistent K = 256
    def _issue_tile_dmas(self) -> None:
        """Both K tiles of the current tile (the prologue's DMA order)."""
        c = self.c32
        for op, k in (("sa", 0), ("bl", 0), ("at", 0), ("br", 0), ("ab", 0), ("sa", 1), ("at", 1), ("bl", 1),
                      ("br", 1), ("ab", 1)):
            self.sched()
            {"sa": self.copy_sa, "at": self.copy_at, "ab": self.copy_ab, "bl": self.copy_bl, "br": self.copy_br}[op](
                k, c(k))
        self.sched()

    # ------------------------------------------------------------------ persistent K = 256: stream schedule
    def _stream_tile_events(self, first: bool) -> List[tuple]:
        """The program of one tile (j) in stream mode, in emission order. Generations: ("k", j, kk) for the tile's K
        tile kk, ("C", j, r) for staging round r. Events: ("dma", op, slot_idx, ("k", j', kk), ptrs) with ptrs
        "cur" | "next"; ("waitk", gens) vmcnt so that every DMA of gens is done; ("bar",); ("barg1",) group-1-only
        (offset open); ("barg0",) group-0-only (offset close); ("lgkm",); ("rd...") / ("phase", q, sl, u) as in the
        trip; ("stage", r) / ("stageread", r) staging round r; ("stores",)."""
        ev: List[tuple] = []
        cur, nxt = 0, 1  # tile offsets: this tile, next tile
        k0 = [("sa", 0), ("bl", 0), ("at", 0), ("br", 0), ("ab", 0)]
        k1 = [("sa", 1), ("at", 1), ("bl", 1), ("br", 1)]
        if first:  # the prologue DMAs of tile 0
            ev += [("dma", op, i, ("k", cur, i), "cur") for op, i in k0]
            ev += [("dma", op, i, ("k", cur, i), "cur") for op, i in k1]
            ev.append(("dma", "ab", 1, ("k", cur, 1), "cur"))
        # open: every wave's DMAs of this tile's k0 complete before the offset barrier (group 1) / first barrier
        ev += [("waitk", [("k", cur, 0)]), ("barg1",), ("bar",)]
        ev += [("rdB", "l", 0, 0), ("rdA", "t", 0, 0), ("sb", 0), ("lgkm",)]
        # the trip: u = 0 DMAs (k + 2) fill the next tile's k0 (slot 0); u = 1's (k + 2) are deferred
        trip = self._trip_events_base()
        out = []
        deferred = []
        for e in trip:
            if e[0] == "pre":
                continue
            if e[0] == "rdB" and e[2] == 1 and e[3] == 1:  # B left of the next tile: read at its open instead
                continue
            if e[0] == "dma":
                op, rel, kd, u = e[1], e[2], e[3], e[4]
                if u == 0:  # kd = 2: next tile's k0 into slot 0
                    out.append(("dma", op, 0, ("k", nxt, 0), "next"))
                elif kd == 1:  # u = 1 A-bottom of k + 1 = next tile's k0 (slot 0)
                    out.append(("dma", op, 0, ("k", nxt, 0), "next"))
                else:
                    deferred.append(("dma", op, 1, ("k", nxt, 1), "next"))
                continue
            if e[0] == "wait":
                kpos = getattr(self, "_stream_k1_pos", None)
                if e[2] == 0 and kpos is None and self.spec.mutant != "race_nowait":  # u = 0, slice 1: k1 landed
                    out.append(("waitk", [("k", cur, 1)]))
                continue  # the u = 1 wait guarded k + 2 (the next tile: its own open waits)
            out.append(e)
        kpos = getattr(self, "_stream_k1_pos", None)
        if kpos is not None:
            out = out[:kpos] + [("waitk", [("k", cur, 1)])] + out[kpos:]
        ev += out
        ev.append(("drain",))
        # staging through the k1 slots (a_t1, a_b1, b_l1, b_r1), two 128-row rounds
        nrounds = self.tm // 128
        for r in range(nrounds):
            # ("stage", r) emits the writes, lgkmcnt(0), s_barrier and the reads (the verifier models the same)
            ev += [("lgkm",), ("bar",), ("stage", r), ("stageread", r)]
        ev += [("lgkm",), ("bar",)]
        ev += deferred + [("dma", "ab", 1, ("k", nxt, 1), "next")]
        ev.append(("stores",))
        return ev

    def _stream_verify(self) -> None:
        """Hazard check of three stream tiles for both wave groups with the generic verifier."""
        slot_of = {"at": "at", "ab": "ab", "bl": "bl", "br": "br", "sa": "sa"}
        nb = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}
        stage_slots = ["at", "ab", "bl", "br"]
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        progs = {}
        bars = None
        for grp in (0, 1):
            prog: List[tuple] = []
            vm: List[tuple] = []  # issued VMEM: ("dma", gen) / ("st",)
            for j in range(3):
                ev = self._stream_tile_events(first=(j == 0))
                bars = iter(self.phase_barriers([e for e in ev if e[0] in ("phase", "sched", "rdA", "rdB", "sb",
                                                                           "brsrc", "dma", "wait", "waitk")]))
                for e in ev:
                    k = e[0]
                    if k == "dma":
                        op, idx, gen, _ = e[1], e[2], e[3], e[4]
                        g = (gen[0], j + gen[1], gen[2])
                        prog.append(("dma", (slot_of[op], idx), g, nb[op]))
                        vm += [("dma", g)] * nb[op]
                    elif k == "waitk":
                        need = [(gq[0], j + gq[1], gq[2]) for gq in e[1]]
                        last = max((i for i, x in enumerate(vm) if x[0] == "dma" and x[1] in need), default=-1)
                        prog.append(("wait", len(vm) - 1 - last))
                    elif k == "bar":
                        prog.append(("bar", False))
                    elif k == "barg1" and grp == 1:
                        prog.append(("bar", False))
                    elif k == "lgkm":
                        prog.append(("lgkm",))
                    elif k == "rdA":
                        half, sl, u = e[1], e[2], e[3]
                        g = ("k", j, u)
                        prog += [("rd", ("at" if half == "t" else "ab", u), g), ("rd", ("sa", u), g)]
                    elif k == "rdB":
                        side, rel, u = e[1], e[2], e[3]
                        g = ("k", j, u + rel) if u + rel < 2 else ("k", j + 1, 0)
                        prog.append(("rd", ("bl" if side == "l" else "br", (u + rel) % 2), g))
                    elif k == "phase":
                        begin, end = next(bars)
                        if begin:
                            prog += [("lgkm",), ("bar", True)]
                        if end:
                            prog.append(("bar", False))
                    elif k == "drain":
                        if grp == 0:
                            prog.append(("bar", False))
                    elif k == "stage":
                        for sl in stage_slots:
                            prog.append(("ldsw", (sl, 1), ("C", j, e[1])))
                        prog += [("lgkm",), ("bar", False)]
                    elif k == "stageread":
                        for sl in stage_slots:
                            prog.append(("ldsr", (sl, 1), ("C", j, e[1])))
                    elif k == "stores":
                        prog.append(("st", nst))
                        vm += [("st",)] * nst
            progs[grp] = prog
        self.verify_program(progs)

    def _stream_vm_counts(self, ev: List[tuple]) -> Dict[int, int]:
        """vmcnt of every "waitk" event of a steady-state tile: VMEM issue model over (previous tile, this tile)."""
        nb = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        vm: List[tuple] = []
        out = {}
        for j, evj in ((0, self._stream_tile_events(first=False)), (1, ev)):
            for i, e in enumerate(evj):
                if e[0] == "dma":
                    vm += [(j + e[3][1], e[3][2])] * nb[e[1]]
                elif e[0] == "stores":
                    vm += [None] * nst
                elif e[0] == "waitk" and j == 1:
                    need = [(j + g[1], g[2]) for g in e[1]]
                    last = max(q for q, x in enumerate(vm) if x in need)
                    out[i] = len(vm) - 1 - last
        return out

    def _persist_stream(self) -> None:
        b = self.b
        if self.spec.mutant != "race_nowait":  # the must-fail race control is built unverified
            try:
                self._stream_verify()
            except ValueError:
                if not self.dropped:
                    raise
                # dropped quadrants: the k1 wait at the latest position of the trip that verifies
                self._stream_k1_pos = None
                n = sum(1 for e in self._stream_tile_events(False) if e[0] in ("phase", "rdA", "rdB", "sb", "sched",
                                                                                  "dma", "brsrc"))
                ok = False
                for pos in range(n, -1, -1):
                    self._stream_k1_pos = pos
                    try:
                        self._stream_verify()
                        ok = True
                        break
                    except ValueError:
                        continue
                if not ok:
                    raise
        self.ntiles_all = self.ntiles
        G = self._gstride()
        self._stream_tile(first=True, lin=None)
        start = self.s(b.add(b.block_id_x(), G))
        with b.scf_for(start, self.ntiles_all, G, iv_name="pt") as t:
            self._tile_vals(t)
            self._stream_tile(first=False, lin=t)

    def _tile_snapshot(self) -> Dict[str, Value]:
        keys = ("pid_m", "pid_n", "a_rows_left", "b_rows_left", "a_rows", "b_rows", "a_nbytes", "b_nbytes", "a_tile",
                "b_tile", "c_tile", "c_nbytes", "sa_lane_off", "tile_valid")
        return {k: getattr(self, k) for k in keys if hasattr(self, k)}

    def _stream_tile(self, first: bool, lin: Optional[Value]) -> None:
        b, c = self.b, self.c32
        ev = self._stream_tile_events(first)
        counts = self._stream_vm_counts(ev) if not first else None
        cur_vals = self._tile_snapshot()
        cur = b.block_id_x() if lin is None else lin
        nxt = self.s(b.add(cur, self._gstride()))
        # the next tile's values (zero-size DMAs when it does not exist: the vmcnt counts stay exact)
        self._tile_vals(nxt)
        valid = b.cmp_lt(nxt, self.ntiles_all)
        self.a_nbytes = self.s(b.select(valid, self.a_nbytes, c(0)))
        self.b_nbytes = self.s(b.select(valid, self.b_nbytes, c(0)))
        self.tile_valid = valid
        nxt_vals = self._tile_snapshot()
        for k_, v in cur_vals.items():
            setattr(self, k_, v)
        self.tile_valid = None
        if first:  # first tile: wait-counts from the model of the first program
            fc = {}
            vm: List[tuple] = []
            nb = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}
            for i, e in enumerate(ev):
                if e[0] == "dma":
                    vm += [(e[3][1], e[3][2])] * nb[e[1]]
                elif e[0] == "waitk":
                    need = [(g[1], g[2]) for g in e[1]]
                    last = max(q for q, x in enumerate(vm) if x in need)
                    fc[i] = len(vm) - 1 - last
            counts = fc
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        self.P = [zero] * 4
        self.Br = None
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        last_q = [e for e in self._trip_events_base() if e[0] == "phase"][-1][1]
        self._pend_target = (last_q, 1)
        trip_ev = [e for e in ev if e[0] in ("phase", "sched", "rdA", "rdB", "sb", "brsrc", "dma", "wait", "waitk")]
        bars = iter(self.phase_barriers(trip_ev))
        sA, sB = None, None
        rows = None
        kis = {0: (c(0), c(2)), 1: (c(1), c(3))}

        def issue(e):
            op, idx, gen, ptrs = e[1], e[2], e[3], e[4]
            vals = nxt_vals if ptrs == "next" else cur_vals
            save = self._tile_snapshot()
            for k_, v in vals.items():
                setattr(self, k_, v)
            kk = c(gen[2])
            {"sa": self.copy_sa, "at": self.copy_at, "ab": self.copy_ab, "bl": self.copy_bl, "br": self.copy_br}[op](
                idx, kk)
            for k_, v in save.items():
                setattr(self, k_, v)

        for i, e in enumerate(ev):
            k = e[0]
            if k == "dma":
                self.sched()
                issue(e)
                self.sched()
            elif k == "waitk":
                b.s_waitcnt(vmcnt=counts[i])
            elif k == "barg1":
                with b.scf_if(b.cmp_ge(self.wave, c(4))):
                    b.s_barrier_bare()
            elif k == "bar":
                b.s_barrier_bare()
            elif k == "lgkm":
                b.s_waitcnt(lgkmcnt=0)
            elif k == "rdA":
                half, sl, u = e[1], e[2], e[3]
                self.At = self.rd_a((self.a_t if half == "t" else self.a_b)[u], sl)
                sA = self.rd_sa(u, 0 if half == "t" else 1, sl)
            elif k == "rdB":
                side, rel, u = e[1], e[2], e[3]
                frag = self.rd_b((self.b_l if side == "l" else self.b_r)[(u + rel) % 2])
                if side == "l":
                    self.Bl = frag
                else:
                    self.Br = frag
            elif k == "sb":
                sB = self.ld_sb(kis[e[1]][0])
            elif k == "sched":
                self.sched()
            elif k == "phase":
                q, sl, u = e[1], e[2], e[3]
                begin, end = next(bars)
                if begin:
                    self.begin_phase()
                left = q in ("tl", "bl")
                if self.spec.scale_mode == "pow2":
                    self.do_gemm_pow2(self.C[q], self.Bl if left else self.Br, self.At, sA, sB[0] if left else sB[1], sl)
                else:
                    tgt, tsl = self._pend_target
                    self.do_gemm(self.C[tgt], self.Bl if left else self.Br, self.At, self.fifo1[0], self.fifo1[1],
                                 tsl)
                    self.fifo1 = (sA, sB[0] if left else sB[1])
                    self._pend_target = (q, sl)
                if end:
                    self.end_phase()
            elif k == "drain":
                self._drain()
            elif k == "stage":
                rows = self._stage_round(e[1], rows)
            elif k == "stores":
                c_rsrc = b.buffer_rsrc(cur_vals["c_tile"], cur_vals["c_nbytes"])
                self._store_rows(rows, c_rsrc, cur_vals["b_rows"], cur_vals["a_rows"])
        for k_, v in nxt_vals.items():
            setattr(self, k_, v)

    # ------------------------------------------------------------------ persistent large K: loop schedule
    _LOOP_NB = {"at": 2, "ab": 2, "bl": 2, "br": 2, "sa": 1}  # VMEM instructions per DMA op

    def _loop_trip_events(self, kind: str) -> Tuple[List[tuple], List[tuple]]:
        """One trip of a tile in loop mode, from the PR trip: kind "first" (kiter 0; waits as computed counts), "mid"
        (the looped trips: the PR trip unchanged) or "last" (kiter KB - 2: its prefetch DMAs of K tiles KB, KB + 1 fill
        the next tile's k0 (slot 0, issued in place) and k1 (slot 1, deferred past the C staging, which uses the k1
        slots); the tick-1 wait and the next trip's TL s0 loads go to the next tile's open). Events: ("dma", op, slot,
        tgt, u) with tgt ("cur", d) = K tile kiter + d of this tile or ("nxt", g) = K tile g of the next tile;
        ("brsrc", u, tgt); ("waitk", [tgt...]) vmcnt so that those K tiles' DMAs are done; the rest as in the trip.
        Returns (events, deferred DMAs)."""
        direct = self.spec.epi == "direct"  # no staging: the last trip is a whole PR trip into the next tile
        out: List[tuple] = []
        deferred: List[tuple] = []
        for e in self._trip_events_base():
            k = e[0]
            if k == "dma":
                op, rel, kd, u = e[1], e[2], e[3], e[4]
                slot = u if rel == 0 else 1 - u
                d = u + kd
                if kind == "last" and d >= 2:
                    (out if d == 2 or direct else deferred).append(("dma", op, slot, ("nxt", d - 2), u))
                else:
                    out.append(("dma", op, slot, ("cur", d), u))
            elif k == "brsrc":
                u = e[1]
                if kind != "last":
                    out.append(("brsrc", u, ("cur", u + 2)))
                elif u == 0 or direct:
                    out.append(("brsrc", u, ("nxt", u)))
            elif k == "wait":
                u = e[2]
                if kind == "mid":
                    out.append(e)
                elif kind == "first":
                    out.append(("waitk", [("cur", 1 + u)]))
                elif u == 0:
                    out.append(("waitk", [("cur", 1)]))
                elif direct:
                    out.append(("waitk", [("nxt", 0)]))
            elif k == "pre":
                if kind != "last":
                    out.append(("pre", ("cur", 2)))
                elif direct:
                    out.append(("pre", ("nxt", 0)))
            elif k == "rdB" and kind == "last" and e[2] == 1 and e[3] == 1:
                if direct:
                    out.append(("rdB", "l", 1, 1, ("nxt", 0)))
                # else: B left of the next tile's k0, read at its open
            else:
                out.append(e)
        return out, deferred

    def _loop_tile_events(self, first: bool, mid: int) -> List[Tuple[str, int, List[tuple]]]:
        """The program of one tile as segments (kind, kiter, events): "open" (first tile: the prologue DMAs of k0, k1;
        then the k0 wait, the group-offset barrier and the TL s0 loads), "first", ``mid`` x "mid", "last", "tail"
        (drain, C staging through the k1 slots in 128-row rounds, the next tile's k1 DMAs, this tile's C stores)."""
        direct = self.spec.epi == "direct"
        pro: List[tuple] = []
        if first:
            k0 = [("sa", 0), ("bl", 0), ("at", 0), ("br", 0), ("ab", 0)]
            k1 = [("sa", 1), ("at", 1), ("bl", 1), ("br", 1), ("ab", 1)]
            pro += [("dma", op, i, ("cur", i), None) for op, i in k0 + k1]
        if first or not direct:  # direct: the groups stay one phase apart across tiles (the last trip's loads)
            pro += [("waitk", [("cur", 0)]), ("barg1",), ("bar",), ("rdB", "l", 0, 0), ("rdA", "t", 0, 0), ("sb", 0),
                    ("lgkm",)]
        segs = [("open", 0, pro), ("first", 0, self._loop_trip_events("first")[0])]
        for i in range(mid):
            segs.append(("mid", 2 + 2 * i, self._loop_trip_events("mid")[0]))
        last, deferred = self._loop_trip_events("last")
        segs.append(("last", 2 + 2 * mid, last))
        if direct:
            segs.append(("tail", 0, [("retire",), ("stores",)]))
            return segs
        tail: List[tuple] = [("drain",)]
        for r in range(self.tm // 128):
            tail += [("lgkm",), ("bar",), ("stage", r), ("stageread", r)]
        k1 = deferred + [("dma", "ab", 1, ("nxt", 1), None)]
        if self.spec.xtile:
            return self._xt_segs(segs, tail, k1, first)
        tail += [("lgkm",), ("bar",)] + k1 + [("stores",)]
        segs.append(("tail", 0, tail))
        return segs

    def _xt_plan(self) -> List[Tuple[int, int, int]]:
        """xtile: (phase p, lo, hi): stores lo .. hi - 1 of the previous tile issue right before phase p of the first
        trip, in the xt_spread consecutive memory intervals from phase 1 on."""
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        per = nst // self.spec.xt_spread
        return [(1 + i, i * per, (i + 1) * per) for i in range(self.spec.xt_spread)]

    def _xt_segs(self, segs, tail: List[tuple], k1: List[tuple], first: bool):
        """xtile: the tail keeps the staged rows (("xtsave",): no stores); a steady tile's first trip issues the
        previous tile's stores (("xst", lo, hi) before the planned phases) and, with xt_dma = p, the K-tile-1 DMAs of
        this tile before phase p (ahead of that interval's stores; then the staging's closing lgkm + barrier go: the
        open's TL s0 loads end in lgkmcnt(0) and phase 0's begin barrier, which every wave passes after its staging
        reads, before any of those DMAs)."""
        p_dma = self.spec.xt_dma
        if p_dma:
            tail += [("xtsave",)]
        else:
            tail += [("lgkm",), ("bar",)] + k1 + [("xtsave",)]
        if not first:
            plan = {p: (lo, hi) for p, lo, hi in self._xt_plan()}
            # this tile's K tile 1 into slot 1: the next-tile targets of the previous tile's tail, seen from this tile
            dmas = [("dma", e[1], e[2], ("cur", e[3][1]), None) for e in k1]
            kind, kiter, ev = segs[1]
            out: List[tuple] = []
            p = 0
            for e in ev:
                if e[0] == "phase":
                    if p == p_dma and p_dma:
                        out += dmas
                    if p in plan:
                        out.append(("xst",) + plan[p])
                    p += 1
                out.append(e)
            segs[1] = (kind, kiter, out)
        segs.append(("tail", 0, tail))
        return segs

    @staticmethod
    def _loop_gen(j: int, kiter: int, tgt: tuple) -> tuple:
        return ("k", j, kiter + tgt[1]) if tgt[0] == "cur" else ("k", j + 1, tgt[1])

    def _loop_counts(self, mid: int, ntile: int = 3):
        """Flatten ``ntile`` tiles (the first, then steady ones) and compute every "waitk" count with an in-order VMEM
        issue model (DMAs and C stores). Returns ({(tile, seg kind, event index): vmcnt}, flat events)."""
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        vm: List[Optional[tuple]] = []
        counts: Dict[tuple, int] = {}
        flat = []
        for j in range(ntile):
            for kind, kiter, ev in self._loop_tile_events(j == 0, mid):
                for i, e in enumerate(ev):
                    if e[0] == "dma":
                        vm += [self._loop_gen(j, kiter, e[3])] * self._LOOP_NB[e[1]]
                    elif e[0] == "pre":
                        vm += [self._loop_gen(j, kiter, (e[1][0], e[1][1] + 1))] * self._LOOP_NB["ab"]
                    elif e[0] == "stores":
                        vm += [None] * nst
                    elif e[0] == "xst":
                        vm += [None] * (e[2] - e[1])
                    elif e[0] == "waitk":
                        need = {self._loop_gen(j, kiter, t) for t in e[1]}
                        hits = [q for q, x in enumerate(vm) if x in need]
                        if not hits:
                            raise ValueError(f"persist loop: wait for {need} before any of its DMAs")
                        n = len(vm) - 1 - hits[-1]
                        if n > 63:
                            raise ValueError(f"persist loop: vmcnt {n} > 63")
                        counts[(j, kind, i)] = n
                    flat.append((j, kind, kiter, i, e))
        return counts, flat

    def _loop_vprog(self, flat, counts, grp: int) -> List[tuple]:
        """The verifier program of wave group ``grp`` for the flattened loop-mode tiles."""
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        stage_slots = ["at", "ab", "bl", "br"]
        prog: List[tuple] = []
        bars = None
        cur_seg = None
        for j, kind, kiter, i, e in flat:
            if (j, kind, kiter) != cur_seg:
                cur_seg = (j, kind, kiter)
                seg_ev = [x[4] for x in flat if (x[0], x[1], x[2]) == cur_seg]
                bars = iter(self.phase_barriers(seg_ev))
            k = e[0]
            if k == "dma":
                prog.append(("dma", (e[1], e[2]), self._loop_gen(j, kiter, e[3]), self._LOOP_NB[e[1]]))
            elif k == "waitk":
                prog.append(("wait", counts[(j, kind, i)]))
            elif k == "wait":
                prog.append(("wait", e[1]))
            elif k == "bar":
                prog.append(("bar", False))
            elif k == "barg1":
                if grp == 1:
                    prog.append(("bar", False))
            elif k == "lgkm":
                prog.append(("lgkm",))
            elif k == "rdA":
                half, sl, u = e[1], e[2], e[3]
                g = ("k", j, kiter + u)
                prog += [("rd", ("at" if half == "t" else "ab", u), g)] + ([] if self.spec.sa_pack >= 3 else [("rd", ("sa", u), g)])
            elif k == "rdSA":
                u = e[3]
                prog.append(("rd", ("sa", u), ("k", j, kiter + u)))
            elif k == "rdB":
                side, rel, u = e[1], e[2], e[3]
                g = self._loop_gen(j, kiter, e[4] if len(e) > 4 else ("cur", u + rel))
                prog.append(("rd", ("bl" if side == "l" else "br", (u + rel) % 2), g))
            elif k == "phase":
                begin, end = next(bars)
                if begin:
                    prog += [("lgkm",), ("bar", True)]
                if end:
                    prog.append(("bar", False))
            elif k == "pre":
                g = self._loop_gen(j, kiter, e[1])
                g1 = self._loop_gen(j, kiter, (e[1][0], e[1][1] + 1))
                prog += [("rd", ("at", 0), g)] + ([] if self.spec.sa_pack >= 3 else [("rd", ("sa", 0), g)]) + [("dma", ("ab", 1), g1, 2)]
            elif k == "drain":
                if grp == 0:
                    prog.append(("bar", False))
            elif k == "stage":
                for sl in stage_slots:
                    prog.append(("ldsw", (sl, 1), ("C", j, e[1])))
                prog += [("lgkm",), ("bar", False)]
            elif k == "stageread":
                for sl in stage_slots:
                    prog.append(("ldsr", (sl, 1), ("C", j, e[1])))
            elif k == "stores":
                prog.append(("st", nst))
            elif k == "xst":
                prog.append(("st", e[2] - e[1]))
        if self.spec.epi == "direct" and grp == 0:  # the final offset close
            prog.append(("bar", False))
        return prog

    def _loop_verify(self) -> None:
        """Hazard check (generic verifier, both wave groups) of three loop-mode tiles with 1 and 2 unrolled loop trips
        (as many as the kernel has), and the vmcnt of every computed wait (first tile / steady tiles, the same for
        every unroll): ``self._loop_cnt``. rt (runtime trip count, K >= 768): 1 to 3 loop trips of the emitted program
        (open, first, the loop, last at kiter KB - 2, tail); the counts must agree."""
        if isinstance(self.num_tiles, int):
            mid_actual = self.num_tiles // 2 - 2
            mids = sorted({min(mid_actual, 1), min(mid_actual, 2)})
        else:
            mids = [1, 2, 3]
        res = None
        for mid in mids:
            counts, flat = self._loop_counts(mid)
            self.verify_program({g: self._loop_vprog(flat, counts, g) for g in (0, 1)})
            per = {}
            for j, nm in ((0, "first"), (1, "steady"), (2, "steady2")):
                per[nm] = {(kd, i): n for (jj, kd, i), n in counts.items() if jj == j}
            if per["steady"] != per["steady2"]:
                raise ValueError("persist loop: steady-tile wait counts differ between tiles")
            if any(kd == "mid" for (kd, _) in list(per["first"]) + list(per["steady"])):
                raise ValueError("persist loop: computed wait inside the loop trip")
            key = {"first": per["first"], "steady": per["steady"]}
            if res is not None and res != key:
                raise ValueError("persist loop: wait counts depend on the loop trip count")
            res = key
        self._loop_cnt = res

    def _persist_loop(self) -> None:
        """persist_mode="loop": grid G work-groups (one per CU); work-group w walks tiles w, w + G, ... (the usual
        group_m / XCD order of the linear tile id). The K pipeline runs across tile boundaries: see
        :meth:`_loop_tile_events`. A next tile past the last gets zero-size descriptors (the vmcnt counts stay
        exact)."""
        b, c = self.b, self.c32
        self._loop_verify()
        self.ntiles_all = self.ntiles
        G = self._gstride()
        self._loop_tile(first=True, lin=None)
        start = self.s(b.add(b.block_id_x(), G))
        if self.spec.xtile:  # the staged rows and C geometry of the previous tile ride the tile loop
            nst = (self.tm // C_ROWS_PER_TILE) * 2

            def carry():  # xtile=2: also the next tile's (pid_m, pid_n), computed for its k0 DMAs in the last trip
                return self._xt_out + ([self._loop_nxt["pid_m"], self._loop_nxt["pid_n"]] if self.spec.xtile == 2
                                       else [])

            loop = b.scf_for_iter(start, self.ntiles_all, G, [(f"xc{i}", v) for i, v in enumerate(carry())],
                                  iv_name="pt", elide_trailing_barrier=False)
            with loop as (t, cr):
                cr = list(cr)
                self._xt_in = cr[:nst] + [self.s(v) for v in cr[nst:nst + 2]]
                self._tile_vals(t, pids=(self.s(cr[-2]), self.s(cr[-1])) if self.spec.xtile == 2 else None)
                self._loop_tile(first=False, lin=t)
                b.scf_yield(*carry())
            res = list(loop.results)
            self._xt_in = res[:nst] + [self.s(v) for v in res[nst:nst + 2]]
            self._xt_rsrc = None
            self._xt_store(0, nst)  # the last tile's stores
            return
        if self.spec.epi != "direct":
            with b.scf_for(start, self.ntiles_all, G, iv_name="pt") as t:
                self._tile_vals(t)
                self._loop_tile(first=False, lin=t)
            return
        # direct: the next tile's TL s0 operands (B left, A top slice 0, its scales) come from the last trip
        def carry():
            return list(self.Bl) + list(self.At) + list(self.pre[0]) + list(self.pre[1])

        init = carry()
        loop = b.scf_for_iter(start, self.ntiles_all, G, [(f"tc{i}", v) for i, v in enumerate(init)], iv_name="pt",
                              elide_trailing_barrier=False)
        with loop as (t, cr):
            cr = list(cr)
            self.Bl, self.At, self.pre = cr[0:2], cr[2:4], (cr[4:6], cr[6:8])
            self._tile_vals(t)
            self._loop_tile(first=False, lin=t)
            b.scf_yield(*carry())
        with b.scf_if(b.cmp_lt(self.wave, c(4))):  # close the group offset kept across the tiles
            b.s_barrier_bare()

    def _loop_tile(self, first: bool, lin: Optional[Value]) -> None:
        b, c = self.b, self.c32
        cnt = self._loop_cnt["first" if first else "steady"]
        rt = not isinstance(self.num_tiles, int)  # runtime trips: the loop always emitted (>= 1 trip: K >= 768)
        mid_actual = 1 if rt else self.num_tiles // 2 - 2
        segs = {kd: ev for kd, _, ev in self._loop_tile_events(first, min(mid_actual, 1))}
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        self.P = [zero] * 4
        self.Br = None
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        last_q = [e for e in self._trip_events_base() if e[0] == "phase"][-1][1]
        self._pend_target = (last_q, 1)
        self._loop_nxt = None
        self._xt_rsrc = None  # xtile: the previous tile's C descriptor, built at this tile's first store
        self._loop_emit(segs["open"], "open", 0, cnt)
        self._loop_emit(segs["first"], "first", 0, cnt)
        if mid_actual > 0:
            init = self._state()
            names = [f"st{i}" for i in range(len(init))]
            loop = b.scf_for_iter(c(2), self.k_ub if rt else c(self.num_tiles - 2), c(2), list(zip(names, init)),
                                  iv_name="kt", elide_trailing_barrier=False)
            with loop as (kt, carried):
                self._set_state(carried)
                self._loop_emit(segs["mid"], "mid", kt, cnt)
                b.scf_yield(*self._state())
            self._set_state(loop.results)
        # the next tile's values (zero-size descriptors when it does not exist)
        cur_vals = self._tile_snapshot()
        cur = b.block_id_x() if lin is None else lin
        nxt = self.s(b.add(cur, self._gstride()))
        valid = b.cmp_lt(nxt, self.ntiles_all)
        # past the last tile: this tile's values (in-range pointers and B scales) with zero-size DMAs
        self._tile_vals(self.s(b.select(valid, nxt, cur)))
        self.a_nbytes = self.s(b.select(valid, self.a_nbytes, c(0)))
        self.b_nbytes = self.s(b.select(valid, self.b_nbytes, c(0)))
        self.tile_valid = valid
        self._loop_nxt = self._tile_snapshot()
        for k_, v in cur_vals.items():
            setattr(self, k_, v)
        self.tile_valid = None
        self._loop_emit(segs["last"], "last", self.nt_m2 if rt else self.num_tiles - 2, cnt)
        self._loop_emit(segs["tail"], "tail", 0, cnt)

    def _loop_emit(self, ev: List[tuple], kind: str, kiter, cnt: Dict[tuple, int]) -> None:
        """Emit one loop-mode segment (``kiter``: Python int or the loop's SGPR induction variable)."""
        b, c = self.b, self.c32
        bars = iter(self.phase_barriers(ev))
        sA, sB = None, None
        sa_def = self.spec.sa_pack >= 3
        sa_buf: Dict[Tuple[int, int], List[Value]] = {}
        brs: Dict[tuple, Value] = {}
        rows = None
        edge = kind in ("open", "tail")

        def kiv(d: int) -> Value:
            if isinstance(kiter, int):
                return c(kiter + d)
            return self.s(b.add(kiter, c(d))) if d else kiter

        def at(tgt, fn):
            if tgt[0] == "cur":  # rt: no max(., 0) on its descriptor size (a compile-time shape proves it away)
                self._in_k = bool(self.spec.rt)
                r = fn(kiv(tgt[1]))
                self._in_k = False
                return r
            save = self._tile_snapshot()
            sbr = self.__dict__.pop("_sb_row_rsrc", None)  # sb_load="soff": the next tile's own B-scale descriptor
            for k_, v in self._loop_nxt.items():
                setattr(self, k_, v)
            r = fn(c(tgt[1]))
            for k_, v in save.items():
                setattr(self, k_, v)
            self.__dict__.pop("_sb_row_rsrc", None)
            if sbr is not None:
                self._sb_row_rsrc = sbr
            return r

        for i, e in enumerate(ev):
            k = e[0]
            if k == "dma":
                op, slot, tgt, u = e[1], e[2], e[3], e[4]

                def go(kk, op=op, slot=slot, tgt=tgt, u=u):
                    if op in ("bl", "br"):
                        (self.copy_bl if op == "bl" else self.copy_br)(slot, kk, brs.get((u, tgt)))
                    else:
                        {"at": self.copy_at, "ab": self.copy_ab, "sa": self.copy_sa}[op](slot, kk)

                if edge:
                    self.sched()
                at(tgt, go)
                if edge:
                    self.sched()
            elif k == "brsrc":
                brs[(e[1], e[2])] = at(e[2], self._b_rsrc)
            elif k == "waitk":
                b.s_waitcnt(vmcnt=cnt[(kind, i)])
            elif k == "wait":
                b.s_waitcnt(vmcnt=e[1])
            elif k == "barg1":
                with b.scf_if(b.cmp_ge(self.wave, c(4))):
                    b.s_barrier_bare()
            elif k == "bar":
                b.s_barrier_bare()
            elif k == "lgkm":
                b.s_waitcnt(lgkmcnt=0)
            elif k == "rdA":
                half, sl, u = e[1], e[2], e[3]
                self.At = self.rd_a((self.a_t if half == "t" else self.a_b)[u], sl)
                if not sa_def:
                    sA = self.rd_sa(u, 0 if half == "t" else 1, sl)
            elif k == "rdSA":
                self._rd_sa_def(e[1], e[2], e[3], sa_buf)
            elif k == "rdB":
                side, rel, u = e[1], e[2], e[3]
                frag = self.rd_b((self.b_l if side == "l" else self.b_r)[(u + rel) % 2])
                if side == "l":
                    self.Bl = frag
                else:
                    self.Br = frag
            elif k == "sb":
                sB = self.ld_sb(kiv(e[1]))
            elif k == "sched":
                self.sched()
            elif k == "phase":
                q, sl, u = e[1], e[2], e[3]
                if (sB if sa_def else sA) is None:  # TL s0 of the trip: the loads of the open / the previous trip's "pre"
                    sA, sB = self.pre
                begin, end = next(bars)
                if begin:
                    self.begin_phase()
                left = q in ("tl", "bl")
                if self.spec.scale_mode == "pow2":
                    self.do_gemm_pow2(self.C[q], self.Bl if left else self.Br, self.At, sA, sB[0] if left else sB[1],
                                      sl)
                else:
                    tgt_q, tsl = self._pend_target
                    self.do_gemm(self.C[tgt_q], self.Bl if left else self.Br, self.At, self.fifo1[0], self.fifo1[1],
                                 tsl)
                    self.fifo1 = (self._sa_next_def(q, sl, sa_buf) if sa_def else sA, sB[0] if left else sB[1])
                    self._pend_target = (q, sl)
                if end:
                    self.end_phase()
            elif k == "pre":
                tgt = e[1]
                self.At = self.rd_a(self.a_t[0], 0)
                sa = [b.const_f32(0.0)] * 2 if sa_def else self.rd_sa(0, 0, 0, cache=False)
                self.sched()
                sb = at(tgt, self.ld_sb)
                at((tgt[0], tgt[1] + 1), lambda kk: self.copy_ab(1, kk))
                self.pre = (sa, sb)
            elif k == "drain":
                self._drain()
            elif k == "stage":
                rows = self._stage_round(e[1], rows)
            elif k == "stageread":
                pass
            elif k == "stores":
                if self.spec.epi == "direct":
                    self._epilogue_direct()
                else:
                    self._store_rows(rows, b.buffer_rsrc(self.c_tile, self.c_nbytes), self.b_rows, self.a_rows)
            elif k == "xtsave":  # xtile: this tile's staged rows and C geometry, stored in the next tile's first trip
                self._xt_out = [v4 for _, _, v4 in rows] + [self.pid_m, self.pid_n]
            elif k == "xst":
                self._xt_store(e[1], e[2])
            elif k == "retire":  # the last partials (as _drain, without the group-offset close)
                if self.spec.scale_mode != "pow2" and self.spec.mutant != "k_skip_last":
                    q, sl = self._pend_target
                    last = self.C[q]
                    for m0 in range(2):
                        for n0 in range(2):
                            ci = n0 * 4 + sl * 2 + m0
                            sc = b.fmul(self.fifo1[0][m0], self.fifo1[1])
                            part, acc = self.P[n0 * 2 + m0], last[ci]
                            last[ci] = b.vec_pack([b.fma(b.vec_extract(part, x), sc, b.vec_extract(acc, x))
                                                   for x in range(4)], F32)
        if kind == "open" and (sB if sa_def else sA) is not None:
            self.pre = ([b.const_f32(0.0)] * 2 if sa_def else sA, sB)

    def _stage_round(self, r: int, rows):
        """Round r of the C staging: the 128 rows of c-tiles 4r .. 4r + 3 through the k1 slots; the rows read back
        to registers are appended to ``rows``. (The surrounding waits and barriers are events of the schedule.)"""
        b, c = self.b, self.c32
        rows = [] if rows is None else rows
        lane, wave_m, wave_n = self.lane, self.wave_m, self.wave_n
        l16 = b.land(lane, c(15))
        lg = b.lshr(lane, c(4))
        slots = [self.a_t[1], self.a_b[1], self.b_l[1], self.b_r[1]]
        row_in_tile = b.add(b.mul(wave_m, c(16)), l16)
        col_lane = b.add(b.add(b.mul(b.land(lg, c(1)), c(64)), b.mul(wave_n, c(16))), b.mul(b.lshr(lg, c(1)), c(8)))
        for qname, qm, qn in self._quads():
            if qm != r:
                continue
            Cq = self.C[qname]
            for m in range(4):
                h = []
                for n0 in range(2):
                    v = b.vec_cast_f32_to(Cq[n0 * 4 + m], self.out_t)
                    h.append(b.vec_bitcast(v, VectorType(I32, 2)))
                x0, y0 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 0), b.vec_extract(h[1], 0)], [I32, I32],
                               result_name_hint="ps").results
                x1, y1 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 1), b.vec_extract(h[1], 1)], [I32, I32],
                               result_name_hint="ps").results
                v4 = b.vec_pack([x0, x1, y0, y1] if self.spec.mutant != "c_col_swap" else [x0, y0, x1, y1], I32)
                col = b.add(col_lane, c(qn * BLOCK_N))
                off = b.add(b.mul(row_in_tile, c(C_PITCH)), b.mul(col, c(2)))
                b.smem_store_vN(slots[m], [b.lshr(off, c(2))], v4, 4)
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        row_of_pair = b.lshr(lane, c(5))
        lane_col = b.mul(b.land(lane, c(31)), c(8))
        for m in range(4):
            for pair in range(2):
                rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
                src = b.add(b.mul(rit, c(C_PITCH)), b.mul(lane_col, c(2)))
                v4 = b.smem_load_vN(slots[m], b.lshr(src, c(2)), dtype=I32, n=4)
                row0 = r * 128 + m * C_ROWS_PER_TILE
                rows.append(((rit, row0) if self.rt_rows else b.add(rit, c(row0)), lane_col, v4))
        return rows

    def _persist(self) -> None:
        """grid G work-groups; work-group w walks tiles w, w + G, ...: wait for the tile's DMAs, compute both K tiles
        from LDS, stage C through LDS into registers, issue the next tile's DMAs, then this tile's C stores (they
        stay in flight under the next tile: the next wait counts them as younger than the DMAs)."""
        b = self.b
        nst = (self.tm // C_ROWS_PER_TILE) * 2  # C store instructions per wave
        self.ntiles_all = self.ntiles  # defined at the top level (later _pids calls sit in nested regions)
        self._issue_tile_dmas()
        self._persist_tile(first=True)
        G = self._gstride()
        start = self.s(b.add(b.block_id_x(), G))
        with b.scf_for(start, self.ntiles_all, G, iv_name="pt") as t:
            self._tile_vals(t)
            self._persist_tile(first=False, nst=nst, lin=t)

    def _persist_tile(self, first: bool, nst: int = 0, lin: Optional[Value] = None) -> None:
        b, c = self.b, self.c32
        # every wave waits for its own DMAs before the group-offset barrier: the leading group's reads after its first
        # barrier then see the lagging group's DMAs (that group's wait precedes the barrier they meet at)
        if self.spec.mutant != "race_nowait":
            b.s_waitcnt(vmcnt=0 if first else nst)
        with b.scf_if(b.cmp_ge(self.wave, c(4))):
            b.s_barrier_bare()
        zero = b.zero_vec_f32(4)
        self.C = {q: [zero] * 8 for q in ("tl", "tr", "bl", "br")}
        if self.spec.mutant == "race_nowait":
            b.s_waitcnt(vmcnt=0 if first else nst)
        b.s_barrier_bare()
        self.sched()
        self.Bl = self.rd_b(self.b_l[0])
        self.Br = None
        self.P = [zero] * 4
        self.fifo1 = ([b.const_f32(0.0)] * 2, b.const_f32(0.0))
        self.pre = self._prefetch_first(c(0))
        b.s_waitcnt(lgkmcnt=0)
        last_q = [e for e in self.trip_events() if e[0] == "phase"][-1][1]
        self._pend_target = (last_q, 1)
        self._iteration(c(0), last_static=True)
        self._drain()
        rows = self._stage_c()
        # next tile: its DMAs before this tile's stores
        c_rsrc = b.buffer_rsrc(self.c_tile, self.c_nbytes)
        b_rows_left = self.b_rows
        a_rows = self.a_rows
        cur = b.block_id_x() if lin is None else lin
        nxt = self.s(b.add(cur, self._gstride()))
        with b.scf_if(b.cmp_lt(nxt, self.ntiles_all)):
            self._tile_vals(nxt)
            self._issue_tile_dmas()
        self._store_rows(rows, c_rsrc, b_rows_left, a_rows)

    def _stage_c(self) -> List[Tuple[Value, Value, Value]]:
        """C through the A / B tile slots into registers: (row in tile, column, 8 x out values) per store."""
        b, c, spec = self.b, self.c32, self.spec
        lane, wave_m, wave_n = self.lane, self.wave_m, self.wave_n
        l16 = b.land(lane, c(15))
        lg = b.lshr(lane, c(4))
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        row_in_tile = b.add(b.mul(wave_m, c(16)), l16)
        col_lane = b.add(b.add(b.mul(b.land(lg, c(1)), c(64)), b.mul(wave_n, c(16))), b.mul(b.lshr(lg, c(1)), c(8)))
        for qname, qm, qn in self._quads():
            Cq = self.C[qname]
            for m in range(4):
                h = []
                for n0 in range(2):
                    v = b.vec_cast_f32_to(Cq[n0 * 4 + m], self.out_t)
                    h.append(b.vec_bitcast(v, VectorType(I32, 2)))
                x0, y0 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 0), b.vec_extract(h[1], 0)], [I32, I32],
                               result_name_hint="ps").results
                x1, y1 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 1), b.vec_extract(h[1], 1)], [I32, I32],
                               result_name_hint="ps").results
                v4 = b.vec_pack([x0, x1, y0, y1], I32)
                col = b.add(col_lane, c(qn * BLOCK_N))
                off = b.add(b.mul(row_in_tile, c(C_PITCH)), b.mul(col, c(2)))
                b.smem_store_vN(self.c_slots[qm * 4 + m], [b.lshr(off, c(2))], v4, 4)
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()
        row_of_pair = b.lshr(lane, c(5))
        lane_col = b.mul(b.land(lane, c(31)), c(8))
        out = []
        for ct in range(self.tm // C_ROWS_PER_TILE):
            for pair in range(2):
                rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
                src = b.add(b.mul(rit, c(C_PITCH)), b.mul(lane_col, c(2)))
                v4 = b.smem_load_vN(self.c_slots[ct], b.lshr(src, c(2)), dtype=I32, n=4)
                out.append(((rit, ct * C_ROWS_PER_TILE) if self.rt_rows else b.add(rit, c(ct * C_ROWS_PER_TILE)),
                            lane_col, v4))
        b.s_waitcnt(lgkmcnt=0)
        b.s_barrier_bare()  # every wave read its rows: the slots are free for the next tile's DMAs
        return out

    def _xt_store(self, lo: int, hi: int) -> None:
        """xtile: stores lo .. hi - 1 (staging order: round r, 32-row group m, pair; index 8 r + 2 m + pair) of the
        previous tile from the carried rows and tile ids (``self._xt_in``: 16 row vectors, pid_m, pid_n); its row
        counts and C descriptor are rebuilt once per tile as :meth:`_tile_vals` builds them (two carried SGPRs, not
        four: the rt mixed kernels are near the SGPR limit)."""
        b, c = self.b, self.c32
        nst = (self.tm // C_ROWS_PER_TILE) * 2
        v4s, (pm, pn) = self._xt_in[:nst], self._xt_in[nst:]
        if self._xt_rsrc is None:
            N, csz = self.N, 2
            a_rows = self.s(self.smin(self.s(b.sub(self.M, b.mul(pm, c(self.tm)))), self.tm))
            b_rows = self.s(self.smin(self.s(b.sub(c(N), b.mul(pn, c(self.tn)))), self.tn))
            if isinstance(N, int):
                c_off = b.add(b.mul(b.zext(pm, I64), b.const_i64(self.tm * N * csz)),
                              b.mul(b.zext(pn, I64), b.const_i64(self.tn * csz)))
            else:
                c_off = b.add(b.mul(b.zext(self.s(b.mul(pm, c(self.tm * csz))), I64), b.zext(N, I64)),
                              b.mul(b.zext(pn, I64), b.const_i64(self.tn * csz)))
            c_nbytes = self.s(b.mul(b.add(b.mul(b.sub(a_rows, c(1)), c(N)), b_rows), c(csz)))
            row_of_pair = b.lshr(self.lane, c(5))
            self._xt_rsrc = (b.buffer_rsrc(b.global_ptr_add(self.pc, c_off), c_nbytes), row_of_pair,
                             b.mul(b.land(self.lane, c(31)), c(8)), a_rows, b_rows)
        rsrc, row_of_pair, lane_col, a_rows, b_rows = self._xt_rsrc
        rows = []
        for i in range(lo, hi):
            r, rem = divmod(i, 8)
            m, pair = divmod(rem, 2)
            rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
            row0 = r * 128 + m * C_ROWS_PER_TILE
            rows.append(((rit, row0) if self.rt_rows else b.add(rit, c(row0)), lane_col, v4s[i]))
        self._store_rows(rows, rsrc, b_rows, a_rows, pair_of=[i % 2 for i in range(lo, hi)])

    def _store_rows(self, rows, rsrc: Value, b_rows_left: Value, a_rows: Optional[Value] = None,
                    pair_of: Optional[List[int]] = None) -> None:
        b, c, spec = self.b, self.c32, self.spec
        n_tail = self._n_tail()
        cp = self._c_cp()
        if self.rt_rows and getattr(self, "_kbr", False):
            # rt K branch: a whole tile (uniform branch: tm rows, tn columns in range) stores without the N-tail
            # predicate: the pair's tile-invariant lane offset (rit N + lane_col) 2 (_full_offsets, before the tile
            # loop) and the row offset row0 N 2 in SOFFSET (no row is past M, so no store relies on the bounds check)
            # (a_rows <= tm and b_rows <= tn: the sum is tm + tn exactly for a whole tile)
            br = b.scf_if_else(b.cmp_eq(b.add(a_rows, b_rows_left), c(self.tm + self.tn)))
            with br as (full_ctx, tail_ctx):
                with full_ctx:
                    for i, ((_, row0), _, v4) in enumerate(rows):  # rows alternate pair 0 / 1 (staging order)
                        pair = i % 2 if pair_of is None else pair_of[i]
                        self._store(rsrc, self._full_base[pair], b.vec_bitcast(v4, VectorType(self.out_t, 8)), cp,
                                    soff=self._full_soff[row0])
                with tail_ctx:
                    for c_row, lane_col, v4 in rows:
                        self._rt_store_row(rsrc, *c_row, lane_col, v4, cp, b_rows_left)
            return
        for c_row, lane_col, v4 in rows:
            if self.rt_rows:
                self._rt_store_row(rsrc, *c_row, lane_col, v4, cp, b_rows_left)
                continue
            goff = b.mul(b.add(b.mul(c_row, c(self.N)), lane_col), c(2))
            hv = b.vec_bitcast(v4, VectorType(self.out_t, 8))
            if n_tail:
                goff = b.select(b.cmp_lt(lane_col, b_rows_left), goff, c(0x7FFFFFF0))
            self._store(rsrc, goff, hv, cp)

    def _rt_store_row(self, rsrc: Value, rit: Value, row0: int, lane_col: Value, v4: Value, cp: int,
                      b_rows: Value) -> None:
        """rt, persist loop: the C store of tile row rit + row0 (staged, stored after the next tile's DMAs), 8 columns
        from lane_col: the per-lane offset (rit N + lane_col) 2 (common to the rows), the N tail as an out-of-range
        offset (0x7FFFFFF0 + row0 N 2 stays past the descriptor), plus the row's SGPR offset row0 N 2. (A compile-time
        N folds the same way; the row index kept per row for a runtime N multiply spilled VGPRs.)"""
        b, c = self.b, self.c32
        hv = b.vec_bitcast(v4, VectorType(self.out_t, 8))
        base = b.select(b.cmp_lt(lane_col, b_rows), b.mul(b.add(b.mul(rit, self.N), lane_col), c(2)), c(0x7FFFFFF0))
        self._store(rsrc, b.add(base, self.s(b.mul(self.N, c(row0 * 2)))) if row0 else base, hv, cp)

    def _sk_accs(self):
        """The accumulators a split-K partial carries: (quadrant, index) of every live quadrant."""
        return [(q, i) for q, _, _ in self._quads() for i in range(8)]

    def _quads(self):
        allq = [("tl", 0, 0), ("tr", 0, 1), ("bl", 1, 0), ("br", 1, 1)]
        return [x for x in allq if x[0] not in self.dropped]

    def _splitk_fixup(self) -> Value:
        if self.spec.sk_mode == "ticket":
            return self._splitk_ticket()
        """Split-K: every CTA stores its fp32 accumulators (per wave, lane-native order: one dwordx4 store covers 1 KiB)
        to ``ws[tile][split]``, releases them, and adds 1 to ``cnt[tile]``; the CTA that reads S - 1 is the tile's last:
        it acquires, sums the S partials in split order 0..S-1 (its own from registers), stores C and resets the
        counter. The bits do not depend on which split arrives last."""
        b, c, spec = self.b, self.c32, self.spec
        accs = self._sk_accs()
        per_wave = len(accs) * 1024
        tile_bytes = 8 * per_wave
        base = b.mul(b.zext(self.tile_id, I64), b.const_i64(self.S * tile_bytes))
        ws = b.global_ptr_add(self.p_ws, b.add(base, b.zext(b.mul(self.wave, c(per_wave)), I64)))
        rsrc = b.buffer_rsrc(ws, c(self.S * tile_bytes))
        voff = b.mul(self.lane, c(16))
        my = self.s(b.mul(self.split, c(tile_bytes)))
        for j, (q, i) in enumerate(accs):  # write-through partials (sc0 sc1): no L2 write-back fence needed
            b._op("tile.buffer_store_vN", [rsrc, voff, self.s(b.add(my, c(j * 1024))), self.C[q][i]],
                  attrs={"cachepolicy": self._sk_cp()})
        b.s_waitcnt(vmcnt=0)
        b.sync()
        flag = self.lds_sa[0]
        self._skci = self._sk_cnt_idx()  # (outside the lane-0 branch: the fold's reset uses it too)
        with b.scf_if(b.cmp_eq(self.tid, c(0))):
            old = b.global_atomic_add(self.p_cnt, self._skci, c(1), ordering="monotonic")
            b.smem_store_vN(flag, [c(0)], b.bitcast(old, F32), 1)
        b.sync()
        old = self.s(b.bitcast(b.vec_extract(b.smem_load_vN(flag, c(0), dtype=F32, n=1), 0), I32))
        order = list(range(self.S))
        if spec.mutant == "sk_order":
            order = order[::-1]
        self._sk_reduce = (rsrc, voff, tile_bytes, accs, order)
        return b.cmp_eq(old, c(self.S - 1))

    def _splitk_ticket(self) -> Value:
        """sk_mode="ticket": cnt[2 tile] hands out tickets at the end of the K loop; ticket S - 1 is the folder. The
        others store their partials (write-through), wait for them, and add 1 to cnt[2 tile + 1]."""
        b, c, spec = self.b, self.c32, self.spec
        accs = self._sk_accs()
        per_wave = len(accs) * 1024
        tile_bytes = 8 * per_wave
        base = b.mul(b.zext(self.tile_id, I64), b.const_i64(self.S * tile_bytes))
        ws = b.global_ptr_add(self.p_ws, b.add(base, b.zext(b.mul(self.wave, c(per_wave)), I64)))
        rsrc = b.buffer_rsrc(ws, c(self.S * tile_bytes))
        voff = b.mul(self.lane, c(16))
        flag = self.lds_sa[0]
        b.sync()  # every wave is past its last read of the scale slot that carries the ticket
        t2 = self.s(b.mul(self.tile_id, c(2)))
        with b.scf_if(b.cmp_eq(self.tid, c(0))):
            old = b.global_atomic_add(self.p_cnt, t2, c(1), ordering="monotonic")
            b.smem_store_vN(flag, [c(0)], b.bitcast(old, F32), 1)
        b.sync()
        ticket = self.s(b.bitcast(b.vec_extract(b.smem_load_vN(flag, c(0), dtype=F32, n=1), 0), I32))
        last = b.cmp_eq(ticket, c(self.S - 1))
        with b.scf_if(b.cmp_ne(ticket, c(self.S - 1))):
            my = self.s(b.mul(self.split, c(tile_bytes)))
            for j, (q, i) in enumerate(accs):
                b._op("tile.buffer_store_vN", [rsrc, voff, self.s(b.add(my, c(j * 1024))), self.C[q][i]],
                      attrs={"cachepolicy": self._sk_cp()})
            b.s_waitcnt(vmcnt=0)
            b.sync()
            with b.scf_if(b.cmp_eq(self.tid, c(0))):
                b.global_atomic_add(self.p_cnt, self.s(b.add(t2, c(1))), c(1), ordering="monotonic")
        order = list(range(self.S))
        if spec.mutant == "sk_order":
            order = order[::-1]
        self._sk_reduce = (rsrc, voff, tile_bytes, accs, order)
        return last

    def _sk_poll(self, idx: Value, target: int) -> Value:
        """Spin until cnt[idx] >= target (sc0 sc1 loads, coherent across XCDs); returns an opaque SGPR zero that the
        partial loads add to their offsets (they cannot be scheduled above the wait)."""
        b, c = self.b, self.c32
        tmpl = ("${:private}skp${:uid}_top:\n"
                "global_load_dword $0, $2, $3 sc0 sc1\n"
                "s_waitcnt vmcnt(0)\n"
                "v_readfirstlane_b32 $1, $0\n"
                "s_cmp_ge_u32 $1, $4\n"
                "s_cbranch_scc1 ${:private}skp${:uid}_done\n"
                "s_sleep 1\n"
                "s_branch ${:private}skp${:uid}_top\n"
                "${:private}skp${:uid}_done:\n"
                "s_mov_b32 $1, 0")
        voff = b.add(b.mul(self.lane, c(0)), b.mul(idx, c(4)))
        return b.inline_asm_multi(tmpl, "=&v,=&s,v,s,s", [voff, self.p_cnt, c(target)], result_types=[I32, I32])[1]

    def _splitk_reduce(self) -> None:
        b, c, spec = self.b, self.c32, self.spec
        rsrc, voff, tile_bytes, accs, order = self._sk_reduce
        if spec.sk_mode == "ticket":
            t2 = self.s(b.mul(self.tile_id, c(2)))
            # every wave polls (no barrier needed); the opaque zero orders its partial loads after the wait
            z = c(0) if spec.mutant == "race_nowait" else self._sk_poll(self.s(b.add(t2, c(1))), self.S - 1)
            voffz = b.add(voff, z)
            # the folder's own slot was never written: an out-of-range offset reads nothing (the select drops it)
            vo = [b.select(b.cmp_eq(self.split, c(s2)), c(0x7FFFFFF0), voffz) for s2 in range(self.S)]
            for j, (q, i) in enumerate(accs):
                tot = None
                for s2 in order:
                    v = b._op("tile.buffer_load_vN", [rsrc, vo[s2], c(s2 * tile_bytes + j * 1024)],
                              [VectorType(F32, 4)], attrs={"dwords": 4, "elem_type": "f32",
                                                           "aux": self._sk_cp()}).result
                    mine = b.cmp_eq(self.split, c(s2))
                    v = b.vec_pack([b.select(mine, b.vec_extract(self.C[q][i], e), b.vec_extract(v, e))
                                    for e in range(4)], F32)
                    tot = v if tot is None else b.vec_pack(
                        [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
                self.C[q][i] = tot
            if spec.mutant != "sk_noreset":
                with b.scf_if(b.cmp_eq(self.tid, c(0))):
                    b.global_store(self.p_cnt, t2, c(0), align=4)
                    b.global_store(self.p_cnt, self.s(b.add(t2, c(1))), c(0), align=4)
            return
        if spec.skx & 6:
            self._splitk_reduce_x(rsrc, voff, tile_bytes, accs, order)
            return
        for j, (q, i) in enumerate(accs):
            tot = None
            for s2 in order:  # sc0 sc1 loads: coherent with the write-through partials of other XCDs (no acquire fence)
                v = b._op("tile.buffer_load_vN", [rsrc, voff, c(s2 * tile_bytes + j * 1024)], [VectorType(F32, 4)],
                          attrs={"dwords": 4, "elem_type": "f32", "aux": self._sk_cp()}).result
                mine = b.cmp_eq(self.split, c(s2))
                v = b.vec_pack([b.select(mine, b.vec_extract(self.C[q][i], e), b.vec_extract(v, e)) for e in range(4)],
                               F32)
                tot = v if tot is None else b.vec_pack(
                    [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
            self.C[q][i] = tot
        if spec.mutant != "sk_noreset":
            with b.scf_if(b.cmp_eq(self.tid, c(0))):
                b.global_store(self.p_cnt, self._skci, c(0), align=4)

    def _sk_cnt_idx(self) -> Value:
        """The tile's split-K counter (i32 index): tile_id; skx bit 8: 32 tile_id (one counter per 128-byte line)."""
        if self.spec.skx & 8:
            return self.s(self.b.mul(self.tile_id, self.c32(32)))
        return self.tile_id

    def _sk_cp(self) -> int:
        """Cache bits of the split-K partial stores / fold loads: sc0 sc1 (system scope), skx bit 1: sc1 (agent)."""
        return 16 if self.spec.skx & 1 else CP_WT

    def _splitk_reduce_x(self, rsrc: Value, voff: Value, tile_bytes: int, accs, order) -> None:
        """skx bits 2 / 4 ("last"): the fold of ``_splitk_reduce`` with the same values and the same sums in split
        order (own partial from the registers, selected per element). Bit 2: the partial loads of a group of
        accumulators (at most 16 loads) are issued before the group's fold arithmetic (a scheduling fence), so their
        latencies overlap instead of the compiler's load-use interleave. Bit 4: the folder's own slot is not loaded
        (an out-of-range voffset: no fetch, the select drops the zeros)."""
        b, c, spec = self.b, self.c32, self.spec
        cp = self._sk_cp()
        if spec.skx & 4:
            vo = {s2: b.select(b.cmp_eq(self.split, c(s2)), c(0x7FFFFFF0), voff) for s2 in order}
        else:
            vo = {s2: voff for s2 in order}
        bulk = spec.skx & 2
        grp = max(1, 16 // self.S) if bulk else 1
        for g0 in range(0, len(accs), grp):
            part = list(enumerate(accs))[g0:g0 + grp]
            if bulk:
                b.sched_barrier(0)
            ld = {}
            for j, _ in part:
                for s2 in order:
                    ld[(j, s2)] = b._op("tile.buffer_load_vN", [rsrc, vo[s2], c(s2 * tile_bytes + j * 1024)],
                                        [VectorType(F32, 4)], attrs={"dwords": 4, "elem_type": "f32",
                                                                     "aux": cp}).result
            if bulk:
                b.sched_barrier(0)
            for j, (q, i) in part:
                tot = None
                for s2 in order:
                    mine = b.cmp_eq(self.split, c(s2))
                    v = b.vec_pack([b.select(mine, b.vec_extract(self.C[q][i], e), b.vec_extract(ld[(j, s2)], e))
                                    for e in range(4)], F32)
                    tot = v if tot is None else b.vec_pack(
                        [b.fadd(b.vec_extract(tot, e), b.vec_extract(v, e)) for e in range(4)], F32)
                self.C[q][i] = tot
        if spec.mutant != "sk_noreset":
            with b.scf_if(b.cmp_eq(self.tid, c(0))):
                b.global_store(self.p_cnt, self._skci, c(0), align=4)

    # ---------------------------------------------------------------- epilogue
    def _epilogue(self) -> None:
        if self.spec.epi == "direct":
            self._epilogue_direct()
            return
        b, c, spec = self.b, self.c32, self.spec
        lane, wave_m, wave_n = self.lane, self.wave_m, self.wave_n
        l16 = b.land(lane, c(15))
        lg = b.lshr(lane, c(4))
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.sync()
        quads = self._quads()
        row_in_tile = b.add(b.mul(wave_m, c(16)), l16)
        col_lane = b.add(b.add(b.mul(b.land(lg, c(1)), c(64)), b.mul(wave_n, c(16))), b.mul(b.lshr(lg, c(1)), c(8)))
        if spec.epi_il:
            self._epilogue_il(quads, row_in_tile, col_lane)
            return
        for qname, qm, qn in quads:
            Cq = self.C[qname]
            for m in range(4):
                h = []
                for n0 in range(2):
                    v = b.vec_cast_f32_to(Cq[n0 * 4 + m], self.out_t)
                    h.append(b.vec_bitcast(v, VectorType(I32, 2)))
                x0, y0 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 0), b.vec_extract(h[1], 0)], [I32, I32],
                               result_name_hint="ps").results
                x1, y1 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 1), b.vec_extract(h[1], 1)], [I32, I32],
                               result_name_hint="ps").results
                words = [x0, x1, y0, y1] if spec.mutant != "c_col_swap" else [x0, y0, x1, y1]
                v4 = b.vec_pack(words, I32)
                slot = self.c_slots[qm * 4 + m]
                col = b.add(col_lane, c(qn * BLOCK_N))
                off = b.add(b.mul(row_in_tile, c(C_PITCH)), b.mul(col, c(2)))
                if spec.live:  # rows past M: the 32-row group is dead (a_rows is uniform: a scalar branch)
                    with b.scf_if(b.cmp_lt(c((qm * 4 + m) * C_ROWS_PER_TILE), self.a_rows)):
                        b.smem_store_vN(slot, [b.lshr(off, c(2))], v4, 4)
                else:
                    b.smem_store_vN(slot, [b.lshr(off, c(2))], v4, 4)
        b.sync()
        row_of_pair = b.lshr(lane, c(5))
        lane_col = b.mul(b.land(lane, c(31)), c(8))
        if spec.epi_op != "none":
            self._epi_fused(row_of_pair, lane_col)
            return
        rsrc = b.buffer_rsrc(self.c_tile, self.c_nbytes)
        n_tail = self._n_tail()
        cp = self._c_cp()
        if spec.nstore:  # 16 lanes x 8 columns cover a 128-column row: 4 rows per instruction, one per wave and group
            row_of_pair = b.lshr(lane, c(4))
            lane_col = b.mul(b.land(lane, c(15)), c(8))
        for ct in range(self.tm // C_ROWS_PER_TILE):
            live_if = b.scf_if(b.cmp_lt(c(ct * C_ROWS_PER_TILE), self.a_rows)) if spec.live else None
            if live_if is not None:
                live_if.__enter__()
            for pair in range(1 if spec.nstore else 2):
                if spec.nstore:
                    rit = b.add(b.mul(self.wave, c(4)), row_of_pair)
                else:
                    rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
                src = b.add(b.mul(rit, c(C_PITCH)), b.mul(lane_col, c(2)))
                v4 = b.smem_load_vN(self.c_slots[ct], b.lshr(src, c(2)), dtype=I32, n=4)
                if spec.rt_lean & 2:  # out-of-range N tail, SGPR row offset (no branch, no per-row multiply)
                    self._rt_store_row(rsrc, rit, ct * C_ROWS_PER_TILE, lane_col, v4, cp, self.b_rows)
                    continue
                c_row = b.add(rit, c(ct * C_ROWS_PER_TILE))
                goff = b.mul(b.add(b.mul(c_row, c(self.N)), lane_col), c(2))
                hv = b.vec_bitcast(v4, VectorType(self.out_t, 8))
                if n_tail and spec.epi_pred == "oob":
                    goff = b.select(b.cmp_lt(lane_col, self.b_rows), goff, c(0x7FFFFFF0))
                if n_tail and spec.epi_pred == "exec":
                    with b.scf_if(b.cmp_lt(lane_col, self.b_rows)):
                        self._store(rsrc, goff, hv, cp)
                else:
                    self._store(rsrc, goff, hv, cp)
            if live_if is not None:
                live_if.__exit__(None, None, None)

    def _epilogue_il(self, quads, row_in_tile, col_lane) -> None:
        """epi_il: per 32-row group g (quadrant row qm = g // 4, m = g % 4): stage g + 1 while g is read back and
        stored; one barrier per group makes the next group's staging visible (the groups use distinct slots)."""
        b, c, spec = self.b, self.c32, self.spec
        lane = self.lane
        ng = self.tm // C_ROWS_PER_TILE

        def stage(g):
            qm, m = g // 4, g % 4
            for qname, qm_, qn in quads:
                if qm_ != qm:
                    continue
                Cq = self.C[qname]
                h = []
                for n0 in range(2):
                    v = b.vec_cast_f32_to(Cq[n0 * 4 + m], self.out_t)
                    h.append(b.vec_bitcast(v, VectorType(I32, 2)))
                x0, y0 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 0), b.vec_extract(h[1], 0)],
                               [I32, I32], result_name_hint="ps").results
                x1, y1 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 1), b.vec_extract(h[1], 1)],
                               [I32, I32], result_name_hint="ps").results
                words = [x0, x1, y0, y1] if spec.mutant != "c_col_swap" else [x0, y0, x1, y1]
                v4 = b.vec_pack(words, I32)
                col = b.add(col_lane, c(qn * BLOCK_N))
                off = b.add(b.mul(row_in_tile, c(C_PITCH)), b.mul(col, c(2)))
                b.smem_store_vN(self.c_slots[g], [b.lshr(off, c(2))], v4, 4)

        rsrc = b.buffer_rsrc(self.c_tile, self.c_nbytes)
        n_tail = self._n_tail()
        cp = self._c_cp()
        if spec.nstore:
            row_of_pair = b.lshr(lane, c(4))
            lane_col = b.mul(b.land(lane, c(15)), c(8))
        else:
            row_of_pair = b.lshr(lane, c(5))
            lane_col = b.mul(b.land(lane, c(31)), c(8))

        def store(g):
            for pair in range(1 if spec.nstore else 2):
                if spec.nstore:
                    rit = b.add(b.mul(self.wave, c(4)), row_of_pair)
                else:
                    rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
                src = b.add(b.mul(rit, c(C_PITCH)), b.mul(lane_col, c(2)))
                v4 = b.smem_load_vN(self.c_slots[g], b.lshr(src, c(2)), dtype=I32, n=4)
                if spec.rt_lean & 2:
                    self._rt_store_row(rsrc, rit, g * C_ROWS_PER_TILE, lane_col, v4, cp, self.b_rows)
                    continue
                c_row = b.add(rit, c(g * C_ROWS_PER_TILE))
                goff = b.mul(b.add(b.mul(c_row, c(self.N)), lane_col), c(2))
                hv = b.vec_bitcast(v4, VectorType(self.out_t, 8))
                if n_tail and spec.epi_pred == "oob":
                    goff = b.select(b.cmp_lt(lane_col, self.b_rows), goff, c(0x7FFFFFF0))
                if n_tail and spec.epi_pred == "exec":
                    with b.scf_if(b.cmp_lt(lane_col, self.b_rows)):
                        self._store(rsrc, goff, hv, cp)
                else:
                    self._store(rsrc, goff, hv, cp)

        def live(g, fn):
            if spec.live:  # rows past M: the 32-row group is dead (a uniform scalar branch)
                with b.scf_if(b.cmp_lt(c(g * C_ROWS_PER_TILE), self.a_rows)):
                    fn(g)
            else:
                fn(g)

        live(0, stage)
        b.sync()
        for g in range(ng):
            if g + 1 < ng:
                live(g + 1, stage)
            live(g, store)
            if g + 1 < ng:
                b.sync()

    # ---------------------------------------------------------------- fused epilogue contracts
    def _unpack8(self, v4: Value) -> List[Value]:
        """8 bf16 (4 dwords) -> 8 f32 (exact)."""
        b, c = self.b, self.c32
        out = []
        for i in range(4):
            w = b.vec_extract(v4, i)
            out += [b.bitcast(b.shl(w, c(16)), F32), b.bitcast(b.land(w, c(-65536)), F32)]
        return out

    def _pack_bf16(self, fl: List[Value]) -> Value:
        """f32 list (even length) -> bf16 (round to nearest even) dwords."""
        b = self.b
        h = b.vec_cast_f32_to(b.vec_pack(fl, F32), BF16)
        return b.vec_bitcast(h, VectorType(I32, len(fl) // 2))

    def _ex_rc(self):
        b = self.b
        return (b.exp2_fast, b.rcp_fast) if self.spec.epi_op.endswith("_fast") else (b.exp2, b.rcp)

    def _silu(self, x: Value) -> Value:
        b = self.b
        exp2, rcp = self._ex_rc()
        e = exp2(b.fmul(x, b.const_f32(-1.4426950408889634)))
        return b.fmul(x, rcp(b.fadd(b.const_f32(1.0), e)))

    def _gelu_tanh(self, x: Value) -> Value:
        b = self.b
        exp2, rcp = self._ex_rc()
        u = b.fmul(b.const_f32(0.7978845608028654), b.fma(b.fmul(b.const_f32(0.044715), b.fmul(x, x)), x, x))
        t = b.fsub(b.const_f32(1.0), b.fmul(b.const_f32(2.0),
                                            rcp(b.fadd(b.const_f32(1.0),
                                                       exp2(b.fmul(u, b.const_f32(2.8853900817779268)))))))
        return b.fmul(b.fmul(b.const_f32(0.5), x), b.fadd(b.const_f32(1.0), t))

    def _cstore(self, rsrc: Value, off: Value, val: Value, cp: int) -> None:
        if self.spec.mutant == "no_store":
            return
        if cp:
            self.b._op("tile.buffer_store_vN", [rsrc, off, self.c32(0), val], attrs={"cachepolicy": cp})
        else:
            self.b.buffer_store_vN(rsrc, off, self.c32(0), val)

    def _epi_fused(self, row_of_pair: Value, lane_col: Value) -> None:
        """The fused epilogue contract (``epi_op``) over the LDS-staged bf16 C rows: every lane holds 8 consecutive
        columns of one row (a half-wave one 256-column row)."""
        b, c, spec, N = self.b, self.c32, self.spec, self.N
        op = spec.epi_op[:-5] if spec.epi_op.endswith("_fast") else spec.epi_op
        lane = self.lane
        cp = self._c_cp()
        n_tail = self.half_n or N % TILE_N != 0
        r0 = b.zext(self.s(b.mul(self.pid_m, c(self.tm))), I64)
        n0 = self.s(b.mul(self.pid_n, c(self.tn)))
        col_ok = b.cmp_lt(lane_col, self.b_rows)
        oob = c(0x7FFFFFF0)
        if op == "swiglu":
            ho = N // 2
            otile = b.global_ptr_add(self.pc, b.add(b.mul(r0, b.const_i64(ho * 2)),
                                                    b.zext(b.mul(self.pid_n, c(256)), I64)))
            orsrc = b.buffer_rsrc(otile, self.s(b.mul(b.add(b.mul(b.sub(self.a_rows, c(1)), c(ho)), c(128)), c(2))))
        elif op == "fp8q":
            otile = b.global_ptr_add(self.pc, b.add(b.mul(r0, b.const_i64(N)), b.zext(n0, I64)))
            orsrc = b.buffer_rsrc(otile, self.s(b.add(b.mul(b.sub(self.a_rows, c(1)), c(N)), self.b_rows)))
            g = N // 128
            stile = b.global_ptr_add(self.p_cs, b.mul(b.add(b.mul(r0, b.const_i64(g)),
                                                            b.zext(b.lshr(n0, c(7)), I64)), b.const_i64(4)))
            ngt = b.lshr(b.add(self.b_rows, c(127)), c(7))
            srsrc = b.buffer_rsrc(stile, self.s(b.mul(b.add(b.mul(b.sub(self.a_rows, c(1)), c(g)), ngt), c(4))))
        else:
            orsrc = b.buffer_rsrc(self.c_tile, self.c_nbytes)
        if op == "bias":
            brs = b.buffer_rsrc(self.p_bias, c(N * 2))
            bias = self._unpack8(b.buffer_load_vN(brs, b.mul(b.add(n0, lane_col), c(2)), c(0), I32, 4))
        if op == "res":
            rtile = b.global_ptr_add(self.p_res, b.add(b.mul(r0, b.const_i64(N * 2)), b.zext(b.mul(n0, c(2)), I64)))
            rrs = b.buffer_rsrc(rtile, self.c_nbytes)
        hi_half = b.cmp_ne(b.land(lane, c(16)), c(0))
        rows = []  # every row's LDS read (and residual load) first: the loads overlap instead of one wait per row
        for ct in range(self.tm // C_ROWS_PER_TILE):
            for pair in range(2):
                rit = b.add(b.add(b.mul(self.wave, c(4)), c(pair * 2)), row_of_pair)
                src = b.add(b.mul(rit, c(C_PITCH)), b.mul(lane_col, c(2)))
                v4 = b.smem_load_vN(self.c_slots[ct], b.lshr(src, c(2)), dtype=I32, n=4)
                c_row = b.add(rit, c(ct * C_ROWS_PER_TILE))
                goff = b.mul(b.add(b.mul(c_row, c(N)), lane_col), c(2))
                if n_tail:
                    goff = b.select(col_ok, goff, oob)
                rv = b.buffer_load_vN(rrs, goff, c(0), I32, 4) if op == "res" else None
                rows.append((c_row, goff, v4, rv))
        for c_row, goff, v4, rv in rows:
            if True:
                if op in ("bias", "res", "silu", "gelu_tanh"):
                    f = self._unpack8(v4)
                    if op == "bias":
                        f = [b.fadd(x, y) for x, y in zip(f, bias)]
                    elif op == "res":
                        f = [b.fadd(x, y) for x, y in zip(f, self._unpack8(rv))]
                    elif op == "silu":
                        f = [self._silu(x) for x in f]
                    else:
                        f = [self._gelu_tanh(x) for x in f]
                    self._cstore(orsrc, goff, self._pack_bf16(f), cp)
                elif op == "swiglu":  # lanes 0-15 hold the gate block, 16-31 the up block of the same row
                    words = [b.vec_extract(v4, i) for i in range(4)]
                    part = [b.ds_swizzle_xor(w, 16) for w in words]
                    own = [b.select(hi_half, words[i + 2], words[i]) for i in range(2)]  # this lane's 4 columns
                    oth = [b.select(hi_half, part[i + 2], part[i]) for i in range(2)]
                    gw = [b.select(hi_half, oth[i], own[i]) for i in range(2)]
                    uw = [b.select(hi_half, own[i], oth[i]) for i in range(2)]
                    gate = self._unpack8(b.vec_pack(gw + [c(0), c(0)], I32))[:4]
                    up = self._unpack8(b.vec_pack(uw + [c(0), c(0)], I32))[:4]
                    o = [b.fmul(self._silu(x), y) for x, y in zip(gate, up)]
                    ocol = b.add(b.mul(b.land(lane, c(15)), c(8)), b.select(hi_half, c(4), c(0)))
                    ooff = b.mul(b.add(b.mul(c_row, c(N // 2)), ocol), c(2))
                    self._cstore(orsrc, ooff, self._pack_bf16(o), cp)
                else:  # fp8q
                    f = self._unpack8(v4)
                    m = b.const_f32(1e-10)
                    for x in f:
                        m = b.fmax(m, b.fabs(x))
                    for xm in (1, 2, 4, 8):
                        m = b.fmax(m, b.bitcast(b.dpp_xor(b.bitcast(m, I32), xm), F32))
                    scale = b.fmul(m, b.const_f32(1.0 / 448.0))
                    inv = b.fdiv(b.const_f32(1.0), scale)
                    # max(p, -448): NaN / Inf inputs give aiter's bytes (finite |p| <= 448 (1 + eps) is unchanged)
                    lo = b.const_f32(-448.0)
                    q = [b.vec_bitcast(b.cvt_pk_fp8_f32x4(b.vec_pack([b.fmax(b.fmul(x, inv), lo)
                                                                      for x in f[h * 4:h * 4 + 4]], F32)),
                                       VectorType(I32, 1)) for h in range(2)]
                    qv = b.vec_pack([b.vec_extract(q[0], 0), b.vec_extract(q[1], 0)], I32)
                    qoff = b.add(b.mul(c_row, c(N)), lane_col)
                    if n_tail:
                        qoff = b.select(col_ok, qoff, oob)
                    self._cstore(orsrc, qoff, qv, cp)
                    first = b.cmp_eq(b.land(lane, c(15)), c(0))
                    soff = b.mul(b.add(b.mul(c_row, c(N // 128)), b.lshr(lane_col, c(7))), c(4))
                    soff = b.select(b.land(first, col_ok) if n_tail else first, soff, oob)
                    self._cstore(srsrc, soff, b.vec_pack([b.bitcast(scale, I32)], I32), 0)

    def _epilogue_direct(self) -> None:
        """C straight from the accumulators: per 16-row block, the two 4-column pieces 64 apart are paired with
        v_permlane16_swap so each lane holds 8 consecutive columns of one row: one 16-byte store per lane (32-byte row
        pieces; no LDS, no barrier)."""
        b, c, spec = self.b, self.c32, self.spec
        lane = self.lane
        l16 = b.land(lane, c(15))
        lg = b.lshr(lane, c(4))
        rsrc = b.buffer_rsrc(self.c_tile, self.c_nbytes)
        n_tail = self._n_tail()
        cp = self._c_cp()
        col_lane = b.add(b.add(b.mul(b.land(lg, c(1)), c(64)), b.mul(self.wave_n, c(16))), b.mul(b.lshr(lg, c(1)), c(8)))
        row_lane = b.add(b.mul(self.wave_m, c(16)), l16)
        lane_off = b.mul(b.add(b.mul(row_lane, c(self.N)), col_lane), c(2))
        for qname, qm, qn in self._quads():
            Cq = self.C[qname]
            for m in range(4):
                h = []
                for n0 in range(2):
                    v = b.vec_cast_f32_to(Cq[n0 * 4 + m], self.out_t)
                    h.append(b.vec_bitcast(v, VectorType(I32, 2)))
                x0, y0 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 0), b.vec_extract(h[1], 0)], [I32, I32],
                               result_name_hint="ps").results
                x1, y1 = b._op("tile.permlane16_swap", [b.vec_extract(h[0], 1), b.vec_extract(h[1], 1)], [I32, I32],
                               result_name_hint="ps").results
                words = [x0, x1, y0, y1] if spec.mutant != "c_col_swap" else [x0, y0, x1, y1]
                hv = b.vec_bitcast(b.vec_pack(words, I32), VectorType(self.out_t, 8))
                row0 = qm * BLOCK_M + 32 * m
                if isinstance(self.N, int):
                    soff = c((row0 * self.N + qn * BLOCK_N) * 2)
                else:  # rt: the block's row offset from the runtime N
                    soff = self.s(b.add(b.mul(self.N, c(row0 * 2)), c(qn * BLOCK_N * 2)))
                if n_tail:
                    col = b.add(col_lane, c(qn * BLOCK_N))
                    off = b.select(b.cmp_lt(col, self.b_rows), b.add(lane_off, soff), c(0x7FFFFFF0))
                    self._store(rsrc, off, hv, cp)
                else:  # the row offset stays in the voffset: the bounds check (rows past M) does not see soffset
                    self._store(rsrc, b.add(lane_off, soff), hv, cp)

    def _c_cp(self) -> int:
        """Cache policy of the C stores: the raw c_cp bits, else nt per the nt_c rule."""
        if self.spec.c_cp >= 0:
            return self.spec.c_cp
        return CACHE_NT if self.p["nt_c"] else 0

    def _store(self, rsrc: Value, off: Value, hv: Value, cp: int, soff=None) -> None:
        if self.spec.mutant == "no_store":  # timing probe: the C stores are dropped (wrong results)
            return
        b = self.b
        so = self.c32(0) if soff is None else soff
        if cp:
            if self.out_t is BF16:
                b.buffer_store_vN_bf16(rsrc, off, so, hv, 4, cachepolicy=cp)
            else:
                b.buffer_store_vN_f16(rsrc, off, so, hv, 4, cachepolicy=cp)
        else:
            b.buffer_store_vN(rsrc, off, so, b.vec_bitcast(hv, VectorType(I32, 4)))


def spec_hash(spec: Fp8BsSpec) -> str:
    return hashlib.sha1(json.dumps(asdict(spec), sort_keys=True).encode()).hexdigest()[:12]
