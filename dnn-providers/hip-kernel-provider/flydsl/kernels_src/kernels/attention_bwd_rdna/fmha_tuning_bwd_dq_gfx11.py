# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Not vendored: written for this provider from the FlyDSL SDPA backward sweep (see README.md); its sources are listed below.
#
# Provenance carried over from the sweep snapshot:
# Adapted from: https://github.com/ROCm/aiter
#   commit:   8253efc4059516f492df597b80ce5311e9fda8bd
#   path:     aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py
# via the gfx11 forward `attention_rdna/flash_attn_func_rdna.py` (ROCm/rocm-libraries PR #14111 @ d850254d45e).
#
# `lds_bytes` and `_fits_lds` re-express the LDS accounting of the AOTriton gfx1201 backward-dQ kernel
# (`fmha_bwd_dq_gfx1201_kernel.py`, MIT; reference only):
#   Copyright (c) 2024-2025 Advanced Micro Devices, Inc. / AOTriton contributors, MIT License.

"""Knob record and schedule policy of the gfx11 / gfx12 generic-target backward dQ (and dB) kernel.

Entry point, the call `tools/variant_gfx11.build` makes:

    bwd_dq_knobs(arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins) -> BwdDqKnobsGfx11

`pins` are the knobs the Spec sets, spelled as in `variant.KNOBS_GENERIC["dq"]`: `num_waves`, `block_m`, `block_n`, `waves_per_eu`,
`store_db` (0), `bias_stage` ("direct"), `contraction_shards`, `kt_lds_layout` ("staged"), `lpt_tile_order` (0), `dump` (1), `bias_f32` (1: the
bias, and with `store_db` the dB, are FLOAT beside 16-bit Q/K/V; bias builds only), `u2` ("dq": V carries its own head count, the `num_head_v` kernarg;
plain and causal builds only, never with `bias_f32`). An unpinned knob takes
the policy below; pins take part in deriving the knobs that depend on them (a pinned `contraction_shards` or `num_waves` moves `block_m`).
The record is frozen; `legal` is False (with `why` naming the rule) for a configuration the Spec cannot see to be wrong, and `variant_gfx11.build`
raises `ValueError` for it, so no illegal object is built.

Geometry (a wave owns 16 query rows of one head-dim shard; no role split, unlike dK/dV):

    BLOCK_M  = 16 * num_waves / contraction_shards      query rows per workgroup (`block_m` is the same number as an input)
    slice    = tile / contraction_shards                  head-dim columns one wave holds of Q, dO and the dQ accumulator (a multiple of 16)
    The S and dP partials of the shards of one 16-row tile are summed through LDS (gfx1201's `reduce_s_across_shards`); dQ stores are disjoint.

Schedule policy: the sweep's initial policy (register-pressure skeletons of this kernel's loop), one
row per rung: (shards Qs, num_waves, block_n). Every row is re-measured on the real objects and may change; `num_waves` and `block_n` are gfx1201's measured prior re-expressed for v16 operands, not confirmed for performance.
A row may carry a fourth element, `sched_strategy`, the LLVM `amdgpu-sched-strategy` its rung builds with; an absent element leaves the option unset,
and no row carries it unless its rung measured a gain. It is not a pin.
`waves_per_eu` 2, `kt_lds_layout` scalar and `lpt_tile_order` on are gfx1201's defaults.
"""

from dataclasses import dataclass

LADDER = (16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256)
MFMA16_LADDER = LADDER + (
    512,
)  # hd 257..512 rides one padded 512 rung on gfx90a / gfx942
# gfx12-generic only: the wide rungs for head dims 257..512. gfx11-generic stops at `LADDER`.
GFX12_ARCH = "gfx12-generic"
WIDE_RUNGS = (320, 384, 448, 512)
GFX12_LADDER = LADDER + WIDE_RUNGS
LDS_CAP_BYTES = 65536
ROWS_PER_WAVE = 16
WARP_SIZE = 32  # WMMA targets; MFMA16 (`MFMA16_ARCHES`) is wave64
MFMA16_WARP_SIZE = 64
MFMA16_ARCHES = ("gfx942", "gfx90a")
RED_LANE_F32 = 256  # lanes x accumulator elements of one 16-kv tile: 32 x 8 (WMMA) = 64 x 4 (MFMA16)
ELEM_BYTES = 2
LDS_PAD = 4  # K, V and K^T row padding (elements): K_STRIDE = tile + 4, KT_STRIDE = block_n + 4
MAX_WAVES = 16  # a 512-thread workgroup; the register-pressure skeletons stop here

# tile -> (contraction_shards, num_waves, block_n[, sched_strategy])
POLICY = {
    16: (1, 16, 32),
    32: (1, 8, 32),
    48: (1, 8, 32),
    64: (1, 8, 32),
    80: (1, 8, 32),
    96: (1, 8, 32),
    128: (
        2,
        8,
        16,
    ),  # schedule trial (gfx1101): 0.89x of Qs 1 on plain and causal; bias re-measured after the dB-writer fix
    160: (2, 8, 16),
    192: (2, 16, 16),
    224: (2, 16, 16),
    256: (4, 16, 16),
}
# gfx12-generic: rows measured on gfx1201 against AOTriton's gfx1201 split kernels (whole-sample J4 timing); one row serves the exact (padded=0) and the padded
# keys of a rung. Tuples are (contraction_shards, num_waves, block_n[, sched_strategy]); the 4th field is the LLVM `amdgpu-sched-strategy` of the rung. The knobs
# that are not policy fields (`waves_per_eu`, `kt_lds_layout`, `lpt_tile_order`; at 80, 160, 192 and 512) are spelled in every key of the rung.
POLICY_GFX12 = {
    **POLICY,
    32: (1, 8, 32, "", "staged"),
    160: (1, 4, 16),
    192: (1, 16, 32),
    256: (2, 16, 16),
    320: (4, 8, 16),
    384: (4, 8, 16, "max-memory-clause"),
    448: (4, 8, 16),
    512: (4, 12, 16),
}
# MFMA16 (wave64): a 16-column Q / dO pack is 2 VGPRs and an accumulator 4, so no rung to 256 needs the contraction shards; 4 waves = 256 threads.
# (contraction_shards, num_waves, block_n): measured on gfx90a with the dK/dV policy (the dQ kernel moves the total by 2-3 %: block_n 16 at
# hd 128, 8 waves with block_n 32 at hd >= 160; the 4-wave block_n 32 default holds at hd <= 64); 80-96 follow hd 128, 160-224 follow hd 256.
POLICY_MFMA16 = {
    16: (1, 4, 32),
    32: (1, 4, 32),
    48: (1, 4, 32),
    64: (1, 4, 32, "", "staged"),
    80: (1, 4, 16),
    96: (1, 4, 16),
    128: (1, 4, 16),
    160: (1, 8, 32),
    192: (1, 8, 32),
    224: (1, 8, 32),
    256: (1, 8, 32),
    512: (2, 8, 16),
}
POLICY_MFMA16_GFX942 = {
    **POLICY_MFMA16,
}
DEFAULT_WAVES_PER_EU = 2
# The values of a policy row's `sched_strategy`: `max-memory-clause` (AOTriton's value at hd 512) and the dK/dV knob's
# `SCHED_STRATEGIES` (held equal by `tests/test_bwd_layout_model.py`). LLVM ignores an unknown value silently, so a row is checked here.
# `default` leaves the option unset, as it does for dK/dV.
SCHED_STRATEGIES = (
    "max-memory-clause",
    "max-ilp",
    "iterative-ilp",
    "iterative-minreg",
    "iterative-maxocc",
    "default",
)
DEFAULT_KT_LDS_LAYOUT = "scalar"
KT_LDS_LAYOUTS = ("scalar", "staged")
BIAS_STAGES = (
    "direct",
)  # per-element global bias loads; the bias is not staged through LDS
FP_MODE = "noninf"  # `fmha.FastMath` mode: keeps the -inf of masked scores and the +inf LSE' of empty rows

_PINS = (
    "num_waves",
    "block_m",
    "block_n",
    "waves_per_eu",
    "store_db",
    "bias_stage",
    "contraction_shards",
    "kt_lds_layout",
    "lpt_tile_order",
    "dump",
    "rne",
    "bias_f32",
    "u2",
    "split_kv",
)
U2_ROLES = ("", "dq")


@dataclass(frozen=True)
class BwdDqKnobsGfx11:
    arch: str
    dtype: str
    tile: int
    num_waves: int
    waves_per_eu: int
    block_m: int
    block_n: int
    contraction_shards: int
    kt_lds_layout: str
    lpt_tile_order: bool
    store_db: bool
    bias_stage: str  # "" (no bias input) or "direct" (per-element bias loads: no alignment or stride contract, no `bias_chunk_contract_ok`)
    dump: bool
    rne: bool  # bf16 dS narrowing: round-to-nearest-even (True) or the legacy round-toward-zero truncation (False)
    fp_mode: str
    BLOCK_M: int  # 16 * num_waves / contraction_shards
    slice: int  # tile / contraction_shards
    lds_bytes: int
    legal: bool
    why: str  # the broken rule when `legal` is False, else ""
    bias_f32: bool = False  # the bias (and the dB store) are FLOAT; bias builds only
    u2: str = ""  # "dq": V heads (`num_head_v` kernarg); "" otherwise
    # The LLVM `amdgpu-sched-strategy` of the build; "" leaves the option unset.
    sched_strategy: str = ""
    split_kv: bool = False

    @property
    def block_size(self):
        return self.num_waves * (
            MFMA16_WARP_SIZE if self.arch in MFMA16_ARCHES else WARP_SIZE
        )

    @property
    def num_s_accs(self):
        return self.block_n // 16


def lds_bytes(tile, num_waves, shards, block_n, kt_lds_layout):
    """Workgroup LDS of the kernel: the K and V tiles (row-major, `tile + 4` per row), the staged K^T tile (`kt_lds_layout == "staged"`), the
    cross-shard S/dP reduction buffer. The reduction buffer holds one private slot of `2 * (block_n / 16) * RED_LANE_F32` f32
    (256 per wave: 8 per lane on 32 lanes, 4 per lane on 64) per wave; it lives in the V tile's storage when it fits there (V is dead once GEMM2 is done and K is not), else after the other
    regions. No reduction (one shard) allocates none."""
    k_tile = block_n * (tile + LDS_PAD)
    v_tile = block_n * (tile + LDS_PAD)
    kt_tile = tile * (block_n + LDS_PAD) if kt_lds_layout == "staged" else 0
    red = 0
    if shards > 1:
        red_bytes = num_waves * 2 * (block_n // 16) * RED_LANE_F32 * 4
        red = 0 if red_bytes <= v_tile * ELEM_BYTES else red_bytes
    return (k_tile + v_tile + kt_tile) * ELEM_BYTES + red


def _fits_lds(*args, **kwargs):
    return lds_bytes(*args, **kwargs) <= LDS_CAP_BYTES


def reduction_aliases_v(tile, num_waves, shards, block_n):
    """Whether the cross-shard reduction buffer shares the V tile's storage (`shards == 1` has no reduction, trivially True)."""
    return (
        shards == 1
        or num_waves * 2 * (block_n // 16) * RED_LANE_F32 * 4
        <= block_n * (tile + LDS_PAD) * ELEM_BYTES
    )


def bwd_dq_knobs(arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins):
    """The frozen knob record for one (functional, pins). See the module docstring."""
    bad = set(pins) - set(_PINS)
    if bad:
        raise TypeError(f"unknown dq knob pin(s) {sorted(bad)}; the knobs are {_PINS}")
    why = []
    if not arch.startswith(("gfx11", "gfx12")) and arch not in MFMA16_ARCHES:
        why.append(f"arch {arch!r} is not a gfx11/gfx12/MFMA16 target")
    if dtype not in ("f16", "bf16"):
        why.append(f"dtype {dtype!r} is not f16 or bf16")
    ladder = (
        MFMA16_LADDER
        if arch in MFMA16_ARCHES
        else GFX12_LADDER if arch == GFX12_ARCH else LADDER
    )
    if tile not in ladder:
        why.append(f"tile {tile} is not a rung of {ladder}")
    if cls not in ("plain", "causal", "bias"):
        why.append(f"class {cls!r}")
    policy = (
        POLICY_MFMA16_GFX942
        if arch == "gfx942"
        else (
            POLICY_MFMA16
            if arch in MFMA16_ARCHES
            else POLICY_GFX12 if arch == GFX12_ARCH else POLICY
        )
    )
    base = policy.get(tile, (1, 8, 32))
    sched_strategy = base[3] if len(base) > 3 else ""
    if sched_strategy not in ("", *SCHED_STRATEGIES):
        raise ValueError(
            f"sched_strategy {sched_strategy!r} of the {arch} dQ policy row {tile} is not one of {SCHED_STRATEGIES}"
        )
    if sched_strategy == "default":
        sched_strategy = ""
    shards = int(pins.get("contraction_shards", base[0]))
    if shards < 1 or shards & (shards - 1):
        why.append(f"contraction_shards {shards} is not a power of two")
        shards = 1
    block_n = int(pins.get("block_n", base[2]))
    if block_n not in (16, 32):
        why.append(f"block_n {block_n} is not 16 or 32")
    if "num_waves" in pins:
        nw = int(pins["num_waves"])
    elif "block_m" in pins:
        nw = int(pins["block_m"]) // ROWS_PER_WAVE * shards
    else:
        nw = base[1]
    if nw < 1 or nw > MAX_WAVES or nw % shards:
        why.append(
            f"num_waves {nw} must be a multiple of contraction_shards {shards} and at most {MAX_WAVES}"
        )
    block_m = ROWS_PER_WAVE * (nw // shards)
    if "block_m" in pins and int(pins["block_m"]) != block_m:
        why.append(
            f"block_m {pins['block_m']} must be 16 * num_waves ({nw}) / contraction_shards ({shards}) = {block_m}"
        )
    if tile % shards or (tile // shards) % 16:
        why.append(
            f"contraction_shards {shards} leaves a {tile / shards:g}-column slice at tile {tile}: it must be a multiple of 16"
        )
    kt_default = base[4] if len(base) > 4 else DEFAULT_KT_LDS_LAYOUT
    if kt_default not in KT_LDS_LAYOUTS:
        raise ValueError(
            f"kt_lds_layout {kt_default!r} of the {arch} dQ policy row {tile} is not one of {KT_LDS_LAYOUTS}"
        )
    kt = pins.get("kt_lds_layout", kt_default)
    if kt not in KT_LDS_LAYOUTS:
        why.append(f"kt_lds_layout {kt!r} is not one of {KT_LDS_LAYOUTS}")
    has_bias = cls == "bias"
    stage = pins.get("bias_stage", "direct" if has_bias else "")
    if stage not in ("", *BIAS_STAGES) or (stage and not has_bias):
        why.append(
            f"bias_stage {stage!r} applies to bias builds only and is one of {BIAS_STAGES}"
        )
    store_db = bool(pins.get("store_db", 1 if has_bias else 0))
    if store_db and not has_bias:
        why.append("store_db applies to bias builds only")
    bias_f32 = bool(pins.get("bias_f32", 0))
    if bias_f32 and not has_bias:
        why.append("bias_f32 applies to bias builds only")
    u2 = pins.get("u2", "")
    if u2 not in U2_ROLES:
        why.append(f"u2 {u2!r} is not one of {U2_ROLES}")
    if u2 and (has_bias or bias_f32):
        why.append("u2 does not combine with a bias")
    if u2 and pins.get("dump", 0):
        why.append("u2 has no dump object")
    wpe = int(pins.get("waves_per_eu", DEFAULT_WAVES_PER_EU))
    lds = lds_bytes(tile, nw, shards, block_n, kt) if not why else 0
    if not why and lds > LDS_CAP_BYTES:
        why.append(f"LDS {lds} B over the {LDS_CAP_BYTES} B workgroup cap")
    return BwdDqKnobsGfx11(
        arch=arch,
        dtype=dtype,
        tile=tile,
        num_waves=nw,
        waves_per_eu=wpe,
        block_m=block_m,
        block_n=block_n,
        contraction_shards=shards,
        kt_lds_layout=kt,
        lpt_tile_order=bool(pins.get("lpt_tile_order", 1)),
        store_db=store_db,
        bias_stage=stage,
        dump=bool(pins.get("dump", 0)),
        rne=bool(pins.get("rne", 0)),
        fp_mode=FP_MODE,
        BLOCK_M=block_m,
        slice=tile // shards if shards else tile,
        lds_bytes=lds,
        legal=not why,
        why="; ".join(why),
        bias_f32=bias_f32,
        u2=u2,
        # split_kv added below
        sched_strategy=sched_strategy,
        split_kv=bool(pins.get("split_kv", False)),
    )
