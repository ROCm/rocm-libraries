# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`atom_attn_fwd`: the gfx942 attention-forward kernel from atoms (AICK-3607, F8 step 5).

Re-expresses `build_attention_dense` of `library/kernels/gfx942/attention_dense.py` for one
configuration: fp16, head size 128, `block_n` 64, `block_m` 256 (8 waves), one CTA per work item,
causal or not. The control stays unchanged.

Like the control, the kernel takes the problem shape as kernel parameters (`batch`, `seqlen_q`,
`seqlen_kv`, `num_query_heads`, `num_kv_heads`, after `scale`), so one code object serves every shape.
The shape arguments of the builder give the launch grid only.

The kernel computes `S^T = K Q^T`: the MMA accumulator row is the key, the column is the query. One lane
holds one query, so the row max and the row sum need one XOR-32 exchange. `P` stays in the lane that
made it and is the B operand of `O^T = V^T P`.

| Part                       | Atom                                                              |
|----------------------------|-------------------------------------------------------------------|
| grid decode                | `HeadTileMap` (`qb_minor`; causal: `bt_hkv_minor`, longest block first) |
| K tile, V tile in LDS      | `LdsTile` (K: row pad 8; V: `RowXor(15, 2)`), `lds_tile_buffer`   |
| K global to LDS            | `AsyncLdsRowCopy` (one row per DMA op)                            |
| V global to LDS            | `RegTransposeTileCopy` (`perm_b32` 2 x 2 transpose)               |
| thread ids, tensor offsets | `WaveLanes`, `HeadMatrix`, `HeadTileMap.query_origin`             |
| Q to registers             | `MmaOperandLoad` (`G2R.emit_global`)                              |
| MFMA 32x32x8               | `MmaAtom`; `QkProduct` (the scores of a tile)                     |
| V as the PV operand        | `MmaOperandVReader`                                               |
| score layout               | `AccLayout.for_atom`                                              |
| causal mask, loop end      | `CausalMask.apply`, `CausalMask.last_tile`                        |
| row max, exp, row sum, rescale | `OnlineSoftmax` (`RowReduce`)                                 |
| P as B operand             | `AccToOperand`                                                    |
| waits, barriers            | `SyncLedger`                                                      |
| KV loop                    | `KLoop.tiles`                                                     |
| O store                    | `GroupStore`                                                      |

Tuning facts of the control at its defaults, copied here: `waves_per_eu` 2, the exact-range exp is off
(`exp2_fast`: every argument is at most 0), the V swizzle is `col ^ ((dim & 15) << 2)`, the K row pad
is 8 elements, the PV loop runs dim tile first, no scheduling hints, no causal diagonal split.
"""

from __future__ import annotations

from rocke.tiling.budget import checked_budget
from rocke.tiling.copy import (
    AsyncLdsRowCopy,
    MmaOperandLoad,
    MmaOperandVReader,
    RegTransposeTileCopy,
)
from rocke.tiling.epilogue import AccLayout, GroupStore
from rocke.tiling.grid import HeadTileMap, WaveLanes
from rocke.tiling.lds_tile import RowXor, lds_addresses, lds_tile_buffer, make_lds_tile
from rocke.tiling.mma_atom import AccToOperand, MmaAtom, QkProduct
from rocke.tiling.pipeline import KLoop
from rocke.tiling.predicate import CausalMask
from rocke.tiling.softmax import OnlineSoftmax
from rocke.tiling.sync import Counter, SyncLedger
from rocke.tiling.tensors import HeadMatrix

D = 128  # head size
BN = 64  # keys per KV tile
BLOCK_M = 256  # queries per CTA
WAVES = BLOCK_M // 32
K_ROW_PAD = 8  # elements; the K tile pitch is 136 (conflict-free ds_read_b64 rows)
V_SWIZZLE = RowXor(15, 2)  # col ^ ((dim & 15) << 2) on the [dim, token] V tile
MASK_FILL = -1e30  # gfx942 masks after the scale


SCALE_MIN, SCALE_MAX = (
    2.0**-64,
    16.0,
)  # the range of the control runner; `scale_at="max"` and the mask fill need it


def check_scale(scale: float) -> None:
    """The softmax scale must be in `[2^-64, 16]` (as the control): the fold of the scale into the max and
    the mask fill are valid only for a positive scale of this size."""
    if not SCALE_MIN <= scale <= SCALE_MAX:
        raise ValueError(f"scale must be in [2^-64, 16], got {scale}")


def check_offsets(B: int, Sq: int, Skv: int, Hq: int, Hkv: int) -> None:
    """The kernel uses 32-bit offsets (as the control): K and V must be smaller than 2 GiB in bytes, Q and O
    must have fewer than 2^31 elements."""
    if B * Skv * Hkv * D * 2 >= 2**31:
        raise ValueError(
            f"K and V of {B * Skv * Hkv * D * 2} bytes exceed the 32-bit offsets (2 GiB)"
        )
    if B * Sq * Hq * D >= 2**31:
        raise ValueError(
            f"Q and O of {B * Sq * Hq * D} elements exceed the 32-bit offsets"
        )


def _head_map(B: int, Sq: int, Hq: int, Hkv: int, causal: bool) -> HeadTileMap:
    """The grid decode of the control at its defaults for the shapes of this slice: `qb_minor`, or for
    causal masking `bt_hkv_minor` with the longest query block first."""
    return HeadTileMap(
        "bt_hkv_minor" if causal else "qb_minor",
        blocks=Sq // BLOCK_M,
        heads_q=Hq,
        heads_kv=Hkv,
        batch=B,
        reverse=causal,
    )


def attn_grid(B: int, Sq: int, Hq: int, Hkv: int, causal: bool):
    """The launch grid; the block is `(512, 1, 1)`."""
    return _head_map(B, Sq, Hq, Hkv, causal).grid()


@checked_budget
def build_atom_attn_fwd(
    B: int,
    Sq: int,
    Skv: int,
    Hq: int,
    Hkv: int,
    *,
    arch: str = "gfx942",
    causal: bool = False,
    waves_per_eu: int = 2,
):
    """Build the kernel. Returns `(kernel, grid)`. Parameters `q_ptr`, `k_ptr`, `v_ptr`, `o_ptr`
    (`[B, S, H, D]` f16), `scale` (f32), then the five shape parameters (i32), in the order of the
    control. `grid` is the launch grid for `B, Sq, Hq, Hkv`; the block is `(512, 1, 1)`. The atoms refuse
    a target that lacks an instruction the kernel needs."""
    from rocke.core.ir import F16, F32, I32, IRBuilder, PtrType

    if Sq <= 0 or Skv <= 0 or Sq % BLOCK_M or Skv % BN:
        raise ValueError(f"Sq must be a positive multiple of {BLOCK_M} and Skv of {BN}")
    if Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"{Hq} query heads are not a multiple of {Hkv}")
    check_offsets(B, Sq, Skv, Hq, Hkv)
    dtype = F16
    n_threads = WAVES * 64

    # Atoms: one MFMA shape (32 x 32, K = 8) for both products.
    mma = MmaAtom(arch, F16, F16, F32, (32, 32, 8), (32, 32))
    acc = AccLayout.for_atom(mma)
    d_tiles, n_sub = D // 32, BN // 32
    k_steps, kk_steps = D // 8, BN // 8  # QK and PV steps (K = 8 each)
    softmax = OnlineSoftmax(acc, scale_at="score", exp="fast")
    p_feed = AccToOperand(acc, mma, tiles=n_sub)
    mask = CausalMask(acc, BN)
    head_map = _head_map(B, Sq, Hq, Hkv, causal)
    lanes_of = WaveLanes(half_cols=4)
    tensor = HeadMatrix(D, dtype)

    k_tile = make_lds_tile(BN, D, dtype, pad=K_ROW_PAD)
    v_tile = make_lds_tile(D, BN, dtype, row_xor=V_SWIZZLE)
    k_copy = AsyncLdsRowCopy(k_tile, WAVES, arch)
    v_copy = RegTransposeTileCopy(v_tile, n_threads, arch)
    qk = QkProduct(mma, k_tile, n_sub, k_steps, step_elems=8, width=4)
    q_load = MmaOperandLoad(k_steps, step_elems=8, lane_bytes=8, dtype=dtype)
    v_reader = MmaOperandVReader(v_tile, step_elems=8, width=4)
    store = GroupStore(acc, dtype)

    b = IRBuilder(
        f"atom_attn_fwd_d128_bn64_fp16_{'causal' if causal else 'full'}_{arch}"
    )
    b.kernel.attrs["max_workgroup_size"] = n_threads
    b.kernel.attrs["waves_per_eu"] = waves_per_eu
    q = b.param(
        "q_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    k = b.param(
        "k_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    v = b.param(
        "v_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    o = b.param(
        "o_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    scale = b.param("scale", F32)
    batch_p, seqlen_q_p, seqlen_kv_p, hq_p, hkv_p = (
        b.param(name, I32)
        for name in (
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        )
    )
    c = b.const_i32
    gqa_p = head_map.ratio(b, hq_p, hkv_p)
    stride_q = tensor.token_stride(b, hq_p)  # elements between two tokens of Q and O
    stride_k = tensor.token_stride(b, hkv_p)
    qk_scale = softmax.log2_scale(b, scale)

    lanes = lanes_of.emit(b, b.thread_id_x())
    neg_inf = b.const_f32(MASK_FILL)

    k_lds = lds_tile_buffer(b, k_tile, name="Klds")
    v_lds = lds_tile_buffer(b, v_tile, name="VldsT")
    zero_soff = c(0)
    (k_lds_addr,) = lds_addresses(b, k_lds)
    kv_bytes = tensor.nbytes(b, batch_p, seqlen_kv_p, heads=hkv_p)
    k_rsrc = tensor.resource(b, k, kv_bytes)
    v_rsrc = tensor.resource(b, v, kv_bytes)

    runtime = dict(
        heads_kv=hkv_p, gqa=gqa_p, blocks=head_map.block_count(b, seqlen_q_p, BLOCK_M)
    )
    qb, hq, bt = head_map.emit(b, runtime)

    # ---- one work item: the query block `qb` of head `hq` and batch `bt` ----
    hkv = head_map.kv_head(b, hq, gqa_p)
    q_tok0 = head_map.query_origin(b, qb, lanes.wave, BLOCK_M, 32)
    q_base = tensor.head_base(b, bt, seqlen_q_p, hq, stride_q)
    k_base = tensor.head_base(b, bt, seqlen_kv_p, hkv, stride_k)

    # Q: the B operand of every QK step, kept in registers.
    q_row = tensor.row(b, q_base, lanes.token(b, q_tok0), stride_q)
    q_packs = q_load.load(b, q, q_row, lanes.d_base)

    parts = acc.lane_parts(b, lanes.lane)
    n_tiles = KLoop.count(b, seqlen_kv_p, BN)
    n_up = mask.last_tile(b, qb, BLOCK_M, n_tiles) if causal else n_tiles

    ledger = SyncLedger(arch)

    def stage_tiles(tile):
        """K by LDS-DMA, V through registers; wait for both; publish the V tile; barrier."""
        key0 = KLoop.first(b, tile, BN)
        ledger.issue(Counter.VM, k_copy.rows_per_wave)
        k_copy.emit(
            b,
            k_rsrc,
            k_lds_addr,
            lanes.wave,
            lanes.lane,
            key0,
            k_base,
            stride_k,
            zero_soff,
        )
        ledger.issue(Counter.VM, 2 * v_copy.items)
        payload = v_copy.load(
            b, v_rsrc, b.thread_id_x(), key0, k_base, stride_k, zero_soff
        )
        ledger.drain(b, Counter.VM)
        v_copy.store(b, v_lds, payload)
        ledger.barrier(b, "lds")

    def softmax_pv(s, tile, m_i, l_i, o_acc):
        if causal:
            mask.apply(b, s, parts, tile, q_tok0, neg_inf)
        m_new, alpha, _skip = softmax.step(b, s, m_i, neg_inf)
        l_local = b.const_f32(0.0)

        def prob(t, r):
            nonlocal l_local
            p = softmax.prob(b, s[t][r], m_new=m_new)
            l_local = softmax.sum_reduce.fold(b, l_local, p)
            return p

        p_packs = [p_feed.build(b, kk, prob, dtype) for kk in range(kk_steps)]
        l_new = softmax.update_l(b, l_i, alpha, softmax.sum_reduce.across(b, l_local))
        o_acc = softmax.rescale(b, o_acc, alpha)
        for dt in range(d_tiles):
            for kk in range(kk_steps):
                v_pack = v_reader.read(b, v_lds, 0, lanes.lane_m, lanes.d_base, dt, kk)
                o_acc[dt] = mma(b, v_pack, p_packs[kk], o_acc[dt])
        return m_new, l_new, o_acc

    init = [("m", neg_inf), ("l", b.const_f32(0.0))] + [
        (f"o{dt}", mma.zero(b)) for dt in range(d_tiles)
    ]
    loop = KLoop.tiles(b, 0, n_up, init, iv_name="kt")
    with loop as (tile, carry):
        with ledger.loop():
            stage_tiles(tile)
            s = qk.scores(b, k_lds, 0, lanes.lane_m, lanes.d_base, q_packs, qk_scale)
            m_new, l_new, o_acc = softmax_pv(
                s, tile, carry[0], carry[1], list(carry[2:])
            )
            ledger.barrier(b, "lds")
        KLoop.next_trip(b, m_new, l_new, *o_acc)

    l_i, o_acc = loop.results[1], list(loop.results[2:])
    rcp_l = softmax.finish(b, l_i)
    o_base = tensor.head_base(b, bt, seqlen_q_p, hq, stride_q)
    row = tensor.row(b, o_base, acc.col_token(b, parts, q_tok0), stride_q)
    store.emit(b, o, row, parts, o_acc, rcp_l)
    b.ret()
    return b.kernel, head_map.grid()


_LAUNCHERS: dict = {}


def run_atom_attn_fwd_torch(
    *, q, k, v, out, scale: float, causal: bool, stream: int = 0, arch: str = "gfx942"
):
    """Compile (cached) and launch the kernel on torch tensors: `q` and `out` are `[B, Sq, Hq, 128]`,
    `k` and `v` are `[B, Skv, Hkv, 128]`, f16, contiguous. Returns `out`. Host code."""
    check_scale(scale)
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.spec import SignatureBuilder
    from rocke.runtime import KernelLauncher, LaunchConfig

    B, Sq, Hq, _ = q.shape
    Skv, Hkv = k.shape[1], k.shape[2]
    key = (arch, causal)
    launcher = _LAUNCHERS.get(key)
    if launcher is None:
        kernel, _grid = build_atom_attn_fwd(
            B, Sq, Skv, Hq, Hkv, arch=arch, causal=causal
        )
        art = compile_kernel(kernel, arch=arch, backend="python", capture_ir_text=False)
        sig = (
            SignatureBuilder()
            .ptr("q_ptr", "f16")
            .ptr("k_ptr", "f16")
            .ptr("v_ptr", "f16")
            .ptr("o_ptr", "f16")
            .scalar("scale", "f32")
        )
        for name in (
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        ):
            sig = sig.scalar(name, "i32")
        launcher = KernelLauncher(
            hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig.build()
        )
        _LAUNCHERS[key] = launcher
    launcher(
        dict(
            q_ptr=q,
            k_ptr=k,
            v_ptr=v,
            o_ptr=out,
            scale=float(scale),
            batch=B,
            seqlen_q=Sq,
            seqlen_kv=Skv,
            num_query_heads=Hq,
            num_kv_heads=Hkv,
        ),
        config=LaunchConfig(
            grid=attn_grid(B, Sq, Hq, Hkv, causal),
            block=(WAVES * 64, 1, 1),
            stream=int(stream),
        ),
    )
    return out
