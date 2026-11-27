"""Phase 2: same attention as kernel_p1, 4 waves per workgroup, K/V tiles in LDS.

One workgroup = 256 threads = 4 waves = 128 query rows (32 per wave). Per
32-key tile the workgroup loads K[32, 64] and V[32, 64] from global memory once,
8 halves per thread (256 * 8 = 2048 halves each), and stores both row-major to
LDS with one 16-byte store per thread:

  Ks[buf][key][d]      Vs[buf][key][d]

All four waves take their MFMA operands for the tile from LDS (lane l of a
wave: r = l % 32, h = l / 32; products transposed as in kernel_p1):

  QK  A = Ks[buf][r][16t + 8h .. +8]                   t = 0..3, ds_read_b128
  PV  A = V^T[32c + r][keys 16s + 4h + {0..3, 8..11}]  s, c = 0..1, two gfx950
        transposed reads (ds_read_b64_tr_b16) each, through the general helper
        rocke.helpers.attention.pv32_v_load_paired, which reads exactly the
        key set kernel_p1 derived for the transposed PV.

Software pipeline, one barrier per tile, two LDS buffers used alternately
(tile i lives in buffer i % 2):

  before the loop:  load tile 0, store to buffer 0, barrier
  iteration i:      issue the global loads of tile i+1 (clamped to the last
                    tile); read tile i's operands from buffer i%2; QK MFMAs,
                    online softmax, PV MFMAs; store tile i+1 to buffer (i+1)%2;
                    barrier

Buffer (i+1)%2 last held tile i-1, whose reads every wave finished before the
barrier that ended iteration i-1, so the stores of iteration i cannot race
them; tile i+1 is read only after the barrier that follows its stores.

What the measurements in NOTES.md selected, relative to kernel_p1's body:
exp2_fast (bare v_exp_f32; every argument is <= 0), the scale folded into one
fma per score (m kept in raw score units), a pairwise f32 row sum, and
v_permlane32_swap instead of ds_bpermute for the cross-half row maximum.
"""
from rocke import F16, F32, I32, IRBuilder, PtrType
from rocke.helpers.attention import pv32_v_load_paired

from kernel_p1 import D, SCALE_LOG2, TILE, scale_vec, store_output

WAVES = 4
BLOCK = 64 * WAVES
ROWS = TILE * WAVES


def softmax_tile(b, S, m, l):
    """Online-softmax update of one 32-key tile for this lane's query row.

    Returns (m_new, l_new, alpha, [p16 x 16]). m is the running maximum in raw
    score units; l is the lane-local partial row sum (the two lane halves hold
    disjoint keys of the same row and are added at the end).
    """
    c = b.const_f32(SCALE_LOG2)
    raw = [b.vec_extract(S, i) for i in range(16)]
    tmax = raw[0]
    for i in range(1, 16):
        tmax = b.fmax(tmax, raw[i])
    # v_permlane32_swap: each lane gets its own and the other half's maximum.
    bits = b.bitcast(tmax, I32)
    lo, hi = b.permlane32_swap(bits, bits)
    m_new = b.fmax(m, b.fmax(b.bitcast(lo, F32), b.bitcast(hi, F32)))

    alpha = b.exp2_fast(b.fmul(b.fsub(m, m_new), c))
    bias = b.fmul(m_new, b.const_f32(-SCALE_LOG2))
    p = [b.exp2_fast(b.fma(x, c, bias)) for x in raw]
    p16 = [b.trunc_f32_to_f16(x) for x in p]
    while len(p) > 1:
        p = [b.fadd(p[i], p[i + 1]) for i in range(0, len(p), 2)]
    return m_new, b.fadd(b.fmul(l, alpha), p[0]), alpha, p16


def build_attn_p2(name="attn_p2"):
    b = IRBuilder(name)
    b.kernel.attrs["max_workgroup_size"] = BLOCK

    Q = b.param("Q", PtrType(F16, "global"), readonly=True, align=16)
    K = b.param("K", PtrType(F16, "global"), readonly=True, align=16)
    V = b.param("V", PtrType(F16, "global"), readonly=True, align=16)
    O = b.param("O", PtrType(F16, "global"), writeonly=True, align=16)
    SK = b.param("SK", I32)

    Ks = b.smem_alloc(F16, [2, TILE, D], "ks")
    Vs = b.smem_alloc(F16, [2, TILE, D], "vs")

    ci = b.const_i32
    tid = b.thread_id_x()
    lane = b.mod(tid, ci(64))
    wave = b.div(tid, ci(64))
    r = b.mod(lane, ci(32))
    h = b.div(lane, ci(32))
    h8 = b.mul(h, ci(8))
    qrow = b.add(b.add(b.mul(b.block_id_x(), ci(ROWS)), b.mul(wave, ci(TILE))), r)

    # Loader role of this thread: key row tid/8, 8 consecutive d from 8*(tid%8).
    ld_key = b.div(tid, ci(8))
    ld_d = b.mul(b.mod(tid, ci(8)), ci(8))
    ld_goff = b.add(b.mul(ld_key, ci(D)), ld_d)

    # Q^T operand: loop-invariant, straight from global memory.
    qbase = b.add(b.mul(qrow, ci(D)), h8)
    qv = [b.global_load_vN_f16(Q, b.add(qbase, ci(16 * t)), 8) for t in range(4)]
    kcol = [b.add(h8, ci(16 * t)) for t in range(4)]

    def load_tile(kt):
        goff = b.add(b.mul(kt, ci(D)), ld_goff)
        return b.global_load_vN_f16(K, goff, 8), b.global_load_vN_f16(V, goff, 8)

    def store_tile(buf, kvec, vvec):
        b.smem_store_vN_f16(Ks, [buf, ld_key, ld_d], kvec, 8)
        b.smem_store_vN_f16(Vs, [buf, ld_key, ld_d], vvec, 8)

    def buf_of(kt):
        return b.mod(b.div(kt, ci(TILE)), ci(2))

    store_tile(ci(0), *load_tile(ci(0)))
    b.sync(fence="compiler")
    last_tile = b.sub(SK, ci(TILE))

    loop = b.scf_for_iter(
        ci(0),
        SK,
        ci(TILE),
        [
            ("m", b.const_f32(-1.0e30)),
            ("l", b.const_f32(0.0)),
            ("acca", b.zero_vec_f32(16)),
            ("accb", b.zero_vec_f32(16)),
        ],
        iv_name="kt",
        elide_trailing_barrier=False,
    )
    with loop as (kt, (m, l, acc0, acc1)):
        nxt = b.smin(b.add(kt, ci(TILE)), last_tile)
        pre = load_tile(nxt)

        buf = buf_of(kt)
        ka = [b.smem_load_vN_f16(Ks, buf, r, kcol[t], n=8) for t in range(4)]
        va = [[pv32_v_load_paired(b, V_lds=Vs, v_buf=buf, n=c, k=s,
                                  lane_half32=h, lane_col32=r, dtype=F16)
               for c in range(2)] for s in range(2)]

        S = b.zero_vec_f32(16)
        for t in range(4):
            S = b.mfma_f32_32x32x16_f16(ka[t], qv[t], S)

        m_new, l_new, alpha, p16 = softmax_tile(b, S, m, l)

        acc = [scale_vec(b, acc0, alpha), scale_vec(b, acc1, alpha)]
        for s in range(2):
            pv = b.vec_pack(p16[8 * s : 8 * s + 8], F16)
            for c in range(2):
                acc[c] = b.mfma_f32_32x32x16_f16(va[s][c], pv, acc[c])

        store_tile(buf_of(b.add(kt, ci(TILE))), *pre)
        b.sync(fence="compiler")
        b.scf_yield(m_new, l_new, acc[0], acc[1])

    _, l, acc0, acc1 = loop.results
    store_output(b, O, [acc0, acc1], l, qrow, h)
    return b.kernel


def launch_geometry(sq):
    return (sq // ROWS, 1, 1), (BLOCK, 1, 1)
