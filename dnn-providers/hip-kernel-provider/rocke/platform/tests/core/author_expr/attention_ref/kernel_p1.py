"""Phase 1: single-head SDPA forward, one wave per workgroup, no LDS.

O = softmax(Q K^T / sqrt(D)) V, D = 64, f16 in / f16 out.

One workgroup = one wave64 = 32 query rows. Keys are walked in tiles of 32 with
an online softmax. Both products use v_mfma_f32_32x32x16_f16, both *transposed*
so that everything belonging to one query row lives in one lane:

  S^T[key, q] = K[key, :] . Q[q, :]        A = K tile, B = Q^T
  O^T[d,   q] = V^T[d, key] P^T[key, q]    A = V^T tile, B = P^T

32x32x16 lane layout (lane l, r = l % 32, h = l / 32):
  A[e] = A[row r, k = 8h + e]    B[e] = B[k = 8h + e, col r]    e = 0..7
  D[i] = D[row (i//4)*8 + 4h + i%4, col r]                      i = 0..15

So after QK lane l holds the scores of query r against 16 of the tile's 32 keys
(key index R(i) = (i//4)*8 + 4h + i%4); lane l^32 holds the other 16. P slot
i = 8s + e is fed to PV step s as B[k = 16s + 8h + e]; the sum over keys is
order-free, so the V^T operand of the same lane-half simply gathers the keys
R(8s + e) = 16s + 4h + {0,1,2,3,8,9,10,11}[e].
"""
import math

from rocke import F16, F32, I32, IRBuilder, PtrType

D = 64
TILE = 32
KEY_OF_E = (0, 1, 2, 3, 8, 9, 10, 11)
SCALE_LOG2 = (1.0 / math.sqrt(D)) * math.log2(math.e)


def softmax_tile(b, S, m, l):
    """Online-softmax update of one 32-key tile for this lane's query row.

    Returns (m_new, l_new, alpha, [p16 x 16]). m is in log2 units; l is the
    lane-local partial row sum (the two lane halves are added at the end).
    """
    c = b.const_f32(SCALE_LOG2)
    s = [b.fmul(b.vec_extract(S, i), c) for i in range(16)]
    tmax = s[0]
    for i in range(1, 16):
        tmax = b.fmax(tmax, s[i])
    tmax = b.fmax(tmax, b.warp_shuffle_xor(tmax, 32))
    m_new = b.fmax(m, tmax)
    alpha = b.exp2(b.fsub(m, m_new))
    p16 = [b.trunc_f32_to_f16(b.exp2(b.fsub(s[i], m_new))) for i in range(16)]
    psum = b.cast_to_f32(p16[0])
    for i in range(1, 16):
        psum = b.fadd(psum, b.cast_to_f32(p16[i]))
    l_new = b.fadd(b.fmul(l, alpha), psum)
    return m_new, l_new, alpha, p16


def scale_vec(b, v, f):
    return b.vec_pack([b.fmul(b.vec_extract(v, i), f) for i in range(16)], F32)


def store_output(b, O, acc, l, qrow, h):
    """acc[c][i] = O^T[d = 32c + (i//4)*8 + 4h + i%4, qrow] (unnormalised)."""
    l_tot = b.fadd(l, b.warp_shuffle_xor(l, 32))
    inv = b.fdiv(b.const_f32(1.0), l_tot)
    obase = b.add(b.mul(qrow, b.const_i32(D)), b.mul(h, b.const_i32(4)))
    for c in range(2):
        for j in range(4):
            vals = [
                b.trunc_f32_to_f16(b.fmul(b.vec_extract(acc[c], 4 * j + t), inv))
                for t in range(4)
            ]
            idx = b.add(obase, b.const_i32(32 * c + 8 * j))
            b.global_store_vN_f16(O, idx, b.vec_pack(vals, F16), 4)


def build_attn_p1(name="attn_p1"):
    b = IRBuilder(name)
    b.kernel.attrs["max_workgroup_size"] = 64

    Q = b.param("Q", PtrType(F16, "global"), readonly=True, align=16)
    K = b.param("K", PtrType(F16, "global"), readonly=True, align=16)
    V = b.param("V", PtrType(F16, "global"), readonly=True, align=16)
    O = b.param("O", PtrType(F16, "global"), writeonly=True, align=16)
    SK = b.param("SK", I32)

    ci = b.const_i32
    tid = b.thread_id_x()
    r = b.mod(tid, ci(32))
    h = b.div(tid, ci(32))
    h8 = b.mul(h, ci(8))
    h4 = b.mul(h, ci(4))
    qrow = b.add(b.mul(b.block_id_x(), ci(TILE)), r)

    # Q^T operand: loop-invariant, 4 K-steps of 16 over D = 64.
    qbase = b.add(b.mul(qrow, ci(D)), h8)
    qv = [b.global_load_vN_f16(Q, b.add(qbase, ci(16 * t)), 8) for t in range(4)]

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
    )
    with loop as (kt, (m, l, acc0, acc1)):
        # S^T tile: A = K rows, B = Q^T.
        kbase = b.add(b.mul(b.add(kt, r), ci(D)), h8)
        S = b.zero_vec_f32(16)
        for t in range(4):
            kv = b.global_load_vN_f16(K, b.add(kbase, ci(16 * t)), 8)
            S = b.mfma_f32_32x32x16_f16(kv, qv[t], S)

        m_new, l_new, alpha, p16 = softmax_tile(b, S, m, l)

        # O^T += V^T P^T, two K-steps of 16 keys, two 32-column halves of D.
        acc = [scale_vec(b, acc0, alpha), scale_vec(b, acc1, alpha)]
        vkey = b.add(kt, h4)
        for s in range(2):
            pv = b.vec_pack(p16[8 * s : 8 * s + 8], F16)
            for c in range(2):
                col = b.add(r, ci(32 * c))
                vt = [
                    b.global_load_f16(
                        V,
                        b.add(b.mul(b.add(vkey, ci(16 * s + KEY_OF_E[e])), ci(D)), col),
                    )
                    for e in range(8)
                ]
                acc[c] = b.mfma_f32_32x32x16_f16(b.vec_pack(vt, F16), pv, acc[c])
        b.scf_yield(m_new, l_new, acc[0], acc[1])

    _, l, acc0, acc1 = loop.results
    store_output(b, O, [acc0, acc1], l, qrow, h)
    return b.kernel


def launch_geometry(sq):
    return (sq // TILE, 1, 1), (64, 1, 1)
