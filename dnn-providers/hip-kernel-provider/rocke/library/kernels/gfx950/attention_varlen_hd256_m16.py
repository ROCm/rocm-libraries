# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""16x16x32 bf16 MFMA body for the hd256 varlen causal forward (``VarlenHd256Spec.mfma == 16``).

Same walks, schedules and item enumeration as the 32x32x16 body (:mod:`.attention_varlen_hd256`); only the tile
body's layouts differ. A wave still owns 32 query rows (two 16-row blocks rb), so a K / V tile serves as many rows
as before and the accumulator footprint is unchanged (S 32, O 128 VGPRs); the atom is the smaller one, which the
MFMA-only probe measures at less energy per FLOP at the power cap.

- QK computes S^T = K Q^T per (key block kb of 16 keys, row block rb): A = K (lane: key kb*16 + l%16, d run
  ds*32 + 8 (l//16)), B = Q (lane: row rb*16 + l%16, the same d run). C lane: query row l%16, keys kb*16 + 4 (l//16)
  + i. Each K fragment feeds both row blocks.
- PV computes O^T += V^T P^T per (d block db of 16, row block rb, key step ks of 32 keys). The B operand P is the
  softmax of two C tiles (kb = 2 ks, 2 ks + 1) packed in place: its K run j stands for key (j // 4) * 16 + 4 (l//16)
  + j % 4 of the step, and the V^T A operand is read with the same key permutation by two ds_read_b64_tr_b16 (keys
  4 (l//16) + 0..3 and 16 + 4 (l//16) + 0..3 at d db*16 + l%16). No lane exchange of P.
- K and V tiles in LDS: 32 slabs of two key rows (1 KB, one DMA instruction each) plus a 16-byte pad; odd rows XOR
  their 16-byte chunk index with 8. A 16-key read then hits 16 distinct bank groups, and both reads stay
  base + immediate with two lane bases (the XOR becomes +8 or -8 chunks depending on the immediate's bit 3). Ring
  buffers are one tile apart; the per-tile toggle adds +- the distance by the tile's parity.
- Softmax per lane: two rows (rb), each spread over four lanes (l, l^16, l^32, l^48): row maxima by ds_swizzle (xor
  16) and permlane32_swap, the running max / threshold / row-sum partials kept per row.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from rocke.core.ir import BF16, F32, I8, I32, Value, VectorType

from .attention_varlen_hd256 import (
    BN, D, DMA_SHIFT, LN2, MASK_UNIT, NEG, ROWS, THREADS, WAVE, _Kernel, tree_sum)

V4F = VectorType(F32, 4)
V8BF = VectorType(BF16, 8)
V4I = VectorType(I32, 4)
V2I = VectorType(I32, 2)
V2F = VectorType(F32, 2)

SLAB = 1040  # 2 key rows of 512 B + 16 B pad
TILE16 = 32 * SLAB
KB16 = BN // 16  # key blocks per tile (4)
DS16 = D // 32  # d steps per QK (8)
DB16 = D // 16  # d blocks of O (16)
KS16 = BN // 32  # key steps per PV (2)


class Kernel16(_Kernel):
    KOFF, VOFF = 0, 2 * TILE16
    KBUF = VBUF = TILE16
    VSZ = TILE16
    QPOFF = 4 * TILE16
    n_o, n_pf = DB16 * 2, KS16 * 2

    # ----- layout -----
    def _lane_parts(self):
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        if self.spec.fast_lane_math:
            return ln, b.lshr(ln, c(4)), b.land(ln, c(15))
        return ln, b.div(ln, c(16)), b.mod(ln, c(16))

    def layout_init(self, wave, lane, col, half):
        b, c, s, EB = self.b, self.c, self.spec, self.EB
        self.make_dma_lanes()
        if s.dma_base_hoist:
            sk2 = b.mul(self.stride_k, c(2))
            sv2 = b.mul(self.stride_v, c(2))
            self.k_step_b = self.u(b.mul(self.stride_k, c(4)))
            self.v_step_b = self.u(b.mul(self.stride_v, c(4)))
            self.k_wbase_b = self.u(b.add(b.mul(b.mul(wave, c(8)), sk2), c(DMA_SHIFT)))
            self.v_wbase_b = self.u(b.add(b.mul(b.mul(wave, c(8)), sv2), c(DMA_SHIFT)))
        kb0, kb1, vb = self.lds_bases()
        self.qp_el = b.div(b.add(c(self.QPOFF), b.mul(wave, c(len(s.park) * WAVE * 16))), c(EB))
        self.qp_base = self.pin(b.add(b.mul(lane, c(16 // EB)), self.qp_el))
        return kb0, kb1, vb

    def lds_bases(self):
        """K bases (byte offsets / EB): kb0 for d steps with bit 1 clear, kb1 = kb0 - 256 b for the others; V base vb
        (buffer 1, the zero tile of PV(-1)); the second V base is vb - 256 b_v (made in m_phase)."""
        b, c, EB = self.b, self.c, self.EB
        ln, g, n = self._lane_parts()
        bk = b.land(n, c(1))
        if self.spec.fast_lane_math:
            lane_k = b.add(b.add(b.mul(b.lshr(n, c(1)), c(SLAB)), b.mul(bk, c(512 + 128))), b.shl(g, c(4)))
            kb0 = b.add(lane_k, c(self.KOFF))
            kb1 = b.sub(kb0, b.shl(bk, c(8)))
            q4, r4 = b.lshr(n, c(2)), b.land(n, c(3))
            bv = b.land(q4, c(1))
            lane_v = b.add(b.add(b.mul(b.add(b.shl(g, c(1)), b.lshr(q4, c(1))), c(SLAB)), b.mul(bv, c(512 + 128))),
                           b.add(b.shl(b.lshr(r4, c(1)), c(4)), b.shl(b.land(r4, c(1)), c(3))))
        else:
            lane_k = b.add(b.add(b.mul(b.div(n, c(2)), c(SLAB)), b.mul(bk, c(512 + 128))), b.mul(g, c(16)))
            kb0 = b.add(lane_k, c(self.KOFF))
            kb1 = b.sub(kb0, b.mul(bk, c(256)))
            q4, r4 = b.div(n, c(4)), b.mod(n, c(4))
            bv = b.land(q4, c(1))
            lane_v = b.add(b.add(b.mul(b.add(b.mul(g, c(2)), b.div(q4, c(2))), c(SLAB)), b.mul(bv, c(512 + 128))),
                           b.add(b.mul(b.div(r4, c(2)), c(16)), b.mul(b.land(r4, c(1)), c(8))))
        vb = b.add(lane_v, c(self.VOFF + self.VBUF))
        return (self.pin(b.div(kb0, c(EB))), self.pin(b.div(kb1, c(EB))), self.pin(b.div(vb, c(EB))))

    def toggle(self, kb0, kb1, vb, itt):
        """The rings are TILE16 apart (not a power of two): this tile's parity picks +- the distance (K moves one way,
        V, a tile behind, the other)."""
        b, c = self.b, self.c
        d = self.u(b.select(b.cmp_eq(b.land(itt, c(1)), c(0)), c(self.KBUF // self.EB), c(-self.KBUF // self.EB)))
        return b.add(kb0, d), b.add(kb1, d), b.sub(vb, d)

    def v_delta(self):
        """256 b_v (in LDS index units): the second V base is vb - this."""
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        if self.spec.fast_lane_math:
            return b.shl(b.land(ln, c(4)), c(6 if self.EB == 1 else 5))
        return b.mul(b.land(b.lshr(ln, c(2)), c(1)), c(256 // self.EB))

    def make_dma_lanes(self):
        """Lane offsets of a slab DMA (row b = l // 32, logical chunk (l % 32) ^ 8 b): one VGPR per tensor."""
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        if self.spec.fast_lane_math:
            bb = b.lshr(ln, c(5))
            ch = b.xor(b.land(ln, c(31)), b.shl(bb, c(3)))
            ch16 = b.shl(ch, c(4))
            mask = b.sub(c(0), bb)  # 0 or -1: replaces quarter-rate 32-bit v_mul_lo_u32
            self.k_dma = self.pin(b.add(b.land(mask, b.mul(self.stride_k, c(2))), ch16))
            self.v_dma = self.pin(b.add(b.land(mask, b.mul(self.stride_v, c(2))), ch16))
            return
        bb = b.div(ln, c(32))
        ch = b.xor(b.mod(ln, c(32)), b.mul(bb, c(8)))
        self.k_dma = self.pin(b.add(b.mul(bb, b.mul(self.stride_k, c(2))), b.mul(ch, c(16))))
        self.v_dma = self.pin(b.add(b.mul(bb, b.mul(self.stride_v, c(2))), b.mul(ch, c(16))))

    def zero_vbuf1(self, tid, ns=False):
        b, c, EB = self.b, self.c, self.EB
        zv = b.zero_vec(I32, 4)
        if ns:
            tid = b.add(b.mul(self.wave, c(WAVE)), b.lane_id())
        vt = V8BF if EB == 2 else VectorType(self.lds.type.elem if hasattr(self.lds.type, "elem") else BF16, 16)
        full = self.VSZ // (THREADS * 16)
        for j in range(full):
            self._zero16(b.add(c((self.VOFF + self.VBUF) // EB), b.mul(b.add(c(j * THREADS), tid), c(16 // EB))), zv)
        rem = (self.VSZ - full * THREADS * 16) // 16
        if rem:
            with b.scf_if(b.cmp_lt(tid, c(rem))):
                self._zero16(b.add(c((self.VOFF + self.VBUF + full * THREADS * 16) // EB),
                                   b.mul(tid, c(16 // EB))), zv)

    def _zero16(self, idx, zv):
        from rocke.core.ir import I8
        b = self.b
        if self.EB == 2:
            b.smem_store_vN(self.lds, [idx], b.vec_bitcast(zv, V8BF), 8)
        else:
            b.smem_store_vN(self.lds, [idx], b.vec_bitcast(zv, VectorType(I8, 16)), 16)

    def _slab_dma(self, rsrc, lane_off, tile_off, buf_off, kv_base_off):
        b, c = self.b, self.c
        if self.spec.dma_base_hoist:
            is_k = rsrc is self.k_rsrc
            wbase = self.k_wbase_b if is_k else self.v_wbase_b
            step = self.k_step_b if is_k else self.v_step_b
            soff = self.u(b.add(tile_off, wbase))
            for i in range(4):
                if i > 0:
                    soff = self.u(b.add(soff, step))
                m = b.add(b.mul(self.wave, c(4)), c(i))
                dst = self.u(b.add(b.add(c(kv_base_off), buf_off), b.mul(m, c(SLAB))))
                self.dma(rsrc, dst, lane_off, soff, 0)
            return
        for i in range(4):
            m = b.add(b.mul(self.wave, c(4)), c(i))
            dst = self.u(b.add(b.add(c(kv_base_off), buf_off), b.mul(m, c(SLAB))))
            rowb = b.mul(b.mul(m, c(2)), b.mul(self._stride_for(rsrc), c(2)))
            self.dma(rsrc, dst, lane_off, self.u(b.add(b.add(tile_off, rowb), c(DMA_SHIFT))), 0)

    def _stride_for(self, rsrc):
        return self.stride_k if rsrc is self.k_rsrc else self.stride_v

    def k_dma_tile(self, tile_off: Value, buf_off: Value) -> None:
        self._slab_dma(self.k_rsrc, self.k_dma, tile_off, buf_off, self.KOFF)

    def v_dma_tile(self, tile_off: Value, buf_off: Value, last: Optional[Value] = None) -> None:
        if last is None:
            self._slab_dma(self.v_rsrc, self.v_dma, tile_off, buf_off, self.VOFF)
            return
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        if self.spec.fast_lane_math:
            bb = b.lshr(ln, c(5))
            ch = b.xor(b.land(ln, c(31)), b.shl(bb, c(3)))
        else:
            bb = b.div(ln, c(32))
            ch = b.xor(b.mod(ln, c(32)), b.mul(bb, c(8)))
        for i in range(4):
            m = b.add(b.mul(self.wave, c(4)), c(i))
            key = b.smin(b.add(b.mul(m, c(2)), bb), last)  # rows past the tile's last key re-load that key
            voff = b.add(b.mul(key, b.mul(self.stride_v, c(2))), b.mul(ch, c(16)))
            dst = self.u(b.add(b.add(c(self.VOFF), buf_off), b.mul(m, c(SLAB))))
            self.dma(self.v_rsrc, dst, voff, self.u(b.add(tile_off, c(DMA_SHIFT))), 0)

    # ----- Q -----
    def load_q(self, it: dict) -> List[Optional[Value]]:
        """Q fragment f = rb * 8 + ds (16 B per lane: row rb*16 + l%16, d ds*32 + 8 (l//16)); parked ones DMA'd."""
        b, c, G, s = self.b, self.c, self.G, self.spec
        ln, g, n = self._lane_parts()
        frags: List[Optional[Value]] = []
        for f in range(2 * DS16):
            rb, ds = f // DS16, f % DS16
            row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.add(c(rb * 16), n))
            q_off = b.add(b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(row)), self.stride_q),
                                      b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), c(D))), c(2)),
                          b.mul(b.add(c(ds * 32), b.mul(g, c(8))), c(2)))
            if f in s.park:
                j = s.park.index(f)
                dst = self.u(b.add(b.mul(self.qp_el, c(self.EB)), c(j * 1024)))
                self.dma(self.q_rsrc, dst, q_off, c(0), 0)
                frags.append(None)
            else:
                frags.append(b.vec_bitcast(b.buffer_load_vN(self.q_rsrc, q_off, c(0), I32, 4, coherency=self.q_bits()),
                                           V8BF))
        return frags

    def pre_v_reads(self, vbase):
        """Pre-read the first `pre_v` V fragments of ks=1 (keys 32..63, already barrier-synced one phase earlier)."""
        n = self.spec.pre_v
        if not n:
            return []
        b = self.b
        out = []
        for db in range(n):  # db < 4: (db & 4) == 0 so vb1 is not needed
            lo = b.ds_read_tr16_b64(self.lds, self._v_addr(vbase, vbase, 1, db, 0), dtype=BF16)
            hi = b.ds_read_tr16_b64(self.lds, self._v_addr(vbase, vbase, 1, db, 1), dtype=BF16)
            out.append(b.vec_concat(lo, hi))
        return out

    # ----- M phase -----
    def m_phase(self, p_frags, o, q_frags, kbase, vbase, tail=False, pre_frags=(), q_load=None, hooks=None,
                mctx=None):
        """PV(previous tile): for ks, db: one V^T fragment (two transposed reads) feeds both row blocks; then QK(this
        tile): for ds, kb: one K fragment feeds both row blocks. Reads are issued `ahead` fragments early.
        diag_skip (mctx = this tile j and the item; the walk passes it for the item's diagonal tiles and the PV tail):
        the grouped body, whose key blocks fully masked for the wave's last row are skipped (a wave-uniform branch per
        PV key step / QK key block)."""
        s, b, c, EB = self.spec, self.b, self.c, self.EB
        if mctx is not None:  # diag_skip: a tile on the causal diagonal (and the PV tail)
            return self._m_grouped(p_frags, o, q_frags, kbase, vbase, tail, mctx["j"], mctx["it"])
        if s.setprio:
            b.s_setprio(1)
        vb1 = b.sub(vbase, self.v_delta())
        pre_frags = list(pre_frags)
        ks_order = (1, 0) if pre_frags else (0, 1)
        thunks = []
        for ks in ks_order:
            for db in range(DB16):
                idx_pv = len(thunks)
                if idx_pv < len(pre_frags):
                    pf_v = pre_frags[idx_pv]
                    thunks.append(lambda pf_v=pf_v: (pf_v, None))
                else:
                    def vread(ks=ks, db=db):
                        lo, hi = [b.ds_read_tr16_b64(self.lds, self._v_addr(vbase, vb1, ks, db, h), dtype=BF16)
                                  for h in range(2)]
                        return b.vec_concat(lo, hi), None
                    thunks.append(vread)
        if not tail:
            for ds in range(DS16):
                for kb in range(KB16):
                    def kread(ds=ds, kb=kb):
                        kf = b.smem_load_vN(self.lds, self._k_addr(kbase, kb, ds), dtype=BF16, n=8)
                        qs = None
                        if kb == 0:
                            qs = [self.q_read(s.park.index(rb * DS16 + ds)) if (rb * DS16 + ds) in s.park else None
                                  for rb in range(2)]
                        return kf, qs
                    thunks.append(kread)
        if "novread" in s.diag or "nokread" in s.diag:  # diagnostic: one LDS read per operand kind, reused
            first = {}
            npv = KS16 * DB16

            def reuse(i, f):
                kind = "v" if i < npv else "k"
                if ("novread" if kind == "v" else "nokread") not in s.diag:
                    return f
                return lambda i=i, f=f, kind=kind: first.setdefault(kind, f()) if kind not in first else first[kind]
            thunks = [reuse(i, f) for i, f in enumerate(thunks)]
        frags = {}
        issued = 0

        def issue_to(n):
            nonlocal issued
            want = min(len(thunks), n + s.ahead + 1, s.start + 2 * n + 1)
            while issued < want:
                frags[issued] = thunks[issued]()
                issued += 1
        def ensure(n):  # rd_mid: only what this pair consumes before its first MFMA; prefetches after it
            nonlocal issued
            while issued <= n:
                frags[issued] = thunks[issued]()
                issued += 1

        pre_issue = ensure if s.rd_mid else issue_to

        def mid(r, rb):
            if s.rd_mid and rb == 0:
                issue_to(r)
                b.sched_barrier(0)

        if s.rd_unit:
            # rd_unit: LDS reads issued as single instructions spread over the MFMA stream (MFMA m = 2 fragment + rb),
            # lead = 2 ahead MFMAs: after MFMA m, everything MFMA m + lead's half of its fragment needs (a V fragment's
            # two transposed reads go one after each MFMA, a K read after every second one); before MFMA m, only its
            # own fragment; up front, min(start, ahead) fragments.
            lead = 2 * s.ahead
            units = []  # (fragment, half or None, thunk)
            split_v = not ("novread" in s.diag or "nokread" in s.diag)
            n_pre = len(pre_frags)
            for i, th in enumerate(thunks):
                if i < n_pre:
                    frags[i] = th()  # already in VGPRs before s_barrier: 0 ds_reads!
                elif split_v and i < KS16 * DB16:
                    ks_i, db_ = divmod(i, DB16)
                    ks_ = ks_order[ks_i]
                    for h in range(2):
                        units.append((i, h, lambda ks_=ks_, db_=db_, h=h: b.ds_read_tr16_b64(
                            self.lds, self._v_addr(vbase, vb1, ks_, db_, h), dtype=BF16)))
                else:
                    units.append((i, None, th))
            u_start, u_cnt = {}, {}
            u_ds = []  # hardware ds_read count per unit (1 for V half or unparked K, +1..2 for parked Q reads)
            for ui, (fi, h_, _) in enumerate(units):
                u_start.setdefault(fi, ui)
                u_cnt[fi] = u_cnt.get(fi, 0) + 1
                nd = 1
                if h_ is None and fi >= KS16 * DB16:
                    r_ = fi - KS16 * DB16
                    ds_, kb_ = r_ // KB16, r_ % KB16
                    if kb_ == 0 and s.park:
                        nd += sum(1 for rb_ in range(2) if (rb_ * DS16 + ds_) in s.park)
                u_ds.append(nd)
            u_cum_ds = [0]
            for nd in u_ds:
                u_cum_ds.append(u_cum_ds[-1] + nd)
            parts = {}
            nu = 0

            def issue_units(upto):
                nonlocal nu
                while nu <= min(upto, len(units) - 1):
                    fi, h, fn = units[nu]
                    v = fn()
                    if h is None:
                        frags[fi] = v
                    else:
                        parts.setdefault(fi, {})[h] = v
                        if len(parts[fi]) == 2:
                            frags[fi] = (b.vec_concat(parts[fi][0], parts[fi][1]), None)
                    nu += 1

            def upto(x):
                f = x // 2
                if f < n_pre:
                    return -1
                if s.qk_mid and f >= KS16 * DB16:
                    if s.qk_mid == 1:
                        f = (x - 2) // 2
                        if f < KS16 * DB16:
                            return u_start[KS16 * DB16 - 1] + u_cnt[KS16 * DB16 - 1] - 1
                    if f >= len(thunks):
                        return len(units) - 1
                    return u_start[f] + u_cnt[f] - 1
                if f >= len(thunks):
                    return len(units) - 1
                return u_start[f] + ((x % 2) + 1) * u_cnt[f] // 2 - 1

            init_u = upto(2 * min(s.start, s.ahead) - 1) if n_pre == 0 else upto(2 * max(n_pre, min(s.start, s.ahead)) - 1)
            if n_pre == 0:
                issue_units(max(u_start[0] + u_cnt[0] - 1, init_u))
            elif init_u >= 0:
                issue_units(init_u)

            def pre_issue(r):  # noqa: F811
                if r in u_start:
                    issue_units(u_start[r] + u_cnt[r] - 1)
                if s.wait_batch and r >= n_pre:
                    in_pv = r < KS16 * DB16
                    do_b = (s.wait_batch & 1) if in_pv else (s.wait_batch & 2)
                    end_r = KS16 * DB16 if in_pv else len(thunks)
                    local_r = (r - n_pre) if in_pv else (r - KS16 * DB16)
                    if do_b and local_r % 2 == 0 and r + 1 < end_r and (r + 1) in u_start:
                        need_u = u_start[r + 1] + u_cnt[r + 1] - 1
                        if need_u < nu:
                            keep = u_cum_ds[nu] - u_cum_ds[need_u + 1]
                            if 0 <= keep <= 14:
                                b.s_waitcnt(lgkmcnt=keep)

            def mid(r, rb):  # noqa: F811
                if nu < len(units):
                    issue_units(upto(2 * r + rb + lead))
                    b.sched_barrier(0)
        o = list(o)
        n_mf = 0
        for r in range(KS16 * DB16):
            ks_i, db = r // DB16, r % DB16
            ks = ks_order[ks_i]
            pre_issue(r)
            for rb in range(2):
                pb = b.vec_bitcast(p_frags[ks * 2 + rb], V8BF)
                o[db * 2 + rb] = b.mfma_f32_16x16x32_bf16(frags[r][0], pb, o[db * 2 + rb])
                b.sched_barrier(0)
                mid(r, rb)
                if hooks and n_mf in hooks:
                    hooks[n_mf]()
                    b.sched_barrier(0)
                n_mf += 1
        if tail:
            return None, o
        sacc = [b.zero_vec_f32(4) for _ in range(KB16 * 2)]
        qpark = {}
        base_r = KS16 * DB16
        for r in range(DS16 * KB16):
            ds, kb = r // KB16, r % KB16
            pre_issue(base_r + r)
            kf, qs = frags[base_r + r]
            if qs is not None:
                for rb in range(2):
                    if qs[rb] is not None:
                        qpark[(rb, ds)] = qs[rb]
            for rb in range(2):
                f = rb * DS16 + ds
                qop = (qpark[(rb, ds)] if (rb, ds) in qpark else next(iter(qpark.values()))) if f in s.park                     else q_frags[f]
                sacc[kb * 2 + rb] = b.mfma_f32_16x16x32_bf16(kf, qop, sacc[kb * 2 + rb])
                b.sched_barrier(0)
                mid(base_r + r, rb)
                if hooks and n_mf // 2 in hooks and n_mf % 2 == 1:
                    hooks[n_mf // 2]()
                    b.sched_barrier(0)
                n_mf += 1
        return sacc, o

    def _m_grouped(self, p_frags, o, q_frags, kbase, vbase, tail, j, it):
        """The M phase of a tile that needs the causal mask, in groups behind wave-uniform branches: PV(j - 1) per key
        step ks (32 keys), QK(j) per key block kb (16 keys, d steps inner); a group whose first key is past the token
        of the wave's last row (row block 1, row 15) is skipped (P = 0 there; the softmax masks the skipped S, left 0,
        to NEG exactly as it masks computed values). Reads run `ahead` fragments early within a group."""
        s, b, c = self.spec, self.b, self.c
        G = self.G
        if s.setprio:
            b.s_setprio(1)
        vb1 = b.sub(vbase, self.v_delta())
        if s.causal:
            t_last = self.u(self.gdiv(b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), c(ROWS - 1))))
        else:
            t_last = self.u(b.sub(it["kv_len"], c(1)))

        def run(reads, mfmas):
            """reads: thunks (one per fragment); mfmas(i, frag): the fragment's MFMAs."""
            frags = {}
            nxt = 0
            for i in range(len(reads)):
                while nxt < len(reads) and nxt <= i + min(s.ahead, 2):  # shorter groups, VGPR-lean read-ahead
                    frags[nxt] = reads[nxt]()
                    nxt += 1
                mfmas(i, frags.pop(i))

        o = list(o)
        jp = b.sub(j, c(1))
        # mutant mut_dskip_early: blocks are skipped one 16-key block early (drops up to 16 live keys of the wave's
        # last rows)
        if "mut_dskip_early" in s.diag:
            t_last = b.sub(t_last, c(16))
        cmp = b.cmp_gt
        for ks in range(KS16):
            skip = cmp(b.add(b.mul(jp, c(BN)), c(ks * 32)), t_last)

            def pv_group(ov, ks=ks):
                ov = list(ov)
                reads = [lambda db=db: b.vec_concat(*[b.ds_read_tr16_b64(self.lds, self._v_addr(vbase, vb1, ks, db, h),
                                                                         dtype=BF16) for h in range(2)])
                         for db in range(DB16)]

                def mf(db, vf):
                    for rb in range(2):
                        pb = b.vec_bitcast(p_frags[ks * 2 + rb], V8BF)
                        ov[db * 2 + rb] = b.mfma_f32_16x16x32_bf16(vf, pb, ov[db * 2 + rb])
                        b.sched_barrier(0)
                run(reads, mf)
                return ov
            o = self.cond(b.lnot(skip), o, pv_group)
        if tail:
            return None, o
        sacc = [b.zero_vec_f32(4) for _ in range(KB16 * 2)]
        for kb in range(KB16):
            skip = cmp(b.add(b.mul(j, c(BN)), c(kb * 16)), t_last)

            def qk_group(sv, kb=kb):
                sv = list(sv)

                def rd(ds):
                    kf = b.smem_load_vN(self.lds, self._k_addr(kbase, kb, ds), dtype=BF16, n=8)
                    qs = [self.q_read(s.park.index(rb * DS16 + ds)) if (rb * DS16 + ds) in s.park else None
                          for rb in range(2)]
                    return kf, qs
                reads = [lambda ds=ds: rd(ds) for ds in range(DS16)]

                def mf(ds, fr):
                    kf, qs = fr
                    for rb in range(2):
                        qop = qs[rb] if qs[rb] is not None else q_frags[rb * DS16 + ds]
                        sv[rb] = b.mfma_f32_16x16x32_bf16(kf, qop, sv[rb])
                        b.sched_barrier(0)
                run(reads, mf)
                return sv
            sacc[kb * 2], sacc[kb * 2 + 1] = self.cond(b.lnot(skip), [sacc[kb * 2], sacc[kb * 2 + 1]], qk_group)
        return sacc, o

    def _v_addr(self, vbase, vb1, ks, db, h):
        """LDS index of V^T read h (keys 16 h + 4 (l//16) + 0..3 of step ks) at d block db."""
        base = vbase if (db & 4) == 0 else vb1
        return self.b.add_nuw(base, self.c(((ks * 16 + 8 * h) * SLAB + 32 * db) // self.EB))

    def _k_addr(self, kbase, kb, ds):
        """LDS index of the K fragment (key block kb, d step ds)."""
        base = kbase[0] if (ds & 2) == 0 else kbase[1]
        return self.b.add_nuw(base, self.c((kb * 8 * SLAB + 64 * ds) // self.EB))

    # ----- V phase -----
    def mlt_init(self):
        """Pinned per use: a hoisted constant vector would be held (or spilled) across the walk."""
        b = self.b
        neg = self.pin(self.f(NEG))
        return [b.vec_pack([neg] * 2, F32), b.zero_vec_f32(2 * self.spec.l_parts), b.vec_pack([neg] * 2, F32)]

    def item_head_hook(self):
        if self.spec.dma_lane_late:  # lane DMA offsets rebuilt per item (not held from the prologue)
            self.make_dma_lanes()

    def q_read(self, j: int) -> Value:
        """Parked Q fragment j: the lane's park slot rebuilt from a pinned lane id (no VGPR held across the walk)."""
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        base = b.add(b.mul(ln, c(16 // self.EB)), self.qp_el)
        return b.smem_load_vN(self.lds, b.add_nuw(base, c(j * 1024 // self.EB)), dtype=BF16, n=8)

    def o_zero(self, z):
        return [self.b.vec_pack([z] * 4, F32) for _ in range(self.n_o)]

    def token_rel(self, it: dict):
        """Per row block: the lane's row token minus 4 (l//16) (the C tile's key offset of this lane)."""
        b, c, G = self.b, self.c, self.G
        ln, g, n = self._lane_parts()
        out = []
        for rb in range(2):
            row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.add(c(rb * 16), n))
            tok = self.gdiv(row) if self.spec.causal else b.sub(it["kv_len"], c(1))
            out.append(self.pin(b.sub(tok, b.mul(g, c(4)))))
        return out

    def _xmax(self, x):
        """Max over the four lanes of a row (l, l^16, l^32, l^48)."""
        b = self.b
        x = b.fmax(x, b.bitcast(b.ds_swizzle_xor(b.bitcast(x, I32), 16), F32))
        a_, b_ = b.permlane32_swap(b.bitcast(x, I32), b.bitcast(x, I32))
        return b.fmax(b.bitcast(a_, F32), b.bitcast(b_, F32))

    def _xsum(self, x):
        b = self.b
        x = b.fadd(x, b.bitcast(b.ds_swizzle_xor(b.bitcast(x, I32), 16), F32))
        a_, b_ = b.permlane32_swap(b.bitcast(x, I32), b.bitcast(x, I32))
        return b.fadd(b.bitcast(a_, F32), b.bitcast(b_, F32))

    def softmax(self, j, sacc, m, l, thr, o, it, token_rel, hook_mid=None, hook_late=None):
        s, b, c = self.spec, self.b, self.c
        need = b.cmp_gt(b.add(b.mul(j, c(BN)), c(BN - 1)), it["wave_tok0"])

        def masked(vs):
            rel = token_rel if token_rel is not None else self.token_rel(it)
            out = []
            for kb in range(KB16):
                for rb in range(2):
                    r = b.fma(b.sitofp_f32(b.sub(rel[rb], b.mul(j, c(BN)))), self.f(MASK_UNIT), self.f(MASK_UNIT / 2))
                    v = vs[kb * 2 + rb]
                    out.append(b.vec_pack([b.fmax(b.fmin(b.vec_extract(v, i),
                                                         b.fsub(r, self.f((kb * 16 + i) * MASK_UNIT))), self.f(NEG))
                                           for i in range(4)], F32))
            return out
        sacc = self.cond(need, sacc, masked)
        tm = []
        for rb in range(2):
            x = [b.vec_extract(sacc[kb * 2 + rb], i) for kb in range(KB16) for i in range(4)]
            if s.vd_max3:  # VALU operand diet: 3-input max (1.5 VGPR reads per element instead of 2)
                while len(x) > 2:
                    nx = [b.fmax3(x[k], x[k + 1], x[k + 2]) for k in range(0, len(x) - 2, 3)]
                    x = nx + x[len(nx) * 3:]
                if len(x) == 2:
                    x = [b.fmax(x[0], x[1])]
            while len(x) > 1:
                x = [b.fmax(x[k], x[k + 1]) for k in range(0, len(x), 2)]
            tm.append(x[0])
        mv = [b.vec_extract(m, 0), b.vec_extract(m, 1)]
        tv = [b.vec_extract(thr, 0), b.vec_extract(thr, 1)]
        grow = b.lor(b.fcmp("ogt", tm[0], tv[0]), b.fcmp("ogt", tm[1], tv[1]))
        if s.soft_clean:
            anyg = b.cmp_ne(b.wave_any(b.select(grow, c(1), c(0))), c(0))
        else:
            anyg = b.cmp_ne(b.wave_ballot(b.zext(grow, I32)), b.const_i64(0))

        def resc(vs):
            mm, ll, oo, tt = vs[0], vs[1], vs[2:2 + self.n_o], vs[2 + self.n_o]
            m_new, corr = [], []
            if s.soft_clean:
                p0, p1 = self.pin(tm[0]), self.pin(tm[1])
                sw0 = b.bitcast(b.ds_swizzle_xor(b.bitcast(p0, I32), 16), F32)
                sw1 = b.bitcast(b.ds_swizzle_xor(b.bitcast(p1, I32), 16), F32)
                x0 = b.fmax(p0, sw0)
                x1 = b.fmax(p1, sw1)
                a0, b0 = b.permlane32_swap(b.bitcast(x0, I32), b.bitcast(x0, I32))
                a1, b1 = b.permlane32_swap(b.bitcast(x1, I32), b.bitcast(x1, I32))
                for rb, (aa, bb_) in enumerate(((a0, b0), (a1, b1))):
                    mo = b.vec_extract(mm, rb)
                    mn = b.fmax3(mo, b.bitcast(aa, F32), b.bitcast(bb_, F32))
                    m_new.append(mn)
                    corr.append(b.exp2_fast(b.fmul(b.fsub(mo, mn), self.scale_log2e)))
            else:
                for rb in range(2):
                    rmax = self._xmax(self.pin(tm[rb]))
                    mo = b.vec_extract(mm, rb)
                    mn = b.fmax(mo, rmax)
                    m_new.append(mn)
                    corr.append(b.exp2_fast(b.fmul(b.fsub(mo, mn), self.scale_log2e)))
            lp = s.l_parts
            lv = [b.fmul(b.vec_extract(ll, k), corr[k // lp]) for k in range(2 * lp)]
            oo = [b.vec_pack([b.fmul(b.vec_extract(oo[i], e), corr[i % 2]) for e in range(4)], F32)
                  for i in range(self.n_o)]
            if not s.tau_rt and s.tau == 0:
                th = list(m_new)
            elif s.soft_clean and s.l_min <= 0.0:
                th = [b.fadd(m_new[rb], self.tau_raw) for rb in range(2)]
            else:
                th = []
                for rb in range(2):
                    l_lane = tree_sum(b, lv[rb * lp:(rb + 1) * lp])
                    th.append(b.select(b.fcmp("olt", l_lane, self.f(s.l_min)), m_new[rb],
                                       b.fadd(m_new[rb], self.tau_raw)))
            return [b.vec_pack(m_new, F32), b.vec_pack(lv, F32), *oo, b.vec_pack(th, F32)]
        r = self.cond(anyg, [m, l, *o, thr], resc)
        m, l, o, thr = r[0], r[1], r[2:2 + self.n_o], r[2 + self.n_o]
        if hook_mid:
            hook_mid()
        l, frags = self.exps(sacc, m, l)
        if hook_late:
            hook_late()
        return m, l, thr, o, frags

    def exps(self, sacc, m, l):
        s, b = self.spec, self.b
        lp = s.l_parts
        acc = [b.vec_extract(l, k) for k in range(2 * lp)]
        p = {}
        for rb in range(2):
            bias = b.fneg(b.fmul(b.vec_extract(m, rb), self.scale_log2e))
            vals = []
            if s.exp_batch:
                pairs = [(kb, i) for kb in range(KB16) for i in range(4)]
                for off in range(0, len(pairs), s.exp_batch):
                    chunk = pairs[off:off + s.exp_batch]
                    args = [self.pin(b.fma(b.vec_extract(sacc[kb * 2 + rb], i), self.scale_log2e, bias))
                            for kb, i in chunk]
                    for (kb, i), a in zip(chunk, args):
                        e = a if "noexp" in s.diag else b.exp2_fast(a)
                        p[(kb, rb, i)] = e
                        vals.append(e)
            else:
                for kb in range(KB16):
                    for i in range(4):
                        a = self.pin(b.fma(b.vec_extract(sacc[kb * 2 + rb], i), self.scale_log2e, bias))
                        e = a if "noexp" in s.diag else b.exp2_fast(a)
                        p[(kb, rb, i)] = e
                        vals.append(e)
            for k in range(lp):
                acc[rb * lp + k] = self.pin(b.fadd(acc[rb * lp + k],
                                                   self.pin(tree_sum(b, [vals[t] for t in range(k, 16, lp)]))))
        frags = []
        for ks in range(KS16):
            for rb in range(2):
                v = b.vec_cast_f32_to(b.vec_pack([p[(2 * ks, rb, i)] for i in range(4)]
                                                 + [p[(2 * ks + 1, rb, i)] for i in range(4)], F32), BF16)
                frags.append(self.pin(b.vec_bitcast(v, V4I)))
        return b.vec_pack(acc, F32), frags

    # ----- item end -----
    def finalize(self, it: dict, m: Value, l: Value, o: Sequence[Value]) -> None:
        """Per row block: the row sum over the lane's partials and the row's four lanes, O^T normalised and stored as
        4 bf16 (8 B) per d block, LSE by the lanes of group 0."""
        s, b, c, G = self.spec, self.b, self.c, self.G
        ln, g, n = self._lane_parts()
        lp = s.l_parts
        for rb in range(2):
            lt = self._xsum(tree_sum(b, [b.vec_extract(l, rb * lp + k) for k in range(lp)]))
            inv_l = b.rcp_fast(lt)
            row = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.add(c(rb * 16), n))
            ok = b.cmp_lt(row, it["row_end"])
            rbase = b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(row)), self.stride_o),
                                b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), c(D))), c(2))
            if s.o_stage:
                self._store_o_staged(it, rb, [o[db * 2 + rb] for db in range(DB16)], inv_l)
            else:
                base = b.select(ok, b.add(rbase, b.mul(g, c(8))), self.o_lim)
                for db in range(DB16):
                    acc = o[db * 2 + rb]
                    v = b.vec_cast_f32_to(b.vec_pack([b.fmul(b.vec_extract(acc, e), inv_l) for e in range(4)], F32),
                                          BF16)
                    b.buffer_store_vN(self.o_rsrc, b.add(base, c(db * 32)), c(0), b.vec_bitcast(v, V2I))
            valid = b.land(ok, b.cmp_lt(ln, c(16)))
            loff = b.mul(b.add(b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(row)), self.stride_lse),
                               b.add(it["start"], self.gdiv(row))), c(4))
            lse = b.fma(b.vec_extract(m, rb), self.scale, b.fmul(b.log2(lt), self.f(LN2)))
            b.buffer_store_vN(self.lse_rsrc, b.select(valid, loff, self.lse_lim), c(0), b.vec_pack([lse], F32))


def _store_o_staged(self, it, rb, accs, inv_l):
    """O of row block rb through this wave's 8 KB of LDS (K buffer 1 past its first KB, then V buffer 0: both idle
    from the item-end barrier to the next head's first barrier; the first KB holds the published ticket rank): each
    lane writes its 4 d x 1 row pieces (ds_write_b64, 16-byte chunk index XOR row so a 16-lane group spans all banks),
    then reads back 16 B row-contiguous (ds_read_b128, two rows per instruction) and stores whole 512-byte rows with
    buffer_store_dwordx4 (rows past the item's end go to the out-of-range offset)."""
    b, c, G = self.b, self.c, self.G
    EB = self.EB
    ln = self.pin(b.lane_id())
    flm = self.spec.fast_lane_math
    g, n = (b.lshr(ln, c(4)), b.land(ln, c(15))) if flm else (b.div(ln, c(16)), b.mod(ln, c(16)))
    # mutant mut_ostage_slot: the staging region starts on the published ticket rank (a race with its readers)
    skip = 0 if "mut_ostage_slot" in self.spec.diag else 1024
    wbase = b.add(c(self.KOFF + self.KBUF + skip), b.mul(self.wave, c(8192)))
    for db in range(DB16):
        acc = accs[db]
        v = b.vec_cast_f32_to(b.vec_pack([b.fmul(b.vec_extract(acc, e), inv_l) for e in range(4)], F32), BF16)
        # d = 16 db + 4 g (+0..3): byte 32 db + 8 g in the 512-byte row n; 16-byte chunk 2 db + g // 2 XOR n
        g_div2 = b.lshr(g, c(1)) if flm else b.div(g, c(2))
        g_mod2 = b.land(g, c(1)) if flm else b.mod(g, c(2))
        chunk = b.xor(b.add(c(2 * db), g_div2), n)
        off = b.add(b.add(wbase, b.mul(n, c(512))), b.add(b.mul(chunk, c(16)), b.mul(g_mod2, c(8))))
        b.smem_store_vN(self.lds, [b.div(off, c(EB))], v if EB == 2 else b.vec_bitcast(v, VectorType(I8, 8)),
                        4 if EB == 2 else 8)
    b.s_waitcnt(lgkmcnt=0)
    half, q = (b.lshr(ln, c(5)), b.land(ln, c(31))) if flm else (b.div(ln, c(32)), b.mod(ln, c(32)))
    for k in range(8):
        row = b.add(c(2 * k), half)  # row of the block read by this lane, 16-byte chunk q of it
        rmod16 = b.land(row, c(15)) if flm else b.mod(row, c(16))
        off = b.add(b.add(wbase, b.mul(row, c(512))), b.mul(b.xor(q, rmod16), c(16)))
        v = b.smem_load_vN(self.lds, b.div(off, c(EB)), dtype=BF16 if EB == 2 else I8, n=8 if EB == 2 else 16)
        grow = b.add(b.add(it["row0"], b.mul(self.wave, c(ROWS))), b.add(c(rb * 16), row))
        okr = b.cmp_lt(grow, it["row_end"])
        rbase = b.mul(b.add(b.mul(b.add(it["start"], self.gdiv(grow)), self.stride_o),
                            b.mul(b.add(b.mul(it["kvh"], self.cG), self.gmod(grow)), c(D))), c(2))
        b.buffer_store_vN(self.o_rsrc, b.select(okr, b.add(rbase, b.mul(q, c(16))), self.o_lim), c(0),
                          b.vec_bitcast(v, V4I))


Kernel16._store_o_staged = _store_o_staged


class Kernel16T(Kernel16):
    """``m16_tiled``: K and V tiles stored in LDS in the order the MFMA operand reads consume them, so each read
    instruction covers one contiguous block (bank-conflict free, no pad, one lane base plus an immediate).

    - K block (kb, ds), 1 KB: lane l at 16 l holds key kb*16 + l%16, d ds*32 + 8 (l//16) (the A operand of QK).
    - V block (ks, h, db), 512 B: lane l at 8 l holds key ks*32 + 16 h + 4 (l//16) + (l%16)//4, d db*16 + 4 (l%4), which
      ds_read_b64_tr_b16 turns into the V^T A operand (lane: d db*16 + l%16, keys 4 (l//16) + 0..3).
    - A DMA lane's 16 B is one K-read lane, or two adjacent V-read lanes (same key, 8 consecutive d), so the DMAs write
      the tiled order from row-major K / V with one lane-offset VGPR per tensor.
    - Rings 32 KB apart: K0 0, K1 32 KB, V0 64 KB, V1 96 KB, Q park 128 KB; the per-tile toggle is one XOR.
    """
    KOFF, VOFF = 0, 65536
    KBUF = VBUF = 32768
    VSZ = 32768
    QPOFF = 131072

    def lds_bases(self):
        b, c, EB = self.b, self.c, self.EB
        ln = self.pin(b.lane_id())
        kb0 = self.pin(b.div(b.add(b.mul(ln, c(16)), c(self.KOFF)), c(EB)))
        vb = self.pin(b.div(b.add(b.mul(ln, c(8)), c(self.VOFF + self.VBUF)), c(EB)))
        return kb0, kb0, vb

    def toggle(self, kb0, kb1, vb, itt):
        return _Kernel.toggle(self, kb0, kb1, vb, itt)

    def v_delta(self):
        return self.c(0)

    def _v_addr(self, vbase, vb1, ks, db, h):
        return self.b.add_nuw(vbase, self.c((((ks * 2 + h) * DB16 + db) * 512) // self.EB))

    def _k_addr(self, kbase, kb, ds):
        return self.b.add_nuw(kbase[0], self.c(((kb * DS16 + ds) * 1024) // self.EB))

    def _v_lane(self, ln):
        """(key within the 16-key half, d within the two blocks) of a V DMA lane: q = l%32 covers read lanes 2q, 2q+1
        of block l//32."""
        b, c = self.b, self.c
        q = b.mod(ln, c(32))
        p8 = b.mod(ln, c(8))
        key = b.add(b.mul(b.div(q, c(8)), c(4)), b.div(p8, c(2)))
        d = b.add(b.mul(b.div(ln, c(32)), c(16)), b.mul(b.mod(p8, c(2)), c(8)))
        return key, d

    def make_dma_lanes(self):
        b, c = self.b, self.c
        ln = self.pin(b.lane_id())
        self.k_dma = self.pin(b.add(b.mul(b.mod(ln, c(16)), b.mul(self.stride_k, c(2))),
                                    b.mul(b.div(ln, c(16)), c(16))))
        key, d = self._v_lane(ln)
        self.v_dma = self.pin(b.add(b.mul(key, b.mul(self.stride_v, c(2))), b.mul(d, c(2))))

    def k_dma_tile(self, tile_off: Value, buf_off: Value) -> None:
        b, c = self.b, self.c
        for i in range(4):
            m = b.add(b.mul(self.wave, c(4)), c(i))  # block m = kb * 8 + ds
            dst = self.u(b.add(b.add(c(self.KOFF), buf_off), b.mul(m, c(1024))))
            rows = b.mul(b.mul(b.div(m, c(DS16)), c(16)), b.mul(self.stride_k, c(2)))
            soff = b.add(b.add(tile_off, rows), b.add(b.mul(b.mod(m, c(DS16)), c(64)), c(DMA_SHIFT)))
            self.dma(self.k_rsrc, dst, self.k_dma, self.u(soff), 0)

    def v_dma_tile(self, tile_off: Value, buf_off: Value, last: Optional[Value] = None) -> None:
        b, c = self.b, self.c
        if last is not None:
            key_l, d_l = self._v_lane(self.pin(b.lane_id()))
        for i in range(4):
            m = b.add(b.mul(self.wave, c(4)), c(i))  # blocks 2m, 2m+1: keys 16 (m // 8) + 0..15, d 32 (m % 8) + 0..31
            dst = self.u(b.add(b.add(c(self.VOFF), buf_off), b.mul(m, c(1024))))
            k0 = b.mul(b.div(m, c(8)), c(16))
            dofs = b.mul(b.mod(m, c(8)), c(64))
            if last is None:
                soff = b.add(b.add(tile_off, b.mul(k0, b.mul(self.stride_v, c(2)))), b.add(dofs, c(DMA_SHIFT)))
                self.dma(self.v_rsrc, dst, self.v_dma, self.u(soff), 0)
            else:  # rows past the tile's last key re-load that key
                key = b.smin(b.add(k0, key_l), last)
                voff = b.add(b.mul(key, b.mul(self.stride_v, c(2))), b.mul(d_l, c(2)))
                self.dma(self.v_rsrc, dst, voff, self.u(b.add(b.add(tile_off, dofs), c(DMA_SHIFT))), 0)
