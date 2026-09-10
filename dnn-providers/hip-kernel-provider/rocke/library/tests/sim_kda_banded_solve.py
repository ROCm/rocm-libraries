#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Lane-exact host simulation of the banded chunk-64 prep solve.

There is no gfx950 in this worktree, so the rewritten phases of
``_emit_chunk_tiles_banded`` are checked the only way that is left: by
re-running their index arithmetic and their arithmetic order here, lane by
lane and slot by slot, against a dense reference.

What is simulated, mirroring the emitter one statement at a time:

* the phase-5 writer, including the ``m_mat`` block-diagonal compaction and
  which lane of which wave writes which ``(row, col)``;
* the banded Aqk drain, including the ``panel_m == band`` predicate and the
  flat HBM offset each 128-bit store lands at;
* the phase-6 banded solve: the 16x16x32 rank update's A/B fragment addressing,
  the accumulator-to-``a_mat`` transpose, and the in-block substitution's reads
  of the compacted ``m_mat``;
* the phase-7 transposed read of ``A`` back out of ``zs``.

What it cannot check: barriers, ``lgkmcnt`` ordering, bank conflicts, and
anything about the code object. Those need hardware.

Run: ``python3 library/tests/sim_kda_banded_solve.py``
"""
from __future__ import annotations

import numpy as np

WAVE = 64


def bf16(x):
    """Round fp32 to bf16 and back, round-to-nearest-even, as the ISA does."""
    a = np.atleast_1d(np.asarray(x, dtype=np.float32))
    u = a.view(np.uint32)
    out = ((u + (((u >> 16) & 1) + 0x7FFF)) & 0xFFFF0000).view(np.float32)
    return out.reshape(np.shape(x))

class Atom:
    """The lane layout half of ``MfmaAtom``, transcribed from atoms.py."""

    def __init__(self, m, n, k, a_per_lane, c_per_lane):
        self.m, self.n, self.k = m, n, k
        self.a_per_lane, self.c_per_lane = a_per_lane, c_per_lane

    def lane_to_output(self, lane, i):
        if (self.m, self.n) == (16, 16):
            return (lane // 16) * self.c_per_lane + i, lane % 16
        if (self.m, self.n) == (32, 32):
            return (i // 4) * 8 + (lane // 32) * 4 + (i % 4), lane % 32
        raise NotImplementedError


ATOM_16 = Atom(16, 16, 32, 8, 4)
ATOM_32 = Atom(32, 32, 16, 8, 16)


def emulate(C, DK, BLOCK, BS, BAND, tile_atom, akk, aqk_full, beta, pad_cb=8):
    """Replay the emitted banded phases 5-7. Returns (A_out, Aqk_out)."""
    atom = tile_atom
    solve = ATOM_16
    waves = BLOCK // WAVE
    panelized = atom.m < C
    npanel = (C // atom.m) ** 2

    NAN = np.float32(np.nan)  # anything the emitter never writes must stay NaN
    tb = np.full((C, C + pad_cb), NAN, np.float32)
    zs = np.full((C, C + pad_cb), NAN, np.float32)
    m_mat = np.full((C, BS), NAN, np.float32)
    a_mat = np.full((BAND, C), NAN, np.float32)
    qk_band_rows = min(C, atom.m)
    qk = np.full((qk_band_rows, C), NAN, np.float32)
    aqk_out = np.full((C, C), NAN, np.float32)
    a_out = np.full((C, C), NAN, np.float32)

    # --- phase 5: zero zs over [0, C) x [0, C) -----------------------------
    n_vec_zs = (C * C) // 8
    for i in range((n_vec_zs + BLOCK - 1) // BLOCK):
        for tid in range(BLOCK):
            vidx = tid + i * BLOCK
            if vidx >= n_vec_zs:
                continue
            zoff = vidx * 8
            zs[zoff // C, (zoff % C) : (zoff % C) + 8] = 0.0

    # --- phase 5: writer, tb (full) + m_mat (block diagonal) ---------------
    def panel_of(tid):
        if not panelized:
            return 0, 0
        panel = (tid // WAVE) % npanel
        return panel // (C // atom.n), panel % (C // atom.n)

    for tid in range(BLOCK):
        if not panelized and tid >= WAVE:
            continue
        pm, pn = panel_of(tid)
        lane = tid % WAVE
        for i in range(atom.c_per_lane):
            ro, co = atom.lane_to_output(lane, i)
            row, col = pm * atom.m + ro, pn * atom.n + co
            tp = beta[row] * akk[row, col] if row > col else np.float32(0.0)
            tb[row, col] = bf16(tp)
            if row // BS == col // BS:
                m_mat[row, col % BS] = tp

    # --- phase 5: banded Aqk drain ----------------------------------------
    NQB = C // qk_band_rows
    n_vec_qb = (qk_band_rows * C) // 8
    for bd in range(NQB):
        qk[:] = NAN
        for tid in range(BLOCK):
            pm, pn = panel_of(tid)
            if NQB > 1 and pm != bd:
                continue
            lane = tid % WAVE
            for i in range(atom.c_per_lane):
                lrow, lcol = atom.lane_to_output(lane, i)
                row, col = pm * atom.m + lrow, pn * atom.n + lcol
                qk[lrow, col] = aqk_full[row, col] if row >= col else np.float32(0.0)
        assert not np.isnan(qk).any(), f"Aqk band {bd} has holes"
        for i in range(max(1, n_vec_qb // BLOCK)):
            for tid in range(BLOCK):
                vidx = tid + i * BLOCK
                if vidx >= n_vec_qb:
                    continue
                off = vidx * 8
                lrow, col = off // C, off % C
                flat = bd * qk_band_rows * C + off
                r, c = flat // C, flat % C
                aqk_out[r, c : c + 8] = bf16(qk[lrow, col : col + 8])

    # --- phase 6: banded blocked forward substitution ----------------------
    NB = C // BS
    RP, CP = BS // solve.m, C // solve.n
    for bi in range(NB):
        r0 = bi * BS
        lr0 = r0 % BAND
        accs = None
        if bi > 0:
            ks_n = (r0 + solve.k - 1) // solve.k
            accs = []
            for rp in range(RP):
                for cp in range(CP):
                    acc = np.zeros((solve.m, solve.n), np.float32)
                    for ks in range(ks_n):
                        # every lane supplies one 8-wide k fragment of A and B
                        afrag = np.zeros((solve.m, solve.k), np.float32)
                        bfrag = np.zeros((solve.n, solve.k), np.float32)
                        for lane in range(WAVE):
                            slm = lane % solve.m
                            koff = (lane // solve.m) * solve.a_per_lane
                            kb = ks * solve.k + koff
                            arow = r0 + rp * solve.m + slm
                            brow = cp * solve.n + slm
                            afrag[slm, koff : koff + 8] = tb[arow, kb : kb + 8]
                            bfrag[slm, koff : koff + 8] = zs[brow, kb : kb + 8]
                        assert not np.isnan(afrag).any()
                        assert not np.isnan(bfrag).any()
                        acc += afrag @ bfrag.T
                    accs.append(acc)
        # RHS - U straight into the band
        touched = np.zeros((BAND, C), np.int32)
        for p in range(RP * CP):
            rp, cp = divmod(p, CP)
            for lane in range(WAVE):
                for i in range(solve.c_per_lane):
                    ro, co = solve.lane_to_output(lane, i)
                    row = r0 + rp * solve.m + ro
                    col = cp * solve.n + co
                    val = beta[row] if row == col else np.float32(0.0)
                    if accs is not None:
                        val = val - accs[p][ro, co]
                    a_mat[lr0 + rp * solve.m + ro, col] = val
                    touched[lr0 + rp * solve.m + ro, col] += 1
        assert (touched[lr0 : lr0 + BS] == 1).all(), "band coverage is not exact"
        # substitution: one chunk column per lane
        for lane in range(C):
            zblk = []
            for r in range(r0, r0 + BS):
                val = a_mat[lr0 + r - r0, lane]
                assert not np.isnan(val)
                for j in range(r0, r):
                    val = val - m_mat[r, j - r0] * zblk[j - r0]
                zblk.append(val)
            for h in range(BS // 8):
                zs[lane, r0 + h * 8 : r0 + h * 8 + 8] = bf16(
                    np.array(zblk[h * 8 : h * 8 + 8], np.float32)
                )

    # --- phase 7: A out, read back transposed out of zs --------------------
    n_vec_cc = (C * C) // 8
    for i in range(max(1, n_vec_cc // BLOCK)):
        for tid in range(BLOCK):
            vidx = tid + i * BLOCK
            if vidx >= n_vec_cc:
                continue
            off = vidx * 8
            row, col = off // C, off % C
            a_out[row, col : col + 8] = bf16(zs[col : col + 8, row])
    return a_out, aqk_out


def reference(akk, aqk_full, beta, C):
    """Dense fp64 oracle for the two tiles the solve produces."""
    tp = np.tril(np.diag(beta.astype(np.float64)) @ akk.astype(np.float64), -1)
    a = np.linalg.solve(np.eye(C) + tp, np.diag(beta.astype(np.float64)))
    return a, np.tril(aqk_full.astype(np.float64))


def run_case(C, BLOCK, BS, BAND, tile_atom, lds, seed=0):
    rng = np.random.default_rng(seed)
    DK = 128
    akk = rng.standard_normal((C, C)).astype(np.float32) * 0.15
    aqk_full = rng.standard_normal((C, C)).astype(np.float32) * 0.5
    beta = (rng.random(C).astype(np.float32) * 0.8 + 0.1).astype(np.float32)

    a_out, aqk_out = emulate(C, DK, BLOCK, BS, BAND, tile_atom, akk, aqk_full, beta)
    assert not np.isnan(a_out).any(), "A has unwritten entries"
    assert not np.isnan(aqk_out).any(), "Aqk has unwritten entries"

    a_ref, aqk_ref = reference(akk, aqk_full, beta, C)
    a_err = np.abs(a_out - a_ref).max()
    qk_err = np.abs(aqk_out - aqk_ref).max()
    # bf16 has ~3 decimal digits; the solve accumulates C/BS bf16 rank updates.
    a_tol = 2e-2 * max(1.0, np.abs(a_ref).max())
    ok = a_err <= a_tol and qk_err <= 8e-3 * max(1.0, np.abs(aqk_ref).max())
    print(
        f"C={C:<3} block={BLOCK:<4} solve_block={BS:<3} band={BAND:<3} "
        f"atom={tile_atom.m}x{tile_atom.n} lds={lds:<7} "
        f"max|A-ref|={a_err:.3e}  max|Aqk-ref|={qk_err:.3e}  "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok


def legal_banded_specs():
    """Every banded prep spec ``is_valid_spec`` accepts, in the knob ranges the
    C=64 race cares about.

    Enumerated from the validator rather than listed by hand, so a case cannot
    drift into testing a shape the kernel refuses to build -- or, worse, silently
    stop covering one it accepts.
    """
    import itertools
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "../.."))
    sys.path[:0] = [root + "/library", root + "/platform/python"]
    from kernels.gfx950.kda_chunkwise import (  # noqa: PLC0415
        KdaChunkPrepSpec,
        KdaTileSpec,
        is_valid_spec,
    )

    out = []
    grid = itertools.product(
        (32, 64), (256, 512, 1024), (16, 32), (16, 32, 64), (16, 32, 64)
    )
    for chunk, block, ta, sb, sbd in grid:
        tile = KdaTileSpec(
            chunk=chunk,
            block_size=block,
            tile_atom_m=ta,
            solve_block=sb,
            solve_band=sbd,
        )
        spec = KdaChunkPrepSpec(tile=tile)
        ok, _ = is_valid_spec(spec, arch="gfx950")
        if ok:
            out.append((chunk, block, sb, sbd, ATOM_16 if ta == 16 else ATOM_32,
                        spec.lds_bytes()))
    return out


def main() -> int:
    cases = legal_banded_specs()
    assert cases, "no banded spec passed is_valid_spec -- validator regression?"
    ok = True
    for C, BLOCK, BS, BAND, atom, lds in cases:
        for seed in (0, 1, 2):
            ok &= run_case(C, BLOCK, BS, BAND, atom, lds, seed=seed)
    print(f"{len(cases)} legal banded specs x 3 seeds: "
          + ("ALL PASS" if ok else "FAILURES"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
