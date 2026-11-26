#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""cmodel.py: Python replica of Origami's counted model (shared/origami gemm.cpp compute_counted_latency, costs of
heuristics.hpp counted_costs) that also returns the ledger terms. Kept equal to the C++ (checked by oeval.py --replica).

terms(M, N, K, kernel, occ, stride_a, stride_b) -> dict of microseconds whose sum is the modeled time:
  wmma      WMMAs of the problem at the WMMA time on all SIMDs (the ceiling of the device)
  edge      WMMAs of the tiles beyond the problem (M and N rounded up to tiles, K to DepthU)
  rounds    idle WGP time of partial rounds and of a fuller WGP in a later partial round
  memory    K loop beyond its WMMAs: LDS loads and stores or row segments longer than the WMMAs
  alone     K loop beyond that with too few waves on a SIMD (load groups, or WMMAs and memory in turn)
  dram      time the DRAM read of the operands adds over the loop
  epilogue  vector ALU of the store path
  store     output at the DRAM store rate, a whole block per store segment
  floor     launch floor
kernel = (mt_m, mt_n, du, a, b) with a, b the 16x16 blocks of a wave (4 waves per workgroup)."""
import math

COST = dict(clock=2.1, wmma=16.1, valu=1.3, mem_group=11.6, lds_load=7.6, lds_store=4.75, seg64=6.04, seg128=7.04, alias=1.88,
            overlap=3.0, dram_rd=238.0, dram_st=218.0, dram_pow2=60.0, floor=11100.0, simds=4.0, epi_valu=9.1, store_block=128.0)
WGPS, WAVES, BYTES = 20.0, 4.0, 2.0


def pow2_stride(s):
    return s >= 2048 and math.log2(s) == int(math.log2(s))


def terms(M, N, K, kernel, occ, stride_a=None, stride_b=None, c=COST):
    m, n, du, a, b = (int(x) for x in kernel[:5])
    sa = stride_a or K * BYTES
    sb = stride_b or K * BYTES
    simds, waves = c["simds"], WAVES
    tiles = math.ceil(M / m) * math.ceil(N / n)
    k16 = math.ceil(K / du) * du / 16.0
    seg = lambda nbytes: c["seg64"] + (c["seg128"] - c["seg64"]) * (nbytes - 64.0) / 64.0
    alias = lambda s: c["alias"] if (s == 2048 or (s >= 4096 and s % 4096 == 0)) else 1.0
    loads = 2.0 * (a + b)
    stores = (m + n) * BYTES * 16.0 / (512.0 * waves)
    s_wmma = a * b * c["wmma"]
    s_lds = loads * c["lds_load"] + stores * c["lds_store"]
    s_seg = (m * seg(du * BYTES) * alias(sa) + n * seg(du * BYTES) * alias(sb)) / waves * 16.0 / du
    s_mem = max(s_lds, s_seg)
    shared, few, alone = max(s_wmma, s_mem), max(s_wmma + (a + b) * c["mem_group"], s_mem), s_wmma + s_mem
    simd_waves = math.ceil(waves / simds)

    def step(on_wgp):
        on = on_wgp * waves / simds
        return shared if on >= c["overlap"] else few if on > 1.0 else alone

    slots = WGPS * occ
    full = math.floor(tiles / slots)
    rem = tiles - full * slots
    on_rem = (math.ceil(rem / WGPS) if full == 0 else occ) if rem > 0 else 0
    # loop time and its split: time = sum over rounds of (workgroups on a WGP) x k16 x step
    loop = full * occ * k16 * step(occ) * simd_waves + on_rem * k16 * step(on_rem) * simd_waves
    wmma_tiles = tiles * k16 * s_wmma * simd_waves / WGPS          # all tiles at the WMMA rate, WGPs evenly loaded
    shared_tiles = tiles * k16 * shared * simd_waves / WGPS
    loop_shared = (full * occ + on_rem) * k16 * shared * simd_waves  # the rounds as they are, every step shared
    dram = M * K * BYTES / (c["dram_pow2"] if pow2_stride(sa) else c["dram_rd"]) + N * K * BYTES / (c["dram_pow2"] if pow2_stride(sb) else c["dram_rd"])
    body = max(loop, dram)
    vw = 4 if a % 4 == 0 else 2 if a % 2 == 0 else 1
    regs = tiles * m * n / 32.0
    epi = regs * c["epi_valu"] * c["valu"] / (WGPS * simds)
    store = M * N * BYTES * max(1.0, c["store_block"] / (16.0 * vw * BYTES)) / c["dram_st"]
    wmma_ideal = 2.0 * M * N * K / 8192.0 * c["wmma"] / (WGPS * simds)
    t = dict(wmma=wmma_ideal, edge=wmma_tiles - wmma_ideal, memory=shared_tiles - wmma_tiles, rounds=loop_shared - shared_tiles,
             alone=loop - loop_shared, dram=body - loop, epilogue=epi, store=store, floor=c["floor"])
    return {k: v / 1000.0 for k, v in t.items()}


def time_us(*args, **kw):
    return sum(terms(*args, **kw).values())


def roofline_us(M, N, K, peak_tflops=43.0, bw_gb=238.0):
    return max(2.0 * M * N * K / (peak_tflops * 1e6), (2.0 * K * (M + N) + 2.0 * M * N) / (bw_gb * 1e3))
