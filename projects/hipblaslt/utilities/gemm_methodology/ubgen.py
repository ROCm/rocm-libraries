#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ubgen.py: hardware characterization micro-benchmarks for gfx115x as assembly kernels.

Each benchmark is a one-wave (32-lane) workgroup running a loop; the launcher (ubrun.py) starts
G such workgroups and times the kernel.  Kernel arguments (by value): buf (u64), iters (u32),
stride (u32): each workgroup uses the region buf + workgroup_id * stride.

Registers: s[0:1] kernarg, s2 workgroup id, s[4:5] buf, s6 iters, s7 stride, s[8:11] buffer
resource of the workgroup's region, s20 running byte offset; v0 lane id, v1 lane id * 16.
Output: a JSON list of {name, kernel, co (base64), body counts...} for ubrun.py."""
import base64, json, os, subprocess, sys, tempfile

ARCH = sys.argv[1] if len(sys.argv) > 1 else "gfx1151"
OUT = sys.argv[2] if len(sys.argv) > 2 else "ubench.json"
CLANG = os.environ.get("UB_CLANG", "amdclang++")

HEAD = """.amdgcn_target "amdgcn-amd-amdhsa--{arch}"
.text
.protected {name}
.globl {name}
.p2align 8
.type {name},@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel {name}
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_next_free_vgpr {vgpr}
  .amdhsa_next_free_sgpr 32
  .amdhsa_group_segment_fixed_size {lds}
  .amdhsa_wavefront_size32 1
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
.text
.amdgpu_metadata
---
amdhsa.version:
  - 1
  - 1
amdhsa.kernels:
  - .name: {name}
    .symbol: '{name}.kd'
    .language:                   OpenCL C
    .language_version:
      - 2
      - 0
    .args:
      - .name:            buf
        .size:            8
        .offset:          0
        .value_kind:      by_value
        .value_type:      u64
      - .name:            iters
        .size:            4
        .offset:          8
        .value_kind:      by_value
        .value_type:      u32
      - .name:            stride
        .size:            4
        .offset:          12
        .value_kind:      by_value
        .value_type:      u32
    .group_segment_fixed_size:   {lds}
    .kernarg_segment_align:      8
    .kernarg_segment_size:       16
    .max_flat_workgroup_size:    {flat}
    .private_segment_fixed_size: 0
    .sgpr_count:                 32
    .sgpr_spill_count:           0
    .vgpr_count:                 {vgpr}
    .vgpr_spill_count:           0
    .wavefront_size:             32
amdhsa.target: amdgcn-amd-amdhsa--{arch}
...
.end_amdgpu_metadata
{name}:
s_load_b64 s[4:5], s[0:1], 0
s_load_b32 s6, s[0:1], 8
s_load_b32 s7, s[0:1], 12
s_waitcnt lgkmcnt(0)
s_mul_i32 s12, s2, s7
s_mul_hi_u32 s13, s2, s7
s_add_u32 s8, s4, s12
s_addc_u32 s9, s5, s13
s_mov_b32 s10, 0xffffffff
s_mov_b32 s11, 0x31004000
s_mov_b32 s20, 0
s_mov_b32 m0, {lds}
v_and_b32 v1, 31, v0
{laneoff}
{init}
label_loop:
{body}
s_sub_u32 s6, s6, 1
s_cmp_lg_u32 s6, 0
s_cbranch_scc1 label_loop
{tail}
s_endpgm
"""

NV = 128  # VGPRs declared: 1536 / 128 = 12 waves fit a SIMD's file
INIT = "\n".join(f"v_mov_b32 v{i}, 0" for i in range(2, NV)) + "\nv_and_b32 v4, 31, v0\nv_lshlrev_b32 v4, 1, v4" + "\nv_and_b32 v5, 15, v0\nv_lshlrev_b32 v5, 3, v5\nv_and_b32 v6, 31, v0\nv_lshrrev_b32 v6, 4, v6\nv_lshlrev_b32 v6, 12, v6\nv_add_nc_u32 v5, v5, v6" + "\nv_and_b32 v7, 31, v0\nv_lshlrev_b32 v7, 3, v7\nv_and_b32 v8, 15, v0\nv_lshlrev_b32 v8, 3, v8\nv_and_b32 v6, 31, v0\nv_lshrrev_b32 v6, 4, v6\nv_mul_lo_u32 v9, v6, 2560\nv_add_nc_u32 v9, v8, v9\nv_lshlrev_b32 v6, 10, v6\nv_add_nc_u32 v6, v8, v6\nv_mov_b32 v8, v9\nv_mov_b32 v9, v6" + "\nv_and_b32 v10, 15, v0\nv_lshlrev_b32 v10, 3, v10\nv_and_b32 v11, 31, v0\nv_lshrrev_b32 v11, 4, v11\nv_lshlrev_b32 v11, 11, v11\nv_add_nc_u32 v10, v10, v11"


def wmma(i, acc=None):
    a = 16 + 8 * (i if acc is None else acc)
    return f"v_wmma_f32_16x16x16_bf16 v[{a}:{a + 7}], v[96:103], v[104:111], v[{a}:{a + 7}]"


FILL = {
    "valu": "v_xor_b32 v112, v112, v113",
    "salu": "s_add_u32 s21, s21, 1",
    "dsload": "ds_load_b128 v[116:119], v1 offset:0",
    "dsstore": "ds_store_b128 v1, v[116:119] offset:0",
    "bufload": "buffer_load_b128 v[116:119], v1, s[8:11], 0 offen offset:0",
    "waitcnt": "s_waitcnt lgkmcnt(15)",
    "nop": "s_nop 0",
}
WAIT = {"dsload": "s_waitcnt lgkmcnt(0)", "dsstore": "s_waitcnt lgkmcnt(0)", "bufload": "s_waitcnt vmcnt(0)"}


def mix(nw, kind=None, k=0, chain=False):
    """nw WMMAs per iteration, k fillers of `kind` after each (wait for memory ops at the end)."""
    lines = []
    for i in range(nw):
        lines.append(wmma(i, 0 if chain else None))
        lines += [FILL[kind]] * k if kind else []
    if kind in WAIT and k:
        lines.append(WAIT[kind])
    return "\n".join(lines)


def stream(nload, depth, op="load"):
    """Each iteration touches nload * 512 B of the region (32 lanes x 16 B per instruction)."""
    ins = "buffer_load_b128 v[{r}:{r3}], v1, s[8:11], s20 offen offset:{o}" if op == "load" else \
          "buffer_store_b128 v[{r}:{r3}], v1, s[8:11], s20 offen offset:{o}"
    lines = [ins.format(r=16 + 4 * i, r3=19 + 4 * i, o=512 * i) for i in range(nload)]
    lines.append(f"s_add_u32 s20, s20, {512 * nload}")
    lines.append(f"s_waitcnt vmcnt({depth})")
    return "\n".join(lines)


def chase(step):
    """One load at a time: load, wait for it, next address `step` bytes on."""
    return "\n".join(["buffer_load_b128 v[16:19], v1, s[8:11], s20 offen offset:0", "s_waitcnt vmcnt(0)",
                      f"s_add_u32 s20, s20, {step}"])


BENCH = []
def add(name, body, **meta):
    BENCH.append(dict(name=name, body=body, **meta))

for nw in (1, 2, 4, 8):
    add(f"wmma{nw}", mix(nw), wmma=nw)
add("wmma1chain4", "\n".join([wmma(0, 0)] * 4), wmma=4)            # 4 WMMAs on one accumulator: latency chain
add("empty", "", wmma=0)                                            # loop skeleton only
for kind in FILL:
    for k in (1, 2, 4, 8):
        add(f"wmma8_{kind}{k}", mix(8, kind, k), wmma=8, fill=kind, nfill=8 * k)
    add(f"only_{kind}64", "\n".join([FILL[kind]] * 64 + ([WAIT[kind]] if kind in WAIT else [])), wmma=0, fill=kind, nfill=64)
FILL["valumov"] = "v_mov_b32 v112, v113"
FILL["valuadd"] = "v_add_nc_u32 v112, v112, v113"
FILL["barrier"] = "s_barrier"


def tail16(kind, k, pre=8, post=16):
    """Wait (for the previous iteration's memory ops) at the start, `pre` WMMAs each followed by k fillers, then `post`
    plain WMMAs, so that a memory op has at least `post` WMMAs of time to return before it is waited for."""
    lines = [WAIT[kind]] if kind in WAIT else []
    for i in range(pre):
        lines.append(wmma(i % 8))
        lines += [FILL[kind]] * k
    lines += [wmma(i % 8) for i in range(post)]
    return "\n".join(lines)


for kind in FILL:
    for k in (1, 2, 4):
        add(f"w24_{kind}{k}", tail16(kind, k), wmma=24, fill=kind, nfill=8 * k)
add("wmma24", "\n".join(wmma(i % 8) for i in range(24)), wmma=24)
for kind in WAIT:  # one memory op, then wait for it: the round trip
    add(f"lat_{kind}", FILL[kind] + "\n" + WAIT[kind], fill=kind, nfill=1, wmma=0)
for depth in (0, 8, 24, 56):
    add(f"stream_load8_d{depth}", stream(8, depth), bytes_per_iter=4096, mem="stream")
add("stream_store8_d24", stream(8, 24, "store"), bytes_per_iter=4096, mem="stream")
for step in (0, 64, 4096, 65536):
    add(f"chase_{step}", chase(step), bytes_per_iter=step, mem="chase")

# Multi-wave workgroups (the real kernels' case): w waves per workgroup, LDS small (many workgroups fit a WGP) or
# 60000 B (2 workgroups fit a WGP's 128 KB), at 20 to 320 waves in total.
for w in (1, 2, 4, 8, 16):
    for lds in (1024, 60000):
        grids = [t // w for t in (20, 40, 80, 160, 320) if t % w == 0 and t // w >= 1]
        add(f"mw{w}_l{lds}_wmma24", "\n".join(wmma(i % 8) for i in range(24)), wmma=24, waves=w, lds=lds, grids=grids)
        add(f"mw{w}_l{lds}_dsload2", tail16("dsload", 2), wmma=24, fill="dsload", nfill=16, waves=w, lds=lds, grids=grids)
        add(f"mw{w}_l{lds}_valu2", tail16("valu", 2), wmma=24, fill="valu", nfill=16, waves=w, lds=lds, grids=grids)

# Dispatch: an empty loop of one iteration; the kernel time against the number of workgroups is the cost of
# starting and ending a workgroup (absolute host time at each grid; the slope over the grid is the result).
for w in (1, 4, 8, 16):
    for lds in (1024, 60000):
        add(f"disp_w{w}_l{lds}", "", wmma=0, waves=w, lds=lds, fixed_iters=1, grids=[1, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240])

# Row gather: every lane of a load reads a different row, the rows `lane_stride` bytes apart (how T/N kernels read the
# weights). Each wave reads its own 32 rows once, 128 B of every row per iteration. Absolute time per launch.
def gather(depth=24):
    lines = ["buffer_load_b128 v[{r}:{r3}], v1, s[8:11], s20 offen offset:{o}".format(r=16 + 4 * i, r3=19 + 4 * i, o=16 * i) for i in range(8)]
    return "\n".join(lines + ["s_add_u32 s20, s20, 128", f"s_waitcnt vmcnt({depth})"])

for S in (2048, 2176, 4096, 4224, 8192, 8320, 16384, 16512, 16640, 32768, 32896):
    add(f"gather_{S}", gather(), lane_stride=S, fixed_iters=S // 128, grids=[20, 80, 160, 320, 640, 1280])

# LDS layout: every lane of a load reads row (lane & 15) of a TensileLite unroll-major LDS buffer: rows of D bytes with
# P bytes of padding after every BS bytes: address = r * D + floor(r * D / BS) * P.  16 loads of 16 B per lane and a wait
# per iteration (the two halves of 8 operand blocks), alone and under WMMAs (8 WMMAs, then the loads).
def lds_layout(D, BS, P, with_wmma):
    lines = []
    if with_wmma:
        lines += [wmma(i % 8) for i in range(16)]
    lines += [f"ds_load_b128 v[{116 + 4 * (i % 2)}:{119 + 4 * (i % 2)}], v1 offset:{16 * (i % 2)}" for i in range(16)]
    lines.append("s_waitcnt lgkmcnt(0)")
    return "\n".join(lines)

for D in (64, 128):
    for BS in (128, 256, 512, 0):
        for P in (16, 32):
            if BS == 0 and P == 32: continue
            for ww in (0, 1):
                add(f"ldsl_D{D}_BS{BS}_P{P}_{'w' if ww else 'n'}", lds_layout(D, BS, P, ww), wmma=16 * ww, lds=8192,
                    lds_layout=[D, BS, P], grids=[80, 160, 320, 480])

# Row segments: how a TensileLite kernel reads an operand. A load's 32 lanes read R rows, 32/R contiguous 16 B chunks of
# each (a row segment of 512/R B); 32/R loads per iteration cover the wave's 32 rows once, then every row advances by its
# segment. Rows are region/32 bytes apart. A: byte offset of the segment start (the kernels' pointer pre-pad is 16 B).
# The time per iteration against R says whether a load costs per byte or per row segment.
def rowseg(R):
    n = 32 // R
    lines = ["buffer_load_b128 v[{r}:{r3}], v1, s[8:11], s{sr} offen offset:0".format(r=16 + 4 * i, r3=19 + 4 * i, sr=20 + i) for i in range(n)]
    # advance along the rows and wrap at 4096 B (rows are longer than that and not a power of two apart)
    lines += [f"s_add_u32 s20, s20, {512 // R}", "s_and_b32 s20, s20, 4095"] + [f"s_add_u32 s{20 + i}, s20, s{12 + i}" for i in range(1, n)]
    return "\n".join(lines + [f"s_waitcnt vmcnt({n})"])   # the previous iteration's loads have returned

for R in (4, 8, 16, 32):   # 32/R loads: running offsets s20..s27, row group bases s13..s19
    for A in (0, 16):
        for S in (4224, 8192):
            add(f"rowseg_R{R}_A{A}_S{S}", rowseg(R), rowseg=[R, A], region=32 * S, grids=[80, 160, 320])

# LDS stores as the kernels issue them: the 32 lanes write contiguous 16 B chunks (R rows of 512/R B, the rows D bytes
# apart with P bytes of padding after every BS bytes); 8 stores at 544 B steps and a wait per iteration.
def lds_store(n=8):
    return "\n".join([f"ds_store_b128 v1, v[{16 + 4 * i}:{19 + 4 * i}] offset:{544 * i}" for i in range(n)] + ["s_waitcnt lgkmcnt(0)"])

for BS, P in ((0, 0), (128, 16), (256, 16)):
    add(f"ldsst_BS{BS}_P{P}", lds_store(), lds=8192, lds_store=[BS, P], grids=[80, 160, 320, 480])

# Epilogue store groups as the kernels issue them (bias and scaleAlpha loaded from LDS, scale and bias, the activation
# call, conversion to bf16, the store): G = 24 groups per iteration (a batch of the kernels), each storing VW elements per lane (2 * VW bytes) to a new
# column 7680 B on. Variants drop the call, the store or the LDS loads. The time per group is the epilogue constant.
def epi(VW, what, G=24):
    lines = []
    if "lds" in what:
        lines += [f"ds_load_b32 v{32 + i}, v3 offset:{8 * (i % 64)}" for i in range(2 * G)]
    for g in range(G):
        if "lds" in what:
            lines.append(f"s_waitcnt lgkmcnt({2 * (G - g - 1)})")
        for e in range(VW):
            lines += [f"v_mul_f32 v{16 + e}, v{32 + 2 * g + 1}, v{16 + e}", f"v_add_f32 v{20 + e}, v{32 + 2 * g}, v{16 + e}"]
        if "call" in what:
            lines.append("s_swappc_b64 s[28:29], s[12:13]")
        for e in range(VW):
            lines += [f"v_mov_b32 v{24 + e}, v{20 + e}", f"v_cmp_u_f32 s14, v{24 + e}, v{24 + e}", f"v_bfe_u32 v28, v{24 + e}, 16, 1",
                      f"v_add3_u32 v28, v{24 + e}, v28, v29", f"v_cndmask_b32 v{24 + e}, v28, v30, s14", f"v_lshrrev_b32 v{24 + e}, 16, v{24 + e}"]
        if VW == 4:
            lines += ["v_pack_b32_f16 v24, v24, v25", "v_pack_b32_f16 v25, v26, v27"]
        if "store" in what:
            lines.append("buffer_store_b16 v24, v1, s[8:11], s20 offen offset:0" if VW == 1 else "buffer_store_b64 v[24:25], v1, s[8:11], s20 offen offset:0")
        lines.append("s_add_u32 s20, s20, 7680")
    return "\n".join(lines)

EPI_INIT = "\n".join(["v_lshlrev_b32 v3, 2, v1", "s_getpc_b64 s[12:13]", "s_add_i32 s15, label_epi_stub, 4", "s_add_u32 s12, s12, s15", "s_addc_u32 s13, s13, 0"])
EPI_TAIL = "\n".join(["s_waitcnt vmcnt(0) lgkmcnt(0)", "s_endpgm", "label_epi_stub:", "s_setpc_b64 s[28:29]"])
for VW in (1, 4):
    for nm, what in (("full", ("lds", "call", "store")), ("nocall", ("lds", "store")), ("nostore", ("lds", "call")), ("nolds", ("call", "store")), ("valu", ())):
        add(f"epi_VW{VW}_{nm}", epi(VW, what), epi=VW, lds=1024, bytes_per_iter=24 * 7680, init=EPI_INIT, tail=EPI_TAIL, grids=[80, 160, 320])

# VGPR banks (bank = first VGPR % 4): a WMMA whose A, B and C are on distinct banks against the layout above, where all
# three are on bank 0. A at v97 (bank 1), B at v106 (bank 2), C/D at v16 + 8 i (bank 0); and each pair on one bank.
def wmma_bank(i, a0, b0):
    c = 16 + 8 * i
    return f"v_wmma_f32_16x16x16_bf16 v[{c}:{c + 7}], v[{a0}:{a0 + 7}], v[{b0}:{b0 + 7}], v[{c}:{c + 7}]"

for nm, a0, b0 in (("abc", 97, 106), ("ab_same", 97, 105), ("ac_same", 96, 106), ("bc_same", 97, 104), ("all_same", 96, 104)):
    add(f"wbank_{nm}", "\n".join(wmma_bank(i, a0, b0) for i in range(8)), wmma=8, grids=[20, 80, 160, 320])

# Vector ALU latency against throughput: 64 v_add_f32 per iteration as D independent chains interleaved (D = 1: one
# dependent chain). And the epilogue's per-register chain (scale, bias, move, NaN test, rounding bit, add, select, shift)
# for I registers, either one register after the other ("seq", as the kernels emit it) or interleaved op by op ("ilv").
def vchain(D):
    return "\n".join(f"v_add_f32 v{16 + (i % D)}, v{16 + (i % D)}, v{40 + (i % D)}" for i in range(64))

def epi_chain(r):
    x, t = 16 + r, 48 + r
    return [f"v_mul_f32 v{x}, v100, v{x}", f"v_add_f32 v{x}, v101, v{x}", f"v_mov_b32 v{t}, v{x}", f"v_cmp_u_f32 s{14 + (r % 2)}, v{t}, v{t}",
            f"v_bfe_u32 v{80 + r}, v{t}, 16, 1", f"v_add3_u32 v{80 + r}, v{t}, v{80 + r}, v102", f"v_cndmask_b32 v{t}, v{80 + r}, v103, s{14 + (r % 2)}",
            f"v_lshrrev_b32 v{t}, 16, v{t}"]

def epiv(I, ilv, R=16):
    chains = [epi_chain(r) for r in range(R)]
    out = []
    for g in range(0, R, I):
        grp = chains[g:g + I]
        out += [op for step in zip(*grp) for op in step] if ilv else [op for ch in grp for op in ch]
    return "\n".join(out)

for D in (1, 2, 3, 4, 6, 8, 16):
    add(f"vchain_D{D}", vchain(D), nvalu=64, grids=[20, 80, 160])
add("epiv_seq", epiv(1, False), nvalu=128, grids=[20, 80, 160])
for I in (2, 4, 8, 16):
    add(f"epiv_ilv{I}", epiv(I, True), nvalu=128, grids=[20, 80, 160])

# Does the output store of one round hold back the next round?  One-wave workgroups with a 60000 B LDS (2 per WGP):
# 24 iterations of 24 WMMAs (the compute of a tile), then at the end 24 stores of 256 B to the workgroup's own 16 KB.
# Variants: no stores; stores and end; stores, release the VGPRs (S_SENDMSG dealloc), end.  The time per round is
# (T(4000 workgroups) - T(400)) / 90 rounds of 40.
ST = "\n".join(f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v1, s[8:11], 0 offen offset:{512 * i}" for i in range(24))
W24 = "\n".join(wmma_bank(i % 8, 97, 106) for i in range(24))
for nm, tail in (("none", "s_endpgm"), ("stores", ST + "\ns_endpgm"), ("dealloc", ST + "\ns_sendmsg sendmsg(MSG_DEALLOC_VGPRS)\ns_endpgm"),
                 ("wait", ST + "\ns_waitcnt_vscnt null, 0x0\ns_endpgm")):
    add(f"stend_{nm}", W24, wmma=24, lds=60000, region=16384, fixed_iters=24, tail=tail, grids=[40, 400, 4000])

# The same at the kernel's load: 16 one-wave workgroups per WGP (4 waves per SIMD, 320 per round), 6 iterations of 24
# WMMAs each (a round of 9 us, as MT128x96x64 at K = 576) and 24 stores of 256 B per wave (1.97 MB per round).
for nm, tail in (("none", "s_endpgm"), ("stores", ST + "\ns_endpgm"), ("dealloc", ST + "\ns_sendmsg sendmsg(MSG_DEALLOC_VGPRS)\ns_endpgm")):
    add(f"stend4_{nm}", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=tail, grids=[320, 3200, 12800])
ST64 = "\n".join(f"buffer_store_b16 v{16 + i}, v4, s[8:11], 0 offen offset:{128 * i}" for i in range(96))
add("stend4_stores64", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=ST64 + "\ns_endpgm", grids=[320, 3200, 12800])

# Stores shaped as the kernels' (VW 4): each lane writes 8 B; lanes 0..15 one 128 B segment of an output column, lanes
# 16..31 the same rows of the next column (4096 B on); 24 stores per wave, 128 B further each.  And full lines: 96
# stores of 64 B contiguous, one line each, every line of 6 KB.  v5 = (lane % 16) * 8 + (lane / 16) * 4096.
STK = "\n".join(f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v5, s[8:11], 0 offen offset:{128 * i}" for i in range(24))
STL = "\n".join(f"buffer_store_b16 v{16 + i}, v4, s[8:11], 0 offen offset:{64 * i}" for i in range(96))
for nm, tail in (("kern128", STK), ("line64", STL)):
    add(f"stend4_{nm}", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=tail + "\ns_endpgm", grids=[320, 3200, 12800])

# Scalar loads as the prologue issues them: 6 loads of the kernel arguments each waited for (dependent groups), against
# the same 6 loads with one wait.
SL = [f"s_load_b32 s{22 + i}, s[0:1], {4 * (i % 4)}" for i in range(6)]
add("sload_wait6", "\n".join(x + "\ns_waitcnt lgkmcnt(0)" for x in SL), nsload=6, grids=[20, 80, 320])
add("sload_batch6", "\n".join(SL) + "\ns_waitcnt lgkmcnt(0)", nsload=6, grids=[20, 80, 320])

# The same once per launch (the prologue's case: the caches below the MALL are invalidated at every kernel launch):
# absolute launch time of 80 one-wave workgroups running one iteration.
add("sloadc_none", "s_nop 0", fixed_iters=1, grids=[80])
add("sloadc_wait6", "\n".join(x + "\ns_waitcnt lgkmcnt(0)" for x in SL), nsload=6, fixed_iters=1, grids=[80])
add("sloadc_batch6", "\n".join(SL) + "\ns_waitcnt lgkmcnt(0)", nsload=6, fixed_iters=1, grids=[80])
SL24 = [f"s_load_b32 s{22 + (i % 6)}, s[0:1], {4 * (i % 4)}" for i in range(24)]
add("sloadc_wait24", "\n".join(x + "\ns_waitcnt lgkmcnt(0)" for x in SL24), nsload=24, fixed_iters=1, grids=[80])

# Which property of the kernel-shaped store costs: one contiguous 256 B per instruction (v7 = lane * 8), against two
# 128 B segments in columns 4096 B apart (kern128), 2560 B apart (v8), or in the same column 128 B apart... (v9 = two
# segments 1024 B apart).
def stk(v, step): return "\n".join(f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v{v}, s[8:11], 0 offen offset:{step * i}" for i in range(24))
for nm, v, step in (("b64c", 7, 256), ("k2560", 8, 128), ("k1024", 9, 128)):
    add(f"stend4_{nm}", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=stk(v, step) + "\ns_endpgm", grids=[320, 3200, 12800])

# Remedy for the two-column store: the same bytes as two stores of 16 lanes each (EXEC mask), every store in one
# column; and columns 2048 B and 4096 B apart with one store (which distance costs).
def stsplit(v):
    out = []
    for i in range(24):
        out += ["s_mov_b32 exec_lo, 0xffff", f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v{v}, s[8:11], 0 offen offset:{128 * i}",
                "s_mov_b32 exec_lo, 0xffff0000", f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v{v}, s[8:11], 0 offen offset:{128 * i}"]
    return "\n".join(out + ["s_mov_b32 exec_lo, 0xffffffff"])
add("stend4_k2560split", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=stsplit(8) + "\ns_endpgm", grids=[320, 3200, 12800])
add("stend4_k2048", W24, wmma=24, lds=8000, region=16384, fixed_iters=6, tail=stk(10, 128) + "\ns_endpgm", grids=[320, 3200, 12800])

# The kernel's LDS read patterns: A lanes 528 B apart (512 + 16 per 512 B), B lanes 144 B apart (128 + 16 per 128 B).
for D, BS, P in ((512, 512, 16), (128, 128, 16), (64, 128, 16)):
    add(f"ldsk_D{D}_BS{BS}_P{P}", lds_layout(D, BS, P, 0), wmma=0, lds=12288, lds_layout=[D, BS, P], grids=[80, 160, 320, 480])

# The same in workgroups of 4 waves with the kernel's LDS size (4 workgroups per WGP): 20, 40, 60, 80 workgroups =
# 1, 2, 3, 4 waves per SIMD in one round.
for D, BS, P in ((512, 512, 16), (128, 128, 16)):
    add(f"ldsk4_D{D}_BS{BS}_P{P}", lds_layout(D, BS, P, 0), wmma=0, waves=4, lds=30720, lds_layout=[D, BS, P], grids=[20, 40, 60, 80])
add("ldsk4w_D512_BS512_P16", lds_layout(512, 512, 16, 1), wmma=16, waves=4, lds=30720, lds_layout=[512, 512, 16], grids=[20, 40, 60, 80])

# The SourceSwap kernel's real store order: every store writes two 128 B segments in two NEW output columns (2560 B
# apart), 48 columns per wave; against the same bytes as 24 segments of 256 B, one new column per store.
def scat(v, step): return "s_mov_b32 s20, 0\n" + "\n".join(f"buffer_store_b64 v[{16 + 2 * i}:{17 + 2 * i}], v{v}, s[8:11], s20 offen offset:0\ns_add_u32 s20, s20, {step}" for i in range(24))
add("stend4_scat128", W24, wmma=24, lds=8000, region=131072, fixed_iters=6, tail=scat(8, 5120) + "\ns_endpgm", grids=[320, 3200, 12800])
add("stend4_scat256", W24, wmma=24, lds=8000, region=131072, fixed_iters=6, tail=scat(7, 2560) + "\ns_endpgm", grids=[320, 3200, 12800])
add("stend4_none2", W24, wmma=24, lds=8000, region=131072, fixed_iters=6, tail="s_endpgm", grids=[320, 3200, 12800])

# First global loads of a round (the prologue's case): 80 workgroups of 4 waves with the kernel's LDS size (one round of
# MT128x96x64); every wave issues n loads of 512 B and waits for them, once per launch.  "dist": every wave its own bytes
# (80 * 4 * n * 512 B unique); "same": all the waves read the same n * 512 B (the wait without the bytes).  "c": the
# launcher moves the region at every launch (cold against the MALL, as the rotating buffers of the bench); "w": the same
# region every launch (resident in the MALL).  Absolute launch time against first_none.
def first(n):
    return "\n".join(f"s_mov_b32 s20, {512 * i}\nbuffer_load_b128 v[{16 + 4 * i}:{19 + 4 * i}], v1, s[8:11], s20 offen offset:0" for i in range(n))

add("first_none", "s_nop 0", waves=4, lds=30720, fixed_iters=1, region=64, grids=[80])
for n in (1, 4, 14, 28):
    for cw in ("c", "w"):
        rot = dict(rotate=1) if cw == "c" else {}
        add(f"first_dist{n}{cw}", first(n), waves=4, lds=30720, fixed_iters=1, region=4 * n * 512, first=n, grids=[80],
            _off=f"v_lshrrev_b32 v2, 5, v0\nv_mul_lo_u32 v2, v2, {n * 512}\nv_lshlrev_b32 v1, 4, v1\nv_add_nc_u32 v1, v1, v2", **rot)
        add(f"first_same{n}{cw}", first(n), waves=4, lds=30720, fixed_iters=1, region=64, first=n, grids=[80], **rot)

# The same shaped as the kernel's first DepthU slice on 1280x768 (stride S between rows): workgroup g is tile (g % 10,
# g / 10); its 4 waves read 128 B of each of the tile's 128 weight rows (8 loads per wave, 4 rows per load) and of its
# 96 activation columns (6 loads per wave).  A row is read by the 8 tiles that share it, a column by 10: 2048 unique
# row segments (262 KB) out of 2.3 MB issued.  PAD: byte offset of the segment in its row (0: whole cache lines).
def first_rows():
    a = "\n".join(f"buffer_load_b128 v[{16 + 4 * i}:{19 + 4 * i}], v12, s[8:11], s20 offen offset:0\ns_add_u32 s20, s20, s22" for i in range(8))
    b = "\n".join(f"buffer_load_b128 v[{48 + 4 * i}:{51 + 4 * i}], v13, s[8:11], s20 offen offset:0\ns_add_u32 s20, s20, s22" for i in range(6))
    return "s_mov_b32 s20, s21\n" + a + "\ns_mov_b32 s20, s23\n" + b

def first_rows_init(pad):
    return "\n".join(["s_mov_b32 s8, s4", "s_mov_b32 s9, s5", "s_mul_i32 s12, s2, 6554", "s_lshr_b32 s12, s12, 16", "s_mul_i32 s13, s12, 10",
        "s_sub_u32 s13, s2, s13", "v_and_b32 v2, 31, v0", "v_lshrrev_b32 v3, 3, v2", "v_mul_lo_u32 v3, v3, s7", "v_and_b32 v2, 7, v2",
        "v_lshlrev_b32 v2, 4, v2", "v_add_nc_u32 v12, v2, v3"] + ([f"v_add_nc_u32 v12, {pad}, v12"] if pad else []) +
        ["v_lshrrev_b32 v3, 5, v0", "v_mul_lo_u32 v2, v3, s7", "v_mul_lo_u32 v13, v2, 24", "v_add_nc_u32 v13, v13, v12", "v_lshlrev_b32 v2, 5, v2",
         "v_add_nc_u32 v12, v12, v2", "s_lshl_b32 s22, s7, 2", "s_mul_i32 s21, s13, 128", "s_mul_i32 s21, s21, s7", "s_mul_i32 s23, s12, 96",
         "s_mul_i32 s23, s23, s7", "s_add_u32 s23, s23, 0x800000"])

for S in (4224, 128, 4096):
    for pad in (0, 16):
        for cw in ("c", "w"):
            rot = dict(rotate=16 << 20) if cw == "c" else {}
            add(f"first_rows_S{S}_P{pad}{cw}", first_rows(), waves=4, lds=30720, fixed_iters=1, region=S, grids=[80], init=first_rows_init(pad), **rot)
add("first_none2", "s_nop 0", waves=4, lds=30720, fixed_iters=1, region=64, grids=[80])

# Variants: first slice of DepthU 32 (64 B per row, 8 rows per load) and of DepthU 128 (256 B per row, 2 rows per load)
# on the same tiles; and an empty launch that does not load its kernel arguments (the cost of the first scalar load).
def first_rows_g(seg):
    n = 512 // seg                     # rows per load
    na, nb = 32 // n, 24 // n          # loads per wave for the weights and for the activations
    a = "\n".join(f"buffer_load_b128 v[{16 + 4 * i}:{19 + 4 * i}], v12, s[8:11], s20 offen offset:0\ns_add_u32 s20, s20, s22" for i in range(na))
    b = "\n".join(f"buffer_load_b128 v[{16 + 4 * (na + i)}:{19 + 4 * (na + i)}], v13, s[8:11], s20 offen offset:0\ns_add_u32 s20, s20, s22" for i in range(nb))
    return "s_mov_b32 s20, s21\n" + a + "\ns_mov_b32 s20, s23\n" + b

def first_rows_init_g(seg):
    import math
    n = 512 // seg; ch = seg // 16
    return "\n".join(["s_mov_b32 s8, s4", "s_mov_b32 s9, s5", "s_mul_i32 s12, s2, 6554", "s_lshr_b32 s12, s12, 16", "s_mul_i32 s13, s12, 10",
        "s_sub_u32 s13, s2, s13", "v_and_b32 v2, 31, v0", f"v_lshrrev_b32 v3, {int(math.log2(ch))}, v2", "v_mul_lo_u32 v3, v3, s7", f"v_and_b32 v2, {ch - 1}, v2",
        "v_lshlrev_b32 v2, 4, v2", "v_add_nc_u32 v12, v2, v3",
        "v_lshrrev_b32 v3, 5, v0", "v_mul_lo_u32 v2, v3, s7", "v_mul_lo_u32 v13, v2, 24", "v_add_nc_u32 v13, v13, v12", "v_lshlrev_b32 v2, 5, v2",
        "v_add_nc_u32 v12, v12, v2", f"s_mul_i32 s22, s7, {n}", "s_mul_i32 s21, s13, 128", "s_mul_i32 s21, s21, s7", "s_mul_i32 s23, s12, 96",
        "s_mul_i32 s23, s23, s7", "s_add_u32 s23, s23, 0x800000"])

for seg in (64, 128, 256):
    for cw in ("c", "w"):
        rot = dict(rotate=16 << 20) if cw == "c" else {}
        add(f"first_seg{seg}{cw}", first_rows_g(seg), waves=4, lds=30720, fixed_iters=1, region=4224, grids=[80], init=first_rows_init_g(seg), **rot)
add("first_noargs", "s_nop 0", waves=4, lds=30720, fixed_iters=1, region=64, grids=[80], noargs=1)
add("first_none3", "s_nop 0", waves=4, lds=30720, fixed_iters=1, region=64, grids=[80])

# The first kernel-argument load on the critical path: one round of 8 iterations of 24 WMMAs (about 12 us), with the
# three argument loads and their wait at the start, against the same kernel with the arguments as constants.
for nm, na in (("args", 0), ("noargs", 1)):
    add(f"first_work_{nm}", W24, wmma=24, waves=4, lds=30720, fixed_iters=8, region=64, grids=[80], noargs=na)
add("first_work_args2", W24, wmma=24, waves=4, lds=30720, fixed_iters=8, region=64, grids=[80])

# WMMA cadence against the loop overhead: 24 and 64 bank-clean WMMAs per iteration (8 accumulators in turn).
for n in (24, 64):
    add(f"wbankn_abc{n}", "\n".join(wmma_bank(i % 8, 97, 106) for i in range(n)), wmma=n, grids=[80, 320])
    add(f"wbankn_same{n}", "\n".join(wmma_bank(i % 8, 96, 104) for i in range(n)), wmma=n, grids=[80, 320])

# The kernel's WMMA pattern: consecutive WMMAs do not read the same A and B registers (B changes at every WMMA, A every
# fourth); banks A 3, B 2, C 0 as in the generated kernels.  Against wbankn_abc24 (the same A and B for all).
def wmma_rot(i, rot_a):
    c = 16 + 8 * (i % 8); a0 = 83 + 8 * ((i // 4) % 2 if rot_a else 0); b0 = 98 + 8 * (i % 3)
    return f"v_wmma_f32_16x16x16_bf16 v[{c}:{c + 7}], v[{a0}:{a0 + 7}], v[{b0}:{b0 + 7}], v[{c}:{c + 7}]"
add("wbankr_rotB24", "\n".join(wmma_rot(i, 0) for i in range(24)), wmma=24, grids=[80, 320])
add("wbankr_rotAB24", "\n".join(wmma_rot(i, 1) for i in range(24)), wmma=24, grids=[80, 320])
add("wbankr_fix24", "\n".join(f"v_wmma_f32_16x16x16_bf16 v[{16 + 8 * (i % 8)}:{23 + 8 * (i % 8)}], v[83:90], v[98:105], v[{16 + 8 * (i % 8)}:{23 + 8 * (i % 8)}]" for i in range(24)), wmma=24, grids=[80, 320])

# All the layouts with A, B and C on distinct banks (C on bank 0): which ones give 32 cycles.
for x in (1, 2, 3):
    for y in (1, 2, 3):
        if x != y:
            add(f"wbankp_a{x}b{y}", "\n".join(wmma_bank(i % 8, 80 + x, 96 + y) for i in range(24)), wmma=24, grids=[80])

out = []
tmp = tempfile.mkdtemp(prefix="ubgen_")
for b in BENCH:
    name = "ub_" + b["name"]
    def _lds_off(b):
        D, BS, P = b["lds_layout"]
        l = ["v_and_b32 v1, 15, v0", f"v_mul_lo_u32 v1, v1, {D}"]
        if BS:
            import math
            l += [f"v_lshrrev_b32 v2, {int(math.log2(BS))}, v1", f"v_mul_lo_u32 v2, v2, {P}", "v_add_nc_u32 v1, v1, v2"]
        return "\n".join(l)
    def _rowseg_off(b):
        import math
        R, A = b["rowseg"]
        n = 32 // R
        l = ["s_lshr_b32 s12, s7, 5", f"v_lshrrev_b32 v2, {int(math.log2(n))}, v1", "v_mul_lo_u32 v2, v2, s12",   # row * row stride
             f"v_and_b32 v1, {n - 1}, v1", "v_lshlrev_b32 v1, 4, v1", "v_add_nc_u32 v1, v1, v2"]                  # + chunk * 16
        if A:
            l.append(f"v_add_nc_u32 v1, {A}, v1")
        # running offsets of the loads: load i starts at row group i (the lanes' rows + i * R rows)
        for i in range(1, n):
            l += [f"s_mul_i32 s{12 + i}, s12, {i * R}", f"s_mov_b32 s{20 + i}, s{12 + i}"]
        return "\n".join(l)
    def _ldsst_off(b):
        import math
        BS, P = b["lds_store"]
        l = ["v_lshlrev_b32 v1, 4, v1"]
        if BS:
            l += [f"v_lshrrev_b32 v2, {int(math.log2(BS))}, v1", f"v_mul_lo_u32 v2, v2, {P}", "v_add_nc_u32 v1, v1, v2"]
        return "\n".join(l)
    if b.get("epi"):
        b = dict(b, _off=f"v_lshlrev_b32 v1, {1 if b['epi'] == 1 else 3}, v1")   # lanes contiguous: 2 * VW bytes each
    if b.get("rowseg") or b.get("lds_store"):
        b = dict(b, _off=_rowseg_off(b) if b.get("rowseg") else _ldsst_off(b))
    src = HEAD.format(laneoff=(b["_off"] if b.get("_off") else _lds_off(b) if b.get("lds_layout") else "s_lshr_b32 s12, s7, 5\nv_mul_lo_u32 v1, v1, s12" if b.get("lane_stride") else "v_lshlrev_b32 v1, 4, v1"), arch=ARCH, name=name, vgpr=NV, lds=b.get("lds", 1024), flat=32 * b.get("waves", 1), init=INIT + "\n" + b.get("init", ""), body=b["body"], tail=b.get("tail", "s_waitcnt vmcnt(0) lgkmcnt(0)"))
    if b.get("noargs"):
        src = src.replace("s_load_b64 s[4:5], s[0:1], 0\ns_load_b32 s6, s[0:1], 8\ns_load_b32 s7, s[0:1], 12\ns_waitcnt lgkmcnt(0)", "s_mov_b32 s4, 0\ns_mov_b32 s5, 0\ns_mov_b32 s6, %d\ns_mov_b32 s7, 0" % b.get("fixed_iters", 1))
        assert "s_load" not in src
    s, o, co = (os.path.join(tmp, name + e) for e in (".s", ".o", ".co"))
    open(s, "w").write(src)
    subprocess.run([CLANG, "-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcode-object-version=5", f"-mcpu={ARCH}", "-c", s, "-o", o], check=True)
    subprocess.run([CLANG, "--target=amdgcn-amd-amdhsa", "-Xlinker", "--build-id=sha1", o, "-o", co], check=True)
    counts = {}
    for l in b["body"].splitlines():
        counts[l.split()[0]] = counts.get(l.split()[0], 0) + 1
    out.append(dict(name=b["name"], kernel=name, co=base64.b64encode(open(co, "rb").read()).decode(), counts=counts,
                    **{k: v for k, v in b.items() if k not in ("name", "body", "_off", "init", "tail")}))
json.dump(dict(arch=ARCH, benches=out), open(OUT, "w"))
print(len(out), "kernels ->", OUT, os.path.getsize(OUT), "bytes; sources in", tmp)
