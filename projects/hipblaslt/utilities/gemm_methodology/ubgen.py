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
INIT = "\n".join(f"v_mov_b32 v{i}, 0" for i in range(2, NV))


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
    src = HEAD.format(laneoff=(_lds_off(b) if b.get("lds_layout") else "s_lshr_b32 s12, s7, 5\nv_mul_lo_u32 v1, v1, s12" if b.get("lane_stride") else "v_lshlrev_b32 v1, 4, v1"), arch=ARCH, name=name, vgpr=NV, lds=b.get("lds", 1024), flat=32 * b.get("waves", 1), init=INIT, body=b["body"], tail="s_waitcnt vmcnt(0) lgkmcnt(0)")
    s, o, co = (os.path.join(tmp, name + e) for e in (".s", ".o", ".co"))
    open(s, "w").write(src)
    subprocess.run([CLANG, "-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcode-object-version=5", f"-mcpu={ARCH}", "-c", s, "-o", o], check=True)
    subprocess.run([CLANG, "--target=amdgcn-amd-amdhsa", "-Xlinker", "--build-id=sha1", o, "-o", co], check=True)
    counts = {}
    for l in b["body"].splitlines():
        counts[l.split()[0]] = counts.get(l.split()[0], 0) + 1
    out.append(dict(name=b["name"], kernel=name, co=base64.b64encode(open(co, "rb").read()).decode(), counts=counts,
                    **{k: v for k, v in b.items() if k not in ("name", "body")}))
json.dump(dict(arch=ARCH, benches=out), open(OUT, "w"))
print(len(out), "kernels ->", OUT, os.path.getsize(OUT), "bytes; sources in", tmp)
