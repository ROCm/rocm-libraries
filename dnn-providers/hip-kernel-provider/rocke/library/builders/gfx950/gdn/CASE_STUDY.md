# GDN/KDA decode on gfx950 — load-first case study: register counts and speed comparison

Measured scope: the single-token GDN/KDA decode kernels of
[`kernels/gfx950/gdn_decode.py`](../../../kernels/gfx950/gdn_decode.py) before
and after the warp-tiled emitter issued every global load first
([ALGORITHM.md §4.3](ALGORITHM.md#43-dataflow-and-pipeline)). Section 4 records
static register, wave-per-SIMD and scratch counts per compiler. Section 6
records the scope, method, correctness gate and qualitative result of a
device-time comparison with the merge base; it publishes no speed numbers.
[ALGORITHM.md](ALGORITHM.md) states the rule and the exception; this file keeps
the measurements, which change with the compiler. The register, wave and
scratch numbers are static counts read from the gfx950 code object, not
hardware counters. Section 8 holds a second record, the spill snapshot of the forced `row_loads`
order for the single-wave `fuse_conv` tiles, with the script that regenerates it.

## Contents

- [1. Mechanism](#1-mechanism)
- [2. Spec set](#2-spec-set)
- [3. How the counts are read](#3-how-the-counts-are-read)
- [4. Results](#4-results)
  - [4.1 ROCm 7.1.0](#41-rocm-710-llvm20-comgr-sha-256-b3e6941ac89a1ba6)
  - [4.2 ROCm 7.13](#42-rocm-713-llvm23-comgr-sha-256-dd9edec7b6e078a2)
  - [4.3 ROCm 10](#43-rocm-10-llvm23-comgr-sha-256-f18da4b1298b9c6f)
- [5. Decisions](#5-decisions)
- [6. Measured speed](#6-measured-speed)
- [7. Reproducing](#7-reproducing)
- [8. Forced `row_loads` order spills](#8-forced-row_loads-order-spills)

## 1. Mechanism

The AMDGPU scheduler does not hoist a load above earlier math or across the
`k_lane == 0` output-store branch, so the emitter issues every global load
before the math. That keeps the raw state tile, `q`, `k`, each owned row's `v`
and, when fused, their conv taps and weights and the norm inputs live at once.
The register count rises on tiles where those inputs used to be loaded and
consumed one row at a time, and falls on tiles where the earlier order kept
intermediate values live longer.

The exception ([ALGORITHM.md §4.3](ALGORITHM.md#43-dataflow-and-pipeline)) is keyed on the wave count: with `fuse_conv`
and one wave, a lane owns many V rows, so that tile loads each row's `v` conv
inputs, each state chunk and the norm inputs where the parent order did (the
rule is `auto_late_row_inputs`, [ALGORITHM.md §4.3](ALGORITHM.md#43-dataflow-and-pipeline), which
decides where it loads first). The `row_loads` knob can force
either order. Multi-wave
`fuse_conv` tiles hoist everything. Their per-lane cap is `512 / ceil(NW / 4)`
VGPRs, so tiles with a small `WTK` (wide `q`/`k` slices with their taps and
weights) or many waves can cross it.

## 2. Spec set

Tiles are `(num_warps, warp_threads_k, blocks_per_v_dim)`. bf16 I/O, bf16 and
`f32` state, `DK = DV = 128` unless stated:

- **Dispatcher tiles (114 tile and state-dtype pairs):** GDN at `Hk/Hv = 16/32`,
  every tile in [`CONFIGURED_TILES`](../../../dispatch/gdn/gfx950.py); KDA at
  `32/32`, the three tiles of the work-keyed table KDA `auto` used then,
  `(4,16,4)`, `(1,16,4)` and `(2,16,1)`; each with bf16 and `f32` state. This
  table was collected before dispatch accepted `f32` state, so the `f32` half
  was built as specs directly. `auto` now runs one tile and knob stack per case
  ([ALGORITHM.md §4.6](ALGORITHM.md#46-registry-and-tile-selection)).
- **Auto-route fallback (4):** GDN `(1,1,1)` at `DK = DV = 64` and `192`, where
  the plain 16-bit `auto` tile `(2,16,8)` is illegal
  ([ALGORITHM.md §4.6](ALGORITHM.md#46-registry-and-tile-selection)).
- **Fused tiles (228):** GDN and KDA at `16/16`, `BPV = 1`, every legal
  `(NW, WTK)` with `NW` in 1–16 and `WTK` in 1–32, with `fuse_conv`,
  `fuse_out_norm` (`rn` below) or both (`cv+rn`). This table was collected
  before dispatch had fusion request fields, so the measurements used
  hand-built specs. `auto` then routed one interim `(4,16,1)` fused tile; it
  now runs each fused case's row (§4.6), and every other registered legal
  `BPV = 1` tile stays selectable by explicit `spec_id`.

The merge base is `153bf493555`, the interleaved order; the head is the
load-first emitter.

## 3. How the counts are read

The Python lowerer (`ROCKE_BACKEND=python`) emits the IR, comgr compiles it, and
[`rocke.analysis.isa.analyze_hsaco`](../../../../platform/python/rocke/analysis/isa.py)
reads the VGPR count and private-segment
(scratch) bytes from the code object. Waves per SIMD are modeled, not measured:
`min(8, 512 // VGPRs rounded up to 8)`. A change in that number below means the
count crossed a granule boundary in that model; a case can cross more than one.

## 4. Results

### 4.1 ROCm 7.1.0 (`llvm20`, comgr SHA-256 `b3e6941ac89a1ba6…`)

Dispatcher tiles (modeled waves per SIMD, merge base → head):

- fewer waves: GDN `(1,4,1)` bf16 (2→1), GDN `(1,16,1)` bf16 (2→1), GDN `(1,16,4)` bf16 (5→4), GDN `(1,16,8)` bf16 (8→7);
- more waves: GDN `(4,16,1)` bf16 (4→5), GDN `(16,16,1)` bf16 (7→8), GDN `(1,8,8)` f32 (5→6), GDN `(2,8,4)` f32 (5→6), GDN `(2,16,8)` f32 (7→8), GDN `(4,8,2)` f32 (5→6), GDN `(4,16,4)` f32 (7→8), GDN `(8,8,1)` f32 (5→6), GDN `(8,16,2)` f32 (7→8), GDN `(16,8,1)` f32 (5→6), GDN `(16,16,1)` f32 (7→8);
- spill: grows: GDN `(1,1,1)` bf16 (448→508 B), GDN `(1,1,1)` f32 (664→712 B).

Auto-route fallback GDN `(1,1,1)`: `DK = 64` bf16 200→206 VGPRs, 0→0 B; `DK = 192` bf16 512→512 VGPRs, 3456→3140 B; `DK = 64` f32 235→235 VGPRs, 0→0 B; `DK = 192` f32 512→512 VGPRs, 3416→3656 B.

Fused tiles (228 cases; modeled waves per SIMD, merge base → head):

- fewer waves (21 cases): `(2,8,1)`: GDN bf16 rn (3→2); `(2,16,1)`: GDN bf16 cv (2→1), GDN bf16 cv+rn (2→1), GDN bf16 rn (3→2), GDN f32 cv (2→1), KDA bf16 cv (2→1), KDA bf16 cv+rn (2→1), KDA bf16 rn (3→2), KDA f32 cv (2→1); `(4,8,1)`: GDN bf16 rn (4→3), GDN f32 cv (2→1); `(4,16,1)`: GDN bf16 cv (3→2), GDN bf16 cv+rn (3→2), GDN f32 cv (3→2), KDA bf16 cv (3→2), KDA bf16 cv+rn (3→2), KDA f32 cv (3→2); `(8,16,1)`: GDN f32 cv (4→3), KDA f32 rn (5→4); `(16,16,1)`: GDN f32 rn (8→7), KDA bf16 rn (8→7);
- more waves (2 cases): `(8,16,1)`: GDN f32 rn (4→5); `(16,8,1)`: GDN bf16 rn (5→6);
- spill starts (10): `(2,4,1)`: GDN bf16 cv, GDN f32 cv+rn, KDA bf16 cv, KDA bf16 cv+rn; `(4,4,1)`: GDN bf16 cv, KDA bf16 cv, KDA f32 cv; `(8,8,1)`: GDN f32 cv; `(16,16,1)`: GDN bf16 cv, KDA bf16 cv;
- spill stops (2): `(1,4,1)`: GDN bf16 cv; `(16,16,1)`: GDN bf16 cv+rn;
- spill grows on 58 and shrinks on 17 cases that already spilled.

### 4.2 ROCm 7.13 (`llvm23`, comgr SHA-256 `dd9edec7b6e078a2…`)

Dispatcher tiles (modeled waves per SIMD, merge base → head):

- fewer waves: GDN `(1,16,2)` bf16 (4→3), GDN `(1,16,4)` bf16 (5→4), GDN `(2,16,1)` bf16 (4→3), GDN `(2,16,2)` bf16 (5→4), GDN `(4,8,1)` bf16 (4→3), GDN `(4,16,1)` bf16 (5→4), GDN `(8,8,1)` bf16 (5→4), KDA `(2,16,1)` bf16 (4→3);
- more waves: GDN `(1,16,16)` bf16 (7→8), GDN `(2,16,8)` bf16 (7→8), GDN `(1,8,16)` f32 (5→6), GDN `(2,8,8)` f32 (5→6), GDN `(2,16,2)` f32 (3→4), GDN `(4,8,4)` f32 (5→6), GDN `(8,8,2)` f32 (5→6);
- spill: grows: GDN `(1,1,1)` bf16 (364→372 B), GDN `(1,1,2)` bf16 (372→380 B), GDN `(1,1,1)` f32 (468→484 B).

Auto-route fallback GDN `(1,1,1)`: `DK = 64` bf16 267→267 VGPRs, 0→0 B; `DK = 192` bf16 512→512 VGPRs, 4376→4440 B; `DK = 64` f32 331→331 VGPRs, 0→0 B; `DK = 192` f32 512→512 VGPRs, 4264→4228 B.

Fused tiles (228 cases; modeled waves per SIMD, merge base → head):

- fewer waves (24 cases): `(1,16,1)`: KDA bf16 rn (2→1); `(2,8,1)`: GDN bf16 rn (3→2); `(2,16,1)`: GDN bf16 cv (2→1), GDN bf16 cv+rn (2→1), GDN bf16 rn (5→4), GDN f32 cv (2→1), GDN f32 cv+rn (2→1), KDA bf16 cv (2→1), KDA bf16 cv+rn (2→1), KDA bf16 rn (5→2), KDA f32 cv (2→1), KDA f32 cv+rn (2→1); `(4,8,1)`: GDN bf16 rn (4→3), GDN f32 cv (2→1), KDA bf16 cv (2→1); `(4,16,1)`: GDN bf16 cv (3→2), GDN bf16 cv+rn (3→2), KDA bf16 cv (3→2), KDA bf16 rn (4→3), KDA f32 rn (4→3); `(8,8,1)`: GDN bf16 rn (5→4), KDA bf16 rn (4→3); `(8,16,1)`: GDN bf16 cv (3→2); `(16,16,1)`: KDA bf16 rn (8→7);
- more waves (2 cases): `(2,4,1)`: KDA bf16 rn (1→2); `(4,8,1)`: KDA f32 rn (2→3);
- spill starts (10): `(2,4,1)`: KDA bf16 cv+rn, KDA f32 cv, KDA f32 cv+rn; `(4,4,1)`: GDN bf16 cv, GDN bf16 cv+rn, KDA bf16 cv, KDA bf16 cv+rn, KDA f32 cv; `(8,8,1)`: KDA bf16 cv; `(16,16,1)`: GDN bf16 cv;
- spill stops (3): `(1,2,1)`: GDN bf16 rn; `(1,4,1)`: GDN bf16 cv; `(4,4,1)`: GDN f32 cv;
- spill grows on 47 and shrinks on 28 cases that already spilled.

### 4.3 ROCm 10 (`llvm23`, comgr SHA-256 `f18da4b1298b9c6f…`)

Dispatcher tiles (modeled waves per SIMD, merge base → head):

- fewer waves: GDN `(1,16,2)` bf16 (4→3), GDN `(2,16,1)` bf16 (4→3), KDA `(2,16,1)` bf16 (4→3);
- more waves: GDN `(4,16,2)` bf16 (7→8), GDN `(1,8,16)` f32 (5→6), GDN `(2,8,8)` f32 (5→6), GDN `(4,8,4)` f32 (5→6), GDN `(8,8,2)` f32 (5→6);
- spill: shrinks: GDN `(1,1,1)` bf16 (432→364 B), GDN `(1,1,1)` f32 (468→348 B), GDN `(1,1,2)` f32 (60→52 B).

Auto-route fallback GDN `(1,1,1)`: `DK = 64` bf16 234→234 VGPRs, 0→0 B; `DK = 192` bf16 512→512 VGPRs, 2340→2492 B; `DK = 64` f32 256→256 VGPRs, 0→0 B; `DK = 192` f32 512→512 VGPRs, 2232→2132 B.

Fused tiles (228 cases; modeled waves per SIMD, merge base → head):

- fewer waves (11 cases): `(2,16,1)`: GDN bf16 cv (2→1), GDN f32 cv (2→1), KDA bf16 cv (2→1), KDA f32 cv (2→1); `(4,2,1)`: KDA bf16 rn (2→1), KDA f32 rn (2→1); `(4,16,1)`: GDN bf16 rn (5→4), GDN f32 cv (3→2), KDA bf16 cv (3→2), KDA f32 cv (3→2); `(8,16,1)`: GDN f32 rn (7→6);
- more waves (18 cases): `(1,8,1)`: GDN bf16 rn (1→2); `(1,16,1)`: GDN bf16 rn (1→2), GDN f32 rn (1→2), KDA bf16 rn (1→2), KDA f32 rn (1→3); `(2,4,1)`: GDN bf16 rn (1→2), GDN f32 rn (1→2), KDA bf16 rn (1→2); `(2,16,1)`: GDN bf16 rn (3→4), GDN f32 rn (2→4), KDA bf16 rn (3→4), KDA f32 cv+rn (1→2), KDA f32 rn (2→4); `(4,16,1)`: GDN f32 rn (4→5); `(8,16,1)`: GDN bf16 cv+rn (2→3); `(16,8,1)`: GDN bf16 rn (5→6); `(16,16,1)`: GDN f32 rn (7→8), KDA f32 rn (7→8);
- spill starts (5): `(4,4,1)`: GDN bf16 cv, GDN bf16 cv+rn, KDA bf16 cv, KDA bf16 cv+rn, KDA f32 cv;
- spill stops (3): `(1,2,1)`: GDN bf16 rn, KDA bf16 rn; `(2,1,1)`: KDA f32 rn;
- spill grows on 60 and shrinks on 36 cases that already spilled.

## 5. Decisions

- **Load-first is kept.** Every compiler moves some tiles up and others down; the
  direction for a given tile is not stable across compilers (for example GDN
  `(4,16,1)` bf16 gains a wave on ROCm 7.1, loses one on ROCm 7.13 and does not
  change on ROCm 10).
- **The exemption stays keyed on `NW == 1`.** The tiles that start to spill are
  multi-wave `fuse_conv` tiles outside the fused tiles `auto` runs (`(4,16,1)`,
  `(8,16,1)` and `(4,8,1)`, §4.6). Which ones spill differs per compiler, so a
  footprint-keyed exemption would encode one compiler's register allocator.
- **The scratch test holds the stable subset.**
  [`test_lowers_and_compiles_without_scratch`](../../../tests/test_gdn_decode_fused.py)
  lowers all 228 fused cases and
  compiles and holds at 0 B the 116 that ROCm 7.1, 7.13 and 10 all keep there:
  every mode on `(1,16,1)`, `(2,8,1)`, `(2,16,1)`, `(4,8,1)`, `(4,16,1)` and
  `(8,16,1)`, plus norm-only on every other legal tile except `(1,1,1)` and
  `(1,2,1)`.
- **The tiles timed in §6 were picked on the interleaved order.** The `auto`
  defaults that replaced them were measured on the load-first order
  ([ALGORITHM.md §4.6](ALGORITHM.md#46-registry-and-tile-selection)).

## 6. Measured speed

The load-first emitter was timed against the merge base (`153bf493555`, the
interleaved order) on gfx950. The two-tree A/B driver that produced the
timings is not in this tree, so this section states the scope, method,
correctness gate and result in words and publishes no speed numbers.

**Scope.** Single-token `DK = DV = 128` decode, bf16 I/O, batches 1, 16 and 128.
GDN uses the `(2,16,8)` tile, its default at the time. KDA uses the `(4,16,4)`,
`(1,16,4)` and `(2,16,1)` tiles of the work-keyed table it used then; the fused
f32 case uses `(4,16,1)`. The f32-state and fused arms were built as specs
directly. No f32 or fused tile was tuned. GDN fused performance was not
measured. The tile choices were made on the old load order ([§5](#5-decisions)).

**Method.** Both trees run in one process, with their arms interleaved, and each
result is the median of 3 independent runs. State, conv-state and output
buffers rotate through at least 1 GiB per cycle, in a cold-memory harness that
is not in this tree (the in-tree helper, `gdn_decode.cold_copies`, gives the
same guarantee for the in-tree tools); that 1 GiB exceeds the caches was not
measured. Every copy has its own cloned inputs. Timing replays a HIP graph. The
Python lowerer and `llvm23` build both trees. The runs used the ROCm 7.13
container.

**Correctness gate.** Every timed arm is checked against the fp32 reference
before it is timed, with tolerance `1e-2` on the max-abs error of the output
and of the written state; for the fused-norm arm the output error is divided
by `max(1, |reference|)` ([`out_error` in `gdn_decode.py`](gdn_decode.py)). All
54 measured cases passed, and output, state and conv state were bitwise equal
between the two trees in every case.

**Result.** The plain paths were faster at every measured configuration. Fused
conv + norm with f32 state was slower at batch 16; the cause was not
investigated.

## 7. Reproducing

Save the block below as `regs.py` anywhere outside the tree. Run it from
[`rocke/library`](../../..) once in a checkout of the merge base and once at the head, with
the same compiler, then join the two outputs. Each row is the kernel name,
VGPRs, modeled waves per SIMD and scratch bytes.

```python
import os
import tempfile
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from dispatch.gdn.gfx950 import CONFIGURED_TILES
from dispatch.gdn.rules import is_dispatchable_spec
from kernels.gfx950.gdn_decode import GdnDecodeSpec, build_gdn_decode
from rocke.analysis.isa import analyze_hsaco
from rocke.helpers.compile import compile_kernel

FUSED = ((True, False), (False, True), (True, True))  # (fuse_conv, fuse_out_norm)
# The KDA work-keyed tiles `auto` used when this table was collected.
KDA_TILES = ((4, 16, 4), (1, 16, 4), (2, 16, 1))


def specs():
    for st in ("bf16", "f32"):
        for nw, wtk, bpv in CONFIGURED_TILES:
            yield dict(gate_kind="gdn", num_k_heads=16, num_v_heads=32, state_dtype=st,
                       num_warps=nw, warp_threads_k=wtk, blocks_per_v_dim=bpv)
        for nw, wtk, bpv in KDA_TILES:
            yield dict(gate_kind="kda", num_k_heads=32, num_v_heads=32, state_dtype=st,
                       num_warps=nw, warp_threads_k=wtk, blocks_per_v_dim=bpv)
        for d in (64, 192):  # (2,16,8) is illegal here, so auto takes (1,1,1)
            yield dict(gate_kind="gdn", num_k_heads=16, num_v_heads=32, state_dtype=st,
                       head_k_dim=d, head_v_dim=d, num_warps=1, warp_threads_k=1,
                       blocks_per_v_dim=1)
        for gate, (cv, rn), nw, wtk in product(("gdn", "kda"), FUSED, (1, 2, 4, 8, 16),
                                               (1, 2, 4, 8, 16, 32)):
            yield dict(gate_kind=gate, num_k_heads=16, num_v_heads=16, state_dtype=st,
                       num_warps=nw, warp_threads_k=wtk, blocks_per_v_dim=1,
                       fuse_conv=cv, fuse_out_norm=rn)


def measure(kw):
    spec = GdnDecodeSpec(**kw)
    art = compile_kernel(build_gdn_decode(spec, arch="gfx950"), arch="gfx950",
                         capture_ir_text=False)
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
        f.write(bytes(art.hsaco))
        f.flush()
        r = analyze_hsaco(Path(f.name)).resources
    waves = min(8, 512 // (-(-r.vgpr_count // 8) * 8))
    return spec.kernel_name(), r.vgpr_count, waves, r.scratch_bytes


if __name__ == "__main__":
    legal = [kw for kw in specs() if is_dispatchable_spec(GdnDecodeSpec(**kw))[0]]
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for row in pool.imap(measure, legal):
            print(*row, sep="\t", flush=True)
```

```bash
git worktree add /tmp/gdn-base 153bf493555
cd /tmp/gdn-base/dnn-providers/hip-kernel-provider/rocke/library
ROCKE_BACKEND=python PYTHONPATH=.:../platform/python python /path/to/regs.py | sort > /tmp/base.tsv
cd <head checkout>/dnn-providers/hip-kernel-provider/rocke/library
ROCKE_BACKEND=python PYTHONPATH=.:../platform/python python /path/to/regs.py | sort > /tmp/head.tsv
# name, base VGPRs, base waves, base scratch, head VGPRs, head waves, head scratch
join -t $'\t' /tmp/base.tsv /tmp/head.tsv
```

Select the compiler with `ROCKE_COMGR_LIB=<path to libamd_comgr.so.3>` and
`ROCKE_LLVM_FLAVOR` (`llvm20` for ROCm 7.1, `llvm23` for ROCm 7.13 and later),
and put that ROCm's `llvm/bin` first on `PATH` so
[`analyze_hsaco`](../../../../platform/python/rocke/analysis/isa.py) uses a
`llvm-objdump` that knows the AMDGPU target. The pool uses every CPU the process
may run on; on a shared node, run one instance at a time.

## 8. Forced `row_loads` order spills

The `row_loads` knob ([ALGORITHM.md §4.10](ALGORITHM.md#410-performance-knobs))
forces the load order of a single-wave `fuse_conv` kernel. The validator refuses
no forced order, so this section records, for one compiler, where the forced
order spills and where `auto`'s does. It is a snapshot: the counts move with the
compiler, and it decides nothing. Whether a spill costs more than the order's
other effects is for the sweep to rank.

**Snapshot.** Target gfx950. Toolchain as installed on the host that produced
it: ROCm 7.1.0 comgr (`llvm20`, SHA-256 `b3e6941ac89a1ba6…`, the one in §4.1),
its `llvm-objdump`, Python lowerer (`ROCKE_BACKEND=python`). Taken on this change's emitter;
re-running the script below reproduces the table.
No build or compile failure in any of the 6,560 compiles.

The sweep covers every single-wave `fuse_conv` spec family at `Hk = Hv = 16`,
`BPV = 1`: gate kind (GDN, KDA) × state (`bf16`; `f32`; `f32` with
`interleave_cols`) × `DK = DV` 64 / 128 / 256 × `WTK` 1–32 × no norm / per-lane
norm / `out_lds` with `norm_gate_once` × `conv_once` × `stream_rows` ×
`waves_per_eu` 0 / 1 / 2 / 4. 3,600 legal specs; some name the same kernel (an
inert knob adds no name token), so rows are keyed by `kernel_name()`: 3,280
distinct kernels, each compiled in both orders. A kernel spills when its scratch
is above 0 B.

| Auto's order | Distinct kernels | Forcing the other order starts a spill | removes one | Spill in both orders |
| --- | ---: | ---: | ---: | ---: |
| late | 3,208 | 358 | 17 | 2,072 |
| first | 72 | 3 | 0 | 0 |

Of the 2,072 late-order kernels that spill in both orders: 1,219 at
`DK = DV = 256`; 333 of the rest at `DK = DV = 128` with `WTK` 1 or 2; 478 of
the rest under a `waves_per_eu` floor of 2 or more; 42 others.

**Reproduce.** Save as `spill_sweep.py` outside the tree and run it from
[`rocke/library`](../../..). It runs as many workers as its first argument says
(default 32); on a shared node run one instance at a time. The run time depends
on the host load and on the worker count.

```bash
export ROCKE_BACKEND=python
export ROCKE_COMGR_LIB=/opt/rocm-7.1.0/lib/libamd_comgr.so.3 ROCKE_LLVM_FLAVOR=llvm20
export PATH=/opt/rocm-7.1.0/llvm/bin:$PATH   # llvm-objdump that knows the AMDGPU target
PYTHONPATH=.:../platform/python python3 /path/to/spill_sweep.py 48
```

```python
import dataclasses as dc
import sys
import tempfile
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from dispatch.gdn.rules import is_dispatchable_spec
from kernels.gfx950.gdn_decode import (
    GdnDecodeSpec,
    auto_late_row_inputs,
    build_gdn_decode,
)
from rocke.analysis.isa import analyze_hsaco
from rocke.helpers.compile import compile_kernel

ARCH = "gfx950"
STATES = (("bf16", False), ("f32", False), ("f32", True))  # (state, interleave_cols)
NORMS = (  # (fuse_out_norm, out_lds and norm_gate_once)
    (False, False),  # no norm
    (True, False),  # per-lane norm
    (True, True),  # out_lds + norm_gate_once
)


def families():
    """Every single-wave fuse_conv spec family (Hk = Hv = 16, BPV = 1)."""
    for gate, (st, ic), dk, wtk, (rn, lds), co, sr, wpe in product(
        ("gdn", "kda"), STATES, (64, 128, 256), (1, 2, 4, 8, 16, 32), NORMS,
        (False, True), (False, True), (0, 1, 2, 4),
    ):
        spec = GdnDecodeSpec(
            gate_kind=gate, num_k_heads=16, num_v_heads=16, state_dtype=st,
            interleave_cols=ic, head_k_dim=dk, head_v_dim=dk, num_warps=1,
            warp_threads_k=wtk, blocks_per_v_dim=1, fuse_conv=True,
            fuse_out_norm=rn, out_lds=lds, norm_gate_once=lds, conv_once=co,
            stream_rows=sr, waves_per_eu=wpe,
        )
        if is_dispatchable_spec(spec, arch=ARCH)[0]:
            yield spec


def scratch(spec):
    art = compile_kernel(build_gdn_decode(spec, arch=ARCH), arch=ARCH,
                         capture_ir_text=False)
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
        f.write(bytes(art.hsaco))
        f.flush()
        return analyze_hsaco(Path(f.name)).resources.scratch_bytes


if __name__ == "__main__":
    rows = {}  # auto kernel name -> (auto order, spec, other-order spec)
    for spec in families():
        order = "late" if auto_late_row_inputs(spec) else "first"
        other = dc.replace(spec, row_loads="first" if order == "late" else "late")
        rows.setdefault(spec.kernel_name(), (order, spec, other))
    kernels = {}  # kernel name -> spec, each distinct kernel compiled once
    for _order, spec, other in rows.values():
        kernels[spec.kernel_name()] = spec
        kernels[other.kernel_name()] = other
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 32) as pool:
        out = dict(zip(kernels, pool.map(scratch, kernels.values(), chunksize=8)))

    def spills(spec):
        return out[spec.kernel_name()] > 0

    print("distinct kernels compiled:", len(kernels))
    print("distinct (auto kernel, other order) rows:", len(rows))
    for auto_order in ("late", "first"):
        group = [(s, o) for ao, s, o in rows.values() if ao == auto_order]
        starts = [s for s, o in group if not spills(s) and spills(o)]
        stops = [s for s, o in group if spills(s) and not spills(o)]
        both = [s for s, o in group if spills(s) and spills(o)]
        print(f"auto {auto_order}: {len(group)} rows; forcing the other order "
              f"starts a spill in {len(starts)}, removes one in {len(stops)}; "
              f"{len(both)} spill in both")
        if auto_order == "late":
            groups = {
                "DK = DV = 256": lambda s: s.head_k_dim == 256,
                "DK = DV = 128, WTK 1 or 2": lambda s: s.head_k_dim == 128
                and s.warp_threads_k in (1, 2),
                "waves_per_eu >= 2 (rest)": lambda s: s.waves_per_eu >= 2,
            }
            left = both
            for label, test in groups.items():
                print(f"  both spill, {label}: {sum(map(test, left))}")
                left = [s for s in left if not test(s)]
            print(f"  both spill, all other: {len(left)}")
```

Output of the run behind the table:

```text
distinct kernels compiled: 6560
distinct (auto kernel, other order) rows: 3280
auto late: 3208 rows; forcing the other order starts a spill in 358, removes one in 17; 2072 spill in both
  both spill, DK = DV = 256: 1219
  both spill, DK = DV = 128, WTK 1 or 2: 333
  both spill, waves_per_eu >= 2 (rest): 478
  both spill, all other: 42
auto first: 72 rows; forcing the other order starts a spill in 3, removes one in 0; 0 spill in both
```
