---
name: prefetch-data-load-rocke
description: >
  Apply prefetch optimization to CK DSL kernel loops by configuring pipeline
  stages to overlap data loads with compute. Use PrefetchStages parameter in
  pipeline configuration to enable multi-stage prefetching (2-8 stages).
  Works with 'mem' pipeline or 'compv4' for automatic double-buffering.
  Use when a CK DSL kernel has global memory bandwidth bottlenecks.
  Usage: /prefetch-data-load-rocke
allowed-tools: Read Edit Bash Grep Glob Agent
---

# Prefetch Data Load Optimization (CK DSL)

Apply pipeline-based prefetch to overlap async data loads with compute in CK DSL
GPU kernels. Unlike FlyDSL's manual loop-carried values, CK DSL uses **pipeline
configuration parameters** to control prefetch depth and staging.

## Core Principle

GPU global memory loads are asynchronous — the load instruction returns
immediately and data is fetched in the background. CK DSL pipelines can issue
loads for future iterations while compute executes on current data, hiding
memory latency behind MFMA throughput.

**Without prefetch** (single-stage, load latency exposed):

```
for i in range(N):
    data = global_load(ptr + i)     # <-- stall: wait for data
    result = mfma_compute(data)     # <-- cannot start until load completes
```

Timeline:
```
|--load--|--stall--|--compute--|--load--|--stall--|--compute--|
```

**With prefetch** (multi-stage pipeline, overlapped):

```
# Pipeline manages prefetch automatically via PrefetchStages parameter
# Stage 0: Prefetch iteration i
# Stage 1: Prefetch iteration i+1 while computing iteration i
# Stage 2: Prefetch iteration i+2 while computing iteration i+1
```

Timeline (2-stage):
```
|--load₀--|--compute₀ + load₁--|--compute₁ + load₂--|--compute₂--|
```

Timeline (3-stage):
```
|--load₀--|--load₁--|--compute₀ + load₂--|--compute₁ + load₃--|...
```

Total time drops from `N * (load + compute)` to roughly
`PrefetchStages * load + N * max(load, compute)`.

## CK DSL Implementation: Pipeline Configuration

CK DSL kernels use **pipeline types** with configurable prefetch stages:

### Pipeline Types

| Pipeline | Description | Prefetch Control | Use Case |
|----------|-------------|------------------|----------|
| `basic_v1` | Single-stage, no prefetch | N/A | Baseline, compute-bound kernels |
| `mem` | Multi-stage with configurable depth | `PrefetchStages=2-8` | Memory-bound kernels, explicit control |
| `compv4` | 2-stage optimized | Fixed 2-stage | General-purpose, good default |

### Configuration via GemmSpec

For GEMM kernels (and implicit GEMM convolutions):

```python
from rocke import GemmSpec

# Basic (no prefetch)
spec = GemmSpec(
    tile_m=128, tile_n=128, tile_k=16,
    pipeline='basic_v1',  # Single-stage
)

# Multi-stage prefetch (2-8 stages)
spec = GemmSpec(
    tile_m=128, tile_n=128, tile_k=16,
    pipeline='mem',
    prefetch_stages=3,  # Prefetch 3 iterations ahead
)

# Optimized 2-stage (recommended for most cases)
spec = GemmSpec(
    tile_m=128, tile_n=128, tile_k=16,
    pipeline='compv4',  # Automatically uses 2-stage prefetch
)
```

### Configuration via Pipeline Policy

For custom kernels using block-level GEMM operations:

```python
from ck_tile.ops.gemm.pipeline import GemmPipelineAgBgCrPolicy

policy = GemmPipelineAgBgCrPolicy(
    stages=3,  # Number of prefetch stages
    scheduler='intrawave',  # Scheduling strategy
    double_smem_buffer=True,  # Enable LDS double-buffering
)

# Use in block GEMM
from ck_tile.ops.gemm.block import BlockGemmAsyncPipeline
block_gemm = BlockGemmAsyncPipeline(policy=policy, ...)
```

## Prefetch Depth Selection

Choose the number of stages based on memory latency vs compute duration:

```python
# Rule of thumb for PrefetchStages:
stages_needed = ceil(memory_latency_cycles / compute_duration_cycles)

# Example 1: Memory-bound (long latency, short compute)
# L2 cache miss = 600 cycles, MFMA block = 200 cycles
# stages_needed = 600 / 200 = 3
spec.prefetch_stages = 3

# Example 2: Compute-bound (short latency, long compute)
# L2 cache hit = 100 cycles, MFMA block = 800 cycles
# stages_needed = 100 / 800 ≈ 0 (1 stage sufficient)
spec.pipeline = 'basic_v1'  # No need for prefetch

# Example 3: Balanced
# L2 latency = 400 cycles, MFMA block = 400 cycles
# stages_needed = 400 / 400 = 1 (2 stages for safety)
spec.pipeline = 'compv4'  # 2-stage default
```

**Empirical guidance:**
- Start with `pipeline='compv4'` (2-stage) as a good default
- If still memory-bound (low MFMA utilization), increase to `pipeline='mem', prefetch_stages=3-4`
- If compute-bound (high MFMA utilization, >90%), use `pipeline='basic_v1'` (no prefetch overhead)
- Beyond 4 stages rarely helps (diminishing returns, register pressure increases)

## LDS Double-Buffering

CK DSL pipelines can also prefetch data into **LDS (Local Data Share)** using
double-buffering to hide LDS write-to-read latency:

```python
spec = GemmSpec(
    tile_m=128, tile_n=128, tile_k=16,
    pipeline='compv4',
    double_smem_buffer=True,  # Enable LDS ping-pong
)
```

**How it works:**
- Two LDS buffers (ping/pong) allocated
- While iteration `i` reads from buffer A, iteration `i+1` writes to buffer B
- Barriers synchronize between write and read phases
- Overlaps LDS write latency with previous iteration's compute

**Trade-off:**
- Doubles LDS usage (2x tile size)
- On gfx942 (64KB LDS): may reduce occupancy if LDS is constrained
- On gfx950 (160KB LDS): recommended, LDS is abundant

## Async Copy (gfx950+)

On CDNA4 (gfx950), use hardware async copy for maximum efficiency:

```python
spec = GemmSpec(
    tile_m=128, tile_n=128, tile_k=16,
    pipeline='compv4',
    use_async_copy=True,  # Use hardware async global->LDS DMA
)
```

**Benefits:**
- Offloads global->LDS transfers to dedicated DMA engine
- Frees up VGPRs (no intermediate buffer registers needed)
- Better overlaps with MFMA execution
- **Requirement:** ROCm 6.1+ and gfx950 ISA support

### LDS DMA and the backend's conservative waits

`buffer_load ... lds` (gfx942 too, one dword per lane) completes on `vmcnt`.
Unless it can prove otherwise, the backend (SIInsertWaitcnts) assumes any
later LDS read may alias an in-flight LDS DMA and inserts `s_waitcnt vmcnt(0)`
before it. That serialises the DMA latency into compute, and it defeats
spreading DMA issue between MFMAs: every read after a DMA waits for it.

rocke pools LDS allocations into one global, so the backend cannot tell
buffers apart on its own. Set the kernel attribute
`b.kernel.attrs["lds_alias_scopes"] = True` and both lowering engines attach
`!alias.scope` / `!noalias` metadata to `smem_load_vN`, `smem_store_vN` and
`async_buffer_load_lds_addr` (the DMA's destination is traced through
`smem_addr_of` / `smem_ptr_add`). Each allocation gets its own scope and is
`noalias` only against allocations whose pooled byte ranges are disjoint, so
liveness-shared bytes stay "may alias". A read then waits only for DMA into its
own allocation -- e.g. the slot being computed on, not the slot being filled.
The attribute assumes `smem_ptr_add` offsets stay inside the base allocation.

On llvm23, `buffer_load_lds_async` with `asyncmark` / `wait_asyncmark` is the
other way out: async DMA is synchronised only by the explicit marks.

### Cache policy of the copies

`async_buffer_load_lds_addr` takes the buffer cache-policy bits (`coherency=`). Name
them with `cache_policy_from_name` (`"all"`, `"global"`, `"stream"`, `"nt"`; the bits
per arch are in [`ir_model.md`](../../../ir_lowering/ir_model.md)). Use `"stream"`
(the NT bit only; `"nt"` also sets SC0) for data that is read exactly once per call and
is larger than the last-level cache, such as the K/V of a large single-token decode
(`_kv_cache_policy_3d` streams only above 256 MiB; smaller K/V keeps `"all"` so the next
call can hit in it), so it does not evict lines something else will reuse.
Judge it on data that is
not cache-resident between launches: replaying the same small input keeps it warm for
the baseline and makes the hint look like a regression. See runbook
[§6.6](../../optimization_runbook.md#66-caches).

### Async DMA does not pay for a narrow operand that must be converted

When the operand arriving from HBM is narrower than the compute dtype and has to
be converted before the MFMA reads it (fp8 KV dequantised to bf16/fp16, for
example), the conversion has to happen somewhere, and that placement decides the
loader more than the load mechanism does.

Two shapes are available:

- **Sync dequant.** `global_load` the narrow bytes into registers, convert in
  registers, `smem_store` the wide result. One trip through LDS, one barrier.
- **Two-phase async DMA.** DMA the narrow bytes into a staging LDS slab, barrier,
  then read the slab back, convert, and write the wide result to a second LDS
  buffer. The DMA covers its own latency, but the data crosses LDS twice.

On the gfx950 dense prefill fp8 KV path the sync-dequant loader measured faster
on the aligned prefill cohort, and the two-phase prototype was dropped. The
second phase pays an extra full LDS round trip and a second block-wide barrier,
and the staging slab competes for the LDS budget that sets occupancy, which
together outweigh the latency the DMA hides. The conversion in the sync path
rides on registers that are already live for the load, so it is close to free.

Reach for async DMA when the bytes land in their final layout and dtype. When a
conversion stands between the load and the MFMA, cost the extra LDS round trip
before assuming the DMA wins, and measure both on the target cohort: the result
is shape-dependent, and a wider operand or a tile with LDS to spare can flip it.
#### Recipe: an alias-scoped DTL ring in a GEMM K-loop

The universal GEMM's `TraitSpec.dtl_stages` (see the case study next to the
gfx950 square-GEMM example) is the reference implementation:

* **One allocation per stage and operand**, `lds_alias_scopes` on, and the K loop
  unrolled by the stage count so every stage index is a Python constant. A
  runtime parity into one allocation defeats the scopes: the backend cannot tell
  the halves apart and still waits `vmcnt(0)` before the first `ds_read`.
* **Watch the register budget.** Static stages multiply loop-invariant LDS
  addresses. Keep wave-uniform address parts in SGPRs (`to_sgpr_u32` of warp row
  offsets, the per-wave DMA slice for M0, the tile origin as the buffer
  `soffset`) and key an XOR swizzle on the lane's in-atom row when the warp / atom
  origins are multiples of the swizzle span.
* **16-bit `ds_read` offsets.** An allocation placed at 64 KiB or more makes the
  backend merge its base with per-atom row constants into an unencodable
  constant (one VGPR per read). Fold the 64 KiB multiple into an opaque per-lane
  row (`optimization_barrier(row0 + shift) - shift`).
* **Static wait counts.** Issue the same number of DMAs every tile; tiles past the
  K range use a zero-size buffer resource with a zero `soffset` (zeros land in a
  dead stage, no memory traffic). With three or more stages the per-tile wait is
  `vmcnt((stages - 2) * loads_per_tile)`; it relies on the DMAs completing in
  order, so gate it with a full-output check at every K-tile residue.
* **Re-sweep the schedule levers afterwards.** Once the alias wait is gone, a
  lever that lost before (the MFMA-cluster `s_setprio` bookends) can win.

## Register Budget

Prefetch stages consume **arch_vgpr** (architectural VGPRs) for buffering:

```python
# VGPR cost estimation:
vgpr_per_tile = (tile_m * tile_n * elem_size) / (64 * 4)  # bytes per wave / bytes per VGPR
vgpr_prefetch = vgpr_per_tile * prefetch_stages

# Example: tile_m=128, tile_n=128, bf16 (2 bytes)
# vgpr_per_tile = (128 * 128 * 2) / (64 * 4) = 128 VGPRs per stage
# 2-stage: 128 * 2 = 256 VGPRs (full allocation, 1 wave/SIMD max)
# 3-stage: 128 * 3 = 384 VGPRs (SPILL! — exceeds 256 per SIMD on gfx942)
```

**Critical thresholds (gfx942, per register file):**
| Arch VGPRs | Waves/SIMD | Status |
|------------|-----------|--------|
| ≤ 128 | 2 | Good occupancy |
| ≤ 256 | 1 | Minimum occupancy |
| > 256 | **SPILL** | Severe perf regression |

**On gfx950:** Async copy reduces VGPR pressure (no intermediate buffers).

**How to check current VGPR usage:**
```bash
# Extract kernel metadata from compiled .so
roc-obj-ls libdispatcher_*.so
roc-obj-extract libdispatcher_*.so
llvm-objdump -d --mcpu=gfx950 *.co | grep -A5 '.amdhsa_kernel'
# Look for: .vgpr_count, .agpr_count

# Or from rocprof trace CSV:
grep 'arch_vgpr\|accum_vgpr' rocprof_kernel_stats.csv
```

## Worked Example: Grouped Conv Optimization

**Problem:** Grouped convolution kernel with global load bottleneck (350 TFLOPS, 60% MFMA utilization).

### Step 1: Baseline (basic_v1, no prefetch)

```python
from rocke import GroupedConvKernelConfig

config = GroupedConvKernelConfig(
    variant='forward', ndim_spatial=2, dtype='bf16',
    tile_m=64, tile_n=128, tile_k=64,
    wave_m=2, wave_n=2, wave_k=1,
    pipeline='basic_v1',  # Single-stage, no prefetch
    scheduler='intrawave',
)

# Compile and run
from grouped_conv_utils import setup_multiple_grouped_conv_dispatchers
libs = setup_multiple_grouped_conv_dispatchers([config])
# Result: 350 TFLOPS, arch_vgpr=120, occupancy=2 waves/SIMD
```

**Diagnosis:** Low MFMA utilization → memory-bound.

### Step 2: Add 2-stage prefetch (compv4)

```python
config.pipeline = 'compv4'  # 2-stage optimized pipeline

# Re-compile and run
libs = setup_multiple_grouped_conv_dispatchers([config])
# Result: 420 TFLOPS (+20%), arch_vgpr=180, occupancy=1 wave/SIMD
```

**Analysis:** TFLOPS improved, but occupancy dropped. MFMA utilization now 75%.

### Step 3: Enable async copy (reduce VGPR pressure)

```python
config.use_async_copy = True  # gfx950 only

# Re-compile and run
libs = setup_multiple_grouped_conv_dispatchers([config])
# Result: 460 TFLOPS (+31%), arch_vgpr=140, occupancy=2 waves/SIMD (restored!)
```

**Analysis:** Async copy recovered occupancy while keeping prefetch benefits.

### Step 4: Add LDS double-buffer (gfx950 has 160KB LDS)

```python
config.double_smem_buffer = True  # LDS ping-pong

# Re-compile and run
libs = setup_multiple_grouped_conv_dispatchers([config])
# Result: 505 TFLOPS (+44%), LDS=96KB, occupancy=2 waves/SIMD
```

**Analysis:** LDS double-buffer overlapped LDS write latency with MFMA.

### Step 5: Optimize for gfx950 (padding swizzle)

```python
config.split_image = True  # Enables padding swizzle (lds_k_pad)
config.epilogue = 'cshuffle'  # Cross-lane shuffle for C writeback

# Re-compile and run
libs = setup_multiple_grouped_conv_dispatchers([config])
# Result: 520 TFLOPS (+48%), LDS=128KB
```

**Final config:** 520 TFLOPS vs 350 TFLOPS baseline = **+48% gain**.

## Applicable Patterns

This optimization applies when you see these signals in profiling:

| Signal | Description | Fix |
|--------|-------------|-----|
| Low MFMA utilization (<70%) | Compute units stalled waiting for data | Add prefetch stages (`pipeline='compv4'` or `'mem'`) |
| High VMEM stall cycles | Global load latency exposed | Increase `prefetch_stages=3-4` |
| High LDS bank conflict rate | LDS reads/writes serialized | Enable `double_smem_buffer=True` |
| VGPR spills | Register file overflow | Use `use_async_copy=True` (gfx950) or reduce `prefetch_stages` |
| Low occupancy (1 wave/SIMD) | Too many VGPRs allocated | Reduce tile size or use async copy |

## Comparison: CK DSL vs FlyDSL Prefetch

| Aspect | CK DSL | FlyDSL |
|--------|--------|--------|
| Mechanism | Pipeline config parameters | Manual `range(..., init=...)` loop-carried values |
| Prefetch depth | `prefetch_stages=2-8` | Manual prologue/epilogue |
| LDS double-buffer | `double_smem_buffer=True` | Manual `SmemAllocator` ping-pong |
| Async copy | `use_async_copy=True` | Manual `buffer_ops.async_*` |
| Complexity | Low (declarative) | High (imperative) |
| Flexibility | Limited to pipeline types | Full control (any pattern) |

**When to use each:**
- **CK DSL:** Most kernels (GEMM, conv, matmul) — declarative, less error-prone
- **FlyDSL:** Custom patterns (paged attention, sparse ops) — full flexibility needed

## Rules and Pitfalls

### Do
- **Start with `pipeline='compv4'`** as a good default (2-stage prefetch)
- **Increase to `prefetch_stages=3-4`** if profiling shows memory bottleneck
- **Enable `use_async_copy=True`** on gfx950 to reduce VGPR pressure
- **Enable `double_smem_buffer=True`** on gfx950 (160KB LDS available)
- **Check VGPR usage** via `llvm-objdump` or `rocprof` to avoid spills
- **Measure occupancy** (waves/SIMD) and ensure it doesn't drop below 1
- **Profile MFMA utilization** to confirm memory-bound assumption

### Don't
- **Don't use prefetch on compute-bound kernels** (>90% MFMA utilization) — adds overhead
- **Don't exceed 4 prefetch stages** — diminishing returns, register pressure increases
- **Don't enable `double_smem_buffer=True` on gfx942** if LDS is tight (<64KB available)
- **Don't combine many prefetch stages with large tiles** — VGPR spills inevitable
- **Don't assume async copy works on gfx942** — requires gfx950+ ISA
- **Don't skip verification** — prefetch should never change correctness, but always test

## Verification

After applying prefetch optimization:

1. **Correctness**: Run `run_manifest(verify=True)` to check against reference
2. **Performance**: Profile with `rocprofv3 --kernel-trace --stats`:
   - Check MFMA utilization increased
   - Check VMEM stall cycles decreased
   - Check overall kernel duration decreased
3. **Register pressure**: Verify `arch_vgpr <= 256` (no spills)
4. **Occupancy**: Verify `waves_per_simd >= 1` (minimum acceptable)

```bash
# Profile before/after
rocprofv3 --stats --kernel-trace -o before -- python run_kernel.py
# (Apply prefetch optimization)
rocprofv3 --stats --kernel-trace -o after -- python run_kernel.py

# Compare metrics
python dsl_docs/optimization/utilities/tools/stage5_compare/compare_rocprof_stats.py \
  before_kernel_stats.csv after_kernel_stats.csv
```

## When NOT To Use

- **Single-iteration loops**: No future iteration to prefetch
- **Compute-bound kernels**: MFMA utilization >90%, memory not the bottleneck
- **Very high register pressure**: If occupancy already 1 wave/SIMD and VGPR near limit
- **Small tiles**: Prefetch overhead may exceed benefit for tiny tile sizes (<32×32)

## Reference

For empirical performance data on prefetch strategies, see:
- `/gemm-optimization-rocke` skill (GEMM-specific pipeline tuning)
- `/lds-optimization-rocke` skill (LDS double-buffering trade-offs)
- `empirical-case-studies.md` (measured case studies)
