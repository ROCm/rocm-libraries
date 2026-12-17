# Core IR Model

The core IR lives in `python/rocke/core/ir.py`. It is a small typed SSA IR designed around CK Tile-style kernels and AMDGPU intrinsics. Every operation it represents has a direct LLVM lowering, served by either of two interchangeable engines that emit byte-identical IR: the native Python lowerer (`core/lower_llvm.py`) and a peer C++ engine (`cpp/`). The engine is chosen by `core/backend.py::resolve_backend()` (default `cpp`, with automatic fallback to the Python lowerer); the IR model below is identical for both.

## Core Objects

### `Type`

Named scalar types are singletons exported from `core/ir.py`:

```text
I1, I8, I32, I64
F16, BF16, F32, F64
FP8E4M3      # e4m3 fp8 (cvt_fp8_to_f32 / cvt_f32_to_fp8)
BF8E5M2      # e5m2 fp8 (cvt_bf8_to_f32 / cvt_f32_to_bf8)
```

Composite types:

- `VectorType(elem, count)` — name format `vec<f16x8>`.
- `PtrType(pointee, space)` — name format `ptr<f16,global>`. Address spaces lower to:
  - `global` -> LLVM `ptr addrspace(1)`
  - `lds`    -> LLVM `ptr addrspace(3)`
  - other     -> LLVM `ptr`
- `SmemType(elem, shape)` — opaque token for an LDS allocation. Lowers to `ptr addrspace(3)`.

Cache-policy bits (the AUX operand; constants in `core/ir.py`) for `async_buffer_load_lds_addr` /
`buffer_load_vN_*`:

```text
CACHE_ALL    = 0   # no bits: the default caching
CACHE_GLOBAL = 1   # GLC (gfx90a) / SC0 (gfx942, gfx950)
CACHE_STREAM = 2   # SLC (gfx90a) / NT (gfx942, gfx950): streaming data
NON_TEMPORAL = 3   # GLC + SLC / SC0 + NT
```

On gfx942 / gfx950, SC0 selects the coherence scope and NT marks the data as streaming; for loads, NT
caches the same with or without SC0. Spec fields name a policy with one of `CACHE_POLICY_NAMES`
(`"all"`, `"global"`, `"stream"`, `"nt"`); `cache_policy_from_name` gives its bits (C:
`rocke_cache_policy_from_name`).
These are raw bit values for buffer ops. They are **not** `temporal_hint=TemporalHint.STREAMING`
on `global_load_vN` / `global_store_vN` (below), whose bits the backend picks per arch: on
gfx942 / gfx950 it sets NT only, the bits of `CACHE_STREAM`, **not** `NON_TEMPORAL`.

### `Value`

```text
name  : "%v42" or "%A"
type  : Type
op    : Optional[Op]      # producer
param : Optional[Param]   # the declaration, for a kernel parameter's Value
```

`Value.__bool__` raises `TypeError`. This is the central safety rail:

> Runtime SSA values cannot drive Python control flow.

Use `IRBuilder.static_if(host_bool, ...)` for Python-time decisions and `IRBuilder.scf_if(ssa_predicate)` for device-time branches.

### `Op`

```text
name      : str
operands  : List[Value]
results   : List[Value]
attrs     : Dict[str, Any]
regions   : List[Region]
loc       : Optional[str]
```

`Op.is_pure` is consulted by `core/passes.py`. Memory ops, barriers, async copies, atomics, and MFMAs are not removed by dead-code elimination.

### `Region`, `Param`, `KernelDef`

```text
Region(label, ops)
Param(name, type, attrs, declared_before)
KernelDef(name, params, body, attrs)
```

`Param.attrs` holds the pointer attributes and the integer facts a declaration states (below);
`declared_before` is the parameters declared before it, the only ones its relations may name.

Kernel attributes consumed by lowering:

- `max_workgroup_size` (int, default 256) -- an upper bound on the launch block size, emitted as
  `"amdgpu-flat-work-group-size"="64,N"`.
- `workgroup_size` (int) -- the exact launch block size. It lowers exactly as `max_workgroup_size` of the same
  value does: both engines read the block size through one accessor (`KernelDef.max_workgroup_size`,
  `rocke_kernel_max_workgroup_size`), which returns `workgroup_size` when it is set. A kernel sets at most one of
  the two; both verifiers refuse a kernel that sets both.
- `waves_per_eu` (int or `(lo, hi)` tuple) — emitted as `"amdgpu-waves-per-eu"`.

## IRBuilder API

`IRBuilder("name")` owns the SSA counter, region stack, parameter list, and `KernelDef`. The full method surface below is verified against `core/ir.py`; entries link to op name and a one-line semantic. Numeric methods accept matching dtypes unless noted.

The builder names each value it makes `%<hint>_<n>`: the op's name hint, `_`, then the SSA counter, so `%cz16_5` and `%cz1_65` can never be the same name. Names you choose (kernel parameters, `iv_name`, loop-carried value names) must be identifiers that are not C++ keywords (the HIP lowering prints them unchanged) and must not end in `_` and digits; the builder refuses them otherwise.

### Constants

```text
const_i32(value)
const_i64(value)
const_f32(value)
const_f64(value)           # printed as the exact IEEE-754 bit pattern
fp16_zero()
zero_vec_f32(n)            # <n x f32>, all zeros
zero_vec_f32_4()           # <4 x f32>, all zeros
zero_vec(elem, n)          # f32 / f16 / bf16 / f64 / fp8e4m3 / bf8e5m2 / i8 / u8 / i16 / i32
```

### Arithmetic / compare / cast

```text
add, sub, mul, div, mod                    # integer arithmetic
add_nuw                                    # integer add, no unsigned wrap (i32/i64)
fadd, fsub, fmul, fdiv, fneg               # f64/f32/f16/bf16 arithmetic
fmax, fmin                                 # llvm.maxnum / llvm.minnum (f64/f32/f16/bf16)
fcmp(pred, a, b)                           # pred in {olt,ole,ogt,oge,oeq,one,ord,uno}
cmp_lt, cmp_le, cmp_gt, cmp_ge, cmp_eq, cmp_ne   # integer compare (-> i1)
cmp_ult                                    # unsigned compare (i32/i64 -> i1)
land, lor, lnot                            # bitwise + i1 logic
zext(v, target_int_type)
sext(v, target_int_type)
select(cond, a, b)                         # i1 -> select
masked_select                              # alias for select
sitofp_f32(v)                              # i32 -> f32 (LLVM sitofp)
cast_to_f32(v)                             # f16/bf16 -> f32
cast_f32_to(v, target)                     # f32 -> f16/bf16
cvt_f32_to_f64(v)                          # f32 -> f64 (fpext, exact)
cvt_f64_to_f32(v)                          # f64 -> f32 (fptrunc, round to nearest even)
trunc_f32_to_f16(v)                        # f32 -> f16 (fptrunc with attrs)
bitcast(v, target)                         # scalar bitcast of equal size
vec_bitcast(v, target_vec_type)            # vector bitcast (e.g. <2xi32> <-> <4xf16>)
clamp_f32(v, lo, hi)                       # fmin(hi, fmax(lo, v)) -> v_med3_f32

# fp/int quantization conversions (one element at a time):
cvt_fp8_to_f32(v)        # llvm.amdgcn.cvt.f32.fp8
cvt_bf8_to_f32(v)        # llvm.amdgcn.cvt.f32.bf8
cvt_f32_to_fp8(v)        # llvm.amdgcn.cvt.pk.fp8.f32 (low byte)
cvt_f32_to_bf8(v)        # llvm.amdgcn.cvt.pk.bf8.f32 (low byte)
cvt_f32_to_i8_sat(v)     # round + saturate to i8
```

### Math intrinsics

LLVM target intrinsics; lowering is f32-centric. `exp2`, `log2`, `sqrt`, `rsqrt`, `rcp_fast`, `fma`, `fmax3`, `fmin3` and `vector_fma` have no f64 lowering and reject f64 inputs in both the LLVM and HIP lowerings. `exp2_fast` lowers to `llvm.amdgcn.exp2.f32` (f32 only; every other dtype is refused) in the LLVM lowering and to `__builtin_amdgcn_exp2f` in the HIP lowering (fp16/bf16 promoted through f32, f64 rejected). `tanh` accepts only f32: the builder rejects any other operand type. `rcp` is a plain `fdiv` and accepts f64, and `fabs` lowers f64 to `llvm.fabs.f64`.

```text
exp2(v)        # llvm.exp2.f32
sqrt(v)        # llvm.sqrt.f32
rsqrt(v)       # llvm.amdgcn.rsq.f32 (single hardware reciprocal-sqrt)
tanh(v)        # OCML-style piecewise f32 expansion (polynomial below |v| < 0.625, exp2/rcp otherwise)
rcp(v)         # 1/v, lowered to hardware reciprocal
```

### Vector ops

```text
vector_binary(op_name, a, b)
vector_add(a, b)
vector_mul(a, b)
vector_max(a, b)
vector_sum(v)                      # elementwise sum -> scalar
vector_reduce_max(v)               # elementwise max -> scalar
vector_splat(scalar, n)
vector_select(mask, a, b)
```

### GPU thread / block IDs

```text
thread_id_x()
block_id_x(), block_id_y(), block_id_z()
lane_id()                          # llvm.amdgcn.mbcnt.hi(-1, mbcnt.lo(-1, 0))
```

### Compile-time structure

```text
static_for(start, stop, step, body=lambda i: ...)   # emits no scf.for; Python-time unroll
unroll(start[, stop], step=1) -> range              # documents intentional unrolling
static_if(host_bool, body)                          # rejects SSA Value
```

### Memory: global / typed

```text
global_load(ptr, idx, dtype, align=1)
global_load_f16(ptr, idx, align=2)
global_load_bf16(ptr, idx, align=2)
global_load_f32(ptr, idx, align=4)
global_load_i32(ptr, idx, align=4)
global_load_i64(ptr, idx, align=8)
global_load_f64(ptr, idx, align=8)
global_load_fp8e4m3(ptr, idx, align=1)
masked_global_load(ptr, idx, mask, other, dtype, align=1)   # clamps false-lane idx to 0
global_store(ptr, idx, value, align=1)
global_load_vN_f16(ptr, idx, n)        # n in {2,4,8}; aligned by default
global_load_vN(ptr, idx, dtype, n, temporal_hint=TemporalHint.DEFAULT)   # 16-bit n in {2,4,6,8,16}; f32/i32 {2,3,4,8}; 8-bit {2,4,8,12,16}
global_store_vN(ptr, idx, value, n, temporal_hint=TemporalHint.DEFAULT)  # vector stores
# TemporalHint.STREAMING: semantic intent (data read/written once). Lowered today to LLVM
# `!nontemporal` (HIP: __builtin_nontemporal_load/store), and only for gfx942/gfx950
# (`nt` only = CACHE_STREAM, NOT NON_TEMPORAL); every lowerer rejects it (ValueError /
# ROCKE_ERR_VALUE) on other targets, whose cache bits differ or are unverified.
# DEFAULT records nothing. C: rocke_b_global_{load,store}_vN_ex(..., const rocke_mem_opts_t*),
# opts initialized with ROCKE_MEM_OPTS_INIT (records struct_size; see ir.h for the contract).
global_atomic_add_f32(ptr, idx, value) # used by split-K paths
```

### Memory: LDS (`tile.smem_*`)

```text
smem_alloc(elem, shape, name_hint)            # module-level addrspace(3) global
smem_addr_of(smem)                            # i64 LDS base address
smem_ptr_add(lds_addr, byte_off)              # i64 LDS address arithmetic
smem_load_f16(smem, indices)
smem_load_vN_f16(smem, *indices, n in {1,2,4,8})
smem_load_v4_f16(smem, row, col)
smem_load_vN(smem, *indices, dtype, n)        # 8/16/32/64-bit dtypes; see the docstring
smem_store_f16(smem, indices, value)
smem_store_vN_f16(smem, indices, value, n)    # ds_write_b{16,32,64,128}
smem_store_vN(smem, indices, value, n)        # n in {1,2,4,8}
```

### Memory: AMDGPU buffer resources

```text
buffer_rsrc(ptr, num_bytes)                   # llvm.amdgcn.make.buffer.rsrc.p1
                                              #   flags=0x00027000  (TYPE=2, DATA_FMT=4, NUM_FMT=4)
buffer_load_f16(rsrc, voffset, soffset)
buffer_load_vN_f16(rsrc, voffset, soffset, dwords)
buffer_store_f16(...), buffer_store_vN_f16(...)
async_buffer_load_lds(rsrc, smem, voffset, soffset, dwords[, coherency])
async_buffer_load_lds_addr(rsrc, lds_addr_i64, voffset, soffset, dwords[, coherency])
```

`async_buffer_load_lds_addr` is the lane-contiguous DMA primitive consumed by `AsyncTileLoader`. The intrinsic accepts `dwords in {1, 3, 4}` on this target (no 2-dword form). Completion uses the VMEM counter; consumers must issue `s_waitcnt(vmcnt=0)` before reading the destination LDS.

### MFMA atoms (matrix instructions)

```text
mfma_f32_16x16x16_f16(a, b, c)     # <4 x half>, <4 x half>, <4 x float>
mfma_f32_16x16x32_f16(a, b, c)     # <8 x half>, <8 x half>, <4 x float>   (gfx950 only)
mfma_f32_16x16x16_bf16(a, b, c)    # gfx950 lowers via *_1k variant with <4 x i16> operands
mfma_f32_16x16x32_bf16(a, b, c)    # <8 x bfloat>, <8 x bfloat>, <4 x float>
mfma_f32_32x32x8_f16(a, b, c)      # <4 x half>, <4 x half>, <16 x float>
mfma_f32_32x32x16_f16(a, b, c)     # <8 x half>, <8 x half>, <16 x float>  (gfx950 only)
mfma_f32_4x4x4_f16(a, b, c)        # 16 independent 4x4 matmuls per wave
mfma_f32_4x4x4_bf16(a, b, c)       # bf16 twin, lowers via *_1k variant with <4 x i16> operands
```

The shipped `MFMA_F16_ATOMS` catalog in `helpers/atoms.py` exposes the five f16 variants with full lane mapping and dispatch. See `reference/mfma_atom_catalog.md`. These MFMA atoms target the CDNA (wave64) backends. For RDNA (wave32) targets the builder also exposes WMMA matrix ops (`wmma_f32_16x16x16_f16` / `wmma_f32_16x16x16_bf16`, and the gfx12 variants) backed by `WmmaAtom` in `helpers/atoms.py`; all matrix ops route through the generic `mma()` builder method.

### Wave / cross-lane

```text
readfirstlane(v)         # llvm.amdgcn.readfirstlane.{i32,i64}; broadcast lane 0
pin_sgpr(v)              # asm volatile("" : "+s"(x)); keep v in SGPR across uses
to_sgpr_u32(v)           # pin_sgpr(readfirstlane(v))
wave_all(pred)           # i32 = 1 iff all lanes' pred != 0
wave_any(pred)           # i32 = 1 iff any lane's pred != 0
wave_ballot(pred)        # i64 mask of lanes satisfying pred
ds_bpermute(addr, data)  # llvm.amdgcn.ds.bpermute  (per-lane source-lane index in bits [7:2])
warp_shuffle_xor(v, lane_xor)   # bpermute with (lane ^ lane_xor) << 2
ds_read_tr16_b64(smem, *indices, dtype=F16)
                         # 16x16 fp16 transpose-read returning <4 x dtype> per lane
                         # exactly the v_mfma_f32_16x16x16_f16 B-operand layout
```

### Synchronization

```text
s_waitcnt(vmcnt=None, lgkmcnt=None, expcnt=None)   # gfx9/10 encoded immarg
sync()                                              # waitcnt vmcnt=0 lgkmcnt=0 + s.barrier
sync_lds_only()                                     # waitcnt lgkmcnt=0 + s.barrier
sync_half_block(...)                                # conditional barrier; dangerous if asymmetric
sched_group_barrier(mask, count, sync_id)
sched_barrier(mask)
s_setprio(priority)
```

Important encoding fact verified by the test suite: gfx950 `s_waitcnt` uses the gfx9/gfx10 layout where `vmcnt` is six bits split across `[3:0]` and `[15:14]`. Asking for `vmcnt=16` must not wrap to `vmcnt(0)`; the lowering clamps `lgkmcnt=16` to 15 (gfx950 LGKM is 4 bits).

### Structured control flow

```text
scf_for(lower, upper, step, body=lambda i: ...)
scf_for_iter(lower, upper, step, init_vars, body=lambda i, *iters: ...)   # loop-carried values
scf_if(cond)                                        # context manager
scf_yield(*values)
```

`scf_for_iter` lowers to header/body/latch/exit basic blocks with phi nodes for the induction variable and every loop-carried value. `scf_yield` records yielded operands; the latch block emits the IV increment and back-edge.

### Parameters and naming

```text
param(name, type, *, ge=, gt=, le=, lt=, eq=, multiple_of=,
      noalias=, readonly=, writeonly=, nocapture=, nonnull=, align=, dereferenceable=, addr_space=) -> Value
get_param(name) -> Value
```

Every keyword is optional and keyword-only; a misspelled one is a `TypeError`.

Pointer attributes consumed by LLVM lowering (on a pointer parameter only):

```text
noalias        -> noalias
readonly       -> readonly
writeonly      -> writeonly + nocapture
nonnull        -> nonnull
nocapture=False -> drops the default nocapture
align=N        -> align N              (N a power of two)
dereferenceable=N -> dereferenceable(N)
addr_space     -> "constant" lowers the pointer as ptr addrspace(4)
```

Verified by `test_param_metadata_lowers_to_llvm_arg_attrs` in `tests/test_rocke.py`.

Facts on an integer parameter, which the GPU trusts and a launcher built by
`KernelLauncher.from_artifact` checks on the host before each launch (no other launch path checks them;
see `runtime/compile_launch_and_manifest.md`). They emit nothing:

```text
ge / gt  -> value >= / > bound      (at most one of the two)
le / lt  -> value <= / < bound      (at most one of the two)
eq       -> value == bound          (a baked length; excludes every other word)
multiple_of=n -> value % n == 0     (an int n >= 1)
```

A bound is an int, an earlier parameter's Value, or `sum_of` / `product_of` / `quotient_of` /
`difference_of` (`rocke.core.intexpr`) over those. The declaration order is the kernel's argument
order, so a relation sits on the parameter declared last among its terms; `quotient_of` and
`difference_of` move a product or a sum to that side:

```python
M   = b.param("M",   I32, ge=1, le=1 << 20, multiple_of=64)
N   = b.param("N",   I32, ge=1, le=1 << 20)
ldc = b.param("ldc", I32, ge=N, le=1 << 20, multiple_of=8)
sb  = b.param("sb",  I32, ge=product_of(M, ldc))
```

A side with no word has the type's limit; there is no hidden default. `quotient_of` needs its
divisor's stated lower bound to be at least 1 and its dividend's at least 0. An int bound is
stored as an int; a relation as the canonical JSON of its intexpr tree
(`{"mul":[{"param":"M"},{"param":"ldc"}]}`), which every serializer carries as a string. The
builder refuses what a declaration cannot state (a word on the wrong type, two lower bounds, a
bound computed in the kernel) with a `ValueError`; both verifiers apply the same rules to
`Param.attrs`, and also refuse a relation that names a parameter declared later. The C++ builder
takes the same facts in `rocke_param_opts_t.facts` (`rocke_int_facts_t`), a relation as its JSON
text.

A C++ caller may also pass a parameter's Value as a bound (`rocke_int_bound_t.value_bound`); it is
stored as that parameter's relation.

The host checks the facts through `KernelLauncher.from_artifact`, which reads them as the kernel's
parameter contract (`rocke.runtime.parameter_contract`; see `runtime/compile_launch_and_manifest.md`).

### Values only the GPU can see: `gpu_checked_value`

```python
gpu_checked_value(value, *, ge=None, gt=None, le=None, lt=None, multiple_of=None) -> Value
```

Always emitted: no build mode drops it; a false fact fails the launch. It is for a value the host
cannot check -- one computed from a memory load or a block id -- and returns `value` carrying the
stated facts. The facts live only on the returned Value, so pass that Value on:

```python
T     = b.param("T", I32, ge=0, le=MAX_T)
start = b.gpu_checked_value(b.readfirstlane(b.global_load(cu, s, I32)), ge=0, le=T)
end   = b.gpu_checked_value(b.readfirstlane(b.global_load(cu, s1, I32)), ge=0, le=T)
seqlen = b.gpu_checked_value(b.sub(end, start), ge=0, le=T)
```

A lane whose value breaks a fact stops at the check, before anything uses the value: it stores 1
to the kernel's GPU-check word (`rocke_gpu_check_failed_<kernel>`, an i32 global in the code
object, zero at load) and returns from the kernel. A wave all of whose lanes have returned has
ended, and an ended wave does not hold the others at a workgroup barrier, so the launch completes
with no trap for any OS to handle. (The GPU tests in `tests/core/test_gpu_checked_value.py` run
on Linux on the processors its `_RUN_ON` lists and are skipped on other GPUs until they have
run there; a workgroup returning before a gfx1250 cluster barrier has not run on hardware yet.) `rocke.runtime` then fails the launch with
`GpuCheckFailed`, and the process keeps the GPU.

**A false fact fails the launch, and every output of that launch is undefined**, not only what the
returned lanes would have written. The lanes that go on can read what a returned lane never wrote
(LDS, a cross-lane read, a matrix-core operand) and compute wrong values, even wrong addresses,
from it; a store made before the check is not undone.

**Check before any cross-workgroup protocol, and in every wave that uses the value.** A wave or
workgroup that returns at a check never signals anything after it, so a kernel in which one waits
on another's flag, semaphore or counter (a stream-K fix-up, a persistent work queue, a hand-off
between waves) hangs when the one it waits on has returned. Run the check before a wave or
workgroup joins any such protocol, so that one that fails leaves before anyone waits on it. And run
it in every wave that uses the value: a wave that only receives the value from one that checked it
(through LDS, say) does not stop, and goes on to use the value or wait for the wave that left.

**How the runtime reads the word.** `rocke.runtime` notes the word at each launch it makes and
reads it, with a copy queued on the stream, at its next wait on that stream:
`Runtime.launch_blocking`, a fenced `KernelLauncher` call, `stream_sync`, `wait_stream`, `sync`,
`release_pending_for_stream` and `check_gpu_checks`. Every stream shares the one word, so when two
streams both have an unread launch of the kernel, a set word fails both their waits: it cannot say
which launch failed. The wait does not clear the word. The first launch after every noted launch
has been read clears it, queued ahead of the launch on its stream, so no failure of a noted launch
is lost between a read and a clear, and a word left set by a launch the runtime never saw is not
blamed on the next one.

**What is not checked.** A wait outside the runtime (`torch.cuda.synchronize()`, an event) reads
nothing: call `Runtime.check_gpu_checks(stream)` after it. Nothing reads the word after a graph
replay, so the runtime refuses to queue a checked kernel on a stream that is being captured
(`GpuCheckCaptureRefused`). A launch of the code object outside `rocke.runtime` is never noted, so
nothing reads the word for it and its failure is silent. That is why `hkp_pack`,
`write_artifact` and both engines' recipe launch plans refuse a kernel that holds a check.

The check does not trap. A taken trap does not let the process carry on (what it does on each
platform, and on which processors it is the simulated trap: `tile.trap` in
[op_vocabulary.md](../reference/op_vocabulary.md)).

So the check is a last line of defence for a value the host cannot see, not a way to reject input;
make bad input impossible upstream.

The words are the parameter words without `eq`; at least one is required, and exactly the stated
sides are checked. A bound is an int or one Value of the value's type whose facts are stated (a
parameter, or a Value `gpu_checked_value` returned); `sum_of`, `product_of`, `quotient_of` and
`difference_of` are host expressions and are refused. It emits one signed compare per stated side
(one unsigned compare for `0 <= v < n` with an int `n`, by `one_unsigned_compare_checks`, the rule
every emitted bound check follows: compare, never form a subtraction that can wrap), `scf.if` on
the failure holding `tile.gpu_check_failed`, and an `arith.assume_range` marker with
`by = "gpu_checked_value"`. `tile.gpu_check_failed` lowers to
`store atomic i32 1, ptr addrspace(1) @rocke_gpu_check_failed_<kernel> syncscope("agent") monotonic`
and `ret void`, ending its block like `cf.return` (HIP: `__hip_atomic_store` on a `__device__ int`
and `return;`). A per-lane value is checked per lane; a wave-uniform value (`readfirstlane`) stops
its whole wave.

It refuses, naming the fix (`rocke.core.value_sources` holds the two walks):

- a value the host already checks: a kernel parameter (state the fact on its declaration), a
  value computed only from parameters and constants, or one computed from thread ids (state
  `workgroup_size`). A value *depends on* a leaf through any operand, conditions and loop-carried
  values included; one that depends on a load or a block id is GPU-only and accepted.
- a value an unchecked load reaches through an `add`, `sub`, `mul`, `div` or `mod` on its data
  path (every operand except a select's or branch's condition and a loop's upper bound): that
  arithmetic can wrap, become poison or divide by zero before the check. Check the loaded value
  first and compute with the returned Values. A load that only feeds a compare (the binary-search
  shape) does not count.

The C++ builder is `rocke_b_gpu_checked_value(b, value, &facts)` with a `rocke_int_facts_t`,
giving the same IR and texts; it builds the marker through the internal `rocke_b_assume_range`
(`ir_internal.h`).

`rocke.core.facts.stated_facts_of(value)` reads the facts stated for a Value -- by its parameter
declaration or by the range marker that produced it, `gpu_checked_value`'s included -- and
resolves each Value bound to numbers through that Value's own facts: `ldc ge N` with `N ge 1`
gives `ldc >= 1`. It never runs the IR range walk.

## IR Printer

`core/ir_print.py::print_ir(kernel)` emits MLIR-style textual IR for inspection and manifest artifacts. A
parameter's facts print after its type: `%ldc: i32 {ge = %N, le = 1048576, multiple_of = 8}`. It is not parsed back into the compiler. The production input to `core/lower_llvm.py::lower_kernel_to_llvm` is the `KernelDef` object, not this text.

## Conservative Passes

`core/passes.py::optimize_kernel(kernel, max_iter=3)` runs:

- constant folding (integer add/sub/mul/div/mod, bit ops, compare, zext/sext, select);
- common subexpression elimination on pure ops with one result;
- dead-pure-op elimination (recursive into nested regions).

It never removes or reorders side-effecting operations, and it keeps every parameter's facts and every range
marker. `PassStats` records `constants_folded`, `common_subexpressions`, `dead_ops_removed`.

## IR Design Rules

- Keep operation names close to the hardware primitive when the primitive matters for performance.
- Put shape-specific algorithm logic in instance builders, not in helpers or core.
- Put repeated CK Tile-style tile/memory/MFMA patterns in `helpers/`.
- Keep runtime predicates as SSA values; refuse Python-bool-on-SSA.
- Prefer explicit validity predicates from `transforms.TensorDescriptor.offset` over implicit assumptions about tails.
- Preserve enough high-level operation identity that generated LLVM/ISA can be inspected against intent (see `analysis/ir.py`, `analysis/isa.py`).

## Common Pitfalls

- Calling `b.and_/or_/not_`: those names do **not** exist. The methods are `b.land`, `b.lor`, `b.lnot`.
- Asking for `async_buffer_load_lds` with `dwords=2`: unsupported on this LLVM target. Use 1, 3, or 4.
- `b.cast_to_f32` only accepts `f16` / `bf16` / `f32` inputs.
- `b.cast_f32_to(target)` only accepts `f32` input and `f16` / `bf16` / `f32` target.
- `b.sitofp_f32(v)` requires `i32` input; signed-int-to-f32 for other integer widths must be widened first.
- `b.ds_bpermute(addr, data)` requires both operands to be `i32`. For half/bf16 payloads, pack to `i32` first.
- `b.s_waitcnt(vmcnt=16)` must not wrap. The encoding spans `[3:0]` and `[15:14]`; LGKM clamps at 15 on gfx950.
- Pinning a wave-uniform value with `b.pin_sgpr` is meaningful only after `readfirstlane`. Use `b.to_sgpr_u32(v)` to combine both.
