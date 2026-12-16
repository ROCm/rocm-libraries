# The `jitkc` kernel language (jkl front end): complete reference

Source of truth: `src/front/jkl_front.cpp` (`registerAll`, `jklGenerator`) and `src/ir/ir.cpp` (type rules).
`kb/tools/check_reference.py` fails if a function, method or target fact registered there is missing here.

## Execution model

- The kernel file's `code:` block is jkl, a source-compatible subset of Lua 5.4 (`jkl.md`). It runs **once,
  at compile time**, and builds the kernel body (BIR) through the `jitkc` module. jkl `if`/`for`/`while`/`break`/functions/tables are generator logic; only
  `jitkc.if_`, `jitkc.for_`, `jitkc.while_`, `jitkc.repeat_until`, `jitkc.break_`, `jitkc.continue_` and `jitkc.ret`
  produce device control flow.
- A **device value** (`jitkc.Value`) is an SSA value in the kernel. jkl numbers and booleans are compile-time
  constants; they become device constants when they meet a device value.
- The sandbox has `base` (without `dofile`, `loadfile`, `load`, `require`, `collectgarbage`), `table`,
  `string` (without the pattern functions `find`, `match`, `gmatch`, `gsub`, which can backtrack for
  hours) and `math` (without `random`, `randomseed`). No `io`, `os`, `package` or `debug`.
- Compile-time budget (deterministic, so a kernel that fits always fits): 50 million operations,
  256 MB of kernel-code memory, vectors of at most 64 lanes, and a BIR op cap of **262,144 ops**. Every compile
  (C API, jitkc, AOT builds) runs in the compile worker, where it is also bounded by a deadline (120 s) and a
  memory cap (4 GiB): those two are the real bounds. Identical constants are one op. LLVM's time grows faster
  than linearly with size and depends on the code's shape (unrolled fma code: ~30 s at 60k ops, ~90 s at
  120k), so above 32,768 ops a successful compile carries a `large kernel` warning; unroll less, or use
  `jitkc.for_` for device loops.
  `jitkc.var` storage is checked against the per-lane private (scratch) segment the hardware can address
  (131,056 B on gfx9 wave64, 262,112 / 262,136 B on gfx10 / gfx11 wave32, 2,097,144 B on gfx12 and gfx1250):
  beyond it, an error. Above one register file per lane (1 KiB wave32, 2 KiB wave64 CDNA) it is a warning
  only, since declared storage is not live registers.
- After code generation every artifact's metadata reports `resources` (VGPR/AGPR/SGPR counts, VGPR/SGPR
  spill counts, `scratch_bytes` per lane, LDS). A private segment beyond the per-lane limit is an error
  (the code object could not launch); more than 1 KiB of scratch per lane (spills) is a warning. Warnings
  go to the metadata's `warnings` array, jitkc's JSON (`warnings`) and the log callback.
  `print(...)` writes to **stderr**, prefixed with the kernel line (`[gemm.jitkc:42] tile 16`), so jitkc's
  JSON on stdout stays intact.
- The first builder error stops the generator; the diagnostic carries `<file>.jitkc:<line>` and a jkl traceback.
  Every BIR op and value records the kernel line that built it, so verifier errors are located too: an
  escaping value reports `<file>.jitkc:<use line>: value %15 (defined at <file>.jitkc:<def line>) is used by ...`.

## Globals

| Name | What it is |
|---|---|
| each descriptor param, e.g. `x`, `n`; each field of a by-value struct param (descriptor `"type": "struct"`, `fields`) by its field name; `host_only` params are not visible | a device value of the param's type (`ptr<...>` or a scalar). Type templates are already expanded with the knob values. |
| fusion params (when a fusion request adds them) | device values, same as params. |
| `knob` | table of knob values: jkl integer, boolean or string (enum). Read it, never write it. |
| `target` | table of target facts: `name` (e.g. `"gfx1151"`), `wave_size`, `lds_bytes` (per-workgroup LDS limit), `is_rdna`, `is_cdna`, `has_wmma`, `has_mfma`, `gfx_major` (ISA generation 9/10/11/12), `wmma_layout` (`"gfx11"`, `"gfx12"`, `"gfx1250"`, or `""` without WMMA: the WMMA operand types and lane layout), `buffer_rsrc_word3` (flags word of a raw buffer resource: `0x00027000` on gfx9, `0x31014000` on gfx10.3+; `jitkc.buffer` and std.buffer use it). They come from an explicit table (below); an unknown target fails every compile/check with `unknown target 'X' (known: ...)`. |
| `jitkc` | the builder module below. |

## Targets

`src/desc/descriptor.cpp` (`TARGETS`); also returned by the C API `jitkcTargetFactsJson(target)`.
A `:feature` suffix (`gfx90a:xnack-`) is ignored for the table lookup (`target.name` is the processor), but not by
code generation: the features reach the backend (module flags on LLVM 24, subtarget features on older LLVM) and
change the code and the code object's e_flags (`gpu/cdna-common.md`, Target ID). A bare processor compiles for
xnack "any".

| Target | `wave_size` | `lds_bytes` | `has_wmma` | `has_mfma` | `is_rdna` | `is_cdna` | `gfx_major` | `wmma_layout` |
|---|---|---|---|---|---|---|---|---|
| gfx906 | 64 | 65536 | no | **no** | no | **no** (GCN5) | 9 | `""` |
| gfx908, gfx90a, gfx942, gfx9-4-generic | 64 | 65536 | no | yes | no | yes | 9 | `""` |
| gfx950 | 64 | 163840 | no | yes | no | yes | 9 | `""` |
| gfx1030-gfx1036 | 32 | 65536 | **no** | no | yes | no | 10 | `""` |
| gfx1100-gfx1103, gfx1150-gfx1153, gfx11-generic | 32 | 65536 | yes | no | yes | no | 11 | `"gfx11"` |
| gfx1200, gfx1201, gfx12-generic | 32 | 65536 | yes | no | yes | no | 12 | `"gfx12"` |
| gfx1250 | 32 | 327680 | yes | no | **no** | **no** | 12 | `"gfx1250"` |

`is_cdna` is the gfx9 CDNA ISA family (wave64, MFMA, AGPRs) and `is_rdna` the consumer RDNA family (gfx10-gfx12).
gfx1250 is neither: a datacenter GPU (MI455X class) from the converging RDNA / CDNA line, not a continuation of
gfx942 / gfx950. Its ISA heritage is gfx12 (wave32, WMMA, gfx12-style waits), so gfx12 code paths are the natural
starting point; its resources are datacenter-scale (320 KiB LDS, up to 1024 VGPRs a wave, CUs not WGPs), so no
consumer-RDNA sizing rule may reach it. Key a gfx1250 rule on `wmma_layout == "gfx1250"`, `wave_size`, `lds_bytes`
or the `std.target` facts (kb/gpu/gfx1250.md).

Register-file facts, for occupancy as a constraint (LLVM's occupancy model, measured with clang 23; gfx1250 is
the model only). Waves per SIMD at `v` registers per lane are `min(max_waves, vgpr_file / align_up(v,
vgpr_granule))`, where `v` counts AGPRs too when `agpr` is `"unified"`. `sgpr_full_occupancy` is the largest
code-object SGPR count (`resources.sgpr`) that keeps `max_waves`; RDNA SGPRs never cost a wave (106 = all).

| Target | `vgpr_file` | `vgpr_granule` | `max_waves` | `agpr` | `sgpr_full_occupancy` |
|---|---|---|---|---|---|
| gfx906 | 256 | 4 | 10 | `"none"` | 64 |
| gfx908 | 256 | 4 | 10 | `"separate"` (a second file of 256) | 64 |
| gfx90a, gfx942, gfx950, gfx9-4-generic | 512 | 8 | 8 | `"unified"` | 80 |
| gfx1030-gfx1036, gfx1102, gfx1103, gfx1150, gfx1152, gfx1153, gfx11-generic, gfx1250 | 1024 | 16 | 16 | `"none"` | 106 |
| gfx1100, gfx1101, gfx1151, gfx1200, gfx1201, gfx12-generic | 1536 | 24 | 16 | `"none"` | 106 |

For example `"constraints": ["target.vgpr_file / align_up(acc + 40, target.vgpr_granule) >= 4"]` keeps four waves
per SIMD for a tile whose accumulators take `acc` registers beside about 40 others. gfx11-generic compiles against
the 1,024 file, so a generic RDNA3 object gets fewer waves than a gfx1100/1101/1151 one at the same count.

gfx9-4-generic (one object for gfx942 and gfx950) has gfx942's LDS and only the instructions both have.
Each target also has a minimum LLVM (`min_llvm` in `jitkcTargetFactsJson`: 20, gfx1250 22); an older
code generator refuses the target as unsupported instead of failing in instruction selection.
Key kernel paths on `has_wmma` / `has_mfma` / `wave_size`, not on `is_rdna` (gfx1250 is wave32 WMMA but not RDNA).
`has_packed_fp32` is LLVM's packed-fp32-ops feature: gfx90a, gfx942, gfx950, gfx9-4-generic and gfx1250 issue two f32
FMAs (or multiplies, or adds) as one `v_pk_fma_f32` on a 64-bit register pair; `jitkc.fma` on `vec<f32,2>` selects
to it. On other targets the same `vec<f32,2>` FMA is two scalar FMAs. A hot loop of independent f32 FMAs that share
an operand (a VALU convolution's accumulators) pairs them explicitly on these targets rather than relying on LLVM's
SLP vectorizer, which packs only some of them (conv_group_valu_wrw on gfx90a: 1010 FMA instructions in the main loop
for 1152 FMAs, 576 when paired by hand). `tests/unit/check_target_packed_fp32.py` checks the fact against LLVM on
every table target.
`has_wmma` does not mean one WMMA layout: gfx11 and gfx12 differ in intrinsic operand types and in the lane
layout (`wmma_layout`; kb/gpu/matrix-instructions.md). A gfx11-layout kernel compiled for gfx1201 dies in the
LLVM backend (`LLVM ERROR: Cannot select: intrinsic %llvm.amdgcn.wmma.f32.16x16x16.f16`), which aborts the
host process: constrain on `target.wmma_layout == "gfx11"` or branch on it.
LDS over `lds_bytes` (static `jitkc.lds` plus the descriptor's `launch.dynamic_lds`) is rejected as
`JITKC_STATUS_UNSUPPORTED` with `resource limit: LDS: ...`: at compile time for static LDS and for dynamic
LDS that depends only on knobs, at `jitkcArtifactLaunchDims` for dynamic LDS that depends on params.

## Types

Written as strings: scalars `i1 i8 i16 i32 i64 f16 bf16 f32 f64`; vectors `vec<f16,8>`; pointers
`ptr<f32,global>`, `ptr<f16,lds>`, `ptr<f32,constant>`, `ptr<f32,private>`, `ptr<i8,buffer>` (a buffer resource, from `jitkc.buffer`). Integer `/`, `//`, `%`, `>>`
and comparisons are **signed** unless you use the unsigned forms (`jitkc.udiv`, `jitkc.urem`, `jitkc.ushr`,
`:ult` `:ule` `:ugt` `:uge`); float `ne` is unordered-or-not-equal, other float comparisons are ordered.

## Operators on device values

| jkl syntax | Meaning |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b`, `a % b`, `-a` | add, sub, mul, div (int: signed, truncating), rem (signed), neg. Both operands need the same type; a jkl number takes the other operand's type (also for vectors: `v * 2.0` splats). A **device** scalar does not broadcast: `vec<f32,8> - mean` with `mean : f32` fails with `sub: operand types differ (vec<f32,8> vs f32)`; write `v - jitkc.splat(mean, 8)`. Float `/` is IEEE-exact (`v_div_scale`/`v_div_fmas`/`v_div_fixup` on gfx11): multiply by a hoisted reciprocal in hot loops. i32 / i64 `+ - *` and `-a` are C's signed arithmetic: they carry LLVM `nsw`, so an overflow is poison; build code that relies on wraparound in `jitkc.ir_flags("wrap", fn)` (unlike arithmetic on jkl numbers, which wraps). |
| `a // b` | integer device values only: the same signed division as `/`, **truncating toward zero** (`-7 // 2` is `-3` on the device, unlike jkl's floor `-4` on numbers). On float device values it is an error (use `/`, then `jitkc.floor`). |
| `a & b`, `a \| b`, `a ~ b`, `a << b`, `a >> b` | and, or, xor, shl, arithmetic shr. Integers only. Logical shr: `jitkc.ushr`. |
| `p[i]` | load `p`'s element type at element index `i` (pointer + `i` elements). |
| `p[i] = v` | store; a scalar `v` of another type is converted to the element type. |
| `tostring(v)` | `<%id : type>`; for debugging the generator. |
| **raise an error** | `<`, `<=`, `>`, `>=`, and `==`/`~=` between two device values: jkl requires a boolean result, so they fail at the kernel line with "use a:lt(b)" / "use a:eq(b)". `..`, `#` are not available. |
| **silent, cannot be caught** | `v == 3` (device value vs jkl number) is always `false`, and `v == v` always `true`: jkl never consults the metamethod there. A device value in a jkl `if v then` is always true. |

## Methods (`v:name(...)`)

| Method | Meaning |
|---|---|
| `v:type()` | the type as a jkl string, e.g. `"vec<f16,8>"` |
| `v:cast(T)` | numeric conversion (float↔float, float↔int signed, int width change signed; `i1`→float is unsigned; int→`i1` is `!= 0`). Lane counts must match. |
| `v:ucast(T)` | unsigned numeric conversion: `zext`/`trunc` between integers, `uitofp`, `fptoui` (lane counts must match; float to float is `cast`). |
| `v:bitcast(T)` | same-size reinterpretation (e.g. `vec<bf16,16>` → `vec<i16,16>`). A pointer reinterprets to a pointer of another element type in the same address space (`p:bitcast("ptr<i16,global>")`), or to `i64` (its address: null tests). An `i64` (any address space) or `i32` (`lds`, `private`) reinterprets to a pointer (`inttoptr`, e.g. an LDS address computed as an integer); `jitkc.select` on two pointers works. |
| `v:trunc(T)` | integer truncation to a narrower integer of equal lane count, keeping the low bits (LLVM `trunc`; to `i1` the lowest bit, where `v:cast("i1")` is `v != 0`). |
| `p:at(i)` | pointer arithmetic: `p` + `i` elements |
| `p:gep(T, i, j, ...)` | LLVM's multi-index `getelementptr T, p, i, j, ...` over an aggregate type `T`: nested arrays of a scalar or vector, at most 8 levels (`"[64 x [72 x f16]]"`, `"[1 x [8192 x bf16]]"`, `"vec<f32,4>"`, `"f16"`). The first index steps over whole `T` objects, each further one descends a level (a padded LDS tile: `lds:gep("[64 x [72 x f16]]", 0, r, c)`). Numbers are `i32` indices. Returns a pointer to `T`'s innermost scalar in `p`'s space. Wrap in `jitkc.ir_flags("inbounds")` (and `"nuw"`) for the GEP's no-wrap flags. The same address as flattened `p:at` arithmetic, but a different IR shape, and the shape reaches the ISA: a port that must reproduce an original emitted as multi-index GEPs uses this form. |
| `p:load(i [, T [, align \| opts]])` | load at element `i`. `T` may be a vector of the pointee (`"vec<f16,8>"`) for a wide load. `align` in bytes (default: natural alignment of `T`). On a buffer resource (`jitkc.buffer`): `buf:load(byte_offset, T)`, `T` required, 16-128 bits; past the records it reads 0 (no cache-policy bits: a load or store with a cache policy goes through std.buffer, whose `policy` = `"stream"` / `"coherent"` sets the bits LLVM gives the `md = "nontemporal"` / relaxed agent-scope forms below, per generation from std.target `cache_policy`; `kb/gpu/cdna-common.md` §Cache policy). With an options table `{order =, scope =, md =, align =}` (memory model): `order` makes it an **atomic load** (`"relaxed"`, `"acquire"`, `"seq_cst"`; scope `"wave"`, `"workgroup"`, `"agent"` (default), `"system"`, `"cluster"` on gfx1250) of one 8-64-bit scalar, e.g. a flag `flag:load(0, "i32", {order = "acquire", scope = "agent"})`; `md = "invariant_load"` (`!invariant.load`), `"last_use"` (`!amdgpu.last.use`, gfx12 and gfx1250) or `"nontemporal"` (`!nontemporal`, streaming: the cache-policy hint plain global loads/stores have; LLVM sets the target's `nt`/`slc` bits) on a plain load. `range = {lo, hi}` (integer scalar loads): the value lies in [lo, hi] (LLVM `!range`; a violation is undefined), e.g. an expert id from a device-side table. |
| `p:store(i, v [, align \| opts])` | store `v` at element `i`; `v` may be a vector of the pointee. On a buffer resource: `buf:store(byte_offset, v)`; past the records it is dropped. Options `{order =, scope =, align =, md = "nontemporal"}`: with `order` an **atomic store** (`"relaxed"`, `"release"`, `"seq_cst"`), e.g. `flag:store(0, 1, {order = "release", scope = "agent"})`. |
| `v:extract(k)` | lane `k` (jkl integer) of a vector |
| `v:insert(k, s)` | copy of `v` with lane `k` replaced by `s` |
| `a:lt(b)`, `a:le(b)`, `a:gt(b)`, `a:ge(b)`, `a:eq(b)`, `a:ne(b)` | comparisons → `i1` (vector operands → vector of `i1`); signed for integers |
| `a:ult(b)`, `a:ule(b)`, `a:ugt(b)`, `a:uge(b)` | unsigned integer comparisons → `i1` (error on floats) |

## `jitkc` functions

| Function | Meaning |
|---|---|
| `jitkc.const(T, x)` | constant of type `T` |
| `jitkc.thread_id([d])` | workitem id in dimension `d` (0-2, default 0), `i32` |
| `jitkc.block_id([d])` | workgroup id, `i32` |
| `jitkc.block_size([d])` | workgroup size from the descriptor's `launch.workgroup`, as a **jkl integer** |
| `jitkc.global_id([d])` | `block_id(d) * block_size(d) + thread_id(d)`, `i32` |
| `jitkc.sqrt rsqrt exp exp2 log log2 floor ceil` (x) | float math (scalars or vectors). On gfx1151 f32 `rsqrt` compiles to an accurate sqrt plus an IEEE divide (~30 instructions; fine once per row, costly per element); `exp2` is `v_exp_f32` plus a denormal-range fixup (`v_cmp` against -126, 2 `v_cndmask`, `v_ldexp`: ~4 extra VALU per element). For the raw instruction see the intrinsic table below. |
| `jitkc.abs(x)` | float or integer absolute value |
| `jitkc.min(a, b)`, `jitkc.max(a, b)` | float: minnum/maxnum; integer: signed |
| `jitkc.umin(a, b)`, `jitkc.umax(a, b)` | unsigned integer min / max (`llvm.umin` / `llvm.umax`) |
| `jitkc.param_facts(mode)` | `"assume"`: the descriptor's facts on integer params become IR facts (`p >= c` / `p <= c` / `p > c` / `p < c` as a `range` attribute, `p % m == 0` as `llvm.assume`), so LLVM may drop checks and widen indices; `"off"` (default) keeps them host-side checks only. A launch that skips `jitkcArtifactCheckArgs` and violates a fact is then undefined. |
| `jitkc.fma(a, b, c)` | fused multiply-add, one float type (scalar or vector). Exactly one rounding per call, on every target: it never carries `contract`, even inside a `fast_math` scope that sets it, so the backend cannot fuse two calls further (AMDGPU folds `fma(ext a.lo, ext b.lo, fma(ext a.hi, ext b.hi, c))` over f16-extended operands into `v_dot2c_f32_f16` on gfx942 / gfx950 but not gfx90a, which would give other bits per family). For a dot product with the hardware instruction, call `llvm.amdgcn.fdot2` explicitly (std.target `has_fdot2`). Other flags of the scope (reassoc, nnan, ...) still apply |
| `jitkc.select(c, a, b)` | `c ? a : b`; `c` is `i1` (or a vector of `i1` for vectors); `a`, `b` may be pointers of one type |
| `jitkc.fcmp(pred, a, b)` | float compare with any LLVM predicate: `oeq one olt ole ogt oge ord uno ueq une ult ule ugt uge` (`ord`/`uno`: neither / either operand NaN; `u*`: true when unordered). `a:lt(b)` etc. are `olt ole ogt oge oeq une`. |
| `jitkc.shuffle(a, b, {lanes})` | LLVM `shufflevector` of two vectors of one type: lane `k < n` takes `a[k]`, `n <= k < 2n` takes `b[k-n]`, `-1` is a poison lane; the result has one lane per mask entry (2..64). |
| `jitkc.concat(a, b)` | the lanes of `a` then `b` (`vec<T,2n>`, one `shufflevector`) |
| `jitkc.asm(text, constraints, T, args... [, {side_effects = true}])` | inline assembly (LLVM inline asm, AT&T dialect): `T` `"void"` or the result type (scalar, vector or pointer); `constraints` as LLVM's: outputs first (`"=v"`, `"=s"`), then inputs (`"v"`, `"s"`, `"0"` ties to output 0), clobbers (`"~{memory}"`). The target's assembler checks the text: an instruction the target lacks is a diagnostic. Bypasses the intrinsic table: prefer `jitkc.intrinsic`; use for instructions LLVM has no intrinsic for (`s_waitcnt_vscnt`, `ds_read_b64_tr_b8` text) and `jitkc.asm("", "~{memory}", "void")` (a compiler memory barrier, except for memory LLVM knows the statement cannot reach: a `noalias` parameter's, unless the statement takes that pointer or its buffer resource as an operand, `jitkc.asm("", "s,~{memory}", "void", p, {side_effects = true})`; pitfalls row 46). |
| `jitkc.asm(text, constraints, {T1, T2, ...}, args... [, opts])` → results | inline assembly with **several outputs**: one result type per output constraint, returned as jkl multiple results in output order (LLVM: a struct return type, one `extractvalue` each), e.g. `local d0, d1 = jitkc.asm(text, "=a,=a,0,1,v,v", {"vec<f32,4>", "vec<f32,4>"}, c0, c1, a, b)` (a cluster of MFMAs accumulating in AGPRs). Up to 64 results; a one-entry table gives one plain result. The constraints are checked for every `jitkc.asm` as LLVM verifies them: outputs (`"=..."`, early-clobber `"=&v"`; `"=*"` is an indirect output taking a pointer argument), then inputs, then clobbers; one output per result type, one input per argument; a tied input (`"1"`) names an earlier output and has its type; no `"+"` (write an output and a tied input). A mismatch is a diagnostic naming the constraint. |
| `jitkc.alias_domain([name])`, `jitkc.alias_scope(domain [, name])` | scoped-noalias metadata handles: a domain and its scopes (LLVM `distinct` metadata nodes). |
| `jitkc.alias({scope = {s...}, noalias = {s...}}, fn)` | runs `fn` with `!alias.scope` / `!noalias` on every load, store, atomic and intrinsic call it builds (returns `fn`'s results): a promise that accesses in `scope` do not alias accesses of the `noalias` scopes, so LLVM may reorder them and skip waits between them (e.g. a `ds_read` and an in-flight buffer->LDS DMA of another tile in a pipelined convolution). A violated promise is undefined behavior. |
| `jitkc.cast(v, T)`, `jitkc.bitcast(v, T)` | same as the methods |
| `jitkc.splat(s, n)` | `vec<T,n>` with every lane `s`. A jkl number becomes `i32` (integer) or `f32` (float), so write `jitkc.splat(jitkc.const("f16", 0), 8)` for other types. |
| `jitkc.vec(a, b, ...)` | vector from scalars of one type |
| `jitkc.and_(a, b)`, `jitkc.or_(a, b)`, `jitkc.not_(a)` | logical/bitwise on `i1` or integers |
| `jitkc.lt le gt ge eq ne` (a, b) | comparison functions; same as the methods |
| `jitkc.ult ule ugt uge` (a, b) | unsigned comparison functions; same as the methods |
| `jitkc.udiv(a, b)`, `jitkc.urem(a, b)`, `jitkc.ushr(a, b)` | unsigned integer division, remainder and logical shift right (BIR `udiv`, `urem`, `ushr`) |
| `jitkc.lds(T, count [, {name = "x"}])` | static LDS array of `count` scalars of `T` → `ptr<T,lds>`, 16-byte aligned. Each call is a separate allocation. **Allowed anywhere** (also inside `jitkc.if_` / `jitkc.for_` bodies and `jitkc.func` bodies): the array is static either way; where the call sits only decides when the jkl code runs. Its LLVM symbol is `__jitkc_lds_<n>` with `n` the allocation index among unnamed arrays, or `__jitkc_lds_<name>` for a named one (identifier, unique per kernel): never the BIR op id, so moving an allocation does not change the code object (LLVM lays LDS out by alignment, size, then name). The value is usable everywhere, including device functions. For a tile whose bank conflicts matter, `std.lds` `layout{..., swizzle = "auto"}` derives the pad or XOR swizzle from the target's LDS model (`kb/skills/jitkc-lds-banks/SKILL.md`). |
| `jitkc.barrier([scope])` | workgroup barrier with release/acquire fences. `"all"` (default) orders every address space (on gfx11 this adds `buffer_gl0_inv`); `"lds"` orders only LDS. `"lds_nowait"`: `s_barrier` after an LDS-only wait (`lgkmcnt` / `dscnt`), with compiler memory barriers on both sides and no fences: buffer/global->LDS DMA stays in flight across it (CK Tile's `block_sync_lds`). LLVM still waits for in-flight DMA before an LDS read it cannot prove disjoint: DMA into a separate `jitkc.lds` array keeps the reads of the other array free (tests/mm `dma_nowait`). Without the back-off barrier (gfx906, gfx908) the hardware itself drains every counter at `s_barrier`. `"wave"` orders one wave's memory ops across its lanes (LDS hand-off inside a wave): wavefront-scope fences around `wave.barrier`, no `s_barrier`. |
| `jitkc.atomic_add(p, v)` | relaxed (monotonic) agent-scope atomic add at `p` (use `p:at(i)`); returns the old value; float or int. Same as `jitkc.atomic("add", p, v)`. |
| `jitkc.atomic(op, p, v [, opts])` | atomic read-modify-write at `p` (global or LDS; `p:at(i)`), returns the old value. `op`: `"add"`, `"sub"`, `"and"`, `"or"`, `"xor"`, `"xchg"`, `"max"`, `"min"` (signed), `"umax"`, `"umin"`; on float values `add`/`sub`/`max`/`min` are the float operations (`fadd`, `fsub`, `fmax`, `fmin` also accepted). Types: `i32`/`i64` for the integer ops; `f16`/`bf16`/`f32`/`f64` for the float ops; `vec<f16,2>` / `vec<bf16,2>` for `add` only, on targets with the packed instruction (global f16: gfx90a, gfx942, gfx950, gfx12, gfx1250; global bf16 and LDS: gfx942, gfx950, gfx12, gfx1250; elsewhere a diagnostic). `opts = {order = "relaxed" \| "acquire" \| "release" \| "acq_rel" \| "seq_cst", scope = "wave" \| "workgroup" \| "agent" \| "system" \| "cluster", md = {...}}`, defaults relaxed / agent. `md`: `"no_fine_grained"` (`!amdgpu.no.fine.grained.memory`), `"no_remote"` (`!amdgpu.no.remote.memory`), `"ignore_denormal"` (`!amdgpu.ignore.denormal.mode`; on LLVM 24 `!atomic.ignore.denormal.mode`; float ops): promises about the memory the atomic touches that let the backend use the native instruction instead of a CAS loop (f32 add on gfx90a and gfx11, integer max/min/and/or/xor at agent scope on gfx11). An unknown option key is an error. |
| `jitkc.atomic_cas(p, expected, desired [, opts])` | compare-and-swap (LLVM `cmpxchg`) of an `i32` / `i64` at `p`; returns `old, success` (`i1`). `opts` as `jitkc.atomic` plus `fail_order` (`"relaxed"`, `"acquire"`, `"seq_cst"`; default: the strongest `order` allows) and `weak = true`. Compare floats as their bits. |
| `jitkc.fence([order [, scope]])` | memory fence (LLVM `fence syncscope(scope) order`); `order` `"acquire"`, `"release"`, `"acq_rel"` (default), `"seq_cst"`; scope as `jitkc.atomic` (default `"agent"`). A relaxed fence is refused. |
| `jitkc.repeat_until(fn)` | device do-while loop: `fn()` runs, then the loop is left when the `i1` it returns is true (`br i1 done, exit, body`). For spin waits: `jitkc.repeat_until(function() return flag:load(0, "i32", {order = "acquire", scope = "agent"}):eq(1) end)`. The body may build any ops; values it defines stay inside it. `jitkc.break_` / `jitkc.continue_` in its body are a diagnostic (its exit is the body's result): use `jitkc.while_`. |
| `jitkc.wait{vm = n, lgkm = n, exp = n, vs = n}` | wait until at most `n` operations of each named counter are outstanding (an absent counter is not waited on), in the target generation's form: one `s_waitcnt` on gfx9 / gfx10 / gfx11 (their different field layouts), the split `s_wait_loadcnt` / `storecnt` / `dscnt` + `kmcnt` / `expcnt` on gfx12 and gfx1250 (`kmcnt` holds 5 bits: an `lgkm` above 31 waits for 31 there). `vm` vector-memory loads (and buffer/global->LDS DMA), `vs` vector-memory stores (`s_waitcnt_vscnt` on gfx10/11, part of `vm` on gfx9), `lgkm` LDS / scalar memory, `exp` exports. |
| `jitkc.var(T [, init])` | mutable private variable (promoted to registers) with `:get()` / `:set(v)`; `T` scalar or vector. Carries values out of `if_` bodies and across loop iterations; for loop state, `jitkc.for_`'s iter_args are the explicit form. Declared storage is not live registers: every var is promoted to SSA values (no dynamic indexing exists), so only what is live at once needs registers. Storage above one register file per lane (1 KiB wave32, 2 KiB wave64 CDNA) is a **warning**; the hard limit is the per-lane scratch the hardware can address (see Limits). |
| `jitkc.if_(c, then_fn [, else_fn])` | device `if`; the bodies are jkl functions taking no arguments |
| `jitkc.if_(c, then_fn, else_fn)` → results | an **if with results** (as MLIR's `scf.if`; the counterpart of `jitkc.for_`'s iter_args): when the bodies return device values, both return the same number, pairwise of one type, and the call returns one value per pair: `local m, k = jitkc.if_(c, function() return a, i end, function() return b, j end)`. A number (or boolean) returned by one body takes the other body's value type; a number in both is a diagnostic (no type: `jitkc.const(T, v)`). Each result is one merge phi in the `if.end` block, created in return order (the order reaches register allocation and the binary, as for iter_args; a `jitkc.var` leaves it to SROA). A count or type mismatch, or results without an else body, is a diagnostic naming the `if_` line and both bodies' lines. Bodies that return nothing give a plain `if`. A body that ends in `jitkc.break_` / `jitkc.continue_` returns nothing and the other body's values are the results: `local v = jitkc.if_(x:gt(t), function() jitkc.break_(s) end, function() return x end)` (a number there has no type: a diagnostic). Prefer it over `jitkc.var` for values that leave an `if`. |
| `jitkc.for_(lo, hi, step, fn)` | device loop `for (i = lo; i < hi; i += step)`, signed compare, test at the top; `fn(i)` gets the induction variable. Numbers take the type of the first device operand (default `i32`). |
| `jitkc.for_(lo, hi, step, fn, {unroll = u})`, `jitkc.for_(lo, hi, step, {init...}, fn, {unroll = u})` | the loop with an **unroll request**, as clang's loop pragmas, lowered to `llvm.loop` metadata on the back edge: `u = n` (2..1024) is `#pragma unroll n` (`llvm.loop.unroll.count`: n copies a trip, LLVM adds the remainder when n does not divide a constant or runtime trip count); `u = 1` or `false` is `#pragma nounroll` (`llvm.loop.unroll.disable`: the body stays one copy a trip at every trip count, also a constant one); `u = "full"` is `#pragma unroll` (`llvm.loop.unroll.full`: unrolled in full when the trip count is a constant, else ignored). No option: LLVM decides (a small constant trip count is unrolled in full, a larger one in part). It controls unrolling only: the loop vectorizer may still widen a vectorizable body (one with no calls, asm or barriers). Use it to stop or limit unrolling instead of hiding a constant bound behind `jitkc.opaque` (the count stays visible; an opaque bound has other effects, see `jitkc.opaque`) and to keep an original's `#pragma unroll n` (a jkl `for` copying the body by hand is the alternative when the copies differ). BIR prints `for ... unroll(n)` / `unroll(full)`. |
| `jitkc.for_(lo, hi, step, {init...}, fn)` | the same loop with **explicit loop-carried values** (iter_args, as MLIR's `scf.for`): `fn(i, c1, c2, ...)` gets the current carried values and **returns the next ones** (same count and types as the inits, in order); the call returns the values after the last iteration (the inits if the loop runs zero times): `local s, m = jitkc.for_(0, n, 1, {s0, m0}, function(i, s, m) return s + x[i], jitkc.max(m, x[i]) end)`. Inits are device values (a number has no type: `jitkc.const(T, v)`); a number returned by the body takes its carried value's type. Each carried value is one header phi, created in the init table's order right after the induction variable's, so the author controls the phi order (it reaches register allocation and the binary). A count or type mismatch is a diagnostic naming the loop line and the body's lines. Prefer it over `jitkc.var` for accumulators: no memory form, no SROA reconstruction, deterministic phi order. |
| `jitkc.while_(cond_fn, body_fn)` | device loop with the test at the top: `cond_fn()` returns the `i1` condition (a jkl boolean is a constant) and may build code (it runs before every iteration; values it builds stay inside it, so the body recomputes what it needs or the loop carries it); while it is true, `body_fn()` runs. Uniform conditions (built from params, constants, `jitkc.uniform` values) give scalar branches; a lane-dependent condition runs the loop under an exec mask until no lane is active (pitfalls.md, divergence rows). |
| `jitkc.while_({init...}, cond_fn, body_fn)` → results | the same loop with **explicit carried values** (as MLIR's `scf.while`; `jitkc.for_`'s iter_args): `cond_fn(c1, c2, ...)` and `body_fn(c1, c2, ...)` get the current values; the body **returns the next ones** (same count and types, in init order); the call returns the values after the loop: the current values when the condition fails (the inits if it fails at once), or a `jitkc.break_`'s values: `local v, n = jitkc.while_({x0, jitkc.const("i32", 0)}, function(v, n) return v:ne(1) end, function(v, n) return jitkc.select((v % 2):eq(0), v // 2, v * 3 + 1), n + 1 end)`. Inits are device values; a number (or boolean) returned by the body takes its carried value's type. Each carried value is one header phi, created in the init table's order. A count or type mismatch is a diagnostic naming the loop line and the body's lines; a condition that is not one `i1` names the condition's lines. |
| `jitkc.break_(v...)` | leaves the innermost enclosing `jitkc.for_` / `jitkc.while_` body, also from inside `jitkc.if_` bodies in it (never an outer loop). In a loop with carried values it passes **the loop's results**, one per carried value in init order (numbers and booleans take the carried value's type); without carried values it takes none. A count or type mismatch is a diagnostic naming the `break_` line and the loop's line. The exit ends the body: **any device code after it in the same body is a diagnostic** (`code after jitkc.break_ ... is unreachable`; make an exit conditional with `jitkc.if_`), and a body that ends in it returns nothing. A diagnostic outside a device loop, inside a `jitkc.func` body that has no loop of its own (an exit never leaves a device function), in a `jitkc.repeat_until` body and in a `while_` condition. Lowering: a branch to the loop's exit block, whose phis merge the test's exit with every `break_`. |
| `jitkc.continue_(v...)` | starts the next iteration of the innermost enclosing `jitkc.for_` / `jitkc.while_` (the same rules as `break_`): in a loop with carried values it passes **the next iteration's values**. In a `for_` the induction variable still steps (a `for.latch` block merges every `continue_` with the body's end, then steps); in a `while_` it branches to the test. |
| `jitkc.ret()` | return from the kernel (may sit inside `if_`) |
| `jitkc.intrinsic(name, T, args...)` | call an LLVM intrinsic by its full overloaded name (must start with `llvm.`) with result type `T` (`"void"` for none). jkl integers become `i32`, booleans `i1`. Returns nothing for `void`. This is the escape hatch for one-off hardware instructions (WMMA/MFMA, `sched.barrier`, `readfirstlane`, DPP, permlane...). The name must be a real LLVM intrinsic, and an `llvm.amdgcn.*` one must be listed, with the targets it exists on, in `src/core/intrinsics.cpp`: LLVM does not check that a target has an AMDGPU instruction and aborts or crashes when it does not. A missing row is a one-line compiler change; `python3 tests/robust/fuzz.py <build> --intrinsic-matrix` checks it on every target. Some rows also check constant operands: `s.setreg` may only write the (field, target) pairs listed in `SETREG` (today `hwreg(HW_REG_MODE, 8, 1)`, DX10_CLAMP, on CDNA, and `hwreg(HW_REG_MODE, 24, 1)` on gfx1250), and `raw.ptr.buffer.load.lds` takes a constant byte size of 1, 2 or 4 (12 or 16 on gfx950). If the toolchain's LLVM changed the intrinsic's overloads (LLVM 24: `make.buffer.rsrc.p8.p1` became `.p8.p1.i64`), the bitcode round trip after emission remangles the name, so the kernel's spelling keeps working; the same round trip applies LLVM's upgrades of changed signatures that LLVM provides (LLVM 24: `asyncmark` and `wait.asyncmark` gained an operand, the gfx1250 16x16x32 f16/bf16 WMMA dropped its two negate operands), so the LLVM 23 form keeps working on LLVM 24. A signature change LLVM does not upgrade (LLVM 24: the named-barrier intrinsics `s.barrier.init`/`join`/`signal.var`/`s.wakeup.barrier` take a `ptr addrspace(15)`) is a verifier diagnostic. A struct result is written `"{i32,i32}"` (two or more fields of one scalar type, e.g. `permlane32.swap`): the call returns a vector of the fields (`vec<i32,2>`), field i in lane i, so `:extract(i)` reads it. |
| `jitkc.prologue(name, v, coords [, valid])` → `v'`; `jitkc.epilogue(name, v, coords [, valid])` → `v', contrib` | fusion hook declared in the descriptor's `fusion` section; returns `v` unchanged when no fusion is attached. `contrib` lists the terminal reductions the fusion request asks for at this hook (`{value, op, axes, output}` entries the block reduces over its own layout); the v0 request format has none, so it is `{}` until the request format gains them. Kernel-level only (not inside a `jitkc.func` body). See fusion.md. |
| `jitkc.hooks()` | the descriptor's fusion hooks, as a list in declaration order and by name: `{name, kind = "prologue"\|"epilogue", param, coords = {...}, vector_axis, compute, requested, reduce = {}}`. `requested`: this compile's fusion request attaches a chain. A block checks `jitkc.hooks()[hook]` to fail closed on an undeclared name and skips work nobody asked for. |
| `jitkc.fn_attr(key, value)` | adds an LLVM function attribute to the kernel, e.g. `jitkc.fn_attr("amdgpu-waves-per-eu", "2,2")` or `jitkc.fn_attr("target-features", "+cumode")`. Only `amdgpu-*` keys, `target-features` and `denormal-fp-math` / `denormal-fp-math-f32` are accepted. `amdgpu-*` values are integers, integer lists (`"2,2"`) or `true`/`false`, except `amdgpu-sched-strategy` (`max-occupancy` = LLVM's default strategy, emitted as no attribute; `max-ilp`, `max-memory-clause`, `iterative-ilp`, `iterative-minreg`, `iterative-maxocc`; the strategy also applies to the kernel's noinline `jitkc.func` device functions; no target sets one by default); `amdgpu-flat-work-group-size` comes from `launch.workgroup`; `target-features` accepts only `+/-cumode`, `+/-real-true16`, `+/-unaligned-access-mode`, `+/-precise-memory` (wave size and ISA come from the target); the denormal keys take `<mode>` or `<mode>,<mode>` with mode `ieee`, `preserve-sign`, `positive-zero` or `dynamic`. |
| `jitkc.fast_math(flags, fn)` | runs `fn` with LLVM fast-math flags on every float op (and float intrinsic call) it builds; returns `fn`'s results. `flags`: `"fast"` or a comma list of `reassoc nnan ninf nsz arcp contract afn nocontract`. `contract` is on by default, outside any scope and inside every one, as clang's HIP default (`-ffp-contract=fast-honor-pragmas`): a multiply feeding an add may become one fused multiply-add (an explicit `jitkc.fma` never carries it). `"nocontract"` turns it off for `fn`, so each multiply and add rounds on its own: wrap error-free transforms (two-sum, two-product with a rounded product), compensated sums, and ports of code compiled without contraction (MLIR-based DSL ops outside their fast-math mode) in it. A nested scope replaces the outer flags. For ports whose original sets them (`fastmath=fast` reductions, `fmha.FastMath` modes): the backend then reassociates the same way. |
| `jitkc.ir_flags(flags, fn)` | runs `fn` with LLVM poison-generating flags on the ops it builds (like `jitkc.fast_math` for floats); returns `fn`'s results. `flags`: comma list of `nsw`, `nuw` (integer add/sub/mul/shl of any width; also a `for_` step and a `p:gep`), `inbounds` (the address arithmetic of `p:at` / `p[i]` / `p:load` / `p:store`, and `p:gep`), `volatile` and `nontemporal` (loads and stores), `wrap`, `""` for the default (nested scopes replace the outer flags). They promise no signed/unsigned wrap or out-of-object addresses; a violation is poison. **`nsw` is on by default**, outside any scope and inside every one, as C's signed `int` / `long` under clang: i32 and i64 (scalar or vector) add, sub, mul and negation, and a `for_` step, carry `nsw`, so LLVM can split a constant or uniform term out of a sign-extended index (immediate `offset:` fields, `ds_read2` / `ds_write2` pairing; pitfalls row 39). Not on `<<` (clang never sets it: `1 << 31` is a mask) and not on i8 / i16 (C computes those in `int` and truncates, which wraps). `"wrap"` removes it, so `fn`'s integer arithmetic wraps modulo 2^N: wrap hashes, RNG (std.rng's Philox), arithmetic on float bit patterns (bf16 / TF32 rounding adds, exponent carries into the sign bit), magic-number division and biased constants (std.index), and any offset that is allowed to overflow because a later OR or mask discards it. `"nuw"` without `"nsw"` removes it too (unsigned sums that may pass the signed maximum, never the unsigned one: std.index's `mulhi(m, x) + x`). `"wrap"` with `"nsw"` or `"nuw"` is an error. A value that overflows under the default is poison, not a wrapped value: an offset consumed through `jitkc.select(ok, off, OOB)` / `buffer.masked` is safe (the unselected arm may be poison), one OR-ed, clamped or masked after the fact is not. Wrap flags let LLVM widen and strength-reduce loop indices, so they change the ISA; rarely that costs registers (a loop whose loads each get a 64-bit pointer induction variable, uniform 64-bit bounds kept live in SGPRs): a `"wrap"` scope around that loop or that index math restores the wrapping form. |
| `jitkc.llvm_option(name, value)` | an LLVM backend option for this kernel's code generation, set as `-name=value` in LLVM's (process-global) option table for this compile's backend. LLVM cannot reset its options, so the compile worker exits after such a compile and the next compile starts in a fresh worker. An allow-list, because an option can change any later stage of code generation: `enable-post-misched`, `lsr-drop-solution`, `amdgpu-use-amdgpu-trackers` (per-kernel options that DSL kernels set) `amdgpu-mfma-vgpr-form` (MFMA results in VGPRs, used with `amdgpu-agpr-alloc` `0,0`), `amdgpu-rewrite-agpr-copy-mfma` and `amdgpu-prepare-agpr-alloc` (LLVM's AGPR passes for MFMA accumulators), each `true`/`false`. Anything else is a compile error; add a row in `jkl_front.cpp` `b_llvm_option` for a new option. Per compile; part of the artifact key through the kernel text. |
| `jitkc.symbol(name)` | overrides the kernel symbol for this knob vector (default: the descriptor's `entry`), e.g. a family's `_f32_` twins. |
| `jitkc.buffer(p, bytes)` | raw buffer resource (`ptr<i8,buffer>`) over `bytes` bytes from the global pointer `p` (wave-uniform base). Loads past `bytes` read 0 and stores are dropped, so padding and tile tails need no branch: pass an offset `>= bytes` (e.g. `0x7fffffff`). Flags word from `target.buffer_rsrc_word3`; std.buffer's `buffer.resource` is the module form of the same resource. Access with `buf:load` / `buf:store` (byte offsets). |
| `jitkc.opaque(v [, reg [, side_effect]])` | `v` unchanged (16-, 32- or 64-bit scalar register value) but hidden from the optimizer (empty inline asm `"=v,0"`, or `"=s,0"` with `reg = "s"`; `side_effect = false` makes it a plain asm the optimizer may move or delete when unused): keeps a rounding step separate, e.g. f32 → f16 after an fma that the backend would otherwise fold into one `v_fma_mixlo_f16`. To keep a loop rolled, use `jitkc.for_`'s `{unroll = 1}` (`{unroll = n}` for a factor): the trip count stays known. An opaque bound does more than stop unrolling, because LLVM no longer sees the count: a one-trip loop stays a loop, and nothing that depends on the count happens. That can matter either way, so compare the two forms' compiled resources: in the conv ports, `{unroll = 1}` with a known count saved up to 22 VGPRs and 2-8% of the instructions on some kernels, and cost up to 100 VGPRs and spills on others (loops whose count was 1 at some knob values, wave32 tiles), which kept their opaque bounds (`pitfalls.md` row 42). A value recomputed after a loop behind `opaque` is not merged with the pre-loop value, so it is not live through the loop (`pitfalls.md` row 40). |
| `jitkc.autovectorize(on)` | LLVM SLP and loop vectorizers for this kernel (default on). Off keeps the kernel's own scalar/vector shapes and op order, e.g. when SLP drags per-channel fmas across `sched.barrier` fences. |
| `jitkc.block_order(mode)` | basic-block layout of the emitted function: `"program"` places an `if_`'s else/merge blocks, a `for_`'s latch (with a `continue_`) and exit blocks, a `while_`'s exit block and a `repeat_until`'s exit block after the body's blocks (source order, as clang emits them); `"default"` keeps jitkc's layout (merge, latch and exit blocks before the body's blocks). Block order survives O3 and changes structurization and block placement, so it changes the ISA (not the semantics). A port that must reproduce its original's ISA uses the original's block order. |
| `jitkc.let(name)` | a descriptor let marked for the kernel (`"let": {name: {"expr", "kernel": "i32"\|"i64"}}`): a wave-uniform argument the host evaluates when it packs the arguments. An unmarked let is a compile error (descriptor.md, `let`). |
| `jitkc.flat_workgroup_min(n)` | minimum of the kernel's `amdgpu-flat-work-group-size` (`"n,N"`, N from `launch.workgroup`; default `"N,N"`, clamped to N). LLVM's occupancy and scheduling heuristics read the minimum, so a smaller one (for example the wave size) can change the ISA. |
| `jitkc.func{name, params = {T...}, results = {T...}, inline = false, body = function(p...) ... return r... end}` | a **device function**: the body runs once, building one internal LLVM function (`noinline`; `inline = true`: `alwaysinline`), returned as a callable handle `f(args...)` → results. A large block used many times is emitted once (op cap, compile time). Inside the body only its parameters, constants and LDS arrays are visible (kernel params and kernel values are passed in: a verifier error names both sides otherwise); no `jitkc.ret`, no fusion hooks, no recursion. `jitkc.var`, `jitkc.for_`, `jitkc.while_`, `jitkc.if_`, `jitkc.lds`, barriers work; `jitkc.break_` / `jitkc.continue_` act only on loops inside the body. LLVM symbol `__jitkc_fn_<name>`; numbers passed as arguments take the parameter's type. |
| `jitkc.call(f, args...)` | call a `jitkc.func` handle (same as `f(args...)`). Any other first argument is a diagnostic: kernels contain no LLVM IR text, so every construct has a `jitkc.*` form. |
| `jitkc.require(cond, msg)` | compile-time rejection: when the jkl value `cond` is false, the compile fails as unsupported (`JITKC_STATUS_UNSUPPORTED`, also when raised inside a module) with `msg`. For knob combinations the descriptor's constraints cannot express. |
| `jitkc.import(name)` | runs module `name` (a **string literal**, e.g. `"std.wmma"`) once per compile and returns the table it returns. `std.*` resolves to the std compiled into the compiler (or the context's / `--std-dir` directory); other names under the descriptor's `module_paths` and the context's roots. `jitkc.import("std")` is `std.version` (`VERSION_STRING`, `MAJOR`, `pin`, `at_least`). The key hashes each module's **token stream** (comments and layout do not re-key) and the std version. See modules.md. |
| `jitkc.has(feature)` | jkl boolean: whether this compiler has a language feature, for choosing a path at compile time (unknown names are false): `iter_args`, `atomics`, `fence`, `atomic_load_store`, `repeat_until`, `wait`, `lds_nowait`, `asm`, `shuffle`, `fcmp`, `trunc`, `alias`, `umin`, `umax`, `param_facts`, `struct_intrinsics`, `gep`, `lds_name`, `lds_anywhere`, `func`, `schedule`, `setprio`, `hooks`, `epilogue_contrib`, `uniform`, `assume`, `load_range`, `num_groups`, `note`, `std_import`, `has`, `if_results`, `asm_multi`, `while`, `break`, `continue`. |
| `jitkc.schedule(pattern, fn [, {reps = 1, sync = n, fence = false}])` | a **schedule region**: `fn` builds straight-line code (a device if / loop / ret inside is an error: a schedule applies to one basic block), followed by `reps` times the `sched_group_barrier` groups of `pattern = {{"mfma", 1}, {"ds_read", 2}, ...}` (names: alu valu salu mfma wmma vmem vmem_read vmem_write ds ds_read ds_write trans, or a mask number) with the region's own sync id (allocated from 1 per region, or `sync`). `fence = true`: `sched.barrier(0)` before the region and after the groups. Returns `fn`'s results. Scheduler hints: judge the ISA order. |
| `jitkc.setprio(n)` | `s_setprio n` (0..3): the wave's issue priority (ping-pong: the wave group in its MMA stage raises it). |
| `jitkc.uniform(v)` | `v` in the wave's first active lane (`llvm.amdgcn.readfirstlane`), for a scalar (not i1) or a pointer: the kernel promises `v` is wave-uniform, so values built from it (a buffer resource from a device-side table entry) stay in SGPRs. |
| `jitkc.assume(cond)` | `llvm.assume(cond)` (an i1): a fact the optimizer may use; a false one is undefined behavior. |
| `jitkc.num_groups(d)` | i32: the dispatch's workgroup count in dimension `d` (0..2), from the hidden kernel argument `hidden_block_count_{x,y,z}` (code object v5+; the runtime fills it), `!invariant.load`, range [1, 2^31 - 1]. Adds the hidden arguments to the kernarg segment. |
| `jitkc.note(key, value)` | an **artifact note**: `value` (a JSON string, or a jkl table / number / boolean: a sequence becomes an array, string keys an object, sorted) goes to the artifact metadata's `"notes"` object under `key` (1-128 of letters, digits, `_ . - : /`; one note per key; 1 MiB per artifact). The compiler never reads notes: std publishes layouts and lane maps there for tools. Not part of the key (a function of the same inputs). |
| `jitkc.llvm_version()` | major, minor, patch of the LLVM that compiles the kernel (three jkl integers), for intrinsic spellings that changed across LLVM releases. |

## Intrinsic names used by the shipped kernels (gfx11, wave32)

Prefer jitkc-std over spelling these: `std.wmma` picks the WMMA intrinsic by dtype, target and LLVM
version, `std.shuffle` names the permlane / v_perm / DPP patterns, `std.buffer` builds resources
(modules.md).

| Purpose | Name and signature |
|---|---|
| WMMA f16 → f32 | `llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16`, `"vec<f32,8>"`, `(a: vec<f16,16>, b: vec<f16,16>, c: vec<f32,8>)` |
| WMMA bf16 → f32 | `llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16`, `"vec<f32,8>"`, operands bitcast to `vec<i16,16>` |
| WMMA f16 → f16 | `llvm.amdgcn.wmma.f16.16x16x16.f16.v16f16.v16f16`, `"vec<f16,16>"`, `(a, b, c: vec<f16,16>, opsel: false)` |
| Scheduling fence | `llvm.amdgcn.sched.barrier`, `"void"`, `(mask: 0)` |
| Raw `v_exp_f32` (2^x, results below 2^-126 flush to 0) | `llvm.amdgcn.exp2.f32`, `"f32"`, `(x: f32)`; scalar only: apply per lane with `extract`/`insert`. softmax_fwd uses it: -150 VALU / -31 VGPR in the cached path. |
| Lane `j`'s value (any lane) | `llvm.amdgcn.ds.bpermute`, `"i32"`, `(byte_addr: i32 = j*4, v: i32)`; bitcast floats |

Fragment lane maps are in `kb/gpu/gfx1151.md`.

**The table (`src/core/intrinsics.cpp`) and how a row is measured.** Every `llvm.amdgcn.*` name must be in the table
with the target classes it exists on (gfx90a, gfx942, gfx950, gfx103x = gfx1030-gfx1036, gfx11, gfx12, gfx1250, gfx906,
gfx908, gfx9-4-generic). A row allows a class only when a probe of the intrinsic (`tests/robust/intrinsic_probes.json`:
exact operand types, result stored to memory so the call reaches instruction selection) compiles with the table
bypassed **and** its ISA assembles with `llvm-mc` for every processor of the class: LLVM sometimes emits an
instruction the target lacks with no error (`v_cvt_scalef32_pk_f32_fp8` on gfx90a), which only the assembler catches.
Re-measure after an LLVM update: `JITKC_EXPERIMENT_NO_INTRINSIC_TABLE=1 fuzz.py BUILD --intrinsic-matrix --probes
--matrix-json M.json` then `probe_verify.py BUILD M.json V.json`. Rows include the gfx1250 WMMA (16x16x32,
fp8 x64/x128, scaled f8f6f4) / tensor-data-mover / async / named-barrier rows, gfx950 scaled MFMA and i8 shapes,
gfx942 XF32, mixed fp8 x bf8 MFMA, CDNA1's bf16 MFMAs (`32x32x4bf16`, `16x16x8bf16`, `32x32x2bf16`, `16x16x2bf16`,
`4x4x2bf16`: gfx908 and gfx90a; gfx942 dropped them), the small i8 shapes (`32x32x4i8`, `16x16x4i8`, `4x4x4i8`),
`global.load.lds` (1/2/4 bytes; 12/16 on gfx950), `ds.read.tr{4,6,8}`, `wave.reduce.*`, `alignbyte`, `s.wqm`, the gfx12
split `s.wait.*` counters and `s.wait.event`.

## Cross-lane recipes (gfx11 wave32 and CDNA wave64)

| Purpose | Code |
|---|---|
| Read lane `j`'s `f32` value (any `j` in the wave) | `jitkc.intrinsic("llvm.amdgcn.ds.bpermute", "i32", j * 4, v:bitcast("i32")):bitcast("f32")` (byte address; goes through the LDS unit, no LDS allocation, no barrier) |
| Wave sum / max (every lane gets the result) | butterfly: for `m = WS/2 .. 1`: `v = v + bpermute((lane ~ m) * 4, v)` with `lane = tid % target.wave_size`; works for wave32 and wave64. Measured on gfx1151 (layernorm_fwd): not faster than an LDS tree; see `kb/playbooks/rowwise.md`. |
