> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Low-precision types: design proposal

This page proposes how jitkc supports low-precision data types end to end: the kernel language, BIR,
code generation, the descriptor and C API, the standard library, tests and documentation. It answers the
open decision [Low-precision formats](open-decisions.md#low-precision-formats) and the data-type
requirements in [requirements §8](requirements.md#8-data-types).

Each section separates **current state** (what the code does today, with file references relative to the
jitkc root) from the **proposal**. Hardware behaviour quoted here was measured on the processors
named, with small probe kernels run on the GPU and compared with an independent CPU model of each format
(see [Hardware facts](#2-hardware-facts-measured)). Nothing about a processor is assumed from
documentation alone; where a processor could not be measured, the text says so.

Contents:

1. [Summary](#1-summary)
2. [Hardware facts (measured)](#2-hardware-facts-measured)
3. [Type representation](#3-type-representation)
4. [Operations and conversions](#4-operations-and-conversions)
5. [Scaling](#5-scaling)
6. [Matrix operations](#6-matrix-operations)
7. [Other standard-library modules](#7-other-standard-library-modules)
8. [Compiler changes](#8-compiler-changes)
9. [Testing](#9-testing)
10. [Work packages](#10-work-packages)
11. [Existing kernels stay byte-identical](#11-existing-kernels-stay-byte-identical)
12. [Open questions](#12-open-questions)

## 1. Summary

- **Storage types in the compiler, arithmetic in wider types.** BIR gains eight low-precision float types
  (`f8e4m3fn`, `f8e5m2`, `f8e4m3fnuz`, `f8e5m2fnuz`, `f8e8m0fnu`, `f6e2m3fn`, `f6e3m2fn`, `f4e2m1fn`) and one
  integer type (`i4`). They are storage types: values can be loaded, stored, moved, selected, bit-cast and
  converted, but not used in arithmetic. Computation happens in f32, f16 or bf16, or inside matrix
  instructions.
- **Formats are distinct types.** OCP and FNUZ fp8 are different types, so one can never be passed where
  the other is expected without an explicit conversion. The target table records each processor's native
  fp8 format, measured: FNUZ on gfx942, OCP on gfx950 and gfx1201.
- **Conversions are a compiler operation with defined semantics on every target.** `cast` to and from the
  storage types rounds to nearest even (or stochastically, on request), is non-saturating by default (as
  the hardware and PyTorch are) and saturating on request. The compiler emits the hardware instruction
  where the processor has one for that exact format, and a bit-exact integer sequence everywhere else.
- **Composite operations live in the standard library.** Scaled conversions, MX block scaling, scale
  computation at every granularity, packing helpers, quantize and dequantize, and matrix-multiply atoms
  for every low-precision matrix instruction are ordinary library code. The compiler knows none of them.
- **Existing kernels do not change.** Every addition is new syntax or a new function. Kernels that carry
  fp8 data as `i8` and call conversion and matrix intrinsics directly keep compiling to the same code
  objects ([§11](#11-existing-kernels-stay-byte-identical)).

## 2. Hardware facts (measured)

### 2.1 Method

Probe kernels converted every 8-bit code to f32, every value of a 393,216-element f32 input set to each
format, and ran the matrix instructions with operands that make the result a known multiple of one
element's value. The f32 input set is every bf16 bit pattern combined with six low-half patterns
(`0x0000`, `0x0001`, `0x7FFF`, `0x8000`, `0x8001`, `0xFFFF`). For any format that keeps at most six
mantissa bits, this set contains every combination of exponent, kept mantissa bits, guard bit and sticky
bit, so it exercises every rounding decision that the full 2^32 inputs would. The results were compared
with a CPU model of each format written from the format definitions, and the CPU model was compared with
PyTorch 2.9 CPU casts on the same inputs.

Processors measured: MI325X (gfx942), MI355X (gfx950), Radeon RX 9070 XT (gfx1201). gfx1250 and gfx1200
were checked by compiling and assembling only.

### 2.2 Results

| Fact | gfx942 | gfx950 | gfx1201 | gfx1250 |
|---|---|---|---|---|
| fp8 / bf8 format of `cvt.*.fp8` / `cvt.*.bf8` | **FNUZ** (E4M3 bias 8, E5M2 bias 16): all 256 codes match | **OCP** (E4M3FN, E5M2): all 256 codes match | **OCP**: all 256 codes match | not measured |
| Encode rounding, in range | RNE, 0 mismatches | RNE, 0 mismatches | RNE, 0 mismatches | not measured |
| Encode overflow (no clamp) | NaN (`0x80`) | E4M3: NaN (`0x7F`/`0xFF`, sign kept); E5M2: ±Inf | as gfx950 | not measured |
| Encode of ±Inf | NaN (`0x80`) | E4M3: NaN; E5M2: ±Inf | as gfx950 | not measured |
| Encode of NaN | `0x80` | `0xFF` (E4M3), `0xFE` (E5M2), whatever the input sign | as gfx950 | not measured |
| Encode of −0 | `0x00` (FNUZ has no −0) | `0x80` | `0x80` | not measured |
| `clamp` (saturation) modifier on `v_cvt_pk_fp8_f32` | rejected by the assembler | rejected | rejected | accepted for fp8, rejected for bf8 |
| Stochastic rounding (`cvt.sr.*`) | the top D bits of the random word are added to the D mantissa bits being dropped, then truncated: 0 mismatches over the input set | same rule, 0 mismatches | same rule, 0 mismatches | not measured |
| Matrix instructions read fp8 as | FNUZ (`mfma.*.fp8/bf8`, all 256 codes) | OCP (`mfma.*.fp8/bf8`, all codes) | OCP (`wmma.*.fp8/bf8`, all codes) | not measured |
| Scaled conversions (`cvt.scalef32.*`) | none | present. The f32 scale contributes **only its exponent field**: scale 3.0 acts as 2.0, 0.0 as 2^-127, ±Inf as NaN. Encode = RNE(x / 2^e); decode = value × 2^e, denormal f32 results kept | none | `cvt.scale.pk8/pk16` take an E8M0 byte in an i32 register (assembled) |
| fp4 / fp6 / bf6 encode (scale 1) | none | RNE in range; overflow, ±Inf **and NaN** → ±max (sign kept) | none | not measured |
| Packed sub-byte layout | — | element *i* at bits `[i·b, (i+1)·b)` of a little-endian bit stream (fp4: element 0 is the low nibble; fp6: 32 elements in six dwords) | — | not measured |
| Scaled MFMA (`mfma.scale.*.f8f6f4`) | none | operand scales are E8M0 bytes: factor 2^(s−127), `0xFF` → NaN; all 5 formats × all codes match (a −0 product added to the +0 accumulator gives +0, as IEEE addition requires); an f32-denormal result (2^-147) came back as 0 | none | `wmma.scale.*`, `wmma.scale16.*` (assembled) |

Comparison with PyTorch (CPU casts, all four fp8 types): the CPU model and PyTorch agree on every non-NaN
input of the set, including overflow (E4M3: NaN; E5M2: Inf; FNUZ: NaN). The hardware agrees with
PyTorch on every non-NaN input. They differ only in which NaN code they write: PyTorch keeps the input's
sign (`0x7F` / `0xFF`), the OCP hardware always writes `0xFF` (E4M3) or `0xFE` (E5M2). For E8M0, PyTorch
rounds f32 to the nearest power of two with ties up (1.5 → 2), while the hardware scale operand and
hipDNN's reference conversion truncate to the exponent field.

Processors without fp8 conversion instructions: gfx906, gfx908, gfx90a, gfx103x, gfx11 and the generic
targets gfx9-4-generic and gfx11-generic. LLVM refuses the instructions there. gfx9-4-generic cannot have
them by construction: gfx942 and gfx950 disagree on the format.

Cost of the software path, measured from compiled probe kernels (gfx1151 and gfx90a ISA, compared with the
same kernel using the hardware instruction on gfx942 and gfx950): an E4M3 decode costs 16 to 18 extra VALU
instructions per element and a round-to-nearest-even, non-saturating encode 11 to 14, against one hardware
instruction per one or two elements. The encode sequence is PyTorch's own algorithm.

### 2.3 Consequences for the design

- The fp8 format is a per-processor fact that must live in the compiler's target table, not be inferred
  from the processor name.
- Hardware fp8 conversion is non-saturating everywhere it was measured. A saturating conversion is a
  NaN-preserving clamp followed by the conversion (gfx1250's `clamp` bit can replace the clamp for E4M3).
- Scaled conversions on gfx950 are exactly "multiply by a power of two, then convert". A software path
  that scales with an exact `ldexp` and then converts gives the same bits, so scaling belongs in the library.
- Bit-exact conformance needs an explicit NaN policy, because the hardware and PyTorch disagree on NaN codes.

## 3. Type representation

### 3.1 Current state

- BIR scalars are `i1, i8, i16, i32, i64, f16, bf16, f32, f64` (`src/ir/ir.h:40`). There is no
  low-precision type. Descriptor params such as `ptr<fp8>` fail to parse.
- Kernels carry fp8, fp6 and fp4 data as `i8`, `i32` or `i64` and call the conversion and matrix
  intrinsics directly. 21 kernel sources and 11 shared kernel modules did this, among them the low-precision
  matrix, tiled attention and quantization modules of the ported attention kernels.
- `std.target` derives `fp8_format` from the processor name (`std/target.lua:96`). `std.quant` handles
  symmetric int8 only, and `std.convert` handles bf16 rounding only.
- Because the format is not part of the data's type, nothing stops FNUZ data from reaching an OCP
  instruction. For example, a ported attention kernel accepted the same `fp8` quantization mode on gfx942
  and gfx950, where the bytes are FNUZ on one processor and OCP on the other.

### 3.2 Proposal: the types

| Type (kernel source, BIR, descriptor) | Format | Bits | Max finite | Inf | NaN | hipDNN data type |
|---|---|---|---|---|---|---|
| `f8e4m3fn` | OCP E4M3 | 8 | 448 | no | `S.1111.111` | `FP8_E4M3` |
| `f8e5m2` | OCP E5M2 | 8 | 57344 | yes | IEEE-like | `FP8_E5M2` |
| `f8e4m3fnuz` | FNUZ E4M3 (bias 8) | 8 | 240 | no | `0x80` only; no −0 | `FP8_E4M3_FNUZ` |
| `f8e5m2fnuz` | FNUZ E5M2 (bias 16) | 8 | 57344 | no | `0x80` only; no −0 | `FP8_E5M2_FNUZ` |
| `f8e8m0fnu` | OCP MX scale, 2^(c−127) | 8 | 2^127 | no | `0xFF` | `FP8_E8M0` |
| `f6e2m3fn` | OCP MX FP6 E2M3 | 6 | 7.5 | no | no | `FP6_E2M3` |
| `f6e3m2fn` | OCP MX FP6 E3M2 | 6 | 28 | no | no | `FP6_E3M2` |
| `f4e2m1fn` | OCP MX FP4 E2M1 | 4 | 6 | no | no | `FP4_E2M1` |
| `i4` | two's-complement or unsigned 4-bit, signless like `i8` | 4 | — | — | — | `INT4` |

- **Names** follow the MLIR and PyTorch spelling (`float8_e4m3fn` and so on), without aliases. The suffix
  states the special-value rules, so `f8e4m3fn` cannot be confused with an IEEE-style E4M3 that has
  infinities. (Open question [Q1](#12-open-questions).)
- **One integer type, signless.** BIR integers carry no signedness; operations choose it (`cast` vs
  `ucast`). `i4` follows that rule, so there is no separate `u4`. hipDNN has no unsigned 4-bit type either.
- **int8 and uint8 need no new type.** `i8` already covers both. The gaps are in the library (unsigned and
  asymmetric quantization, [§7](#7-other-standard-library-modules)).
- **Packed int8 forms** (`vec<i8,4>`, `vec<i8,32>`) are ordinary vectors and need nothing new.

### 3.3 Proposal: values, vectors and packing

- **8-bit types** behave like `i8` for storage: scalars and vectors `vec<f8e4m3fn,N>`, any N up to the
  lane limit. In LLVM they are `i8` and `<N x i8>`, the same IR as today's `i8` code. LLVM's C API has no
  fp8 IR type (its `LLVMTypeKind` stops at bfloat), and its APFloat semantics for these formats are not
  reachable from the C API.
- **Sub-byte types (`f6*`, `f4*`, `i4`) exist only packed.** A value is `vec<T,N>` with `N × bits` a
  multiple of 8. There are no scalar sub-byte values in registers: the hardware never holds one (every
  fp4 and fp6 instruction works on packed words), and the packed form maps directly onto those
  instructions' operand types instead of leaving LLVM to legalize `i4` and `i6` vectors. Element
  access goes through conversions to a wider type, or through an explicit bitcast to integers.
- **Packing order** is the measured hardware order, which is also the order of the OCP MX specification:
  element *i* occupies bits `[i·b, (i+1)·b)` of the little-endian bit stream. fp4 element 0 is the low
  nibble of byte 0; 32 fp6 elements fill six dwords with no padding.
- **LLVM lowering of a packed vector** of B bits: `<B/32 x i32>` when B is a multiple of 32 (the form the
  scaled conversion and matrix intrinsics take), otherwise `<B/8 x i8>`.
- **Bitcast** works between any two types of the same total size, as today (`vec<f4e2m1fn,8>` ↔ `i32`,
  `vec<f8e4m3fn,8>` ↔ `i64`). It is the explicit way to hand storage data to an intrinsic.
- **Constants:** `jitkc.const("f8e4m3fn", 1.5)` must be exactly representable (anything else is a
  diagnostic naming the two nearest values). `jitkc.const_bits(T, bits)` gives any bit pattern, including
  NaN codes. Packed constants use `jitkc.const_bits("vec<f4e2m1fn,8>", 0x...)`.

### 3.4 Proposal: addressing, loads and stores

- **8-bit types** address like `i8`: `p[i]`, `p:at(i)`, `p:load(i, "vec<f8e4m3fn,16>")`.
- **Sub-byte pointers index elements.** `ptr<f4e2m1fn,global>` advances in elements. The compiler emits the
  byte offset `i · bits / 8`. The element index of a load or store must be a multiple of the packing
  group (2 for fp4 and i4, 4 for fp6): a constant index that breaks this is a diagnostic, and a dynamic
  index carries that requirement in the language reference. Loads and stores move whole packed vectors
  only. Element indexing keeps the coordinates kernels and views already use; the alternative, PyTorch's
  two-per-byte container type, is open question [Q6](#12-open-questions).
- **Vectorization** is the packed vector itself: `vec<f4e2m1fn,32>` is one 16-byte load; `vec<f6e2m3fn,32>`
  is 24 bytes (`dwordx3` twice, or one `dwordx3` per 16 elements). `std.buffer` and `std.copy` already
  move any 1 to 16-byte type and need only the bit width from `std.types`.

### 3.5 Proposal: descriptor and C API

- **Descriptor param types** accept the new types: `ptr<f8e4m3fn,global>`, `ptr<${dtype_a},global>` with a
  knob value of `f8e4m3fn`, and `ptr<f4e2m1fn,global>`. A by-value scalar param may be an 8-bit storage
  type; a sub-byte by-value param is refused (there are no scalar sub-byte values).
- **Tensor dtype is then part of the descriptor**, where the hipDNN generator can read it and map it to
  hipDNN's data type (table in [§3.2](#32-proposal-the-types)) instead of relying on knob strings.
- **C API argument packing:** pointers are unchanged. A by-value 8-bit storage param is one byte at its
  kernarg offset. A new `jitkc_args_set_bits(a, name, uint64_t bits)` sets it exactly. `jitkc_args_set_float`
  refuses storage-type params with a diagnostic, because a conversion from a double would need a rounding
  and saturation choice that the caller did not make.
- **Artifact metadata** prints the new type names in param types. `jitkc_target_facts_json` gains
  `"fp8_format": "fnuz" | "ocp" | ""`, and kernel code sees `target.fp8_format`.

## 4. Operations and conversions

### 4.1 What is allowed on storage types

| Operation | Allowed | Notes |
|---|---|---|
| load, store, `p:at`, `gep` | yes | whole packed vectors for sub-byte types |
| `jitkc.select`, vector build / extract / insert / shuffle / splat | 8-bit types: yes; sub-byte: whole vectors only | no arithmetic involved |
| `bitcast` | yes | same total size |
| `cast` to and from f32, f16, bf16 (f64 via f32) | yes | [§4.2](#42-conversion-semantics) |
| `cast` between two storage types | yes, explicitly | decode, then encode with the requested rounding |
| arithmetic, comparisons, `fma`, math, atomics, reductions | **no** | diagnostic: "`add`: `f8e4m3fn` is a storage type; cast to f32, f16 or bf16 first" |
| `jitkc.intrinsic` operands and results | **no** | diagnostic asks for a bitcast to the intrinsic's integer type, so every raw use is visible ([§8](#8-compiler-changes)) |

*Why no arithmetic:* no AMD processor has scalar fp8 arithmetic; every product happens in a matrix or
dot instruction, which the library reaches through atoms. Arithmetic in a storage type would be a hidden
round trip through f32 with a rounding after every operation, which is lower precision without the author
asking for it.

### 4.2 Conversion semantics

`v:cast(T)` and `jitkc.cast(v, T, opts)`. Options:

| Option | Values | Default |
|---|---|---|
| `round` | `"rne"`, `"sr"` | `"rne"` |
| `rng` | an `i32` device value (required with `"sr"`) | — |
| `sat` | `true`, `false` | `false` |
| `nan` | `"any"` (some NaN of the format), `"canonical"` (PyTorch's codes: `0x7F` or `0xFF` by input sign for OCP fp8, `0x80` for FNUZ) | `"any"` ([Q3](#12-open-questions)) |
| `round` for `f8e8m0fnu` encode | `"floor"`, `"ceil"`, `"nearest"` | none: must be given ([Q4](#12-open-questions)) |

Rules, per direction:

- **Decode (storage → f32, f16 or bf16)** is exact: every value of the fp8, fp6 and fp4 formats is
  representable in f16, bf16 and f32 (the smallest, the E5M2 FNUZ subnormal 2^-17, is above f16's
  2^-24). `f8e8m0fnu` decodes exactly to f32 and bf16 only (its range is 2^-127 to 2^127); a cast to f16
  is refused. NaN gives a quiet NaN; Inf gives Inf; E8M0 code 0 gives 2^-127, an f32 denormal, so the
  conversion requires f32 denormals to be preserved, as the hardware does.
- **Encode, `round = "rne"`, `sat = false`:** round to nearest even on the exact input value. Overflow
  follows the measured hardware and PyTorch: E4M3FN → NaN; E5M2 → ±Inf; FNUZ → NaN (`0x80`); fp4 and
  fp6 have no Inf or NaN and always saturate (±max). −0 → −0, except FNUZ, which has no −0 (→ `0x00`).
- **Encode, `sat = true`:** ±Inf and every finite overflow → ±max; NaN → NaN (fp8). The compiler emits a
  NaN-preserving clamp (`llvm.minimum`/`llvm.maximum`, never `minnum`/`maxnum`, which turn NaN into the
  bound) before the conversion, or uses gfx1250's `clamp` bit where it applies.
- **Encode, `round = "sr"`:** the measured hardware rule on every processor: the top D bits of `rng` are
  added to the D dropped mantissa bits, then the result is truncated. The software path implements the
  same rule bit for bit, so the result for a given `rng` is the same on every target.
- **NaN → fp4 / fp6** (no NaN encoding): ±max, as measured on gfx950. hipDNN's reference gives +0; the
  OCP specification leaves it implementation-defined. ([Q3](#12-open-questions))
- **f64 sources** convert to f32 first and then to the target format. This is what PyTorch does. The
  double rounding is documented.
- **Between formats** (for example `f8e4m3fnuz` → `f8e4m3fn`): decode exactly, then encode with the
  options given. The cast is explicit, so the "never interchanged silently" requirement holds.

### 4.3 Hardware and software paths

The compiler picks the path per (source, destination, target). Both paths give identical bits, which the
conformance suite checks ([§9](#9-testing)).

| Conversion | gfx942 | gfx950 | gfx1200/1201, gfx12-generic | gfx1250 | Others |
|---|---|---|---|---|---|
| FNUZ fp8 ↔ f32 | `cvt.pk.fp8.f32`, `cvt.pk.f32.fp8` (and bf8) | software | software | software | software |
| OCP fp8 ↔ f32 | software | `cvt.pk.*` | `cvt.pk.*` | `cvt.pk.*` (+ `clamp` for sat E4M3) | software |
| OCP fp8 ↔ f16 / bf16 | software (via f32) | `cvt.scalef32.pk.*.f16/bf16` at scale 1 (compile-verified; the f32 forms were measured) | via f32 | `cvt.pk.fp8.f16`, `cvt.pk.f16.fp8` | via f32 |
| fp8 SR | `cvt.sr.fp8/bf8.f32` (FNUZ) | `cvt.sr.*` (OCP) | `cvt.sr.*` | `cvt.sr.*` | software |
| fp4 / fp6 ↔ f32, f16, bf16 | software | `cvt.scalef32.*` at scale 1 (2, 16 or 32 per instruction) | software | `cvt.scale.pk8/pk16`, `cvt.scalef32.pk8/pk16` | software |
| E8M0 ↔ f32 | integer shift of the exponent field on every target, with code 0 → 2^-127 (an f32 denormal) and 255 → NaN as special cases | | | | |
| i4 ↔ i8 / i32 | integer shifts and sign extension on every target | | | | |

"Software" is a fixed integer sequence (11 to 18 VALU instructions per element, measured above),
emitted by the compiler. The gfx1200 and gfx1250 entries are compile-verified only, so those processors
take the software path until the probe has run on them ([work package 0](#10-work-packages),
[Q9](#12-open-questions)). The intrinsic table decides availability, so the path choice and the table
cannot disagree.

*Why the compiler and not the library for plain conversions:* a conversion between a type and its storage
form is part of the type's meaning, like bf16 rounding is for LLVM. If the library had to choose between
hardware and software, every kernel would need a target branch for a cast, and a kernel written without
one would fail on half the targets. Scaled conversions, by contrast, are compositions (a power-of-two scale
then a cast), so they belong in the library ([§5](#5-scaling)).

## 5. Scaling

### 5.1 Current state

`std.quant` computes a symmetric int8 scale from a caller-supplied absolute maximum and quantizes with
round-half-even and clamping (`std/quant.lua`). There is no fp8, MX or E8M0 support. Ported kernels such
as the gfx950 block-scaled GEMM pass E8M0 scale bytes straight to the scaled matrix instruction.

### 5.2 Proposal

Scaling is three separate steps, each a library function. Granularity is not a parameter of any of them:
it is decided by which values the kernel reduces to an absolute maximum and how it indexes the scale
tensor.

1. **Absolute maximum** over the group: `std.reduce` (lanes, wave, block) and `std.xwg` (across
   workgroups, for per-tensor scales). One helper, `quant.amax(v, opts)`, takes `|x|` with a stated NaN policy.
2. **Scale from the maximum:** `quant.scale(amax, T, {kind, rule})`.
   - `kind = "f32"`: `scale = amax / max(T)`, with `amax == 0 → 1`. This is per-tensor, per-row,
     per-channel and per-group fp8 and int8 quantization.
   - `kind = "e8m0"`, with an explicit `rule` ([Q4](#12-open-questions)):
     - `"ocp"`: the OCP MX rule, `2^(floor(log2 amax) − emax(T))`, with elements saturating on encode;
     - `"ceil"`: hipDNN's reference rule, the smallest power of two not below `amax / max(T)`, so no element
       overflows;
     - `"nearest"`: PyTorch's f32 → E8M0 rounding (to nearest, ties up), applied to `amax / max(T)`.
3. **Scaled conversion:** `convert.encode_scaled(x, T, scale, opts)` and `convert.decode_scaled(q, scale,
   T_out)`.
   - With an E8M0 scale *e*, encode is `cast(ldexp(x, 127 − e), T, opts)` and decode is `ldexp(cast(q, f32),
     e − 127)`. Both are exact apart from the final rounding, so they give the same bits as the gfx950
     instructions (measured: the instruction is RNE(x / 2^e)).
   - On gfx950 the library uses `cvt.scalef32.*`. The f32 scale operand is the E8M0 byte shifted left by 23
     (the instruction reads only the exponent field), so no conversion of the scale is needed. On gfx1250 it
     uses `cvt.scale.pk8/pk16` with the byte directly.
   - With an f32 scale that is not a power of two, encode is `cast(x / scale)` or `cast(x * inv)`. The
     form is an option, because the two differ in the last bit and hipDNN's reference divides.

The MX block is a fourth helper on top: `quant.mx_block(v, T, {block = 32, rule})` returns the E8M0 scale
and the packed elements for one 32-element block. It builds on the three steps above and on
`std.shuffle` / `std.reduce` for blocks spread across lanes.

Granularity examples (all from the same functions):

| Granularity | Absolute maximum | Scale indexing |
|---|---|---|
| per tensor | `reduce.block` + `xwg.atomic_max`, or a previous kernel's output | one value |
| per row (token) | `reduce.lanes` / `reduce.wave` over the row | `row` |
| per channel | over the column, usually precomputed (weights) | `col` |
| per group (K-block) | over `g` consecutive K elements | `(row, k / g)` |
| MX block | over 32 consecutive K elements | `(row, k / 32)`, E8M0 |

## 6. Matrix operations

### 6.1 Current state

`std.mma` has f16, bf16 and f32 atoms for gfx11 and gfx12 WMMA, CDNA MFMA and a VALU dot fallback, and
declines gfx1250 (`std/mma.lua:110`). The intrinsic table admits the dense fp8 MFMA and WMMA shapes and the
scaled f8f6f4 instructions on gfx950 and gfx1250, but no sparse low-precision instruction
(`src/core/intrinsics.cpp:127`, `:138`, `:152`, `:163`).

### 6.2 Instructions with low-precision operands

Compiled on every processor, from the toolchain's intrinsic definitions. "In table" means the compiler
admits it today.

| Target | Dense | Sparse (2:4) | In table today |
|---|---|---|---|
| gfx942 | `mfma.f32.{16x16x32,32x32x16}.{fp8,bf8}.{fp8,bf8}` (8, FNUZ); `mfma.i32.{16x16x32,32x32x16}.i8`; `mfma.i32.{4x4x4,16x16x4,32x32x4}i8` | `smfmac.f32.{16x16x64,32x32x32}.{fp8,bf8}.{fp8,bf8}` (8); `smfmac.i32.{16x16x64,32x32x32}.i8` | dense fp8 and the newer i8 shapes |
| gfx950 | as gfx942, with OCP fp8; `mfma.i32.{16x16x64,32x32x32}.i8`; `mfma.scale.f32.{16x16x128,32x32x64}.f8f6f4` (fp8, bf8, fp6, bf6, fp4 per operand, E8M0 scale per operand) | as gfx942 plus `smfmac.f32.{16x16x128,32x32x64}.{fp8,bf8}.{fp8,bf8}` (8), `smfmac.i32.{16x16x128,32x32x64}.i8` | dense, scaled |
| gfx90a, gfx908 | `mfma.i32.{32x32x8,16x16x16}i8` and the x4 shapes | — | the two main shapes |
| gfx11 | `wmma.i32.16x16x16.{iu8,iu4}` | — | yes |
| gfx12 | `wmma.f32.16x16x16.{fp8,bf8}.{fp8,bf8}` (4, OCP); `wmma.i32.16x16x16.{iu8,iu4}`, `wmma.i32.16x16x32.iu4` | `swmmac.f32.16x16x32.{fp8,bf8}.{fp8,bf8}` (4); `swmmac.i32.{16x16x32.iu8, 16x16x32.iu4, 16x16x64.iu4}` | dense |
| gfx1250 | `wmma.{f32,f16}.16x16x{64,128}.{fp8,bf8}.{fp8,bf8}` (16); `wmma.f32.16x16x128.f8f6f4`; `wmma.{scale,scale16}.f32.16x16x128.f8f6f4`; `wmma.f32.32x16x128.f4` and its `scale` / `scale16` forms; `wmma.i32.16x16x64.iu8` | `swmmac.{f32,f16}.16x16x128.{fp8,bf8}.{fp8,bf8}` (8); `swmmac.i32.16x16x128.iu8` | 7 of the 23 dense, none of the 9 sparse |
| gfx906, gfx103x | no matrix instructions; `sdot4`, `sdot8` (int8 and int4 dot products) | — | no |
| gfx12 (VALU) | `dot4.f32.{fp8,bf8}.{fp8,bf8}` | — | no |

### 6.3 Proposal: atoms

`std.mma.atom{a = T_a, b = T_b, acc = ..., shape = ..., scale = ..., sparse = ...}` returns an atom with
the existing contract, extended with:

- `a`, `b`: the operand types, which may differ (fp8 × bf8, fp8 × fp4 on scaled instructions). `ab` remains
  for the common case of equal types.
- `scale`: `nil`, or the scale contract of scaled atoms: E8M0 per 32 K-elements (gfx950, gfx1250
  `scale`) or per 16 (gfx1250 `scale16`), with `scale_type()` and `scale_coord(ln, i)` describing which
  lane supplies which block's scale.
- `sparse`: `nil` or `"2:4"`, with the compressed operand layout and the index operand's lane map
  (`idx_coord`). Sparse atoms are a separate constructor, `mma.sparse_atom{...}`, because their B operand
  and index operand change the contract.
- `mma(a, b, c [, sa, sb])` takes typed fragments (`vec<f8e4m3fn,8>`, `vec<f4e2m1fn,32>`) and does the
  bitcast to the intrinsic's integer operand types itself.

**Format check.** An fp8 atom on a target whose native format differs from the operand type declines
cleanly: "std.mma: gfx950 matrix instructions read OCP fp8; f8e4m3fnuz operands need `via = "f16"`".

**Clean decline everywhere else**, naming the target and the instruction family it lacks. An author can
then write one fp8 GEMM that runs natively on gfx942 (FNUZ), gfx950, gfx12 and gfx1250 (OCP), and an MX
GEMM on gfx950 and gfx1250.

**Emulation is explicit.** `via = "f16"` (or `"bf16"`) builds an atom that converts operands exactly to
f16 and uses the f16 atom. Products of fp8 values are exact in f32, so results differ from the native
instruction only in summation order. The requirements make emulation a separate engine, so it is never
chosen by default ([Q8](#12-open-questions)). Integer atoms (i8, iu8, iu4) follow the same pattern, with
the signedness flags of `iu8` and `iu4` as atom options.

## 7. Other standard-library modules

The layering rule stays: only L0 branches on the target.

| Module (layer) | Change |
|---|---|
| `std.types` (L0) | Bit widths for the new types (`std/types.lua:16`); `is_storage(t)`; `format(t)` returning exponent bits, mantissa bits, bias, special-value kind and max; `packing(t)` (elements per byte group). `is_float` stays false for storage types. |
| `std.target` (L0) | `fp8_format` read from the compiler's `target.fp8_format` (same values as today, so byte-identical); facts for the scaled conversions, the f8f6f4 instructions and the LDS transposing loads for 4, 6 and 8-bit data. |
| `std.convert` (L0) | `encode_scaled`, `decode_scaled`, packed forms that use the 2, 8, 16 and 32-wide instructions where they exist; `e8m0` helpers (`from_f32{rule}`, `to_f32`, `to_scale_operand`); unsigned saturating narrow `to_uint_sat` next to `to_int_sat`. |
| `std.math` (L0) | Unchanged: compute types only. `math.max(a, b, "propagate")` is the NaN-preserving form the saturating clamp needs. |
| `std.mma`, `std.mfma`, `std.wmma` (L0) | The atoms of [§6.3](#63-proposal-atoms), including gfx1250, and sparse atoms. |
| `std.shuffle`, `std.reduce`, `std.scan` (L0/L2) | Move storage values as raw bits: any type whose width divides 32 is packed into an `i32` and moved. Reductions stay on compute types. `quant.amax` uses `reduce` on `|x|` in f32. |
| `std.view`, `std.buffer`, `std.copy`, `std.lds` (L1) | Sizes from `std.types.bits`, so sub-byte element offsets become byte offsets. `copy.plan{vec = ...}` counts elements. Named options for gfx950's `ds_read_b64_tr_b4/b8` and `ds_read_b96_tr_b6`, and gfx1250's transposing global and LDS loads, which MX GEMMs need for the B operand. |
| `std.quant` (L2) | [§5.2](#52-proposal), plus asymmetric uint8 quantization with a zero point, int4 pack and unpack (two per byte, eight per `i32`), and bf16 and f16 inputs (today it takes f32 only). |
| `std.epilogue` (L4) | `dtype` may be a storage type, with `scale`, `sat`, `round` and an optional amax output for the next step's scale. The fusion hook still receives f32, so fused pointwise work keeps compute precision. |
| `std.rng` (L2) | Supplies the random words for `round = "sr"`. The words are deterministic per element, so results are reproducible. |
| `std.block.quant`, `std.block.gemm` (L4) | Low-precision variants composed from the above. These are reference kernels, not compiler features. |

## 8. Compiler changes

Everything below concerns types, conversion semantics, safety or per-target admission, which is what the
[standard-library design](std-library-design.md#where-code-belongs) reserves for the compiler. The
compiler learns no library module.

| # | Change | Where |
|---|---|---|
| C1 | Nine scalar kinds, appended to `Scalar` after `F64` so existing values keep their numbering. A new `isStorageElem()` predicate. Every use of `isFloatElem()` / `isIntElem()` is audited, because `isIntElem()` is today simply `!isFloatElem()` and would otherwise admit integer arithmetic on fp8. | `src/ir/ir.h:40`, `:84`; `src/ir/ir.cpp` |
| C2 | Parsing and printing of the type names; `vec<T,N>` validity for sub-byte types (`N·bits % 8 == 0`); pointer element types. | `src/ir/ir.cpp` (`parseType`) |
| C3 | LLVM type mapping: 8-bit → `i8`; packed sub-byte → `<B/32 x i32>` or `<B/8 x i8>`. Sub-byte pointer arithmetic in bytes (`i·bits/8`) with the packing-group check for constant indices. | `src/codegen/llvm_emit.cpp:295` |
| C4 | Verifier rules of [§4.1](#41-what-is-allowed-on-storage-types), each with its own diagnostic; `jitkc.intrinsic` refuses storage-typed operands and results. | `src/ir/ir.cpp`, `src/front/lua_front.cpp` |
| C5 | `Cast` carries `round`, `sat`, `nan` and an optional `rng` operand. A BIR legalization step after the front end lowers storage casts for the target: an intrinsic call where the table admits one for the exact format, otherwise the integer sequence. Doing it at BIR level keeps the lowered form visible in `jitkc bir`, counted against the operation cap, and testable without a GPU. | new `src/ir/legalize_lowprec.cpp`; `src/codegen/llvm_emit.cpp:611` |
| C6 | `jitkc.const` exactness check; `jitkc.const_bits`. | `src/front/lua_front.cpp` |
| C7 | `fp8_format` in the target table, from the measurements in [§2](#2-hardware-facts-measured), exposed as `target.fp8_format` and in `jitkc_target_facts_json`. | `src/desc/descriptor.cpp:373`, `src/desc/descriptor.h:111` |
| C8 | Intrinsic rows: the 106 conversion, 49 sparse and remaining gfx1250 matrix rows, plus `dot4.f32.fp8*` and `sdot`/`udot`/`sudot`. These come from the planned [generated intrinsic table](work-areas.md#a-generated-intrinsic-table-m), which also checks immediate operands (matrix format codes 0–4, `op_sel`, `scale_sel`). | `src/core/intrinsics.cpp` |
| C9 | Descriptor param types; hipDNN data-type mapping in the generator. | `src/desc/descriptor.cpp`, `jitkc hipdnn` |
| C10 | `jitkc_args_set_bits`; one-byte packing of 8-bit by-value params; `jitkc_args_set_float` refuses storage params. | `include/jitkc/jitkc.h:229`, `src/api.cpp:904` |
| C11 | Prerequisite fixes in the same code: f16 ↔ bf16 `cast` (today an invalid `fpext`, `src/codegen/llvm_emit.cpp:631`) and float → `i1` (today `fptosi`: 1.0 becomes poison, and bf16 → `i1` aborts LLVM). | `src/codegen/llvm_emit.cpp` |

Diagnostics name the failing rule and the source line, as every compiler diagnostic does. For example:
`cast: f8e4m3fnuz -> f32 on gfx950 uses the software path` is not a diagnostic but an artifact note, so an
engine can tell that a conversion is not native.

## 9. Testing

### 9.1 References

- **Format conversions:** the bit-level conversion functions of hipDNN's data SDK (every format here, with a
  `saturate` flag for OCP fp8), copied with their source commit as the [testing
  strategy](testing-strategy.md#references-by-kernel-family) requires. Three additions are written here,
  because hipDNN does not have them:
  - non-saturating FNUZ (hipDNN's FNUZ conversions always saturate, but the hardware does not);
  - stochastic rounding;
  - the NaN policies of [Q3](#12-open-questions) (hipDNN maps NaN to +0 for fp4 and fp6).
- **Block scaling:** hipDNN's CPU block-scale quantize and dequantize references (every input, output and
  scale type here, block size along any axis), copied the same way.
- **PyTorch:** a one-time cross-check, recorded with the reference: the CPU model agreed with PyTorch's casts
  on every non-NaN input of the f32 set for all four fp8 types.

### 9.2 Suites

| Suite | Needs | Content | Defect it catches |
|---|---|---|---|
| Language (compiler) | CPU | Type parsing; one refusal per verifier rule, each checked by mutation; `cast` lowers to the hardware instruction on processors that have it (an ISA check where the form matters) and to the integer sequence elsewhere; constants | A storage type accepted where it must not be; a missed hardware path |
| Conversion conformance (compiler) | GPU | Decode of every code of every type (256 / 64 / 16 codes); encode from f16 and bf16, all 65,536 inputs each; encode from f32 over the class-exhaustive set of [§2.1](#21-method); `sat` true and false; `round = "sr"` with random and swept `rng`; every target family. The software path runs on gfx1151 and gfx90a, and also on gfx942 (OCP types) and gfx950 (FNUZ types), so both paths are covered on hardware with fp8 instructions, with no test-only compiler switch. | Any wrong bit in either path |
| Scaled conversion (std self-test) | GPU | E8M0 scales: codes 0, 1, 126, 127, 128, 254, 255 and random; f32 scales; every rule; against hipDNN's block-scale references | Scale application, rule, saturation |
| Quantization (std self-test) | GPU | Every granularity of [§5.2](#52-proposal) on small tensors, against hipDNN's block-scale references | Indexing and reduction of scales |
| MMA atoms (std self-test) | GPU | Each atom on each target it claims, against a CPU GEMM of the decoded values. Test data are drawn from values whose products and partial sums are exact in f32 (small integers times powers of two), so the comparison is **bit-exact** whatever the hardware's summation order. Special values (NaN, Inf, ±0) and scale codes are tested separately. | Lane maps, operand packing, format mix-ups |
| Compile matrix (std) | CPU | Every module × target × type it claims compiles; every unclaimed combination declines cleanly | Declines that crash instead |
| Byte identity | CPU | Every existing kernel before and after each work package ([§11](#11-existing-kernels-stay-byte-identical)) | Unintended code changes |

### 9.3 Tiers and budgets

| Tier | Content | Budget and reason |
|---|---|---|
| Smoke | Decode of all codes of all types; f16 → each fp8 type exhaustive; one MMA atom on the local GPU | ≤ 15 s total. All inputs fit in one kernel launch per type; compile time dominates. |
| Wide | All conversion conformance on the local GPU; every std self-test of [§9.2](#92-suites); compile matrix | ≤ 3 min, estimated: about 40 small kernels at 1–3 s compile each, GPU time under 1 s, and a CPU reference of a few million table-free conversions. Measured when the suite exists, and the budget revised with its reason. |
| Full | The same on every hardware family; atoms on every target | Part of the nightly hardware lanes. No 2^32 sweep: the f32 input set already covers every rounding case for formats with up to six mantissa bits. |

No snapshot gates: every check compares against a reference or states a budget with its reason.

## 10. Work packages

Sizes: S (days), M (one to two weeks), L (several weeks). Each package lists what must already be done,
and how it is verified.

| # | Package | Size | Depends on | Verification |
|---|---|---|---|---|
| 0 | **Hardware facts:** check in the probe kernels and the format model; run them on gfx1200 and gfx1250 when hardware is available; record the results in the knowledge base | S | — | Probe outputs against the model; current results in [§2](#2-hardware-facts-measured) |
| 1 | **Cast fixes:** f16 ↔ bf16 and float → `i1` (C11) | S | — | Language tests; byte identity of all kernels |
| 2 | **Generated intrinsic table** including the low-precision rows and immediate-operand checks (C8) | M | — | Probe matrix and assembler, the existing intrinsic matrix test; no kernel changes |
| 3 | **Types:** C1–C4, C6 (parse, print, LLVM mapping, verifier, constants, sub-byte addressing) | M | 1 | Language and diagnostics tests; byte identity of all kernels |
| 4 | **Conversions:** C5 (legalization, both paths, `rne`/`sr`/`sat`/`nan`, E8M0 rules, packed vectors) | L | 2, 3 | Conversion conformance suite (package 6) on gfx1151, gfx942, gfx950, gfx1201 |
| 5 | **Descriptor and C API:** C7, C9, C10, hipDNN data-type mapping | S | 3 | C API tests (packing, facts); generated hipDNN descriptors |
| 6 | **Conformance suite and references:** copied hipDNN conversion and block-scale references with the three additions; tiers and labels | M | CPU reference: none; GPU runs: 3 | The suite fails on a mutated conversion (one mutation per rule) |
| 7 | **`std.types`, `std.target`, `std.convert`** ([§7](#7-other-standard-library-modules)) | M | 4, 5 | Self-tests; byte identity of kernels using the modules |
| 8 | **`std.quant`**: granularities, MX block, rules, int8 asymmetric, int4 | M | 7 | Self-tests against hipDNN block-scale references |
| 9 | **Dense atoms**: fp8/bf8 (gfx942, gfx950, gfx12, gfx1250), i8/iu8/iu4, scaled f8f6f4 (gfx950, gfx1250), explicit `via` emulation | L | 2, 3, 7 | Bit-exact atom tests per target; compile matrix |
| 10 | **Sparse atoms** (`smfmac`, `swmmac`) | M | 9 | Atom tests with 2:4 data per target |
| 11 | **Data movement and epilogues**: views, copies, transposing loads, low-precision epilogue stores | M | 3, 7 | Self-tests; byte identity of existing users |
| 12 | **Reference kernels**: an fp8 GEMM (per-tensor scales), an MX GEMM, quantize and dequantize at each granularity, built only from the library | M | 8, 9, 11 | Kernel reference tests; performance against existing engines |
| 13 | **Documentation**: language reference, module docs, knowledge-base pages per processor | S | alongside 3–11 | The knowledge-base drift check |

Packages 0, 1, 2 and the CPU half of 6 can start at once and run in parallel. After 3, packages 4, 5 and
11 can proceed in parallel; 9 can start on its contract and lane maps as soon as 3 lands. Migrating the
ported kernels to the typed forms is not in this plan. It would be a separate, optional step, taken
kernel by kernel under the byte-identity check.

## 11. Existing kernels stay byte-identical

- **What existing kernels use:** `i8`, `i32` and `i64` storage, `jitkc.intrinsic` calls to the conversion and
  matrix intrinsics, `bitcast`, `cast` between existing types, and `std.convert` / `std.quant` /
  `std.target` functions that exist today. None of these change.
- **Why they cannot change:**
  - the new scalar kinds are appended, and the LLVM types of existing scalars are untouched;
  - storage types are new spellings that no existing source uses, and the new verifier rules apply only
    to them;
  - `jitkc.intrinsic` with integer operands keeps today's behaviour; the generated table only adds rows, and
    its first version is checked to admit every pair the hand-written table admits;
  - library changes are new functions and options. `std.target.fp8_format` keeps its values, now read
    from the compiler.
- **The one semantic fix** (float → `i1` `cast`) could change a kernel that relies on today's `fptosi`
  behaviour. Package 1 checks byte identity over every kernel. A kernel that changes is listed and the
  fix waits for a decision, as the [library rules](std-library-design.md#zero-cost-and-byte-identity)
  require.
- **The check:** the existing byte-identity harness (front-end BIR comparison, then code objects for
  differing variants) over every kernel's knob space on representative RDNA and CDNA targets, run for
  every package that touches the compiler or the library.
- Content keys change with every compiler build, as they always do. Code objects must not.

## 12. Open questions

| # | Question | Options | Recommendation |
|---|---|---|---|
| Q1 | Type names | MLIR and PyTorch style (`f8e4m3fn`, `f8e5m2`, `f8e4m3fnuz`, `f8e5m2fnuz`, `f8e8m0fnu`, `f6e2m3fn`, `f6e3m2fn`, `f4e2m1fn`, `i4`); the ported kernels' style (`fp8e4m3`, `bf8e5m2`, …); hipDNN style (`fp8_e4m3`, …) | **MLIR and PyTorch style.** The suffix states the special-value rules, the names match what frameworks hand to hipDNN, and `bf8` is an AMD-only name for E5M2. |
| Q2 | Default saturation of `cast` | Non-saturating (hardware, PyTorch); saturating (hipDNN's conversion default) | **Non-saturating**, with `sat = true` explicit. It is what the instruction does, so the default costs nothing, and it matches PyTorch. Quantization helpers that need saturation ask for it. |
| Q3 | NaN codes | Any NaN of the format (compare NaN-ness only); sign-preserving canonical codes as PyTorch (an estimated two extra VALU instructions per element on OCP hardware); for fp4 / fp6, ±max (gfx950 hardware) or +0 (hipDNN) | **Any NaN by default**, `nan = "canonical"` for byte-exact PyTorch output. **±max for fp4 / fp6**, as the hardware does; ask hipDNN to align its reference, or record the difference in the copied reference. |
| Q4 | E8M0 rounding and MX scale rule | `floor` (OCP MX, hardware scale operand, hipDNN's f32 → E8M0), `ceil` (hipDNN's block-scale quantize), `nearest` (PyTorch) | **No default:** `cast` to E8M0 and `quant.scale{kind = "e8m0"}` require the rule. Three references disagree, and a silent default would make one of them wrong. |
| Q5 | Where plain conversions are implemented | Compiler, hardware and software paths (this proposal); library only, with the compiler refusing casts where no instruction exists | **Compiler.** A cast must mean the same on every target without a target branch in every kernel; the software path is a fixed sequence, tested exhaustively once. |
| Q6 | Sub-byte addressing | Element-indexed pointers with a packing-group rule (this proposal); PyTorch-style container types (`f4e2m1fnx2`, one per byte) | **Element-indexed.** Views, strides and coordinates stay in elements for every type; the packing-group rule is checked where indices are constant. |
| Q7 | Software conversion where the hardware has the other fp8 format (OCP on gfx942, FNUZ on gfx950 and gfx12) | Allow (exact, slower) with an artifact note; refuse | **Allow with a note.** The result is exact, so this is not reduced precision; the note lets an engine prefer a native variant. |
| Q8 | Emulated low-precision matrix atoms (`via = "f16"`) | Offer as an explicit option; leave to kernels | **Offer, explicit only.** Products are exact; only summation order differs. The requirements make it a separate engine, and an explicit option keeps it from being chosen by accident. |
| Q9 | gfx1250 and gfx1200 facts | Wait for hardware before enabling their hardware paths; enable from compile-level checks | **Enable conversions on gfx1250 and gfx1200 only after the probe runs on them.** Until then they use the software path, which is exact. gfx1250 matrix atoms stay behind the same gate. |
