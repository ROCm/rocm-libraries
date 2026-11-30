# MMA Metadata and Queries

This reference describes the `MmaOp` metadata and `MmaCatalog` queries used to
select matrix operations. For the overall kernel-building workflow, see the
[authoring model](../architecture/authoring_model.md).

## Selection, IR Emission, and Dispatch

These APIs operate at different levels:

| API | Responsibility | Result |
|---|---|---|
| `target.mma.op_for_shape(...)` | Match one instruction's shape, A/B/C dtypes, family and scale contract in the target catalog | An `MmaOp`; no match returns `None`, ambiguity raises `ValueError`; no IR is emitted |
| `builder.mma(atom, a, b, c, *extra)` | Record the selected operation and its operands | One `tile.mma` IR operation; lowering later emits the LLVM intrinsic selected by `op_id` |
| `MfmaAtom.emit_scaled(...)` | Call the existing named 16x16x128 scaled-MFMA wrapper | Delegates to `builder.mma` with a fixed operation ID, regardless of the helper atom's shape or dtype. It passes the optional `a_format` and `b_format` (default `fp8e4m3`) to the builder. A and B must use the same format in this version |
| Operator dispatcher | Select a kernel implementation and specialization for a workload | A kernel builder and spec; that builder selects and emits instructions |

`mma` also accepts a raw operation-ID string, as the existing named wrappers
do. The selected `MmaOp` supplies accumulator size and dtype; the operation ID
identifies the concrete lowering. Matrix loads, packing and scale-tensor loads
belong to the surrounding kernel builder. A dispatcher is above this authoring
layer: request -> kernel/spec selection -> IR construction -> compilation/launch.
Direct examples may start from a spec and builder without dispatch.

### gfx950 Scaled-MFMA Paths

Both instruction shapes have rocKE lowering support, through different
authoring entrypoints:

| Path | Authoring entrypoint | Per-lane FP32 accumulator | Current consumer |
|---|---|---|---|
| Existing 16x16x128 scaled wrapper | `IRBuilder.mfma_scale_f32_16x16x128_f8f6f4(...)`, also called by `MfmaAtom.emit_scaled(...)` | 4 values | Direct operation authoring; `a_format` and `b_format` set the `cbsz` and `blgp` format selectors (default `fp8e4m3`). A and B must use the same format in this version. Every operand has 256 bits per lane |
| Unscaled 16x16x128 op for every format | `IRBuilder.mfma_f32_16x16x128_fp4fp6fp8(...)` | 4 values | Direct operation authoring; both scale operands are literal 0, and `a_format` and `b_format` select the data type. A and B must use the same format in this version |
| Existing 16x16x128 FP8 atom | `MfmaAtom.fp8_16x16x128().emit(...)` | 4 values | gfx950 FP8 fused-MoE dispatcher; the same scaled intrinsic is used with constant in-instruction scales |
| Native 32x32x64 scaled family | `op_for_shape(family="mfma_scaled", ...)`, then `IRBuilder.mma(atom, a, b, c, a_scale, b_scale)` | 16 values | Direct packed GEMM builder and untuned examples, with independent A/B formats and K32 E8M0 scales |

The [fused-MoE dispatcher](../../python/rocke/dispatch/families/moe.py) selects
the 16x16x128 FP8 atom on gfx950 and the 16x16x32 FP8 atom on gfx942. Its
[FP8 builder](../../python/rocke/instances/common/moe_fused_mega_fp8.py) uses
`atom.emit()` and applies FP32 block-scale factors outside the MFMA. It does
not call `emit_scaled()` with variable E8M0 operands. The native 32x32x64
GEMM instead loads raw E8M0 bytes and passes separate A/B scales to the
instruction. It currently has no GEMM dispatcher registration.

The new 32x32x64 lowering lives beside the existing 16x16x128 lowering in
[`core/lower_llvm.py`](../../python/rocke/core/lower_llvm.py) and
[`cpp/core/lower_llvm/mma.cpp`](../../cpp/core/lower_llvm/mma.cpp). Its catalog
and lane maps are in the existing architecture layer. The Python/C++
`instances/gfx950/block_scaled_gemm` builders and `examples/gfx950/gemm`
entrypoints mirror the gfx1250 scaled-GEMM structure. See the
[gfx950 family contract](../instances/gfx950_block_scaled_gemm.md) and
[example guide](../../python/rocke/examples/gfx950/gemm/README.md).

## Operand Metadata

MMA metadata stores three `srcs` and an independent `dst`. `srcs[0]` and
`srcs[1]` are the multiplicands; `srcs[2]` is the accumulator input. Each source
and the destination have their own dtype, fragment length, and layout. Historical
A/B/C projections refer to `srcs[0]`/`srcs[1]`/`srcs[2]`, matching the source
query arguments. Result consumers use `dst` and `dst_layout()` explicitly;
`dst_dtype` projects only the independent result dtype.

A source's optional `MmaScaleOperand` owns its scale `dtype`, `block_size`,
logical `frag_len`, and `layout`. `block_size` is the number of matrix elements
along K that share one scale value: 16 or 32, independently of the atom's K. Scale values are independent of matrix dtypes
and register carriers. Block sizes normalize to `MmaScaleBlockK.K16` or `K32`.
Generic metadata can describe different block sizes for each source. Scaled
WMMA requires a complete pair with a shared block size; its backend also checks
supported formats, fragment counts, and both accumulator and result dtypes.

`a_scale_dtype`, `b_scale_dtype`, `a_scale_frag_len`, and `b_scale_frag_len`
are computed compatibility properties. `scale_block_k` projects the shared
block size and raises when the two sources cannot form that shared contract.
Unscaled sources have `scale=None`; the compatibility properties return
`None` for their dtypes and shared block size, and zero for fragment counts.
Construct or replace the nested source descriptors to change scale metadata.
The JSON loader accepts indexed rows and legacy A/B/C rows with top-level scales;
conflicting indexed and legacy matrix dtypes or scales are rejected. Equivalent
aliases remain accepted. Legacy JSON C describes `srcs[2]`. In both row forms,
omitted `dst` inherits `srcs[2]`; an explicit result may differ. Present-null `srcs` or
`dst`, incomplete rows and missing dtype fields are rejected before scale merging.

Scale dtypes normalize to the string-backed `MmaScaleDType` enum: `E8M0`,
`E4M3`, or `E5M3`. Existing string inputs remain accepted, and string formatting
and JSON retain the canonical `e8m0`, `e4m3`, and `e5m3` spellings.
`fp8e4m3` is an alias for `E4M3`. E5M3 is an unsigned scale format, distinct from
the signed E5M2 matrix format: `e5m2`, `fp8e5m2`, `bf8e5m2`, and `bf8` are
rejected as scale dtypes. LLVM defines separate matrix and scale format names
in [WMMAMods](https://github.com/ROCm/llvm-project/blob/6bd443a039454b7d2d9f34740ce0a6e3c10ac8d4/llvm/lib/Target/AMDGPU/Utils/AMDGPUAsmUtils.h#L146).
Enum membership describes a format; supported operations still come from the
target catalog and backend.

## Scale Layouts

`a_scale_frag_len` and `b_scale_frag_len` count logical scale elements per lane.
`a_scale_layout()` maps `(lane, slot)` to `(row, K-group)`;
`b_scale_layout()` maps it to `(K-group, column)`. These instruction-local maps
are separate from register byte packing and global tensor strides. Unscaled
atoms default to zero scale fragments and absent maps. An unavailable map raises
`NotImplementedError`, including for a scaled atom whose layout is not verified.
The canonical accessor is `src_scale_layout(index)`; stored roles are
`scale_src0` and `scale_src1`, matching the ISA fields `SCALE_SRC0` and
`SCALE_SRC1`. The C source record owns `scale_dtype`,
`scale_block_size`, `scale_frag_len`, and `scale_layout`. Native consumers must
rebuild against matching ABI12 headers and libraries for the indexed struct
layout and role enum changes. ABI11 libraries are incompatible with this combined
native layout and are refused before binding; the recipe ABI remains 4.

### gfx1250 Scale Mapping and Packing

The ten gfx1250 FP8/BF8/FP6/BF6/FP4 scaled atoms provide these scale maps: lane `l` and
slot `j` map to `(l % 16, j)` for A and `(j, l % 16)` for B. Both half-waves
duplicate the scales. K32 uses four E8M0 elements per lane packed into i32;
K16 uses eight packed into i64, with slot `j` at bit offset `8*j`. Matrix A/B
maps for these atoms remain unavailable. The gfx1250 loader applies tile and
instruction-step offsets to the scale coordinates before applying tensor strides.

## Catalog Queries

For scaled operations, query the complete contract and pass the selected atom
to `IRBuilder.mma`:

```python
from rocke.core.arch import ArchTarget, MmaScaleBlockK, MmaScaleDType

atom = ArchTarget.from_gfx("gfx1250").mma.op_for_shape(
    family="wmma_scaled",
    src_dtypes=("fp8", "fp8", "fp32"), dst_dtype="fp32",
    scales=(MmaScaleDType.E8M0, MmaScaleDType.E8M0, MmaScaleBlockK.K32),
    m=16, n=16, k=128,
)
assert atom is not None
# result = builder.mma(atom, a, b, c, scale_a, scale_b)
```

All Python query methods accept `src_dtypes` and `dst_dtype`; native queries
provide corresponding `_indexed` entry points with the same optional scale filter.
Native three-dtype queries also accept a trailing nullable `dst_dtype` argument
(defaulted in C++). Omitted destinations default to `src2`, not a wildcard.
C callers must supply the trailing argument and rebuild against matching native
headers and libraries. When
Python callers also supply indexed source dtypes, each supplied legacy dtype
must agree with its corresponding source after alias normalization.

The instruction takes A and B as sixteen 32-bit words per lane. Each operand may
arrive in any shape its own matrix format allows:

| Operand holds | Shape | Reaches the register by |
|---|---|---|
| the sixteen register words | `vec<i32x16>` | nothing (passed unchanged) |
| 64 fp8 or bf8 values | `vec<fp8e4m3x64>`, `vec<bf8e5m2x64>` | one bitcast |
| the packed words of 64 fp6 or bf6 values | `vec<i32x12>` | four zero words appended |
| the packed words of 64 fp4 values | `vec<i32x8>` | eight zero words appended |

A mixed op such as fp8 x fp4 takes `vec<fp8e4m3x64>` for A and `vec<i32x8>` for
B. Any other shape is refused with an error naming the operand and the register
type, including a packed payload of fewer words than its format needs (an
incomplete matrix). These operations lower with LLVM 23 only.

For gfx950, select the 32x32x64 scaled-MFMA family in the same way. This
example selects FP8 A and FP4 B, with independent E8M0 scales over K32:

```python
atom = ArchTarget.from_gfx("gfx950").mma.op_for_shape(
    family="mfma_scaled",
    a_dtype="fp8", b_dtype="fp4", c_dtype="fp32",
    scales=(MmaScaleDType.E8M0, MmaScaleDType.E8M0, MmaScaleBlockK.K32),
    m=32, n=32, k=64,
)
assert atom is not None
# result = builder.mma(atom, a, b, c, scale_a, scale_b)
```

This operation takes two `vec<i32x8>` packed payloads, a `vec<f32x16>`
accumulator and two i32 scale operands. The catalog describes all 25 ordered
FP8/BF8/FP6/BF6/FP4 pairs. The scale-group K=32 is separate from instruction
K=64. The existing 16x16x128 scaled wrapper retains its fixed operation ID;
`MfmaAtom.emit_scaled()` does not perform this catalog lookup.

Omitting `scales` leaves scales unconstrained. Passing `(a_type, b_type, block_k)`
matches the scale contract exactly; `(None, None, None)` selects unscaled atoms.
Partially specified scale contracts are invalid. Enumeration
and existence queries may match several records, while `op_for_shape` and
`select_largest_k` reject ambiguous exact matches or largest-K ties. The C queries
use the same rules: a NULL `rocke_mma_scale_filter_t` pointer is unconstrained,
and `{NULL, NULL, ROCKE_MMA_SCALE_NONE}` requests an unscaled atom. The C block
enum has `ROCKE_MMA_SCALE_K16` and `ROCKE_MMA_SCALE_K32`, plus the unscaled
sentinel. Scale value formats are `e8m0`, `e4m3`, and `e5m3`, with
`fp8e4m3` accepted as an alias for `e4m3`; actual target support comes from the
catalog.

### Native C/C++ Atom Lookup

When holding an `ArchTarget`, use `rocke_archtarget_op_for_shape` from
`rocke/helper_rocke.core.arch.h`. It forwards to
`rocke_mma_catalog_op_for_shape(&target->mma, ...)`, which is also available
directly from `rocke/arch_target.h`. Both select the same catalog record.
Kernel builders use that record's operation ID, fragment sizes, and layouts;
support checks use the lookup to establish whether the requested atom exists.
The `(m, n, k)` arguments describe one instruction atom, not the full GEMM.

This C++ example selects the gfx1250 FP8 atom with E8M0 scales shared over K32:

```cpp
#include "rocke/error.hpp"
#include "rocke/helper_rocke.core.arch.h"

int main()
{
    try
    {
        const auto* target = rocke_archtarget_from_gfx("gfx1250");
        const rocke_mma_scale_filter_t scales = {"e8m0", "e8m0", ROCKE_MMA_SCALE_K32};
        const auto* atom = rocke_archtarget_op_for_shape(
            target, "wmma_scaled", "fp8", "fp8", "fp32", 16, 16, 128, &scales);
        return atom ? 0 : 1;
    }
    catch(const ckc::Error&)
    {
        return 2;
    }
}
```

The helper requires the trailing filter argument in both C and C++.
Pass `NULL` (`nullptr` in C++) for unconstrained scales, or a pointer to
`{NULL, NULL, ROCKE_MMA_SCALE_NONE}` to select only unscaled atoms.
The scale-contract rules above apply. Indexed queries default a NULL `dst_dtype`
to the third source dtype, matching Python's omitted `dst_dtype`. Required source
dtype pointers must be non-NULL; an explicit empty destination stays an exact
filter. Legacy three-dtype catalog queries use the same default: a NULL
`dst_dtype` selects the accumulator-source dtype (`c_dtype`, or `srcs[2]`).
An explicit `dst_dtype` filters the result independently, so it may differ from
`c_dtype`. Query `c_dtype` and the legacy C metadata accessors both describe
the accumulator input; destination metadata and queries remain independent.
No match, or a null target, returns
`NULL`; invalid filters and ambiguous matches raise `ckc::Error`. Handle those
errors at a C++ boundary before returning to C. In particular, the scaled
FP8/BF8/FP6/BF6/FP4 `16x16x128` shapes have both K16 and K32 records, so an unconstrained
lookup is ambiguous.

## Operation IDs and Migration

Scaled-WMMA IDs have the form
`wmma_<gfx>_<acc>_<MxNxK>_<a>_<b>_scale_<a_scale>_<b_scale>_k<block>`.
For example, `wmma_gfx1250_f32_16x16x128_fp8_fp8_scale_e8m0_e8m0_k32`
has atom K=128 and one scale per 32 K elements for both inputs. Both scale
types are written even when equal. Lowering reads the catalog fields, never
parses the ID, and selects LLVM intrinsic names and packed carriers separately.
The scaled backend requires exact integer `(16, 16, 128)` shape fields and
positive integer A/B carrier widths, checked independently before signatures are
constructed. Accumulator and result widths must each be exactly eight.

[`IRBuilder.mma`](../../python/rocke/core/ir.py) resolves the result element
type through [`dtype_to_ir_type`](../../python/rocke/core/ir.py), using
[`dst.dtype`](../../python/rocke/core/arch/target.py) for an object or the
catalog destination dtype for a raw ID.
This includes FP64 for supported MFMA atoms. A raw ID absent from the catalog
retains its historical FP32 dtype default; an unrecognized destination dtype
is rejected. Lowering enforces the selected instruction's operand and result
types.
Existing `wmma_scale*_f32_*` and dotted `wmma.scaled.*` IDs are retired, as are
the dedicated scaled builder wrappers; serialized IR using those IDs must be regenerated.
Use `tile.mma` with a resolved catalog atom. Other MMA operation IDs retain
their existing spelling.

## Logical TF32 operands

On gfx942, `tf32` (`xf32` alias) selects `mfma_f32_16x16x8_xf32` or
`mfma_f32_32x32x4_xf32`. Both take two logical TF32 A/B elements per lane;
C/D are FP32 with four or sixteen elements. FP32 queries retain the ordinary
FP32 atoms. The logical type uses one I32 storage word per element and is
bitcast to the intrinsic's float-vector ABI during lowering.

On gfx950, `tf32` selects the emulated `mfma_f32_16x16x32_xf32` or
`mfma_f32_32x32x16_xf32`: eight logical TF32 A/B elements per lane, C/D FP32 with
four or sixteen elements, so the same `(tf32, tf32, fp32)` query returns an atom with
the same operand ABI on either target. Such a row carries an `emulation` descriptor
(`MmaOp.emulation`, `is_native` is `False`) naming the physical BF16 atom it expands
into; its fragment lengths and layout maps are inherited from that atom, and
the catalog refuses a row whose physical atom is not a native atom of the same arch.
The lowering reinterprets the TF32 payload as FP32 and splits it, so no payload bit is
dropped; see the [emulation description](../architecture/xf32_bf16x3_emulation.md).

See the [TF32 numerical example](../../python/rocke/examples/gfx942/tf32_numerics/README.md)
for the distinction between raw FP32 payloads and explicit RNE preparation,
and for a reproducible comparison through both engines.

## FP64 operands

On gfx90a, gfx942 and gfx950, an `fp64`/`fp64`/`fp64` query selects `mfma_f64_16x16x4_f64`
(`m=n=16`) or `mfma_f64_4x4x4_f64` (`m=n=4`, four independent blocks). A/B take
one f64 element per lane, as `f64` or a one-element `vec<f64x1>` (reinterpreted
with one bitcast); another number format is rejected. C/D take four and one, so
`IRBuilder.mma` returns `<4 x f64>` or `<1 x f64>`. The accumulator element
follows the atom's `c_dtype`. Both C/D layouts differ from the f32 atoms (see
the [MFMA atom catalog](mfma_atom_catalog.md)). The probe instance
`instances/common/f64_mma_probe.py` (`build_f64_mma_probe(spec, arch)`) drives
both atoms through both engines on each of the three targets; the
[f64 GETT family](../instances/gett_f64.md) is their GEMM / contraction user.
