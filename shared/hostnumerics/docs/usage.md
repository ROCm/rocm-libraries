# HostNumerics concepts and usage

## Mental model

```text
 product descriptors and buffers
              |
       product-owned adapter
              |
              v
  ScalarType + Shape + Layout + Tensor
              |
       +------+------+----------+
       |             |          |
       v             v          v
  generation   reference math  comparison
       |
       +---- block-scaled (MX) generation
                         |
                         v
            optional AMD GPU layout transform
```

The arrows point from product code into reusable code. `hostnumerics` never
depends on a consuming product, HIP, or a GPU runtime. The AMD GPU layout
module is a separate CPU implementation that rearranges already-generated
bytes into an architecture's physical format; generic tensors and numerical
operations do not depend on it.

## Tensors and layouts

A `Tensor` combines four things that should not travel as unrelated arguments:
the `ScalarType` of each element, a logical `Shape`, an affine `Layout`, and the
encoded backing storage. The layout maps logical coordinates to storage
offsets, so the same tensor model represents row-major and column-major data,
padding, batches, transposed views, offsets, and negative strides.

Tensor storage is owned or lifetime-anchored. Copying a `Tensor` creates a
shallow handle to the same bytes; `deepCopy()` makes an independent value.
Factories also support copying native values, preserving exact encoded bytes,
or sharing externally owned mutable storage. This makes ownership explicit at
the boundary instead of passing an untracked pointer beside separate type and
stride metadata.

`broadcastTo()` creates a shallow zero-stride view using NumPy's trailing-axis
broadcasting rules. Elementwise `add` and `multiply` therefore consume ordinary
tensors without separate axis or replication descriptors.

`ScalarType` includes ordinary integer, floating-point, and complex types as
well as the packed FP4, FP6, Int4, and UInt4 encodings and the scale formats used by
MX. A complex element stores an FP16, BF16, FP32 or FP64 real component, then an
imaginary component of the same type. Strides are measured in logical elements
even when several encoded values share one byte.

Rank-zero tensors represent runtime-typed numerical values without a parallel
scalar container. Operations also accept ordinary native C++ numbers where that
is convenient; they are converted to a rank-zero tensor of the other operand's
type. `Tensor::item<T>(options)` returns a rank-zero value as a chosen native C++
type.

Reading or writing an element (`item`, `loadAs`, `storeFrom`), creating a tensor
from values of another type (`Tensor::scalar`, `copyValuesWithConversion`) and
`copyConvertedTo` take `ScalarConversionOptions`, as `encodeScalar` and
`decodeScalar` do. Constructing a tensor from native values of the matching type
(`Tensor(value)`, `copyNativeValues`, `copyNativeStorage`) is exact and takes no
options. Operations that round results to an output type, including recipe
generation without options, truncate and wrap integers as a C++ cast does,
saturate Int4 and UInt4, and use the floating defaults. A native number operand
also truncates and wraps integers, but rounds a floating-point value once to the
other operand's type (`FloatingSourcePrecision::Direct`), as NumPy converts a
Python scalar operand.

`PeriodicInitialization` repeats an encoded seed tensor across a logical shape
of the same rank. It owns a compact snapshot: changing the original seed cannot
change later fills. `fillInto(destination, logicalOrigin)` fills a region using
global coordinates, preserving the destination's layout gaps and packed bits.
For example, a seed of shape `{2, 3}` can fill shape `{5, 7}` in any sequence of
chunks; each value comes from seed coordinate `{row % 2, column % 3}`. The
operation applies to every scalar encoding and does not require a GEMM or
integer-valued data. Convert the seed explicitly before constructing the
initialization if another stored type is required.

`preparePeriodicMatmul` reuses periodic definitions to compute small reference
products and check bounded output regions. It offers exact-integer and
floating-point contracts, described in
[periodic verification](periodic_verification.md). `prepareFreivalds`
instead accepts ordinary eligible integer-valued inputs and prepares modular
projections, with bounded recomputation for rounded output values. Its
[numerical and observation contracts](freivalds_verification.md) are
independent of device execution. Both verifiers retain immutable preparation
state for reuse across output checks.

`verifyExactActivation`, `verifyExactSum` and `recoverExactMaximumAbsolute`
cover supporting checks on auxiliary outputs and reductions. They accept
owned Tensor handles, retain strict exactness guards, and reuse the ordinary
activation, reduction, conversion and comparison operations. See the
[exact-check contracts](freivalds_verification.md#supporting-exact-checks).

## Deterministic generation

A `GenerationRecipe` fixes the value generator and its seed. Pass the order
when generating a tensor so that the same recipe works across shapes and views.

```cpp
using namespace roc::hostnumerics;

// Fill a 2-by-3 F32 tensor with reproducible values sampled uniformly from
// the range -1 to 1, numbering elements with the last dimension fastest.
GenerationRecipe recipe = GenerationRecipe::realOnly(
    GenerationRecipe::uniformReal({.lower = -1.0, .upper = 1.0}), 17);
Tensor values = generate(ScalarType::Float32, Shape{2, 3}, recipe, Permutation::identity(2));
```

Pass a `Permutation` listing all axes from slowest to fastest to `generate`,
`generateAt` and `generateMx`. For a tensor of rank `r`, `Permutation::identity(r)`
numbers the last axis fastest and `Permutation::reverse(r)` numbers the first
axis fastest. For example, `Permutation{1, 0}` numbers rows first in a matrix.
The order maps each coordinate to a sample independently of storage strides.
An empty permutation applies only to a scalar. Structured sparsity also takes
the order at execution to number the lines used for slicing and random group
selection.

Each generation call uses the seed in its recipe. Give each operand its own
seed so that skipping one operand preserves the values of the others. For
example, three matrices can share an order and use an optional bias vector.

```cpp
const auto matrixOrder = Permutation::identity(2);
generate(a, recipe.withSeed(seed), matrixOrder);
generate(b, recipe.withSeed(seed + 10), matrixOrder);
if (useBias)
    generate(bias, recipe.withSeed(seed + 20), Permutation::identity(1));
generate(c, recipe.withSeed(seed + 30), matrixOrder);
```

The counter-based generator mixes the complete seed, so adjacent seeds are
valid. Sampling depends on the logical index, coordinates and seed. Results
are independent of loop order and thread count. Complex Cartesian generation
uses separate streams for the real and imaginary components.

Each component starts with a scalar source and applies transforms in call order.
For example, `serialIndex().sin().abs()` evaluates `abs(sin(i))`, and
`constant(1).onDiagonal(0, 1)` generates an identity on each matrix slice.
`choice({-1, 0, 1})` samples one candidate per element. Integer constants
and choices retain their full signed or unsigned width through masks and
conversion. Arithmetic transforms compute in double.

`binomialHalf(n)` counts successes in `n` independent fair trials, for `n`
from 0 through 64. Applying `.exp2()` maps the count `k` to `2^k`.
`withIndexOffset(offset)` adds to the sampling index while preserving
coordinates and storage addresses. Generation rejects an overflowing sampling
index before writing the destination.

The `generate` and `generateAt` overloads accepting `ScalarConversionOptions`
select source precision and overflow behavior for encoded floating storage.
`ScalarConversionOptions` requires the integer rounding and overflow policies;
the encoded-storage choices default to nearest-even BF16 rounding, an FP32
intermediate, each format's overflow policy and nearest E8M0 rounding. Native
destinations ignore the encoded-storage choices.
`FloatingSourcePrecision::Direct` retains the double significand until FP16,
BF16 or narrower destination rounding. `Float32` preserves the intermediate
FP32 conversion. `FloatingOverflow::SaturateFinite` maps infinity to the largest
finite destination value; `FormatDefault` retains each format's existing policy.
Generation uses the same conversion checks as `Tensor::storeFrom`. A finite
value outside the Float32 range raises an error for a Float32 destination
or a component of ComplexFloat32. ComplexFloat16 and ComplexBFloat16 follow
the corresponding FP16 and BF16 policies for each component.
`E8M0Underflow::FlushBelowFloat32Normal` maps values below `2^-126` to raw zero,
which decodes as `2^-127` in E8M0. `Nearest` uses arithmetic midpoint rounding
with an even biased exponent.

## Tutorials

The complete C++ and Python walkthroughs are
[`examples/tutorial.cpp`](../examples/tutorial.cpp) and
[`examples/tutorial.py`](../examples/tutorial.py). They progress from basic
tensors through deterministic generation, broadcast arithmetic,
ordinary/integer/complex matrix multiplication, MXFP4 generation, higher-level
operations, zero extents, and comparison diagnostics.

## Reference operations

The component provides CPU references for matrix multiplication, elementwise
tensor arithmetic and activations, product epilogues, reductions, and
structured sparsity. The tutorials build softmax and LayerNorm from reductions,
broadcast arithmetic, exponentials and square roots. Storage, compute, accumulator, and result
types stay explicit because the purpose is to model low-precision behavior
rather than silently promote every calculation to the host's preferred type.

Some operations have two forms. The ordinary form accepts tensors and options, then
allocates and returns its output tensors. An `...Into` form accepts
caller-owned destinations when a product needs a particular layout, wants
in-place operation where it is valid, or needs only selected outputs. Product
adapters translate raw pointers and enums before calling either form.

Zero-length dimensions are valid. A matrix multiplication with zero M or N
does no work, while zero K produces the additive-identity product. Product
adapters compose any C or epilogue terms afterward and preserve a zero batch
count as empty work.

`add`, `subtract` and `multiply` broadcast along trailing dimensions. With
matching operand types, `x + y` and `add(x, y)` return that same type. The
explicit overloads let callers choose separate compute and output types or
write into a supplied tensor. Product adapters use these operations to
express `alpha * product + beta * c`.

In Python, a number operand rounds once to the compute type. When only the
output type is supplied, it also determines the compute type. Passing
`None` for both types gives the same arithmetic as the two-argument call.
For example, if `x` is an FP16 zero and `v = 1 + 2**-11 + 2**-30`, both
`x + v` and `add(x, v, None, None)` round up to `1 + 2**-10`.

For a complete matrix product, choose the output type, accumulator type and backend.
The owning form returns a compact matrix with the last dimension fastest. Pass an
output layout to change its storage, or use `matmulInto` to fill an existing matrix
and preserve its padding.

```cpp
const MatmulOptions options(ScalarType::Float32);
const Tensor product = matmul(a, b, ScalarType::Float32, options, GemmBackend::Blocked);
matmulInto(a, b, padded, options, GemmBackend::Blocked);
```

```python
f32 = hn.ScalarType.Float32
product = hn.matmul(a, b, f32, f32, backend=hn.GemmBackend.Blocked)
hn.matmul_into(a, b, padded, f32, backend=hn.GemmBackend.Blocked)
```

Both languages use the stored operand types by default, with no scaling or
conjugation. FP16 and BF16 accumulators round after each product and sum.
The other accumulators use full register precision. `MatmulOptions` and the
corresponding Python keywords select input quantization, block scales,
conjugation, math mode and rounding. The optional C++ BLAS component provides
`matmulWithBlasBackend` and `matmulIntoWithBlasBackend`.

For a sampled result, pass both a selection and its logical order to
`matmulInto` (Python `matmul_into` with `indices` and `index_order`). Only
selected coordinates are written. An empty selection writes nothing.

## Numerical comparison

Comparison consumes two tensors and a policy, then returns structured evidence
rather than printing or depending on a test framework. Policies cover exact,
absolute, relative, and ULP comparisons; NaN and infinity behavior; norms;
selected logical elements; and unwritten sentinel regions. Product code decides
how to render the result and attach its own problem context.

An explicitly passed `ComparisonOptions{}` uses zero absolute and relative
tolerances. Caller-supplied tolerances use NumPy's `allclose` relationship:

```text
absolute_difference <= absolute_tolerance
                     + relative_tolerance * abs(expected)
```

`ElementwiseToleranceModel::SymmetricUnitScaled` instead scales the sum of both
magnitudes plus one. `strictElementwiseTolerance` selects `<` at the boundary,
and `arithmeticPrecision` chooses float or double evaluation. These settings
allow product adapters to preserve their existing numerical validation rules
without reimplementing tensor traversal or reporting.

## Block dequantization and MX data

Block-scaled matrices share a scale across consecutive elements along one axis.
`dequantizeBlocks` (`dequantize_blocks` in Python) reads the stored codes, subtracts
the optional zero point, and multiplies by the scale in Float32. The scale matrix
follows the operand axes, with one entry per block including a partial final block.
Zero points can be a scalar or a tensor that broadcasts to the scale matrix.
The output type selects FP16, BF16 or FP32 rounding.

`generateMx` accepts the same `GenerationRecipe` as `generate`. It returns
the packed data and its scales in MX's natural layout.
`MxTensor::dequantize` decodes their current values into compact FP32 columns.

For numerical data, set the scale to `MxScaleGenerationMode::Derived` to
choose it from the values in each block. To supply scales, pass a tensor
broadcastable to the natural scale shape. A scalar such as `Tensor(2.0)`
applies to every block. The generator encodes the scales before dividing
source values by them. For example, source value 2 with scale 2 stores 1.
`RandomFinite` samples positive finite scales with a separate counter stream.

Use `MxTensor::allocate` and fill `data` and `scales` separately to generate
stored values independently. A raw data recipe writes its codes directly
and requires a scale tensor or `RandomFinite`. For numerical recipes,
`representedValueRange` optionally bounds the decoded values. Generation
fails if a chosen scale has no same-sign data code in that interval.

Natural scale layout is architecture-independent. Products that need a
GFX950- or GFX1250-specific physical scale layout pass the natural bytes to the
separate AMD GPU layout target. That boundary keeps GPU storage conventions out
of the tensor and reference-operation layers.

## Python use

Python callers pass arithmetic types, generation seeds and execution policies
explicitly. Optional input tensors can be omitted.
`copy_from_numpy(array, layout="compact")` copies exact encodings in C order. With `layout="preserve"` the copy keeps the NumPy element strides and zero-fills gaps. Use `Tensor.from_storage` to supply the entire encoded span, including padding or sentinels. `copy_from_numpy_converted` and `Tensor.to` convert to a named ScalarType with explicit conversion options. `Tensor.from_values` accepts a flat sequence of Python numbers, preserving signed and unsigned 64-bit integer sources. `decode_to_numpy` returns an independent array of decoded values and accepts an optional output dtype.

Shape defines an ordered set of coordinates to visit from either an IndexRange or an explicit sequence of flat indices, with an axis order passed separately as a Permutation. A Permutation lists every axis once, from slowest to fastest; its constructors validate the entries and are explicit, so a list of indices or extents is never accepted as an order. `Permutation::identity(rank)` makes the last axis fastest and `Permutation::reverse(rank)` the first. IndexRange requires a start, exclusive stop and nonzero stride, in that order; `IndexRange::all(stop)` supplies the contiguous range `[0, stop)`. A range whose stop exceeds the shape's element count is rejected, as is an explicit index outside the shape. Explicit indices are visited in the order given, including repeats. Shape checks the order's rank and every bound before traversal, even for empty work. Range traversal streams coordinates without materializing an index list. Layout converts coordinates to storage offsets.

IndexRange::count() counts entries without enumerating them, and IndexRange::indices() materializes those entries only when requested; a start at or beyond the stop yields no entries. Numerical invocation boundaries validate and bind the count, order and index lookup without expanding ranges. Shape::forEachCoordinate supplies coordinates for whole-tensor loops, partial copies and batch projection; its callback borrows a reused coordinate span. Python Shape.selected_coordinates returns owning lists. primeIndexRange, in the sampling header, samples with the smallest prime stride not less than the logical element count divided by the requested count, so the sample count is approximate; a request of zero selects no index.

The `hostnumerics` module mirrors the tensor, generation, operation, and
comparison APIs shown in the Python tutorial above. Python operations accept
tensors and ordinary numeric operands directly; there is no public request,
operand, scalar, or result wrapper to construct.

Packed encodings remain packed in `Tensor.storage`. For example, copying a NumPy array of eight `ml_dtypes.float4_e2m1fn` values into a compact Tensor uses four bytes. Its default decoded NumPy dtype is float32.

`tensor.permute(axes)` returns a view whose axis `d` comes from source axis
`axes[d]`. For example, `Permutation([1, 0])` transposes a matrix. Python
`tensor.reshape(shape)` and C++ `reshapeSharingStorage` require the same element
count and contiguous values in C order. They never copy a noncontiguous input.
In C++, `tensor.select(axis, index)` fixes one coordinate and removes that axis.

Python tensors support integer positions and slices, including negative indices
and steps: `tensor[:, ::2, -1, :]` selects every other position on the second axis
and the last position on the third. Integer selections remove an axis; omitted
trailing axes receive full slices. One ellipsis fills the remaining axes, and
`None` inserts a singleton axis with zero stride. The result shares the original
storage, and writes through either handle are visible through the other. Selecting
all axes returns a rank-zero Tensor; use `.item()` to decode its scalar value.
`len(tensor)` returns the first-axis extent, and iteration lazily selects shared
first-axis views. Rank-zero tensors have neither length nor iteration.
Truth testing uses the numerical value when the tensor has exactly one element;
otherwise it raises an error because the truth value is ambiguous.
Boolean and array indices and indexed assignment are not supported.
The indexing contract preserves selected values and shared storage, rather than
every ndarray metadata convention. Shape and stride properties return lists,
and strides count encoded elements rather than bytes. Empty selections retain
the source offset; empty and singleton axes can have different strides from
NumPy without changing any addressed element. NumPy imports and exports copy,
and broadcast views remain mutable shared Tensor handles. `.item()` requires
a rank-zero Tensor, even when a higher-rank Tensor has only one element.
If a slice stride exceeds the representable range on an empty or singleton axis,
it retains the original stride because that axis never advances through storage.
