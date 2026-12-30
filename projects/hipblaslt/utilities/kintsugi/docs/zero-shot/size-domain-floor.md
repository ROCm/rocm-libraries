# Size-domain floor

The hipBLASLt API accepts sizes that no kernel derived for a library can serve. Kintsugi uses the
floor to exclude those sizes from the library's size domain before sampling. It builds the floor
from the generator's responses and saves the requests and refusals in the library record. Check the
floor when a library record reports `no kernel` for a size or when a selection check fails with a
reason that starts with `size domain:`.

[`floor.py`](../../advisor/zeroshot/floor.py) implements the floor, and the
[API reference](../api-reference.md) documents its functions. [Shape sampling](shape-sampling.md)
describes the size domain.

## Sizes without a kernel

TensileLite uses two kinds of size predicate to restrict the sizes that a kernel can serve.

- `LeadingFree0SizesGreaterOrEqual` and `LeadingFree1SizesGreaterOrEqual` require a leading free
  size to be at least the kernel's global read width.
- `BufferLoadOffsetLimitCheck` and `BufferStoreOffsetLimitCheck` require the operands to stay within
  the range of the kernel's 32-bit buffer offsets. Each check applies only when the kernel uses the
  corresponding buffer operation, so Kintsugi tests whether TensileLite can derive a kernel without
  buffer loads or one without buffer stores.

Neither kind of predicate becomes less restrictive when the read width, `DepthU`, or the macro tile
grows. Kernels with the narrowest reads, shallowest loops, and smallest macro tiles therefore refuse
the fewest sizes. If all of these kernels refuse a size, so does every kernel with equally strict or
stricter predicates. Kintsugi excludes that size from the domain before sampling and saves the
reason in the library record.

## Definition

The floor is a short list of kernels. It excludes a size only if every listed kernel refuses it,
while the [index limits and memory budget](shape-sampling.md#size-domain) apply independently. For
every kernel derived from a recorded request, at least one floor kernel has equally strict or weaker
size predicates. If all floor kernels refuse a size, none of the derived kernels can serve it.

Kintsugi obtains the size predicates from the generator's responses without duplicating the
generator's rules or hard-coding any sizes. After choosing the mode, opening the search space, and
placing the starting kernels, Kintsugi sends its requests to the oracle for the library's published
problem type.

The floor kernels take the least values found among the kernels derived from the
[recorded requests](#standard-of-evidence), so they bound those kernels only. A request that
Kintsugi did not send could produce a kernel with weaker predicates.

## Standard of evidence

The standard consists of five rules, which the code refers to as E1 to E5.

1. Kintsugi bases every exclusion on requests that it sent to the generator and saves each response
   with its request. After the last request, Kintsugi builds the evidence record from the responses,
   regardless of request order. The record includes the counts and the generator's refusal messages.
   For a read width that excludes sizes, it includes the refusals of the widths below the narrowest
   width that TensileLite derived.
2. All [six passes](#generator-requests) send their requests to the oracle for the published type.
   Four passes generate requests from previously derived kernels according to rules that are the
   same for every library.
3. If a pass exhausts its request budget, it establishes no bound for its field. The floor then
   takes the smallest possible value for that field, a 1 x 1 tile or a read of one element. During
   synthesis, Kintsugi places the starting kernels first because a floor built before their
   placement cannot bound reads, tiles, or depth. Kintsugi uses an operand's minimum read width as a
   bound only if a family tested by the reads pass has a kernel with that width.
4. Kintsugi includes all derived kernels in [one collection](#kernel-collection).
5. The library's published problem type must match the type used for the floor requests. The
   selection check compares the resolved fields of the two types and ignores their names. If the
   types differ, the check fails because Kintsugi sent no floor requests for the published type.

## Generator requests

Most passes work on one kernel family at a time. A kernel family is the set of kernels with one
matrix-instruction shape, except in a MAC library, which has a single family defined by its starting
kernels. The reference kernel of a family is the first of its kernels that TensileLite derives and
the assembler accepts.

### Starting kernels

Kintsugi submits the search's own request for each starting kernel, so no starting kernel can fall
below the floor.

### Reads

For each family and operand, the reads pass tries every registry width below the narrowest width
that TensileLite has derived so far for that family. It first tries each width alone. If TensileLite
derives no kernel with that width, the pass pairs the width with every registry width of the other
operand.

The reads pass tests each width on four sets of kernels.

- All kernels in the family that Kintsugi has tried and TensileLite has derived
- The family's reference kernel
- The family's smallest-tile kernels
- For an operand whose read width constrains a size, every kernel on which Kintsugi places a
  narrow-read starting kernel for that family

A smallest-tile kernel is the first kernel that TensileLite derives for one of the family's smallest
tile pairs. The pass requests it with the read widths of its original request.

### Tiles

The tiles pass looks for smaller macro tiles on each family's reference kernel. It uses the read
widths specified in the parameter set for MAC references and the generator's default widths for
other references.

The pass considers all pairs of tile and group products from 1 x 1 through the reference kernel's
pair, extending the range to at least 4 on each side. A pair above any previously derived pair
cannot lower the floor, so the pass skips it. For each remaining pair, it tries every factorization
into tile and group that the search space allows.

`SourceSwap` exchanges the two sides of a matrix instruction on the macro tile. If the sides differ
and the search space includes the swap, the pass considers the pairs again with the swap set and
keeps a separate list of derived pairs for it. The floor then also bounds the swapped kernels that
the search derives.

The pass submits each request at the reference kernel's depth and at twice that depth. If neither
produces a kernel, it tries each depth in the [starting-kernel lattice](starting-kernels.md) and
every registry depth below the lattice until TensileLite derives a kernel. The lattice depths double
from 16 to 256 for MI kernels and from 8 to 32 for MAC kernels.

At each depth, the pass first submits the request unchanged. If the unchanged request fails, the
pass compares each operand's default read width with the narrowest width derived for that family. It
tries each narrower width alone and both together.

### Depth

To find a shallower loop, the depth pass tries powers of two below each family's minimum derived
depth until TensileLite derives a kernel. It uses the tiles in the starting-kernel lattice with both
the smallest groups that the search space allows and the reference kernel's groups. For each
combination of tiles and groups, the pass tries every prefetch value from the starting kernels and
also the reference kernel's prefetch value. Where the tiles pass also sets the swap, the depth pass
tries each combination with and without it.

The pass then tries each registry depth below the current minimum until TensileLite derives a
kernel. At each depth, it requests the family's smallest-tile kernels as they were originally
requested, the reference kernel, and the lattice kernel that TensileLite derived in the preceding
step. For the first kernel on that list, the pass repeats the request with the read widths from the
tiles pass.

### Buffers

Omitting a buffer operation removes its offset check, so the buffers pass tries to derive kernels
without buffer loads and kernels without buffer stores. The generator ties buffer loads to the
prefetching read path and buffer stores to the split and persistent execution.

The buffers pass sends six requests for every kernel that the reads pass uses, except the starting
kernels. Three of them disable `BufferLoad`, with `PrefetchGlobalRead` set to 0, 1, and 2. The other
three disable `BufferStore`, with the kernel's own split, with `GlobalSplitU` set to 1, and with
persistent execution. The pass always sends all six.

### Families

To identify kernel families, Kintsugi requests every instruction shape in the generator's tables for
the problem's types, including shapes that the search does not rank. For each shape, the families
pass tries its probe kernel, the kernel assembled by an MX plan, and the other kernels used by the
coverage probe. It submits the derived kernels to the assembler in that order until the assembler
accepts one.

Kintsugi rules out a shape on the first refusal if the generator's instruction tables refuse the
shape or the assembler refuses the instruction itself. Otherwise, the shape qualifies as a family if
and only if TensileLite derives at least one kernel that the assembler accepts.

### Pins and overrides

A request contains the parameter values of a parameter set after Kintsugi applies the library's
pins. A pass adds its overrides after the pins. It can override a read width, disable a buffer, or
set the split to 1 when buffer stores are off. Because a derived kernel can only lower the floor,
Kintsugi counts it even if an override violates a pin.

Pins apply to all [searched parameters](kernel-space.md), including prefetch when buffer loads are
disabled and persistent mode when buffer stores are disabled.

### Rounds

The reads, tiles, depth, and buffers passes build requests from the kernels derived so far. A kernel
derived in one pass can trigger requests in another, so Kintsugi repeats all four passes until a
round produces no new requests. Each pass then has a complete request list for the kernels used to
build the floor. If this takes more than 8 rounds, the floor establishes no bounds on reads, tiles,
or depth.

## Kernel collection

The search and floor oracles cache every response, including those from the mode and search-space
probes. Kintsugi includes all derived kernels in the collection, regardless of which step requested
them. Even when the search type differs from the published type, kernels derived for the search type
count because including them can only lower the floor.

Once the floor passes produce no new requests, Kintsugi compares each kernel that the oracles
derived earlier with the floor established by those requests. If Kintsugi adds any of these kernels
to the collection, it repeats the passes. After the last request, Kintsugi builds the floor kernels
once from the full collection. Any floor that Kintsugi returns is at or below every kernel in the
collection.

Kintsugi checks each derived kernel individually when it builds the floor and again after the
search. If the assembler refuses a kernel below the floor, Kintsugi does not count that kernel and
records the first 300 characters of the refusal alongside the kernel's fields. When it builds the
floor, Kintsugi applies the same rule to a kernel that the oracles derived earlier for a shape that
does not qualify as a family, wherever that kernel lies, because counting it leaves the floor
without a bound on tiles or depth. Kintsugi rules out an entire shape by name only if the assembler
lacks the corresponding instruction. Published kernels always count.

After the search, the [floor check](selection-check.md#floor-checks) compares every published kernel
with the floor. It also checks every kernel that either oracle has derived since Kintsugi built the
floor, even if the search never scored it. The selection check fails if no single floor kernel
bounds the kernel under test in every field. The job then lists the sizes excluded by the floor as
unverified in the result of its [problem-type coverage check](coverage-check.md).

Kintsugi does not widen the domain after a breach because none of the four
[samples](shape-sampling.md#splits) drawn before the search would cover the added sizes.

## Limitations

TensileLite can derive some kernels only for combinations of searched parameters that the floor
requests do not cover.

- A tile at a depth that is neither in the starting-kernel lattice nor below it
- A read on a kernel that Kintsugi has not used to test a family or place a starting kernel
- A starting kernel that TensileLite can derive only with read widths that the search does not
  request

The evidence cannot rule out such a kernel, and its predicates can be weaker than those of every
floor kernel. This limit is part of the standard. If the search derives a kernel that no floor
kernel bounds, the selection check fails after the search unless the assembler refuses that kernel.
Published kernels always count.

Kintsugi limits the enumeration because testing every smaller tile at every registry depth would
require 42,000 to 160,000 requests per synthesis for a library with a 4-bit type. The
[limitations](limitations.md) of a zero-shot build include what the floor does not establish.

The search reuses the oracle's cached responses for the starting kernels unless the build requires
epilogue features. In that case, the floor requests use the planned published type, so the search
derives the starting kernels again for its own type.

## Floor kernels

The library record lists the floor kernels under `sizes.floor.kernels`. For each family, Kintsugi
pairs the shallowest loop with every macro tile derived for that family. It keeps the list minimal
by dropping any kernel whose predicates are at least as restrictive as another kernel's. For some
libraries, TensileLite derives a 16 x 32 tile and a 32 x 16 tile but no 16 x 16 tile, so both tiles
can remain on the list.

All floor kernels use the same buffer flags. When a read width constrains a size, every floor kernel
uses the narrowest width across all families for that read. The evidence records each family's
minimum read widths separately. For each buffer, it also records whether the oracle for the
published type derived a kernel without that buffer. Kintsugi clears the corresponding flag on every
floor kernel even if TensileLite derived a kernel without that buffer only for the search type.

When a problem type has more than one kernel family, the floor can depend on kernels that the search
does not use.

- If only an unranked shape can serve a size, Kintsugi keeps the size in the domain and reports it
  as uncovered. The search skips the shape because Origami cannot rank it. The evidence includes the
  family and the search's verdict on its shape. Kintsugi also lists the shapes that do not qualify
  as families, each with its refusals.
- A MAC library has no floor if TensileLite derives an MI kernel for the library's problem type and
  the assembler accepts it. A note in the library record explains that the MAC kernels cannot bound
  the MI kernels.
- If an MI library's problem type also supports MAC kernels, Kintsugi counts every MAC kernel that
  either oracle derives for that type. These kernels form a separate family, so the floor must be at
  or below each of them. During synthesis, Kintsugi probes 24 MAC kernels without enumerating the
  family.

## Effect on the size domain

For an operand with a free leading size, the narrowest read width raises the lower bound on that
axis in `sizes.box`. All other bounds match those of the domain without a floor, even when the
evaluation sizes cap the upper bounds. Applying the floor to the upper bounds would exclude sizes
that a kernel can serve, such as K = 0 when the lower bound on N increases.

With a floor, Kintsugi limits Sobol draws on each axis to the largest value that fits when all other
axes are at their minima. That value can be below the upper bound in `sizes.box`. Kintsugi skips
these Sobol draws if the minimum size does not fit and the domain contains only epilogue sizes.

For a size that the domain would otherwise accept, `shapes.outside_reason` returns
`no kernel: <predicate>` if every floor kernel refuses it. It needs only the recorded JSON to
evaluate the packed size with the shared implementation of the runtime predicates in
[`models.py`](../../advisor/models.py).

Adding a floor preserves all existing exclusions and their reasons. If a size exceeds an upper bound
in `sizes.box` or an API index limit, `shapes.outside_reason` still returns the reason from the box
check. Of the remaining sizes, the floor excludes exactly those that every floor kernel refuses.

When the [required settings](required-settings.md) of a build include epilogue features, Kintsugi
adds the patterns from the shipped logic to the search type to obtain the published type. For
example, when bias is required, TensileLite refuses kernels without buffer loads.

A library without a legal reference kernel has no floor. A floor with no constraints leaves the
domain unchanged, key for key, and preserves every sample. Kintsugi builds the floor before the
search without using any search results.

## Effect on the boundary strata

The floor can raise the minimum size above the fixed starting corner of a
[boundary stratum](shape-sampling.md#boundary-strata).

- If a stratum's lower corner falls below the minimum size that a kernel can read, Kintsugi starts
  sampling at that minimum. For `prime`, it starts at the first prime at or above the minimum.
- Kintsugi skips tiny values below the minimum and records each exclusion in
  `sizes.excluded_strata`, for example as `tiny_n = 1`. It draws the same number of samples from the
  remaining values.
- If the first remaining value is also excluded, Kintsugi records the range starting at that value,
  for example as `tiny_n >= 4`. The skipped values have their own exclusion reason, so the entry
  covers only the tail of the stratum.
- If a stratum's own corner fits the domain without the floor but the raised corner exceeds a limit,
  the floor alone excludes the stratum. Kintsugi then records the floor's reason,
  `no kernel: <predicate>`, in place of the limit's reason.
- Kintsugi checks the `epilogue_only` stratum and computes its ranges at K = 0, where A and B are
  empty. Using the smallest positive size after raising the minimum M or N would exclude some sizes
  that fit at K = 0.

Because 2 is the smallest prime, sampling for `prime` stays unchanged if every minimum remains at or
below 2. All sides still share the stratum's ceiling and use the same random draws as they would
without a floor. If any side has a minimum above 2, Kintsugi draws one prime at a time. For each
side, it draws a prime between that side's minimum and the largest value that fits with the primes
already drawn and the smallest allowed primes on the remaining sides. The upper bound is capped at
16,383 for sides with minima above 2 and at the common ceiling for the other sides. If the smallest
prime triple fits, so does every sampled triple.

## Floor record

Kintsugi stores the floor under `sizes.floor` in the library record.

- `kernels` is the list of floor kernels.
- `no_kernel` describes excluded sizes in plain language. An entry can report a leading size below
  the narrowest read width. The only other condition is that every floor kernel fails at least one
  32-bit buffer offset check when loading A, loading B, or storing D. Each entry includes the rule,
  `api: accepted`, and the TensileLite message that explains why no kernel has weaker predicates.
- `evidence` contains the requests and the refusals.

Kintsugi compares each derived kernel with the floor kernels field by field. If no floor kernel
bounds it, Kintsugi lists the derived kernel in `selection_check.floor_breaches`, and the selection
check fails. The check also fails if the library's published problem type differs from the type used
for the floor requests. Either failure means that a kernel might serve a size excluded by the floor.

## Related pages

- [Shape sampling](shape-sampling.md)
- [Selection check](selection-check.md)
- [Starting kernels and mutation](starting-kernels.md)
- [Kernel space](kernel-space.md)
- [Coverage check](coverage-check.md)
- [Required settings](required-settings.md)
- [Limitations](limitations.md)
- [API reference](../api-reference.md)
