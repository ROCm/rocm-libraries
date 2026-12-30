# Starting kernels and mutation

For a zero-shot search, Kintsugi enumerates grids of starting kernels from TensileLite's parameter
registry without reading an existing library or kernel source. It explores the
[legal kernel space](kernel-space.md) by mutating parameter sets from separate MI and MAC starting
grids. For some starting kernels, it adds a size predicate to restrict dispatch where the cost model
is unreliable.

[`genes.py`](../../advisor/zeroshot/genes.py) defines the starting grids and implements mutation,
while [`synth.py`](../../advisor/zeroshot/synth.py) determines where to place the starting kernels
for each synthesis. In the code, a starting kernel is a seed.

## MI starting kernels

The two MI starting grids share eight wave groups, each with 1, 2, or 4 waves per side and at most
eight waves in total. The wide-read grid combines wave tiles of 1, 2, 4, or 8 on each side with
`DepthU` values of 16, 32, 64, 128, and 256 for a total of 640 parameter sets. It fixes
`PrefetchGlobalRead` at 2 and leaves the read width to the generator.

The narrow-read grid has 192 parameter sets across the eight wave groups. Each side of the wave tile
can be 1 or 2, and each tile uses all combinations of `DepthU` (16, 32, or 64) and `grvw` (1 or 2).
For each operand, the narrow read width is `grvw` elements rounded up to a whole number of bytes.
TensileLite refuses a read of half a byte, so a request for one 4-bit element becomes a read of two
elements. Kintsugi reduces the read width even when an MX rule fixes it.

During synthesis, Kintsugi places the narrow-read starting kernels at the smallest `DepthU` values
in the MI grid that allow at least one matrix instruction to execute. If one instruction accumulates
128 terms along K, TensileLite derives no kernel at depths of 16, 32, or 64 because the loop would
run zero times. With two usable depths (128 and 256) instead of three, the narrow-read grid has 128
starting kernels.

A third group combines the narrowest reads with Stream-K to cover every problem size that requires
both narrow reads and persistence. In
[layouts where M or N is a leading free size](#narrow-read-kernels), a kernel's global read width
cannot exceed that dimension, so a size of 1 requires single-element reads. In this search space, a
launch grid that exceeds the host's work-item limit requires a persistent Stream-K kernel.

Among the kernels derived from the starting grids, Kintsugi finds those with the smallest read
width and selects up to eight of them at evenly spaced intervals. It requests each one in every
Stream-K mode that the target supports, with the kernel's other settings unchanged. If a mode passes
the [target probe](kernel-space.md#target-probe) only with companion settings, Kintsugi also
requests the mode with those settings. The probe uses wide-read kernels, so a narrow-read kernel may
work without those settings or reject them. Kintsugi stores the request count under
`narrow_read_starting_kernels` in the library record.

When Kintsugi computes the [size-domain floor](size-domain-floor.md), it requests every starting
kernel exactly as it does during the search.

## MAC starting kernels

The MAC search starts with 1,680 parameter sets and uses thread tiles of 2, 4, 8, or 16 on each
side. The ten work groups are square and skewed thread grids of whole waves, with 128 to 512
threads. For each `DepthU` value of 8, 16, or 32, the search sets the read width `grvw` and the
vector width `vw` to the same value, either 1 or 4. `PrefetchGlobalRead` is 1 throughout.

If both dimensions of a thread tile are at least 8, Kintsugi also requests a variant for each `gate`
setting (1, 2, or 4 macro tiles per side). Smaller tiles have no size gate.

## Feature starting kernels

Mutation alone would introduce some feature values late in the search, so Kintsugi normally
requests each supported value on 32 evenly spaced legal starting kernels. Each request includes any
companion settings that the value needs to pass the probe.

`dual` is the only feature with a preferred value. If the target supports the preferred value,
Kintsugi requests it for every starting kernel and the other value for a separate group of starting
kernels. The generator drops the dual-issue form for kernels that cannot use it, even when Kintsugi
requests it. A required `UseDualFMAC` setting applies to every request and overrides the requested
value.

## Narrow-read kernels

The generator chooses the widest legal read by default. At runtime,
`LeadingFree0SizesGreaterOrEqual` and `LeadingFree1SizesGreaterOrEqual` reject a kernel if its
global read width exceeds the corresponding leading free size. M is a leading free size in NN and NT
layouts, while N is a leading free size in NT and TT layouts. With only default-width kernels, the
runtime finds no solution for the smallest values of those dimensions, so Kintsugi includes read
width in the search. Before the search had narrow-read kernels, a build in the
[gfx1201 case study](case-study-gfx1201.md) had no solution for sizes with M or N of 1.

## Size predicate of narrow-read kernels

Origami predicts the same latency for the narrow-read and wide-read variants of a large tile because
its analytical model ignores global read width. The runtime's tie-breaker cannot distinguish the
variants, so the runtime may dispatch the narrow-read kernel even for large problems, where narrow
reads take longer.

To prevent that, Kintsugi gives every narrow-read kernel the predicate
`AssertAnySizeLessThan = {leading index: 16 // max(bytes_a, bytes_b)}`, where `bytes_a` and
`bytes_b` are the element sizes of the operands. The predicate confines the kernel to sizes that are
too small for a 16-byte read.

## Size predicates of MAC kernels

For each kernel without a matrix instruction, the runtime passes a dot2 configuration to Origami.
When M exceeds 2, Origami's feasibility check rejects these configurations, but Origami still ranks
them by tile intensity. At those sizes, the runtime launches the highest-ranked kernel whose
predicates admit the problem size. Without a size predicate, the runtime would
[choose the largest tile in the library](dispatch-replay.md) whenever M exceeds 2, even if most of
the tile would sit idle.

Kintsugi
[generates the size predicate from `gate`](kernel-space.md#conversion-to-kernel-parameters). The
predicate keeps a large tile off the sizes where most of the tile would sit idle, so the runtime
falls back to a smaller tile there.

Kintsugi handles gaps in the cost model with runtime predicates on the kernels. The runtime enforces
the restrictions that Kintsugi assumes when it selects kernels, so the selection code needs no
heuristic for those gaps.

## Mutation

To create a candidate, Kintsugi copies an existing parameter set, then draws one parameter with
probability 2/3 or two with probability 1/3. It samples uniformly with replacement from the searched
parameters that the target supports, so it can select the same parameter twice. The resulting
candidate can be identical to its parent. Mutation cannot change a parameter pinned by a required
setting.

For each draw, Kintsugi moves the selected parameter to one of the neighboring values that its
[move policy](kernel-space.md#searched-parameters) allows.

| Policy | Neighboring values |
|---|---|
| any other | Every other value of the domain |
| adjacent | The next lower and the next higher value of the domain |
| catalog `scale` | Registry values obtained by multiplying the current value by one half, three quarters, one and a half, or two |
| catalog `wave_tile` | Tiles with one dimension halved, decreased by 1, increased by 1, or doubled |
| catalog `wave_group` | Groups with one side halved or doubled, the sides exchanged, or one side halved and the other doubled |

Under every policy, the possible moves also include the next registry value on each side, so
mutation can reach every value in the domain from the starting kernels. A test traverses each
registry using the allowed moves.

The domains of wave tiles and wave groups are not enumerated, so a move can go beyond what the
target allows. The generator or the kernel writer rejects such a move. Kintsugi checks every new
candidate with the legality oracle, then counts and discards any that fail.

The planner package (`tensilelite.Kintsugi`) defines the three catalog policies in
`structural_parameters.json` for probing, and its
[structural planner](../planner/structural-planner.md) reuses them.

## Related pages

- [Kernel space](kernel-space.md)
- [Size-domain floor](size-domain-floor.md)
- [Dispatch replay](dispatch-replay.md)
- [Selection](selection.md)
- [Structural planner](../planner/structural-planner.md)
