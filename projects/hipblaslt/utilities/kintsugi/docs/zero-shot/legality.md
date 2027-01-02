# Legality

In the first stage of a zero-shot synthesis, Kintsugi's legality oracle checks whether TensileLite
can derive each candidate kernel and generate its assembly source on the CPU. Kintsugi also decides
whether to include the hipBLASLt API's default epilogue and whether to build the library with MI or
MAC kernels. The oracle is in [oracle.py](../../advisor/zeroshot/oracle.py), and
[synth.py](../../advisor/zeroshot/synth.py) implements the epilogue probe and the mode choice.

## Legality oracle

A candidate kernel is a parameter set with one value for each TensileLite solution parameter that
the search varies. The oracle uses neither a GPU nor a logic file when it checks whether TensileLite
can generate a kernel from that set.

The oracle checks each parameter set in three steps, which together make up a derivation.

1. It merges the parameter set into both the problem type and the constants that TensileLite's
   `BenchmarkProcess` derives for a single-size configuration.
2. It calls TensileLite's `_build_and_validate_solution` with the ISA capabilities from the ROCm
   compiler probe.
3. If TensileLite accepts the solution, the oracle calls `processKernelSource` with
   `KernelWriterAssembly` for each kernel. Each call generates assembly source in the oracle's
   process.

A parameter set that passes all three steps is legal. Each derivation returns a legality result,
which the code calls a certificate. The result contains the verdict and, for a legal parameter
set, the derived state of the solution and a digest of that state. For a refused one, it contains
TensileLite's reasons instead.

During synthesis, the oracle generates assembly source for every candidate that passes validation,
but it does not assemble every candidate. The coverage probes also assemble the source that they
generate.

The cache key for each legality result is the canonical JSON encoding of the parameter set.
Kintsugi keeps TensileLite's reasons for each refusal in the legality result and tallies them under
`refusals_top` in the library's record. For some kernels, TensileLite ends code generation by
calling `printExit`, which raises `SystemExit`. The oracle catches the exception and records a
refusal, so the process can continue.

### Derivation independence

For a fixed architecture, problem type, and toolchain, a legality result depends on its parameter
set alone. The kernel writer persists across derivations, but reversing the order of the candidates
leaves each candidate's verdict, reasons, state, and digest unchanged. The oracle gets the same
results when it derives each candidate in a separate generator session or in a fresh process.
[test_derivation_independence.py](../../tests/test_derivation_independence.py) checks this with the
real generator and is skipped without the generator or the ROCm compiler.

TensileLite's cycle pass uses Origami to compute `MathClocksUnrolledLoop`, a cycle count in the
derived state. For kernels with more than 16 waves, derivation independence requires an Origami
build that returns the same cycle count for a given kernel on every derivation. If the count varies
between derivations, the state and its digest vary too.

A library's worker can also start [helper processes](helper-processes.md), which derive candidates
in parallel with it.

## Code generation

Parameter validation does not check code, so a kernel can pass `_build_and_validate_solution` and
still fail when the library is built for the device. The following failures show up only when
TensileLite generates assembly source.

- The kernel needs more than 256 VGPRs.
- The kernel writer does not support the compute type that the kernel uses for its bias.
- The MAC kernel writer fails on a kernel with `LocalSplitU`.

The oracle generates assembly source for each candidate that passes validation, so it detects all
three failures and refuses the affected kernels on the CPU.

## Numerical correctness

Kintsugi relies on TensileLite for validation and code generation. Because Kintsugi never runs
kernels or checks numerical results, the oracle can accept a kernel that produces incorrect values.

An fp32 MAC kernel whose `ThreadTile` is not a multiple of its `VectorWidth` computes wrong values
in the last part of each thread tile. This happens, for example, with a tile of 6 and a width of
4, or with a tile of 3 and a width of 2. The [gfx1201 case study](case-study-gfx1201.md) reports
NaN writes from kernels with this defect. The search varies `ThreadTile` and `VectorWidth`
independently, and Kintsugi has no rule of its own that ties one to the other. Its CPU checks
cannot find the defect, because they run no kernel.

Kintsugi therefore depends on a rule in TensileLite's solution validation that refuses a MAC kernel
whose `ThreadTile` is not a multiple of its `VectorWidth`. With the rule, the oracle refuses such a
kernel with TensileLite's reason. Without it, TensileLite accepts the kernel, the oracle marks it
as legal, and Kintsugi can include it in a library.
[test_zeroshot.py](../../tests/test_zeroshot.py) also requires the rule, because it asserts that
the oracle refuses the kernel.

## Epilogue

For builds without required epilogue features, Kintsugi includes the hipBLASLt API's default
epilogue if it passes the probe. `oracle.EPILOGUE` contains the default settings.

```
UseBias=1, Activation=True, ActivationType=hipblaslt_all, UseScaleAlphaVec=1
```

Kintsugi probes the epilogue for each type and layout during setup, before the search starts. It
drops the epilogue in two cases.

- Building the `ProblemType` with the epilogue raises an exception. Kintsugi catches every such
  exception and treats it as a refusal.
- At least one probe kernel is legal without the epilogue, but none is legal with it.

For the second case, Kintsugi compares only the matrix-instruction probes if at least one of them
is legal without the epilogue. Otherwise, it compares all probes. The library's note quotes the
refusal messages for the probes that are legal without the epilogue. The
[gfx1201 build measurements](case-study-gfx1201-build.md) list the types built without the
epilogue.

Each kernel has a runtime switch for the epilogue. Kintsugi has no separate tuning objective for
the epilogue, but including it in every candidate during derivation can change which kernels are
legal. Whether Origami's latency estimate includes the epilogue cost has not been verified, so treat
performance as unmodelled for requests that use the epilogue.

If a build specifies [required epilogue features](required-settings.md), Kintsugi skips the probe,
synthesizes the type without the epilogue, and attaches the features after selection.

## Mode

Kintsugi probes matrix-instruction shapes to decide whether to build the library in MI or MAC
mode.

1. It tries the instruction shapes `[16,16,16,1]`, `[16,16,32,1]`, `[32,32,8,1]`, and `[16,16,4,1]`
   first, and then every other shape that TensileLite's tables list for the types.
2. For each shape, Kintsugi derives a small probe kernel with a 2 by 2 wave tile and a 2 by 2 wave
   group. Origami scores the kernel at M = N = K = 1024.
3. Kintsugi selects MI mode for the first shape that TensileLite accepts and Origami scores with
   `mi_known` set. The flag indicates that Origami's hardware profile for the type includes the
   instruction.
4. If no shape qualifies, the mode is MAC, which uses vector fused multiply-add.

Kintsugi uses operand A's MAC type as the instruction type, just as the runtime does. If A is 4 or
6 bits wide, Kintsugi requests an instruction of the same width. The result of the mode choice
records the operand, storage, and MX block fields that the scorer was given, under
`scorer_inputs`.

The `mi_known` flag exists because TensileLite and Origami can disagree about an instruction. On
gfx1201, TensileLite derives `[16,16,4,1]` for fp32, but Origami has no such instruction in its
profile and would score the kernel with a placeholder latency. Without the `mi_known` check,
Kintsugi would use placeholder scores to build MI libraries for types with this mismatch.

When choosing the mode for a supported [MX case](mx-cases.md), Kintsugi starts with the kernel
specified in that case's plan.

## Related pages

- [Stages of a zero-shot build](overview.md)
- [Helper processes](helper-processes.md)
- [Probes and verdicts of problem types](problem-types.md)
- [Kernel space](kernel-space.md)
- [Scoring](scoring.md)
- [Required epilogue features](required-settings.md)
