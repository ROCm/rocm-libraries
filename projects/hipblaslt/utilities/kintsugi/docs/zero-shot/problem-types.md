# Problem types

For each GEMM problem type and layout in the scope of a request, a zero-shot build makes a library
if the architecture supports that combination. Kintsugi enumerates the candidate types from
TensileLite's own table and assigns each one a verdict in every layout that applies to it. It also
classifies every other key of a TensileLite problem type. The enumeration is implemented in
[coverage.py](../../advisor/zeroshot/coverage.py) and the classification in
[axes.py](../../advisor/zeroshot/axes.py).

## Enumeration rules

Kintsugi reads complete tuples of input, output, and compute types from TensileLite's own table,
because one input type can pair with several output and compute types. A list written by hand with
one output per input would omit valid combinations, and a type that is not on the list is never
built.

A tool failure is never a refusal. If Kintsugi counted every exception as a refusal by TensileLite,
it would hide failures such as a missing rocisa build or a stale scorer. In either case, it would
mark every type as not supported.

The kernel writer emits an instruction whether or not the target has it, so the probe assembles each
kernel it derives. The assembler cannot tell the two fp8 encodings apart, because they use the same
mnemonics. The probe therefore reads the target's fp8 encoding from the HIP headers. For the 4-bit
and 6-bit types, it also checks the instruction family. A check based on code generation alone would
accept FNUZ fp8 and fp4 WMMA kernels for gfx1201 and OCP fp8 kernels for gfx942.

## Candidates

Kintsugi generates the candidate list from every `(MacA, MacB, Dest, Compute)` tuple in
TensileLite's `Problem._validGEMMTypes` and adds an fp32 candidate with `F32XdlMathOp=x` for TF32
math. No problem type is listed by hand.

The fields of each candidate come from its tuple. Kintsugi sets `HighPrecisionAccumulate` if the
tuple is in TensileLite's `_HPATypes` or if the compute type differs from the input type. When A and
B have different types, `DataType` is the type of A and `DataTypeB` is the type of B.

Each candidate has a label of the form `A[xB]->D/compute`. For example, `f16->f16/f32` denotes fp16
inputs and an fp16 output with fp32 computation. In a label, `f8` and `b8` are the OCP types e4m3
and e5m2, `f8n` and `b8n` are the FNUZ types, and `f32c` is complex.

## Layouts

Every candidate gets a verdict in each of the layouts NN, NT, TN, and TT. The first letter is the
operation on A and the second is the operation on B. For a complex type, Kintsugi also reports
verdicts in NC, CN, TC, CT, and CC, where C denotes a transpose with `ComplexConjugateA` or
`ComplexConjugateB` set. Kintsugi can [reuse the NN result](#reuse-of-the-nn-probe) to avoid a full
probe of another layout.

## Verdicts by type and layout

For a given type and layout, the probe runs the following checks in order until one determines the
verdict.

1. If the hipBLASLt API cannot request the type, the probe marks it as not supported (`excluded`).
   The `4xi8` storage type has no corresponding `hipDataType`, and hipBLASLt uses fp32 arithmetic
   when the compute type is fp16. The rule mirrors
   `library/src/amd_detail/rocblaslt/src/include/tensile_type_map.hpp` under `projects/hipblaslt/`.
   A test parses that header to verify that the rule in the code matches it. The read guard has no
   explicit rule against reading the header, but Kintsugi does not read it at run time.
2. To find the fp8 encoding of the target, the probe has the ROCm compiler preprocess
   `<hip/hip_fp8.h>` with `--offload-arch` set to the target, and reads `HIP_FP8_TYPE_OCP` and
   `HIP_FP8_TYPE_FNUZ` from the output. It marks a type as not supported if the target does not
   compute in the type's fp8 encoding. For example, gfx1201 and gfx950 compute in OCP, while gfx942
   computes in FNUZ.
3. If TensileLite lists neither `HasMFMA_f8f6f4` nor `HasWMMA_f8f6f4` among the target's assembler
   capabilities, the probe marks the fp6, bf6, and fp4 types as not supported.
4. If TensileLite's `ProblemType` refuses the type, the probe marks it as not supported and quotes
   TensileLite's reason.
5. The probe derives six kernels for each matrix instruction that TensileLite's tables list for the
   types. For an instruction of depth K, it pairs each wave tile size (1, 2, or 4) with two
   `DepthU` values, `max(32, K)` and twice that value. All six kernels use a wave group of 2 by 2
   and a `PrefetchGlobalRead` of 2. The probe assembles every legal kernel. If the first input is
   fp32 or fp64, real or complex, the probe also tries up to 96 MAC starting kernels, unless the
   candidate uses TF32 math.
6. If a kernel assembles, the probe needs a working scorer. Without one, the type is not buildable
   (`gap`), even if the kernel is a MAC kernel. With a working scorer, the probe runs the
   [mode choice](legality.md#mode). If the mode choice finds a matrix instruction that Origami
   models, and the kernel that the mode choice starts from also assembles, the type is supported
   (`served`) and Origami scores it. The type is also supported if a MAC kernel assembles, but
   Origami does not score such a type. In every other case the type is not buildable. To explain
   that verdict, the probe reports the instruction that the mode choice selected, or it lists the
   result from Origami's profile for each instruction that TensileLite derives.
7. If no kernel assembles, the probe assigns each refusal to one of four classes.

   - TensileLite refuses the instruction based on its matrix-instruction table (`tensilelite`).
   - TensileLite's generator writes kernels of these types only for another target (`target`).
   - The assembler rejects the instruction itself (`isa`).
   - None of these conditions applies (`inconclusive`).

   For each `inconclusive` refusal, the probe then assembles TensileLite's bare mnemonic for the
   instruction. The diagnostic "too few operands" means that the target has the instruction, and
   "invalid instruction" means that it does not. The probe reports the type as not supported only
   if every refusal is a capability fact, which means that its class is `tensilelite`, `target`, or
   `isa`. Otherwise the type is undetermined (`inconclusive`).

A tool failure never becomes a verdict about the type. When the assembler fails without a clang
diagnostic, the oracle raises a tool error and the probe reports a check error (`error`). Before it
runs any probe, Kintsugi also checks the assembler in a preflight that derives and assembles an fp32
MAC kernel. If the assembler fails the preflight, the enumeration stops with a `CoverageError` and
the command exits with 2. Without the preflight, a compiler launcher that always fails would let the
enumeration pass with every candidate marked as not supported.

A type with a 4-bit or 6-bit input gets its verdict from the [staged probe](mx-cases.md), one layout
at a time.

## Reuse of the NN probe

A full probe sets up synthesis for one type and layout, including the epilogue probe and the mode
choice, so a full probe of every layout is expensive. Kintsugi therefore runs the full NN probe
first and reuses its result where it can.

- Kintsugi copies an exclusion that does not depend on the layout to every layout.
- If the type is supported in NN, Kintsugi derives a kernel of the same kind as NN's for each
  remaining layout and tries to assemble it. It runs a full probe only for the layouts where that
  kernel does not assemble.
- If the NN verdict is not buildable, undetermined, or a check error, Kintsugi probes each remaining
  layout in full.
- For a type with a 4-bit or 6-bit input, the kernel rules vary by layout, so Kintsugi runs the
  staged probe for each layout without reusing the NN kernel.

With these rules, Kintsugi skips the synthesis setup for each layout that can use the same kind of
kernel as NN. Enumerating the problem types of an architecture then takes minutes of CPU time (see
the [gfx1201 measurements](case-study-gfx1201-build.md)). Kintsugi keeps the rows in memory for the
life of the process. With `--coverage-cache`, it also [stores the rows on disk](coverage-cache.md).

## Problem type rows

Starting with NN, Kintsugi looks for the first supported layout that Origami scores. It copies that
layout's `ranked_by_origami` and `kernel_family` into the problem type row. If Origami scores no
supported layout, Kintsugi uses the first supported one, or NN if none is supported. As a result, if
any supported layout uses a matrix instruction, Kintsugi starts the form probes for all layouts with
the instruction from the selected layout. The wider grid search for each form uses only that
instruction, even if other layouts use different ones.

Kintsugi gives the row the most severe status among its layouts. In descending order of severity,
the statuses are check error, undetermined, not buildable, supported, and not supported. The row's
`served` flag is true when at least one layout is supported. The request preview lists a type as
`not_ranked_by_origami` when any supported layout of the type is not scored by Origami.

## Sharing one enumeration

[discovery.py](../../advisor/zeroshot/discovery.py) coordinates concurrent requests to enumerate the
same architecture. The first caller runs the enumeration while the others wait for the result. A
`CoverageError` propagates to every waiting caller. After any other failure, such as a cancelled
job, a waiting caller runs the enumeration itself.

## Probing in several processes

Set the worker count on the command line with `--workers N`. When N is 1, which is the default,
every probe runs in the calling process. If N is greater than 1, Kintsugi spawns N processes to run
the probes. [Workers and the CPU budget](workers-and-budget.md) explains how many probe processes a
build uses.

Each probe runs in one process from start to finish. As soon as Kintsugi has the NN verdict for a
type, it starts the probes for that type's other layouts. It passes each process the scorer's answer
from the preflight.

Each process runs under a read guard that enforces the session's rules, and the session's file-read
audit counts the guard's checks under `child_processes`. A refused read or a dead process fails the
enumeration.

Kintsugi orders the rows by each type's position in TensileLite's table and by layout, never by the
order in which the probes finish. The type rows, form rows, and cache records are therefore
identical for every worker count, including 1.

In place of a fixed worker count, a caller can pass a function that returns a context manager. A CPU
budget lends its slots through this context manager, which yields the count. Kintsugi calls the
function only when it has to run probes, so it claims no slot when it finds the result in memory or
in the cache.

## Failure handling

A failed enumeration leaves no rows at any worker count. If the read guard refuses a read, the probe
turns the refusal into a verdict. That invalidates the whole enumeration, so Kintsugi raises a
`CoverageError` and discards all rows without caching them.

A probe process writes each refusal to a journal as it happens, so the refusal reaches the session's
file-read audit even if the process dies or is stopped. The audit lists every process that started
and records whether its report is complete.

Each probe process and everything it starts form one process group. On an error or a cancelled job,
Kintsugi kills every such group. A caller that is waiting for a probe reports every 30 seconds, and
a cancelled job stops at one of those reports.

If the pool fails to close while a probe process might still write to its journal, Kintsugi leaves
the journals in their temporary directory without reading or removing them. It marks every process
report as incomplete and records a failure in the session's file-read audit, with the path of the
journal directory.

## Key classification

TensileLite's table of GEMM types specifies only the input, output, and compute types. A single
table in `axes.py` assigns one of four kinds to every key of `Problem._defaultProblemType` and to
every further configuration key that `ProblemType` reads.

| Kind | Meaning |
|---|---|
| `enumerated` | The values of the key are generated, probed, and checked. |
| `fixed` | The key has one value, and the table records why it cannot vary. |
| `excluded` | The key is never requested, because no hipBLASLt entry point sets it. |
| `delegated` | The key belongs to another stage report. |

Kintsugi enumerates the types, the layout, and every key that defines a class of
[request forms](request-forms.md). It classifies a key as fixed if TensileLite overwrites it or
derives it from another key. For example, TensileLite overwrites `IndexAssignmentsA` and derives
`BiasDataTypeList`. Kintsugi also fixes a key whose value never varies in hipBLASLt requests. The
values of `Batched` and `StridedBatched` are constant across requests, and hipBLASLt always uses
unit strides for the first index. Kintsugi fixes a key as well if one value covers every request
that the other value serves, as with `UseBeta` and `SupportUserArgs`.

Kintsugi excludes `Sparse`, `MetadataLayout`, `UseGateResidual`, and `GateResidualDataTypeList`. It
delegates the MX block keys to [mx.py](../../advisor/zeroshot/mx.py), which registers as their
owner. The MX cases therefore get staged verdicts and libraries of their own, and Kintsugi generates
no generic forms for them. It still checks every key in a label, even if the label contains an MX
key.

For each reason, the table lists a source file, the text to look for, and whether that text must be
present or absent. Examples are a predicate in `ContractionProblemPredicates.hpp`, a setter in
`tensile_host.cpp`, and a line of `Problem.py`. A test reads each cited file and fails if a reason
has no evidence or if the file does not match the evidence. For an excluded key, the test also
requires evidence that no hipBLASLt entry point requests the key.

If TensileLite adds or drops a key, any use of the table raises `axes.Unclassified`, which fails
both the problem-type coverage check and a test.

For each enumerated key, the generator determines which values exist and the API determines which
values a request can carry. Kintsugi takes the generator's values from `_validGEMMTypes`,
`VALID_SCALE_ALPHA_VEC_MODES`, `FUSED_A2A_MODES`, `_INT4_ENCODING_CHAR`, and the type of the key
itself. It keeps copies of the API tables in `axes.py`. [test_axes.py](../../tests/test_axes.py)
compares those copies with the values it parses from `tensile_type_map.hpp`, `tensile_host.cpp`,
`utility.hpp`, `rocblaslt-types.h`, and `rocblaslt_mat_utils.hpp`.

For each enumerated key, the table also records the rule that the runtime uses to match a request to
a library.

| Match rule | Meaning | Keys |
|---|---|---|
| `equal` | The library's value equals the request's value. | Grouped GEMM, swizzled inputs, `OutputAmaxD`, the aux output, the gradient, and the types |
| `superset` | The library admits a request that omits the field. For example, a scaled library admits an unscaled request. | The scales, the bias, and the activation |
| `bitmask` | Every bit that is set in the request's value is also set in the library's value. | The alpha vector |

## Coverage report

The coverage command enumerates the problem types of an architecture and prints a summary. With
`-v`, it also prints the status and the reason for each combination of problem type and layout. Use
`--output` to write the report as JSON. [Coverage check](coverage-check.md) documents the command
line and its exit codes.

## Related pages

- [Zero-shot terms and verdicts](overview.md)
- [Request forms](request-forms.md)
- [MX cases](mx-cases.md)
- [Problem-type coverage check](coverage-check.md)
- [Coverage cache](coverage-cache.md)
- [Legality oracle and mode choice](legality.md)
