.. meta::
   :description: hipBLASLt experimental API reference
   :keywords: hipBLASLt, ROCm, library, API, reference, experimental

.. _experimental-api:

********************************
hipBLASLt experimental API
********************************

hipBLASLt ships some features through an experimental API before they become part of the
stable :doc:`hipBLASLt API <./api-reference>` or :doc:`hipBLASLtExt API <./ext-reference>`.
The experimental API lets early adopters evaluate a feature and give feedback while its interface
is still being refined.

.. warning::

   The experimental API is not covered by the hipBLASLt backward compatibility guarantees. Any
   experimental function, type, or enumerator can change or be removed in any ROCm release,
   including patch releases. Code that uses it must keep a working path without it.

Enabling the experimental API
=============================

The experimental API is declared in ``hipblaslt/hipblaslt-experimental.h``, which is installed
with every hipBLASLt build but is not included by ``hipblaslt/hipblaslt.h``. The header declares
nothing unless the consumer defines ``ROCM_ENABLE_EXPERIMENTAL_APIS`` to a nonzero value before
including it. The same switch enables the experimental APIs of every ROCm library; there is no
per-library switch.

.. code-block:: c

   #define ROCM_ENABLE_EXPERIMENTAL_APIS 1
   #include <hipblaslt/hipblaslt-experimental.h>

CMake consumers can link ``roc::hipblaslt_experimental`` instead of ``roc::hipblaslt``. It is
``roc::hipblaslt`` plus the define, and it is exported with the hipBLASLt package but not listed in
``hipblaslt_LIBRARIES``:

.. code-block:: cmake

   find_package(hipblaslt CONFIG REQUIRED)
   target_link_libraries(my_target PRIVATE roc::hipblaslt_experimental)

Any other build system can set the define, for example
``target_compile_definitions(my_target PRIVATE ROCM_ENABLE_EXPERIMENTAL_APIS=1)``.

Defining it to ``0`` turns the experimental API off explicitly. Including the header without the
switch is not an error, so code that checks for features (below) builds either way.

Checking for a feature
======================

Each experimental feature defines a revision macro, ``HIPBLASLT_EXPERIMENTAL_<FEATURE>``, set to
the feature's current revision. The revision starts at 1 and increases only when the feature
changes in a way that can break existing callers. Additions don't change it.

Because the shared library version does not track experimental changes, also check at runtime
that the loaded library implements the revision you compiled against.
``hipblasLtExperimentalGetFeatureRevision`` returns the loaded library's revision of a feature, or
0 if it doesn't have the feature. Code that uses a feature should check both and fall back when
either doesn't match:

.. code-block:: cpp

   #if defined(HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM) && HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM == 2
       if(hipblasLtExperimentalGetFeatureRevision("PARTITIONED_GEMM") == 2)
       {
           /* Use the experimental feature. */
       }
       else
   #endif
       {
           /* Stable path. */
       }

Code that cannot work without a feature can report an error instead of falling back. Framework
code, which is built both with and without the switch, must keep the fallback.

The runtime check helps only once the program has loaded. A program references every
experimental function it calls, so against a library that lacks one, such as a hipBLASLt from
before the feature or a revision that renamed the function, it fails with a dynamic-loader error:
at startup if its symbols are bound when it loads, otherwise at the first call. A binary that must
run on such libraries has to look the functions up itself; RFC0016 defers a library-provided
lookup.

Experimental enumerators
========================

Experimental values of stable enum types, such as new epilogues or matmul descriptor attributes,
are declared in their feature's header with ``HIPBLASLT_EXPERIMENTAL_ENUM_BIT`` set. They are
passed to the existing stable functions, for example ``hipblasLtMatmulDescSetAttribute``. When an
experimental enumerator graduates, it is assigned a new value in the stable enum.

A stable enum that takes experimental values declares one reserved enumerator equal to
``HIPBLASLT_EXPERIMENTAL_ENUM_BIT``, for example ``HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED``.
In C++, an enum without a fixed underlying type holds only the values that fit the bits of its
largest enumerator, and converting any other value to it is undefined behavior. The reserved
enumerator extends that range over the experimental values, so they can be stored, compared and
declared ``constexpr`` like stable ones. They are also valid ``case`` labels in a ``switch`` over the
enum, but GCC and Clang warn about them (``-Wswitch``) because they are not enumerators of it. The
reserved enumerator is not itself a valid value for any function.

Experimental enumerator values are never renumbered or reused, even after the enumerator is
removed. ``HIPBLASLT_EXPERIMENTAL_ENUM_HIGH_WATER`` records the highest value ever assigned and
only increases. A removed value is rejected with ``HIPBLAS_STATUS_INVALID_VALUE``. The mark is
shared by every experimental enum, C++ scoped enums included, so a new enum's first value is
above it: one library-wide number is what lets the check compare only two versions of the
headers and still never reuse a value.

Lifecycle
=========

* A breaking change never changes a declaration in place. A function whose signature or
  documented behavior changes gets a new name (for example with a ``_v2`` suffix) and the old name
  is removed, so a program built against the old revision fails to load or falls back instead of
  calling the new code with old arguments. The same applies to structs, unions and typedefs: any
  change to one, including adding a member, gives it a new name, and the functions that use it
  get new names too. Each breaking change increments the feature's revision
  and is listed under an ``Experimental`` heading in the CHANGELOG.
* C++ features follow the same rule, applied to what decides which symbol a caller binds to and
  what memory it assumes:

  * A function or method is identified by its scope, name and parameter types. Adding a method
    or an overload is an addition. Removing one is a breaking change. A different parameter list
    is a different overload, so changing one is a removal plus an addition. The return type,
    default arguments and qualifiers (``const``, ``noexcept``, ``= delete``) never change under
    the same parameter list. Renaming a parameter is not a change.
  * A class's layout is its bases, its data members and its virtual functions. Any change to it
    gives the class a new name. A class that keeps its state behind a private pointer to an
    implementation (as ``PartitionedGemm`` does) can then gain methods freely. Private methods
    are not part of the API.
  * Templates are not allowed in experimental headers, because they can't be compared without
    instantiating them.
* An experimental feature ships in at most four ROCm releases, counted from the release that
  introduced it (patch releases don't count). Revision increments don't reset this. By then it
  either graduates to the stable API or is removed. A feature can be extended by one release,
  once, with an approver recorded in the registry.
* At most three experimental features exist at a time.
* When a feature graduates, the stable declaration is added under a new name and the
  experimental feature, including its revision macro, is removed in the same release. After that,
  ``hipblasLtExperimentalGetFeatureRevision`` returns 0 for it.

Adding or changing an experimental feature
==========================================

These rules are checked automatically, so they cannot be forgotten.

* Each feature has its own header, ``library/include/hipblaslt/hipblaslt-experimental-<feature>.h``,
  which ``hipblaslt-experimental.h`` includes and which defines the feature's revision macro.
  Enumerators must have explicit integer values.
* Each feature is registered in ``library/experimental/features.cmake`` with an owner, a tracking
  issue, the ROCm release that introduced it, and the last ROCm release that may ship it. Releases
  are counted on the ordered list in ``cmake/rocm_feature_releases.cmake``, and the release being
  built is ``HIPBLASLT_ROCM_RELEASE``. CMake configure warns in the last release and fails after
  it, so the change that starts the next release cannot merge until the feature graduates, is
  removed, or is extended. Configure also fails if a feature header is not registered, is
  missing its revision macro, or if there are too many features.
* Each feature has contract tests in ``clients/tests/src/experimental/contract_<feature>*_gtest.cpp``.
  They define the feature's promised behavior. Adding a contract test is free; changing or
  deleting one is a breaking change. Headers they share, such as test helpers, are named
  ``contract_<feature>*.hpp`` in the same directory and are part of the contract too. Every CI
  lane checks part of the contract: a feature that is limited to some architectures has a
  contract test that it refuses on the others, so lanes without the supported hardware don't
  just skip.
* ``tools/scripts/check_experimental_api.py`` runs on every pull request that touches the
  experimental API. It compares the declarations and contract tests with the target branch and
  fails if:

  * a function, C++ method, struct, union, typedef, C++ class layout or enumerator was changed in
    place, an enumerator value was reused, or
    ``HIPBLASLT_EXPERIMENTAL_ENUM_HIGH_WATER`` went down or is too low;
  * a declaration, contract test or contract header was removed or changed without incrementing
    that feature's revision;
  * a header declares a template;
  * a revision went backwards, or a new feature doesn't start at revision 1 or higher.

  It warns when a revision was incremented with no breaking change. Run it locally with:

  .. code-block:: shell

     python3 tools/scripts/check_experimental_api.py --base origin/develop

  The checker cannot see implementation changes. If a change alters a feature's behavior, a
  contract test fails, and updating that test triggers the check.

Experimental API reference
==========================

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_ENUM_BIT

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_ENUM_HIGH_WATER

hipblasLtExperimentalGetFeatureRevision()
-----------------------------------------
.. doxygenfunction:: hipblasLtExperimentalGetFeatureRevision

Experimental feature PARTITIONED_GEMM
-------------------------------------

``PartitionedGemm`` is supported on gfx1250 devices only. On any other architecture
``setProblem`` returns ``HIPBLAS_STATUS_NOT_SUPPORTED``.

``hipblaslt_experimental::PartitionedGemm`` (C++ only) runs one GEMM as slices on the devices of a
partitioned GPU, for example the two partitions of a DPX card, where each partition is a separate
HIP device. The partitions can also be separate GPUs that can reach each other's memory; the
slices that are not local then travel over the link between them. The caller passes one hipBLASLt
handle per partition (created with that partition's device current), and one stream, workspace,
and event per partition when it initializes and runs.
``SplitDim`` picks the dimension to split (M, N, or the batch). The first ``N - 1`` partitions take
``size / N`` rounded up to a 256-byte boundary of every matrix they cut when that changes the
balance by at most 1%, and the last takes the rest; otherwise they take ``size / N`` and a hint is
logged (``HIPBLASLT_LOG_MASK=4``). A slice that starts off a 256-byte boundary runs much slower, so
pad the leading dimensions (and batch strides) to multiples of 256 bytes, which is enough for N and
Batch splits; for an M split also make M a multiple of ``parts * 256 / element size``. hipBLASLt
does not allocate or copy any matrix, and does not enable peer access: every partition's slices
must be accessible from its device (local memory, or peer or VMM access that the caller has set
up), otherwise the run faults like any GEMM given an inaccessible pointer. Run in DPX mode for
speed; SPX (every partition on one device) gives correct results but is only meant for checking
them without a DPX GPU. ``setProblem`` queries where the memory is, so call it when a pointer or
the shape changes, not on every launch. The caller passes one pointer per partition for each
matrix: the same pointer shares a matrix between the partitions, different pointers give each
partition its own copy. Where the memory lives (``hipMalloc`` on one device, or a VMM range with
pages on several devices) is up to the caller: the library gives each partition the slice whose
pages are on that partition's device, and ``getSlice`` reports it. See
``clients/samples/31_hipblaslt_gemm_partitioned_ext`` for an example, including the revision
checks, and ``hipblaslt-bench --partitions`` to benchmark it. The device user arguments overloads
are declared and return ``HIPBLAS_STATUS_NOT_SUPPORTED``.

The ``setProblem`` overload that takes a ``hipblaslt_ext::GemmEpilogue`` supports what
``hipblaslt_ext::Gemm`` supports beyond a plain GEMM: the epilogue (activation, bias, aux, bias
gradients), the scale inputs, ``amaxD``, and MX (block-scaled) types. The epilogue and the inputs
describe the full problem; the library adds each partition's slice offset to every tensor the
split cuts (a bias or alpha vector with an M split, an aux matrix like D, the scale rows or batches
of an MX scale tensor) and passes the rest unchanged. Each partition writes the ``amaxD`` of its
own slice to its own pointer, and the caller takes the largest. Partition ``i`` reads and writes
only the slice that ``getSlice(i)`` reports, of every tensor; that can differ from slice ``i``,
because ``setProblem`` may reassign slices by where A to D live. Whole copies and shared tensors
always work. A framework that gives a partition a copy holding only its range must make the
assignment predictable (for example, each partition's copies of A to D on its own device) and
check ``getSlice``; making copies is the caller's job. The extra pointers are not sampled for
placement and go with the copies of A to D in the same list element. MX scale blocks run along K,
which is never split. The combinations that cannot be sliced return
``HIPBLAS_STATUS_NOT_SUPPORTED`` and log the reason: a bias gradient split across the dimension
it sums over, an MX scale tensor cut along its rows unless K is innermost (A with ``op T``, B
with ``op N``) and ``batch_count`` is 1, ``BLK32_UE8M0_128_4`` (it needs an order a
PartitionedGemm cannot set), the gfx950 ``BLK32_UE8M0_32_8`` layout, int4 with its group scales,
and ``scaleAux`` (refused by ``Gemm`` too). See the ``setProblem`` reference below for the exact
rules.

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_PARTITIONED_GEMM

.. doxygenclass:: hipblaslt_experimental::PartitionedGemm
    :members:
    :protected-members:
    :private-members:

.. doxygenenum:: hipblaslt_experimental::SplitDim

Experimental feature GEMM_A2A
-----------------------------

``GEMM_A2A`` fuses an all-to-all across the ranks of a device communicator into a GEMM, so the
collective needs no kernel or staging buffer of its own. Its epilogue,
``HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX``, sends a leading run of D's feature
positions to the ranks' receive buffers from the GEMM's store path. Its prologue,
``HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX``, gathers this rank's block of B from every
peer before the main loop. The data moves on copy-engine (SDMA) queues that the caller creates
and passes in. The device library carries fused kernels for gfx950 with BF16 data; for any other
fused matmul, ``hipblasLtMatmulAlgoGetHeuristic`` finds no algorithm.

Every rank of a group does the following on its own handle:

#. Allocate its flag region, of ``hipblasLtExperimentalDeviceCommFlagBytes`` bytes, make the
   regions of all ranks addressable from every rank (HIP IPC, RCCL symmetric windows or rocSHMEM),
   and register them once with ``hipblasLtExperimentalSetDeviceComm_v2``.
#. Create a fusion descriptor with ``hipblasLtExperimentalFusionCreate``, add the epilogue or
   prologue stage, and set its attributes with ``hipblasLtExperimentalFusionSetAttribute``.
#. Attach the descriptor to the matmul descriptor through
   ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE`` or
   ``HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE``, then call
   ``hipblasLtMatmulAlgoGetHeuristic`` and ``hipblasLtMatmul`` as usual. Every rank of the group
   launches the same matmul.

An epilogue may instead set ``HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED``: its kernel may then
retire before this rank's receive buffer is full, so the next work on the stream can overlap the
tail of the transfer. The caller follows every such matmul with one
``hipblasLtExperimentalDeviceCommWait`` on the same handle, channel and stream, and until that
wait it neither reads the receive buffer nor writes D. No rank starts another collective on the
channel until every rank's wait has completed on the device, for example after each rank
synchronizes its stream and the ranks meet at a host barrier. Either both are captured or neither
is, and the wait runs after the matmul. If the capture that holds the matmul is invalidated, capture
the wait into a new graph on the same stream and destroy that graph without launching it; this
frees the channel. The library does not detect a missing wait; without it, a
later collective that uses the channel's flags through another handle can hang. Operations in
flight at the same time need distinct channels; on different streams they also need disjoint SDMA
queue sets.

The two attributes are experimental values of ``hipblasLtMatmulDescAttributes_t`` (see
`Experimental enumerators`_). ``clients/samples/30_hipblaslt_a2a_sdma`` runs the whole sequence
with real SDMA queues across processes, including the revision checks, and
``hipblaslt-bench-a2a`` benchmarks it. Both create their queues through ``hsakmt``, so they build
only with ``-DHIPBLASLT_ENABLE_A2A_SDMA_CLIENTS=ON`` (the sample also needs
``-DHIPBLASLT_ENABLE_A2A_SDMA_SAMPLE=ON``).

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_GEMM_A2A

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE

.. doxygenenum:: hipblasLtExperimentalFuseableEpilogue_t

.. doxygenenum:: hipblasLtExperimentalFuseablePrologue_t

.. doxygenenum:: hipblasLtExperimentalFusionAttribute_t

.. doxygenenum:: hipblasLtExperimentalA2ACompletionMode_t

.. doxygenstruct:: hipblasLtExperimentalSdmaQueue_t
    :members:

.. doxygenenum:: hipblasLtExperimentalPeerRelation_t

.. doxygentypedef:: hipblasLtExperimentalFusionDescriptor_t

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD

.. doxygendefine:: HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT

.. doxygenfunction:: hipblasLtExperimentalDeviceCommFlagBytes

.. doxygenfunction:: hipblasLtExperimentalSetDeviceComm_v2

.. doxygenfunction:: hipblasLtExperimentalDeviceCommWait

.. doxygenfunction:: hipblasLtExperimentalFusionCreate

.. doxygenfunction:: hipblasLtExperimentalFusionAddEpilogue

.. doxygenfunction:: hipblasLtExperimentalFusionAddPrologue

.. doxygenfunction:: hipblasLtExperimentalFusionSetAttribute

.. doxygenfunction:: hipblasLtExperimentalFusionDestroy
