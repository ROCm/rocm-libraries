.. meta::
  :description: Programming guide for rocRAND
  :keywords: rocRAND, ROCm, API, documentation, programming, generator types

.. _programmers-guide:

*******************************************************************
rocRAND programming guide
*******************************************************************

This topic discusses some issues to consider when using rocRAND in your application.

Generator types
===============================

There are two main generator classes in rocRAND

*  Pseudo-Random Number Generators (PRNGs)
*  Quasi-Random Number Generators (QRNGs)

The following pseudo-random number generators are available:

*  XORWOW
*  MRG32K3A
*  MTGP32
*  Philox 4x32-10
*  MRG31K3P
*  LFSR113
*  MT19937
*  ThreeFry 2x32-20, 4x32-30, 2x64-20, and 4x64-20

The following quasi-random number generators are available:

*  Sobol32
*  Sobol64
*  Scrambled Sobol32
*  Scrambled Sobol64

For more information about the generator types, see :doc:`generator-types`.

Ordering
========

rocRAND generators can be configured to change how the results are ordered in global memory.
These parameters can be used to, for example, tune the performance versus the reproducibility of rocRAND generators.
The following ordering types are available:

*  ``ROCRAND_ORDERING_PSEUDO_BEST``
*  ``ROCRAND_ORDERING_PSEUDO_DEFAULT``
*  ``ROCRAND_ORDERING_PSEUDO_SEEDED``
*  ``ROCRAND_ORDERING_PSEUDO_LEGACY``
*  ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``
*  ``ROCRAND_ORDERING_QUASI_DEFAULT``

``ROCRAND_ORDERING_PSEUDO_DEFAULT`` and ``ROCRAND_ORDERING_QUASI_DEFAULT`` are the default ordering types
for pseudo- and quasi-random number generators, respectively. ``ROCRAND_ORDERING_PSEUDO_DEFAULT`` is the
same as ``ROCRAND_ORDERING_PSEUDO_BEST`` and ``ROCRAND_ORDERING_PSEUDO_LEGACY``.

``ROCRAND_ORDERING_PSEUDO_DYNAMIC`` indicates that rocRAND can change the output ordering
to obtain the best performance for a particular generator on a particular GPU.
Using this ordering, the generated sequences can vary between GPU models and rocRAND versions.
For more information about generating these configurations, see :doc:`dynamic_ordering_configuration`.
``ROCRAND_ORDERING_PSEUDO_DYNAMIC`` is not supported for generators created with ``rocrand_create_generator_host``.

``ROCRAND_ORDERING_PSEUDO_LEGACY`` indicates that rocRAND should generate values in a backward-compatible way.
When this type is set, rocRAND generates exactly the same sequences across releases.

All supported orderings for all generators are listed below:

.. table:: XORWOW ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_SEEDED``    The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There are :math:`131072` generators in total, each of which are separated by :math:`2^{67}` values. The results are generated in an interleaved fashion. The result at offset :math:`n` in memory is generated from offset :math:`(n\;\mathrm{mod}\; 131072) \cdot 2^{67} + \lfloor n / 131072 \rfloor` in the XORWOW sequence for a particular seed.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: MRG32K3A ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There are :math:`131072` generators in total, each of which are separated by :math:`2^{76}` values. The results are generated in an interleaved fashion. The result at offset :math:`n` in memory is generated from offset :math:`(n\;\mathrm{mod}\; 131072) \cdot 2^{76} + \lfloor n / 131072 \rfloor` in the MRG32K3A sequence for a particular seed.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: MTGP32 ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There are :math:`512` generators in total, each of which generates :math:`256` values per iteration. Blocks of :math:`256` elements from generators are concatenated to form the output. The result at offset :math:`n` in memory is generated from generator :math:`\lfloor n / 256\rfloor\;\mathrm{mod}\; 512`.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: Philox 4x32-10 ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There is only one Philox generator, and the result at offset :math:`n` is the :math:`n`-th value from this generator.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: MT19937 ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    The Mersenne Twister sequence is generated from :math:`8192` generators in total, and each of these are separated by :math:`2^{1000}` values. Each generator generates :math:`8` elements per iteration. The result at offset :math:`n` is generated from generator :math:`(\lfloor n / 8\rfloor\;\mathrm{mod}\; 8192) \cdot 2^{1000} + \lfloor n / (8 \cdot 8192) \rfloor + \lfloor n / 8 \rfloor`.
    ====================================  ====================================================================================================================

.. table:: MRG31K3P ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There are :math:`131072` generators in total, each of which are separated by :math:`2^{72}` values. The results are generated in an interleaved fashion. The result at offset :math:`n` in memory is generated from offset :math:`(n\;\mathrm{mod}\; 131072) \cdot 2^{72} + \lfloor n / 131072 \rfloor` in the MRG31K3P sequence for a particular seed.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: LFSR113 ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There are :math:`131072` generators in total, each of which are separated by :math:`2^{55}` values. The results are generated in an interleaved fashion. The result at offset :math:`n` in memory is generated from offset :math:`(n\;\mathrm{mod}\; 131072) \cdot 2^{55} + \lfloor n / 131072 \rfloor` in the LFSR113 sequence for a particular seed.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: ThreeFry ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_PSEUDO_BEST``      The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_DEFAULT``   The same as ``ROCRAND_ORDERING_PSEUDO_LEGACY``.
    ``ROCRAND_ORDERING_PSEUDO_LEGACY``    There is only one ThreeFry generator, and the result at offset :math:`n` is the :math:`n`-th value from this generator.
    ``ROCRAND_ORDERING_PSEUDO_DYNAMIC``   The ordering depends on the GPU that is used.
    ====================================  ====================================================================================================================

.. table:: Sobol ordering support
    :widths: auto

    ====================================  ====================================================================================================================
    Ordering
    ====================================  ====================================================================================================================
    ``ROCRAND_ORDERING_QUASI_DEFAULT``    The (scrambled) 32- and 64-bit sobol quasi-random number generators generated the result from :math:`d` dimensions by flattening them into the output. The result at offset :math:`n` in memory is generated from offset :math:`n\;\mathrm{mod}\; d` in dimension :math:`\lfloor n / d \rfloor`, where :math:`d` is the generator's number of dimensions.
    ====================================  ====================================================================================================================

.. _change-generator-stream:

Change a generator's stream
===========================

A stream is a HIP queue of GPU work that runs in order. For more information about streams, see
:doc:`Asynchronous concurrent execution <hip:how-to/hip_runtime_api/asynchronous>` in the HIP
documentation.

A generator created with ``rocrand_create_generator`` or ``rocrand_create_generator_host`` queues all of
its work, including ``rocrand_initialize_generator`` and every ``rocrand_generate*`` call, on the stream
set with ``rocrand_set_stream``. These calls return once the work is queued, which is usually before it
has finished. A host generator created with ``rocrand_create_generator_host_blocking`` instead runs each
call synchronously on the calling thread and ignores the stream, so this section doesn't apply to it.

When switching from one stream to another, you must complete all work previously queued by the generator
on the old stream by calling ``hipStreamSynchronize(old_stream)`` before setting the new stream.

.. code-block:: cpp

    // Synchronize the old stream
    if(hipStreamSynchronize(old_stream) != hipSuccess) return EXIT_FAILURE;

    // Set the generator to use the new stream (must come after synchronization)
    if(rocrand_set_stream(generator, new_stream) != ROCRAND_STATUS_SUCCESS) return EXIT_FAILURE;

This call to ``hipStreamSynchronize`` is necessary because the generator contains an internal state,
such as the engine states of a pseudo-random number generator and the Poisson distribution tables,
that can't be worked on by more than one stream at the same time. ``rocrand_set_stream`` doesn't
order the new stream after the old one. Without the synchronization, work on the two streams can run
at the same time and give wrong results without returning an error. For example, a generate call on
the new stream can repeat the values of the previous call, or return values that don't follow the
requested distribution. Using a separate output buffer for each stream doesn't prevent this.

If one of the streams is the default (``NULL``) stream and the other was created without the
``hipStreamNonBlocking`` flag, HIP orders work on them implicitly and the synchronization isn't needed.
This doesn't apply to streams created with ``hipStreamNonBlocking``, or when the default stream is
per-thread (for example, when compiling with ``-fgpu-default-stream=per-thread``).

.. note::

   To avoid blocking the host, make the new stream wait for the work queued on the old stream:
   call ``hipEventRecord(event, old_stream)`` and then ``hipStreamWaitEvent(new_stream, event, 0)``
   before the next generator call on the new stream.

The same applies to the ``stream()`` member function of the C++ wrapper engines in ``rocrand.hpp``.

.. _use-rocrand-multiple-gpus:

Use rocRAND with multiple GPUs
==============================

A device generator allocates its state on the device of its stream the first time it is
initialized or generates numbers, and belongs to that device from then on. After that, use it
only with streams that belong to the same device, including the stream passed to
``rocrand_set_stream``. If the generator's stream belongs to another device, initialization and
generation return ``ROCRAND_STATUS_OUT_OF_RANGE``. For the default (``NULL``) and per-thread
streams, the device is the one that is current at the time of the call.

To use several GPUs, call ``hipSetDevice`` for each device and create one generator per device.
Distribution objects created with ``rocrand_create_poisson_distribution`` and
``rocrand_create_discrete_distribution`` are allocated on the current device in the same way,
so create one of those per device as well.

.. _use-rocrand-hip-graphs:

Use rocRAND in HIP Graphs
=========================

rocRAND supports capturing the random number generation with HIP Graphs.
However, the construction, initialization, and cleanup of the generator objects must take place
outside of the recorded section. See the following example (error handling is omitted for brevity):

.. literalinclude:: ../../test/hipgraphs_doc_sample.hpp
    :language: c++

A graph that contains generator calls uses the generator's internal state each time it's launched.
Each launch runs on the stream passed to ``hipGraphLaunch``, which can differ from the stream set with
``rocrand_set_stream``. For the same reason as described in :ref:`change-generator-stream`, order
each launch with all other work that uses the same generator, including generator calls on the
generator's current stream and other launches of this graph or of other graphs that use the generator.
For example, launch them all on the same stream, or order the streams with ``hipStreamSynchronize``
or an event.
