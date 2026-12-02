.. meta::
   :description: hipRAND interface usage notes
   :keywords: hipRAND, ROCm, library, API, tool, interface, usage


*******************************************************************
Using hipRAND interfaces
*******************************************************************

The hipRAND interface is compatible with the rocRAND API.
Porting a CUDA application that calls the cuRAND API to an application that calls the hipRAND API is relatively straightforward.

Host API
===============================

For example, to create a generator, follow this example:

.. code-block:: cpp

   hiprandStatus_t
   hiprandCreateGenerator(
      hiprandGenerator_t* generator,
      hiprandRngType_t rng_type
   )

Changing a generator's stream
-----------------------------

When switching from one stream to another, you must complete all work previously queued by the
generator on the old stream, including ``hiprandGenerateSeeds`` and every ``hiprandGenerate*``
call, by calling ``hipStreamSynchronize(old_stream)`` before setting the new stream. This doesn't
apply to host generators created with ``hiprandCreateGeneratorHost``, which run each call
synchronously and don't use the stream.

.. code-block:: cpp

   // Synchronize the old stream
   if(hipStreamSynchronize(old_stream) != hipSuccess) return EXIT_FAILURE;

   // Set the generator to use the new stream (must come after synchronization)
   if(hiprandSetStream(generator, new_stream) != HIPRAND_STATUS_SUCCESS) return EXIT_FAILURE;

The call to ``hipStreamSynchronize`` above is necessary because the generator contains internal state
that must not be used by work on more than one stream at the same time. ``hiprandSetStream`` doesn't
order the new stream after the old one, so without the synchronization, work on the two streams can
give wrong results without returning an error, even when each stream writes to its own output buffer.
This applies to both the rocRAND and the cuRAND backends.

If one of the streams is the default (``NULL``) stream and the other was created without the
``hipStreamNonBlocking`` flag, the runtime orders work on them implicitly and the synchronization
isn't needed. This doesn't apply to streams created with ``hipStreamNonBlocking``, or when the
default stream is per-thread (for example, when using ``hipStreamPerThread`` or compiling with
per-thread default stream semantics).

.. note::

   To avoid blocking the host, you can instead make the new stream wait for the work queued on the old
   stream: call ``hipEventRecord(event, old_stream)`` and then ``hipStreamWaitEvent(new_stream, event, 0)``
   before the next generator call on the new stream.

Switching streams has the same requirement as graph launches. The same applies to a HIP graph that
contains generator calls captured from a stream: each launch runs on the stream passed to
``hipGraphLaunch`` and uses the generator's internal state. Order each launch with all other work
that uses the same generator, including generator calls on the generator's current stream and other
launches of this graph or of other graphs that use the generator. For example, launch them all on
the same stream, or order the streams with ``hipStreamSynchronize`` or an event.

Device API
===============================

Here is an example that generates a log-normally distributed float from a generator.
These functions are templated for all generators.

.. code-block:: cpp

   __device__ double
   hiprand_log_normal_double(
      hiprandStateSobol64_t* state,
      double mean,
      double stddev
   )
