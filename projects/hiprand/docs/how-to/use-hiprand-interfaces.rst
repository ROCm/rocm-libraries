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
-------------------------------

When switching from one stream to another, you must complete all work previously queued by the
generator on the old stream, including ``hiprandGenerateSeeds``, using the ``hipStreamSynchronize(old_stream)``
API before setting the new stream. This doesn't apply to host generators created with
``hiprandCreateGeneratorHost``, which run each call synchronously and don't use the stream.

.. code-block:: cpp

   // Synchronize the old stream
   if(hipStreamSynchronize(old_stream) != hipSuccess) return EXIT_FAILURE;

   // Set the generator to use the new stream (must come after synchronization)
   if(hiprandSetStream(generator, new_stream) != HIPRAND_STATUS_SUCCESS) return EXIT_FAILURE;

The call to ``hipStreamSynchronize`` above is necessary because the generator contains internal state
that must not be used by multiple asynchronous streams at the same time. ``hiprandSetStream`` doesn't
order the new stream after the old one, so without the synchronization, work on the two streams can give
wrong results without returning an error, even when each stream writes to its own output buffer.
This applies with both the rocRAND and the cuRAND backends.

If one of the streams is the default (``NULL``) stream and the other was created without the
``hipStreamNonBlocking`` flag, the runtime already orders them and the synchronization isn't needed.
This doesn't apply to streams created with ``hipStreamNonBlocking``, or when the default stream is
per-thread.

.. note::

   To avoid blocking the host, you can instead make the new stream wait for the work queued on the old
   stream: call ``hipEventRecord(event, old_stream)`` and then ``hipStreamWaitEvent(new_stream, event, 0)``
   before the next generator call on the new stream.

The same applies to a HIP graph that captured generator calls: each launch uses the generator's
internal state on the stream passed to ``hipGraphLaunch``. Order each launch with all other work that
uses the same generator, including generator calls on its current stream and launches of other graphs
that use the generator.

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