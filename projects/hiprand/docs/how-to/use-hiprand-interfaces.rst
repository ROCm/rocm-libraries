.. meta::
   :description: hipRAND interface usage notes
   :keywords: hipRAND, ROCm, library, API, tool, interface, usage


*****************************************************************
Use hipRAND interfaces
*****************************************************************

The hipRAND interface is compatible with the rocRAND API.
Porting a CUDA application that calls the cuRAND API to an application that calls the hipRAND API is relatively straightforward.

Create and configure a generator with the host API
==================================================

For example, to create a generator, follow this example:

.. code-block:: cpp

   hiprandStatus_t
   hiprandCreateGenerator(
      hiprandGenerator_t* generator,
      hiprandRngType_t rng_type
   )

Change a generator's stream
---------------------------

Before calling ``hiprandSetStream`` to switch a generator to a new stream, call
``hipStreamSynchronize(old_stream)`` to complete all work that the generator queued on the old stream.
Without this synchronization, work on the two streams can run at the same time and give wrong results
without returning an error. This applies to both the rocRAND and the cuRAND backends. It doesn't apply
to host generators created with ``hiprandCreateGeneratorHost``, which run each call synchronously and
don't use the stream.

On the rocRAND backend, a device generator belongs to the device of its stream at its first
generation. If the generator's stream later belongs to another device, generation returns
``HIPRAND_STATUS_OUT_OF_RANGE``. See :ref:`Use rocRAND with multiple GPUs <rocrand:use-rocrand-multiple-gpus>`.

For an explanation of why this is required, how to avoid blocking the host, and how the same
requirement applies to HIP graph launches, see
:ref:`Change a generator's stream <rocrand:change-generator-stream>` and
:ref:`Use rocRAND in HIP Graphs <rocrand:use-rocrand-hip-graphs>` in the rocRAND
programmer's guide. The ``rocrand_set_stream`` guidance there applies to ``hiprandSetStream``.

Generate random numbers in device code with the device API
==========================================================

Here is an example that generates a log-normally distributed double from a generator.
These functions are templated for all generators.

.. code-block:: cpp

   __device__ double
   hiprand_log_normal_double(
      hiprandStateSobol64_t* state,
      double mean,
      double stddev
   )
