.. meta::
  :description: Using rocSOLVER with HIP graphs
  :keywords: rocSOLVER, ROCm, API, documentation, HIP graph, stream capture

.. _graphs:

*******************************
Use rocSOLVER with HIP graphs
*******************************

rocSOLVER functions can be captured into a HIP graph using stream capture
(``hipStreamBeginCapture`` and ``hipStreamEndCapture``) on the stream associated with the ``rocblas_handle``.
Note that the legacy default stream (stream 0) does not support capture, therefore a non-default HIP stream
should be created and bound to the ``rocblas_handle`` with ``rocblas_set_stream`` before beginning stream
capture.

A captured function must not synchronize the stream or perform synchronous memory operations.
Because rocSOLVER uses the :doc:`rocBLAS memory model <memory>`, the main risk is a reallocation of the
handle's workspace during capture. Use one of the two approaches below to avoid it.
For more information, see the rocBLAS :doc:`graph support <rocblas:reference/beta-features>` documentation.

Stream-ordered memory allocation
================================================

When rocBLAS manages the workspace, enable stream-ordered memory allocation by setting the environment
variable ``ROCBLAS_STREAM_ORDER_ALLOC`` to a value greater than ``0`` before creating the ``rocblas_handle``.
rocBLAS then uses ``hipMallocAsync`` and ``hipFreeAsync`` to resize the workspace, and these operations are
captured into the graph as memory nodes instead of synchronizing the stream.

.. code-block:: bash

    export ROCBLAS_STREAM_ORDER_ALLOC=1

The device must support memory pools. To check this, call ``hipDeviceGetAttribute`` with
``hipDeviceAttributeMemoryPoolsSupported``. For more details, see the rocBLAS
:ref:`stream-ordered memory allocation <rocblas:stream order alloc>` documentation.

User-owned workspace
================================================

Alternatively, allocate a workspace that is large enough for every captured function before capture
begins. When the workspace is provided with ``rocblas_set_workspace``, rocBLAS will not allocate or free
device memory. Use a device memory size query with the same problem sizes as the captured calls to find
the required size:

.. code-block:: cpp

    size_t memory_size;
    rocblas_start_device_memory_size_query(handle);
    rocsolver_dgetrf(handle, n, n, nullptr, lda, nullptr, nullptr);
    rocsolver_dgetrs(handle, rocblas_operation_none, n, nrhs, nullptr, lda, nullptr, nullptr, ldb);
    rocblas_stop_device_memory_size_query(handle, &memory_size);

    void* workspace;
    hipMalloc(&workspace, memory_size);
    rocblas_set_workspace(handle, workspace, memory_size);

    hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
    rocsolver_dgetrf(handle, n, n, dA, lda, dIpiv, dInfo);
    rocsolver_dgetrs(handle, rocblas_operation_none, n, nrhs, dA, lda, dIpiv, dB, ldb);
    hipStreamEndCapture(stream, &graph);

If the workspace is too small, the function returns ``rocblas_status_memory_error``.
The workspace must not be freed for as long as the graph can be launched and until all submitted launches
have completed. For more details, see :ref:`memory`.

Graph-unsafe functions
================================================

Some rocSOLVER functions copy data to the host and synchronize the stream during execution, for example to
check convergence of an iterative algorithm. These functions cannot be captured into a HIP graph,
regardless of how the workspace is managed. They include:

*  ``syevj``/``heevj`` and the functions that use them: ``syevdj``/``heevdj``, ``sygvj``/``hegvj``, and ``gesvdj``
*  ``bdsqr`` and the functions that use it, such as ``gesvd``
*  ``gecon``

This applies to the batched and strided-batched variants as well.

In addition, any function running in the hybrid algorithm mode (``rocsolver_alg_mode_hybrid``, set with
``rocsolver_set_alg_mode``) performs part of its computation on the host and is not graph-safe. Profile logging
(set with ``rocsolver_log_set_layer_mode`` or by setting environment variable ``(ROCSOLVER_LAYER & 4) != 0``)
synchronizes the stream and is also not graph-safe.
