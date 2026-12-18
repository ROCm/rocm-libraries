.. meta::
   :description: hipBLASLt library precision support
   :keywords: hipBLASLt, ROCm, data type support

.. _hipblaslt-data-type-support:

******************************************
hipBLASLt precision support
******************************************

This topic lists the supported data types for the hipBLASLt GEMM operation,
which is performed by :ref:`hipblasltmatmul`.

This page lists the data types supported by the library itself and does not
indicate hardware support. A type listed here is only usable if the GPU
architecture also supports it; otherwise it is unsupported. For data type support
across the other ROCm libraries and by GPU architecture, see the
:doc:`Data types and precision support page <rocm:reference/precision-support>`.

.. _hipblaslt-input-output-type-support:

Supported data types overview
=============================

The following table summarizes the input and output data types supported by
hipBLASLt. For the full ``hipDataType`` enumeration, compute modes, and
supported type combinations, see the sections that follow.

.. list-table::
    :header-rows: 1

    *
      - Icon
      - Definition
    *
      - ✅
      - Fully supported as both an input and output type.
    *
      - ⚠️
      - Partially supported as an input or output type.

Data types not listed in the table below are not supported.

.. datatemplate:yaml:: /data/reference/precision-support.yaml

    .. list-table::
        :header-rows: 1
        :widths: 70, 30

        *
            - Data type
            - Support
    {% for data_type in data.data_types %}
        *
            - {{ data_type.type }}
            - {{ data_type.support }}
    {% endfor %}

hipDataType enumeration
=======================

The ``hipDataType`` enumeration defines data precision types and is primarily
used when the data reference itself does not include type information, such as
in ``void*`` pointers. This enumeration is mainly utilized in BLAS libraries.

The hipBLASLt input and output types are listed in the following table.

.. list-table::
    :header-rows: 1

    *
      - hipDataType
      - hipBLASLt type
      - Description

    *
      - ``HIP_R_8I``
      - ``hipblasLtInt8``
      - 8-bit real signed integer.

    *
      - ``HIP_R_32I``
      - ``hipblasLtInt32``
      - 32-bit real signed integer.

    *
      - ``HIP_R_4F_E2M1``
      - N/A
      - 4-bit real float4 precision floating-point

    *
      - ``HIP_R_8F_E4M3_FNUZ``
      - ``hipblaslt_f8_fnuz``
      - 8-bit real float8 precision floating-point

    *
      - ``HIP_R_8F_E5M2_FNUZ``
      - ``hipblaslt_bf8_fnuz``
      - 8-bit real bfloat8 precision floating-point

    *
      - ``HIP_R_8F_E4M3``
      - ``hipblaslt_f8``
      - 8-bit real float8 precision floating-point

    *
      - ``HIP_R_8F_E5M2``
      - ``hipblaslt_bf8``
      - 8-bit real bfloat8 precision floating-point

    *
      - ``HIP_R_16F``
      - ``hipblasLtHalf``
      - 16-bit real half precision floating-point

    *
      - ``HIP_R_16BF``
      - ``hipblasLtBfloat16``
      - 16-bit real bfloat16 precision floating-point

    *
      - ``HIP_R_32F``
      - ``hipblasLtFloat``
      - 32-bit real single precision floating-point

    *
      - ``HIP_C_16F``
      - N/A
      - 16-bit complex half precision floating-point

    *
      - ``HIP_C_16BF``
      - N/A
      - 16-bit complex bfloat16 precision floating-point

    *
      - ``HIP_C_32F``
      - ``hipblaslt_complex_float``
      - 32-bit complex single precision floating-point

    *
      - ``HIP_C_64F``
      - ``hipblaslt_complex_double``
      - 64-bit real complex precision floating-point

.. note::

   The ``hipblaslt_f8_fnuz`` and ``hipblaslt_bf8_fnuz`` data types are only
   supported on the gfx942 platform. The ``hipblaslt_f8`` and ``hipblaslt_bf8`` data types are only
   supported on the gfx950 and gfx12 platforms.

.. note::

   The ``HIP_C_16F`` and ``HIP_C_16BF`` data types are only supported on the gfx1251 platform.
   They store interleaved real and imaginary components and require the ``HIPBLAS_COMPUTE_32F``
   compute type with ``HIP_C_32F`` alpha and beta. A and B must have the same type, and C and D
   must share one type: either the input type or ``HIP_C_32F``. The product accumulates in
   complex single precision, and ``HIP_C_16F`` or ``HIP_C_16BF`` outputs are rounded to nearest
   even on store. Bias and activation epilogues, scaling modes (scaleA/B/C/D, alpha vector, amax),
   and grouped GEMM are not supported for these types.

The hipBLASLt compute modes are listed in the following table.

.. list-table::
    :header-rows: 1

    *
      - hipDataType
      - Description

    *
      - ``HIPBLAS_COMPUTE_32I``
      - 32-bit integer compute mode.

    *
      - ``HIPBLAS_COMPUTE_16F``
      - 16-bit half precision floating-point compute mode.

    *
      - ``HIPBLAS_COMPUTE_32F``
      - 32-bit single precision floating-point compute mode.

    *
      - ``HIPBLAS_COMPUTE_64F``
      - 64-bit double precision floating-point compute mode.

    *
      - ``HIPBLAS_COMPUTE_32F_FAST_16F``
      - Enables the library to utilize Tensor Cores with automatic down-conversion and 16-bit half-precision computation for 32-bit float-precision input and output matrices.

    *
      - ``HIPBLAS_COMPUTE_32F_FAST_16BF``
      - Enables the library to utilize Tensor Cores with automatic down-conversion and 16-bit bfloat16-precision computation for 32-bit float-precision input and output matrices.

    *
      - ``HIPBLAS_COMPUTE_32F_FAST_TF32``
      - Enables the library to utilize Tensor Cores with TF32 computation (on the gfx942 and gfx950 platforms)
        or emulated TF32 computation (on the gfx950 platform) for matrices with 32-bit input and output.

.. note::

   For information on how to override certain compute types,
   see the :ref:`environmental variables <env-type_overrides>` documentation.

.. note::

   On supported hardware, hipBLASLt can emulate ``HIPBLAS_COMPUTE_64F`` and
   ``HIPBLAS_COMPUTE_32F`` matmuls on INT8 matrix cores instead of running them
   natively, which can raise throughput where INT8 peak throughput is much
   higher than FP64 or FP32 peak throughput. Emulation is opt-in and changes
   the arithmetic: results are about as accurate as the native path at the
   default precision target, but the emulated path doesn't promise IEEE 754
   compliance. For the supported hardware, accuracy targets, and limitations,
   see :doc:`FP32/FP64 fixed-point emulation <../how-to/fp-emulation>`.

Data type combinations
======================

hipBLASLt supports various combinations of input (A, B), accumulation (C),
output (D), and compute data types for GEMM operations. The library enables
mixed-precision operations, allowing you to use lower precision inputs with
higher precision compute for optimal performance while maintaining accuracy
where needed.

The GEMM operation follows this equation:

.. math::

 D = Activation(alpha \cdot op(A) \cdot op(B) + beta \cdot op(C) + bias)

Where :math:`op( )` refers to in-place operations, such as transpose and
non-transpose, and :math:`alpha` and :math:`beta` are scalars.

For complete details on supported data type combinations, including specific
compute types, scale types, and bias configurations, see the
:ref:`hipBLASLt API reference page <api-reference>`.

.. note::

   Grouped GEMM supports a smaller set of data type combinations than
   ``hipblasLtMatmul`` with ordinary, non-grouped layouts, and the set depends on
   the GPU architecture. See :ref:`Grouped GEMM <grouped-gemm>`.
