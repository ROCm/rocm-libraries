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

.. _hipblaslt-grouped-gemm-type-support:

Grouped GEMM data types
=======================

Grouped GEMM runs only kernels built for grouped GEMM, and they cover fewer data
type combinations than the ones listed for ``hipblasLtMatmul``. This applies to
``hipblaslt_ext::GroupedGemm`` and to ``hipblasLtMatmul`` with grouped layouts
(``HIPBLASLT_BATCH_MODE_GROUPED``). The following table lists every combination
that has grouped GEMM kernels, by GPU architecture, with the transposes
(``opA`` and ``opB``) they cover.

An architecture, combination of A, B, and C/D types, or transpose that the table
doesn't list has no grouped GEMM kernels. For it, the grouped heuristic query
succeeds but returns no algorithms, which means that it isn't supported on that
architecture. Other problem settings, such as the epilogue, can still leave a
listed combination without an algorithm.

The computeType column shows a compute type that selects these kernels. Where A
and B have different types, or for ``HIP_R_32F`` with
``HIPBLAS_COMPUTE_32F_FAST_TF32``, it's the one to pass. Some rows also accept
other compute types that hipBLASLt maps to the same kernels, for example
``HIPBLAS_COMPUTE_16F`` or ``HIPBLAS_COMPUTE_32F_FAST_16F`` with ``HIP_R_16F`` A
and B.

``gfx1250-strict`` has its own library, separate from gfx1250's, so it has its own
rows.

..
   The table data is generated from the logic files with GroupedGemm: true by
   projects/hipblaslt/scripts/generate_grouped_gemm_type_table.py. Rerun it after
   changing grouped logic; the logic-corpus CI lane fails when the data is stale.

.. datatemplate:yaml:: /data/reference/grouped-gemm-support.yaml

    .. list-table::
        :header-rows: 1

        *
            - Architecture
            - Atype
            - Btype
            - Ctype/Dtype
            - computeType
            - opA, opB
            - Notes
    {% for row in data.combinations %}
        *
            - {{ row.architecture }}
            - ``{{ row.a_type }}``
            - ``{{ row.b_type }}``
            - ``{{ row.cd_type }}``
            - ``{{ row.compute_type }}``
            - {{ row.transposes }}
            - {{ row.notes }}
    {% endfor %}
