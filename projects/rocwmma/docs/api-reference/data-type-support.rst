.. meta::
   :description: rocWMMA library precision support
   :keywords: rocWMMA, ROCm, API library, API reference, data type, support, precision

.. _rocwmma-data-type-support:

******************************************
rocWMMA precision support
******************************************

This topic lists the data type support for the rocWMMA library on AMD GPUs.

This page lists the data types supported by the library itself and does not
indicate hardware support. A type listed here is only usable if the GPU
architecture also supports it; otherwise it is unsupported. For data type support
across the other ROCm libraries and by GPU architecture, see the
:doc:`Data types and precision support page <rocm:reference/precision-support>`.

.. _rocwmma-input-output-type-support:

Supported data types overview
=============================

The following table summarizes the input and output data types supported by
rocWMMA. For the supported mixed-precision multiply-accumulate combinations and
their per-architecture availability, see the section that follows.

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

.. _rocwmma-supported-data-types:

Supported data type combinations
================================

rocWMMA mixed precision multiply-accumulate operations support the following data type combinations.

gfx1170 and gfx1171 support 16-by-16 WMMA tiles with FP16/BF16 inputs and
FP32 or matching 16-bit accumulation, INT8 inputs with INT32 accumulation,
and all four FP8/BF8 input pairings with FP32 accumulation. Larger K tiles
compose native K=16 operations.

Data Types **<Ti / To / Tc>** = <Input type / Output Type / Compute Type>, where:

* Input Type = Matrix A / B
* Output Type = Matrix C / D
* Compute Type = Math / Accumulation type

Supported data types:

* i8: 8-bit precision integer
* f8: 8-bit precision floating point
* bf8: 8-bit precision brain floating point
* f16: half-precision floating point
* bf16: half-precision brain floating point
* f32: single-precision floating point
* i32: 32-bit precision integer
* xf32: single-precision tensor floating point
* f64: double-precision floating point

.. note::
    f16 includes support for both _Float16 and __half types.

    f8 NANOO (optimized) format is only supported on gfx942, otherwise f8 OCP is assumed on targets that support f8 datatypes.

    f8(bf8) represents any one of mixed  Matrix A / B input type: f8 / f8, f8 / bf8, bf8 / f8, bf8 / bf8.

    Mixed f8 / bf8 inputs must use the same f8 format: ``float8_fnuz_t`` with ``bfloat8_fnuz_t`` on gfx942, and ``float8_t`` with ``bfloat8_t`` on gfx950, gfx1200, gfx1201, gfx1250 and gfx1251.

    xf32 is an input type only. Use an f32 accumulator with xf32 inputs; ``mma_sync`` with an xf32 accumulator fails to compile.

.. tabularcolumns::
   |C|C|C|C|C|C|

+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|Ti / To / Tc                  |BlockM      |BlockN     |BlockK Range*  |       CDNA Support         |    RDNA Support    |
|                              |            |           |(Powers of 2)  |                            |                    |
+==============================+============+===========+===============+============================+====================+
|                              |16          |16         | 32+           |      gfx942, gfx950,       |  gfx1200, gfx1201  |
|     bf8 / f32 / f32          +------------+-----------+---------------+      gfx1250, gfx1251      +--------------------+
|                              |32          |32         | 16+           |                            |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |16          |16         | 32+           |      gfx942, gfx950,       |  gfx1200, gfx1201  |
|     f8 / f32 / f32           +------------+-----------+---------------+      gfx1250, gfx1251      +--------------------+
|                              |32          |32         | 16+           |                            |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |      gfx908, gfx90a,       |  gfx11, gfx1200,   |
|                              |            |           |               |      gfx1250, gfx1251      |  gfx1201           |
|                              |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32            |      gfx942, gfx950,       |        \-          |
|                              |            |           |               |      gfx1250, gfx1251      |                    |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 64+           |  gfx950, gfx1250, gfx1251  |        \-          |
|     i8 / i32 / i32           +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |      gfx908, gfx90a        |        \-          |
|                              |     32     |    32     +---------------+----------------------------+--------------------+
|                              |            |           | 16            |      gfx942, gfx950        |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |           gfx950           |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |    gfx908, gfx90a,         |   gfx11, gfx1200,  |
|                              |            |           |               |      gfx1250, gfx1251      |   gfx1201          |
|                              |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32            |    gfx942, gfx950,         |        \-          |
|                              |            |           |               |      gfx1250, gfx1251      |                    |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 64+           |  gfx950, gfx1250, gfx1251  |        \-          |
|     i8 / i8 / i32            +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |      gfx908, gfx90a        |        \-          |
|                              |     32     |    32     +---------------+----------------------------+--------------------+
|                              |            |           | 16            |      gfx942, gfx950        |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |           gfx950           |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |      gfx1250, gfx1251      |        \-          |
|     f8(bf8) / f16 / f16**    |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32            |      gfx1250, gfx1251      |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 64            |      gfx1250, gfx1251      |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |      gfx1250, gfx1251      |  gfx1200, gfx1201  |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     16     |    16     | 32            |      gfx942, gfx950,       |        \-          |
|                              |            |           |               |      gfx1250, gfx1251      |                    |
|     f8(bf8) / f32 / f32      |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 64            |      gfx942, gfx950,       |        \-          |
|                              |            |           |               |      gfx1250, gfx1251      |                    |
|                              +------------+-----------+---------------+----------------------------+--------------------+
|                              |     32     |    32     | 16+           |       gfx942, gfx950       |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |       gfx9, gfx1251        |  gfx11, gfx1200,   |
|                              |            |           |               |                            |  gfx1201           |
|     f16 / f32 / f32          |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |      gfx950, gfx1251       |        \-          |
|                              +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |           gfx9             |        \-          |
|                              |     32     |    32     +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |           gfx950           |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |   gfx9, gfx1250, gfx1251   |  gfx11, gfx1200,   |
|                              |            |           |               |                            |  gfx1201           |
|     f16 / f16 / f32          |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |  gfx950, gfx1250, gfx1251  |        \-          |
|                              +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |           gfx9             |        \-          |
|                              |     32     |    32     +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |           gfx950           |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 16            |   gfx9, gfx1250, gfx1251   |  gfx11, gfx1200,   |
|                              |            |           |               |                            |  gfx1201           |
|     f16 / f16 / f16**        |     16     |    16     +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |  gfx950, gfx1250, gfx1251  |        \-          |
|                              +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |           gfx9             |        \-          |
|                              |     32     |    32     +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |           gfx950           |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |          gfx908            |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     16     |    16     | 16            |  gfx90a, gfx942, gfx950,   |  gfx11, gfx1200,   |
|                              |            |           |               |          gfx1251           |  gfx1201           |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |      gfx950, gfx1251       |        \-          |
|     bf16 / f32 / f32         +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 4+            |          gfx908            |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     32     |    32     | 8             |   gfx90a, gfx942, gfx950   |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |          gfx950            |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |          gfx908            |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     16     |    16     | 16            |   gfx90a, gfx942, gfx950,  |  gfx11, gfx1200,   |
|                              |            |           |               |      gfx1250, gfx1251      |  gfx1201           |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |  gfx950, gfx1250, gfx1251  |        \-          |
|     bf16 / bf16 / f32        +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 4+            |          gfx908            |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     32     |    32     | 8             |   gfx90a, gfx942, gfx950   |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |          gfx950            |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 8             |          gfx908            |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     16     |    16     | 16            |   gfx90a, gfx942, gfx950,  |  gfx11, gfx1200,   |
|                              |            |           |               |      gfx1250, gfx1251      |  gfx1201           |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 32+           |  gfx950, gfx1250, gfx1251  |        \-          |
|     bf16 / bf16 / bf16**     +------------+-----------+---------------+----------------------------+--------------------+
|                              |            |           | 4+            |           gfx908           |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |     32     |    32     | 8             |   gfx90a, gfx942, gfx950   |        \-          |
|                              |            |           +---------------+----------------------------+--------------------+
|                              |            |           | 16+           |          gfx950            |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |16          |16         | 4+            |   gfx9, gfx1250, gfx1251   |        \-          |
|     f32 / f32 / f32          +------------+-----------+---------------+----------------------------+--------------------+
|                              |32          |32         | 2+            |           gfx9             |        \-          |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|                              |16          |16         | 8+            |                            |                    |
|      xf32 / f32 / f32        +------------+-----------+---------------+          gfx942            |        \-          |
|                              |32          |32         | 4+            |                            |                    |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+
|      f64 / f64 / f64         |16          |16         | 4+            |  gfx90a, gfx942, gfx950,   |        \-          |
|                              |            |           |               |          gfx1251           |                    |
+------------------------------+------------+-----------+---------------+----------------------------+--------------------+

.. note::
    BlockM/N values are minimum recommended values. Below these values padding is used which may impact performance. Above this value powers of 2 are acceptable.

    \* BlockK range specifies the minimum recommended value. Below this value padding is used which may impact performance. Above this value powers of 2 are acceptable. In practice, BlockK values are typically 32 or less.

    \*\* A 16-bit compute (accumulator) type is rounded to its data type after every MMA block, not once per ``mma_sync`` call. On CDNA architectures, each MFMA block converts the accumulator to 32-bit precision, accumulates in 32-bit precision and converts the result back to the 16-bit type. On RDNA architectures, the native WMMA instructions with a 16-bit accumulator round each block result in the same way. A fragment whose K is larger than the block K of the target is computed as several blocks, so its result depends on the block K of the target (for example, K=16 for f16 on gfx942 and K=32 on gfx950) and on how K is split across ``mma_sync`` calls. Use an f32 accumulator, for example f16 / f32 / f32 or f16 / f16 / f32, when this precision matters.

.. note::
    rocWMMA supports partial fragment sizes, where ``FragMNK`` may be smaller than the ``BlockMNK`` sizes listed in the table above or not a power of 2. These fragments are internally padded:

    - ``FragM`` and ``FragN`` round up to a power of 2 that is a multiple of 16. For example, sizes from 1 to 16 become 16, 24 becomes 32, and 48 becomes 64.
    - ``FragK`` rounds up to a power of 2 that gives each thread at least one full register of the input type. For example, ``FragK`` 12 becomes 16.

    ``load_matrix_sync`` fills the padding with zeros, and ``load_matrix_sync`` and ``store_matrix_sync`` only access memory inside the fragment size. Padding uses extra registers and adds bounds checks, so prefer the sizes in the table above. For a tile such as 48 x 16, three 16 x 16 fragments avoid padding 48 to 64.

    Fragments of the wave size in both M and N (64 x 64 on gfx9, 32 x 32 on gfx11 and gfx12) are not padded, because ``to_register_file`` uses this size. They need a ``FragK`` of at least one register per thread in a 16 x 16 block, for example 8 for f16 on gfx9. Cooperative fragments are split across the waves after padding, and each wave needs at least one full register.
