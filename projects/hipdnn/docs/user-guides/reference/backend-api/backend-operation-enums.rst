.. meta::
  :description: Learn about the hipDNN backend operation and data-type enum C API.
  :keywords: hipDNN, ROCm, API, enums, operations

.. _backend-api-operation-enums:

************************************
hipDNN backend operation enums C API
************************************

Data and operation types
========================

.. doxygenfile:: HipdnnDataType.h

.. doxygenfile:: HipdnnOperationType.h

Pointwise and reduction modes
=============================

.. doxygenfile:: HipdnnPointwiseMode.h

.. doxygenfile:: HipdnnReduceTensorOp.h

Convolution, padding, and resample modes
========================================

.. doxygenfile:: HipdnnConvolutionMode.h

.. doxygenfile:: HipdnnPaddingMode.h

.. doxygenfile:: HipdnnResampleMode.h

Normalization, MoE, and attention modes
=======================================

.. doxygenfile:: HipdnnNormFwdPhase.h

.. doxygenfile:: HipdnnMoeGroupedMatmulMode.h

.. doxygenfile:: HipdnnDiagonalAlignment.h

.. doxygenfile:: HipdnnAttentionImplementation.h
