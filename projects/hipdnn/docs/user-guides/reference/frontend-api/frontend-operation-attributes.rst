.. meta::
  :description: Learn about the hipDNN frontend operation and graph attributes C++ API.
  :keywords: hipDNN, ROCm, API, attributes, operations

.. _frontend-operation-attributes:

********************************************
hipDNN frontend operation attributes C++ API
********************************************

This page documents the graph and operation attribute classes in ``hipdnn_frontend::graph`` (for tensor attributes, see :ref:`frontend-tensor-attributes`).

Base and graph attributes
=========================

.. doxygenfile:: Attributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: GraphAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Batch normalization
===================

.. doxygenfile:: BatchnormAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: BatchnormBackwardAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: BatchnormInferenceAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: BatchnormInferenceAttributesVarianceExt.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Block scale quantization
========================

.. doxygenfile:: BlockScaleQuantizeAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: BlockScaleDequantizeAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Convolution
===========

.. doxygenfile:: ConvolutionFpropAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: ConvolutionDgradAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: ConvolutionWgradAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Custom operation
================

.. doxygenfile:: CustomOpAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Layer normalization
===================

.. doxygenfile:: LayernormAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: LayernormBackwardAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Matrix multiplication
=====================

.. doxygenfile:: MatmulAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Mixture-of-Experts grouped matmul
=================================

.. doxygenfile:: MoeGroupedMatmulAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: MoeGroupedMatmulBwdAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Pointwise and reduction
=======================

.. doxygenfile:: PointwiseAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: ReductionAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Resample
========

.. doxygenfile:: ResampleFwdAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: ResampleBwdAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

RMS normalization
=================

.. doxygenfile:: RMSNormAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: RMSNormBackwardAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Scaled dot-product attention (SDPA)
===================================

.. doxygenfile:: SdpaAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

.. doxygenfile:: SdpaBackwardAttributes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define
