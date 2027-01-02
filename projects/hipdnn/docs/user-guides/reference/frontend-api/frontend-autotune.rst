.. meta::
  :description: Learn about the hipDNN frontend autotune C++ API.
  :keywords: hipDNN, ROCm, API, autotune, benchmarking

.. _frontend-autotune:

********************************
hipDNN frontend autotune C++ API
********************************

This page documents the autotune types, plan specification, and timed run-loop headers in ``<hipdnn_frontend/autotune/>``.
For usage guidance, see :ref:`autotune-and-heuristics`.

Autotune types
==============

.. doxygenfile:: AutotuneTypes.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Plan specification
==================

.. doxygenfile:: PlanSpec.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Timed run loop
==============

.. doxygenfile:: TimedRunLoop.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define
