.. meta::
  :description: Learn about the methods and classes for knobs in hipDNN.
  :keywords: hipDNN, ROCm, knobs, API

.. _knob-api:

**************************
hipDNN knobs API reference
**************************

Use this article as a reference for the classes, constraints, and types for knobs in the ``hipdnn_frontend`` namespace.

Include ``<hipdnn_frontend.hpp>`` (or the individual headers ``<hipdnn_frontend/knob/Knob.hpp>``, ``<hipdnn_frontend/knob/KnobSetting.hpp>``, and ``<hipdnn_frontend/knob/KnobConstraint.hpp>``).
For conceptual background and usage examples, see :ref:`knobs` and :ref:`set-engine-knobs`.

Knob metadata
=============

.. doxygenfile:: Knob.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Knob settings
=============

.. doxygenfile:: KnobSetting.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define

Knob constraints
================

.. doxygenfile:: KnobConstraint.hpp
   :sections: briefdescription detaileddescription innerclass typedef enum func var define
