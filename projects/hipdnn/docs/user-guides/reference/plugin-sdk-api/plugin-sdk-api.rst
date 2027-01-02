.. meta::
  :description: Learn about the hipDNN Plugin SDK C ABI API for engine and heuristic plugins.
  :keywords: hipDNN, ROCm, API, plugin, C ABI, engine, heuristic

.. _plugin-sdk-api:

******************************
hipDNN Plugin SDK C ABI API
******************************

This page documents the C ABI headers in ``<hipdnn_plugin_sdk/>`` used to build hipDNN engine plugins (ABI ``1.7.0``) and heuristic plugins (ABI ``0.1.0``).
For a step-by-step guide, see :ref:`develop-plugins`.

Core plugin API and data types
==============================

.. doxygenfile:: PluginApi.h

.. doxygenfile:: PluginApiDataTypes.h

Engine plugin API
=================

.. doxygenfile:: EnginePluginApi.h

.. doxygenfile:: engine_api_version.h

Heuristic plugin API
====================

.. doxygenfile:: HeuristicsPluginApi.h

.. doxygenfile:: heuristic_api_version.h

Behavior and numerical notes
============================

Plugins report engine behavior and numerical notes using ``<hipdnn_plugin_sdk/BehaviorNote.h>`` and ``<hipdnn_plugin_sdk/NumericalNote.h>``, which define the shared ``hipdnnBackendBehaviorNote_t`` and ``hipdnnBackendNumericalNote_t`` C enumerators documented in :ref:`backend-api-notes`.
