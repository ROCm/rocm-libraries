.. meta::
  :description: Migrating from CCCL 2.x to CCCL 3.0 with hipCCL
  :keywords: hipCCL, hipCUB, rocThrust, rocPRIM, CCCL, migration, CCCL 3.0, legacy API

.. _cccl-3.0-migration-guide:

*******************************************
CCCL 2.x to 3.0 migration guide
*******************************************

In hipCCL 3.x, hipCUB and rocThrust follow CCCL 3.x. Compatibility with CCCL 2.x has been dropped, so code that uses the CCCL 2.x APIs of hipCUB or rocThrust might need changes to build with this release. A small set of deprecated hipCUB and rocPRIM APIs from before CCCL 3.0 remains available by default. See :ref:`cccl-legacy-apis`.

The changes are described on the migration page of each library. Each page lists the removed macros, the removed functions and classes, and the deprecations with planned removal, with a replacement for each where one exists:

* `hipCUB CCCL 3.0.3 updates <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipccl/hipccl3/hipcub/docs/about/hipCUB-cccl-updates.rst>`_
* `rocThrust migration to CCCL 3.0.3 <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipccl/hipccl3/rocthrust/docs/about/rocThrust-cccl-update.rst>`_

.. _cccl-legacy-apis:

Legacy APIs that are still available
====================================

By default, hipCCL is configured with ``HIPCCL_USE_LEGACY_API`` set to ``ON``. With this setting, the hipCUB and rocPRIM APIs listed here remain available for backward compatibility. They are deprecated and might be removed in a future release. Some of them, such as ``hipcub::Equality`` and ``hipcub::Sum``, are listed as removed on the hipCUB migration page. The option doesn't affect rocThrust.

To remove these APIs, configure hipCCL with ``-DHIPCCL_USE_LEGACY_API=OFF``. The setting is recorded in the installed ``hipcub_version.hpp`` and ``rocprim_version.hpp`` headers as ``HIPCUB_USE_LEGACY_API`` and ``ROCPRIM_USE_LEGACY_API``. For more information, see :doc:`Build from source <../install/build>`.

hipCUB
------

These operators are available when ``HIPCCL_USE_LEGACY_API`` is ``ON``. Each one is marked as deprecated.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - API
     - Replacement
   * - ``hipcub::Max``
     - ``hip::maximum``
   * - ``hipcub::Min``
     - ``hip::minimum``
   * - ``hipcub::Sum``
     - ``hip::std::plus``
   * - ``hipcub::Equality``
     - ``hip::std::equal_to``

rocPRIM
-------

Offset iterators for segmented radix sort
    The device segmented radix sort functions advance the begin and end offset iterators when they launch in batches. When ``HIPCCL_USE_LEGACY_API`` is ``ON``, offset iterators that only provide ``operator[]``, such as index functors, are accepted. rocPRIM wraps them to apply the batch offset. When ``HIPCCL_USE_LEGACY_API`` is ``OFF``, the offset iterators must support adding an integer offset (``it + n``).
