.. meta::
  :description: Migrate a project from standalone rocPRIM, hipCUB, and rocThrust and the CCCL 2.x APIs to hipCCL 3.x
  :keywords: hipCCL, hipCUB, rocThrust, rocPRIM, CCCL, migration, CCCL 3.0, libhipcxx, legacy API

.. _cccl-3.0-migration-guide:

*********************
Migrate to hipCCL 3.x
*********************

In ROCm 10.3.0, hipCCL 3.1.0 replaces the standalone rocPRIM, hipCUB, and rocThrust packages. It bundles all three. The move brings two kinds of change:

* **Packaging and include paths.** The three libraries install as one package, with headers under ``install_prefix/include/hipccl``. hipCUB and rocThrust now depend on libhipcxx.
* **APIs.** hipCUB and rocThrust move from the CCCL 2.x APIs to the CCCL 3.x APIs, and compatibility with CCCL 2.x is dropped. Code that uses APIs removed in CCCL 3.0 needs changes to build.

Migrate a project
=================

1. Replace the standalone packages with hipCCL.
   Remove the ``rocprim``, ``hipcub``, and ``rocthrust`` development packages, then install ``amdrocm-ccl-dev`` (Debian-based) or ``amdrocm-ccl-devel`` (RPM-based).
   See :ref:`install-upgrading`.

2. If you build hipCCL from source, install libhipcxx 3.4 or later.
   ``find_package(hipcub)`` and ``find_package(rocthrust)`` need it, and so do the hipCUB and rocThrust headers.
   The ``amdrocm-ccl-dev`` and ``amdrocm-ccl-devel`` packages already include libhipcxx.
   See :ref:`hipccl-libhipcxx`.

3. Update include paths.
   If you link the CMake targets, such as ``hip::hipcub`` or ``roc::rocthrust``, the include paths are set for you.
   If you set include paths by hand, add ``-Iinstall_prefix/include/hipccl``.
   hipCUB and rocThrust need it even while the compatibility symlinks are installed.
   See :ref:`use-hipccl-include-paths`.

4. Build your project and fix the API errors.
   Each library's CCCL migration page lists the removed macros, functions, and classes, and the deprecations with planned removal, with a replacement for each where one exists:

   * :doc:`hipCUB CCCL updates <hipcub:about/hipCUB-cccl-updates>`
   * :doc:`rocThrust CCCL updates <rocthrust:about/rocThrust-cccl-update>`

   For rocPRIM, see :ref:`cccl-legacy-apis-rocprim`.

5. Check the legacy APIs that are still available.
   A few hipCUB and rocPRIM APIs from before CCCL 3.0 remain available by default for backward compatibility.
   They're deprecated and might be removed in a future release.
   See :ref:`cccl-legacy-apis`.

If you can't move to the CCCL 3.x APIs yet
------------------------------------------

The legacy API option covers only a few hipCUB and rocPRIM APIs.
rocThrust has no equivalent option.

If your code depends on CCCL 2.x APIs that hipCCL 3.x no longer provides, you can build the ``hipccl2`` layout from source.
It provides rocPRIM, hipCUB, and rocThrust 4.7.0 from before the CCCL 3.x alignment, and doesn't require libhipcxx.
``hipccl2`` is a frozen, temporary snapshot and will be removed in a future release.
Use it only to give yourself time to migrate.
See :ref:`hipccl-layout`.

.. _cccl-legacy-apis:

Legacy APIs that are still available
====================================

By default, hipCCL is configured with ``HIPCCL_USE_LEGACY_API`` set to ``ON``, and the ``amdrocm-ccl-dev`` and ``amdrocm-ccl-devel`` packages are built this way. With this setting, the hipCUB and rocPRIM APIs listed here remain available for backward compatibility. They are deprecated and might be removed in a future release. The option doesn't affect rocThrust.

``hipcub::Sum`` and ``hipcub::Equality`` were removed in CCCL 3.0, so the hipCUB migration page lists them as removed. hipCCL keeps them as deprecated APIs while this option is ``ON``.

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

.. _cccl-legacy-apis-rocprim:

rocPRIM
-------

Offset iterators for segmented radix sort
    The device segmented radix sort functions advance the begin and end offset iterators when they launch in batches. When ``HIPCCL_USE_LEGACY_API`` is ``ON``, offset iterators that only provide ``operator[]``, such as index functors, are accepted. rocPRIM wraps them to apply the batch offset. When ``HIPCCL_USE_LEGACY_API`` is ``OFF``, the offset iterators must support adding an integer offset (``it + n``).
