.. meta::
  :description: Learn how to install hipDNN.
  :keywords: hipDNN, ROCm, install, prerequisites, Windows, Linux

.. _prerequisites:

*******************
hipDNN installation
*******************

The hipDNN frontend API is distributed as a header-only library. It requires a development ROCm package installation (``-dev`` on Debian/Ubuntu, ``-devel`` on RPM-based distributions).

.. note::

  hipDNN is included in **ROCm 10.0 and later**. Because hipDNN is under rapid development, upgrade to the latest ROCm release for the newest operations, engines, and fixes.

Dependencies
============

Before you begin, verify that your system is supported. For more information,
see :ref:`ROCm Core SDK components <rocm:release-components>`.

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Dependency
     - Version
     - Description
   * - ROCm development installation
     - ROCm 10.0 or later
     - AMD GPU programming stack (latest release recommended)
   * - CMake
     - 3.25.2 or later
     - Build system generator
   * - Ninja (recommended)
     - 1.12.1 or later
     - Faster build system
   * - C++ Compiler
     - C++17 compatible
     - AMD Clang (or MSVC on Windows); plugins with device code may require C++20 and AMD Clang
   * - Python (optional)
     - 3.12 or later
     - Required for the Python frontend (Tech Preview)

.. _install-rocm:

Install the ROCm Core SDK
=========================

hipDNN is included with the ROCm Core SDK on Linux and Windows. For the most
complete installation on Linux, we recommend that developers use the
``amdrocm-core-sdk`` meta package.

For instructions, see :doc:`Install AMD ROCm <rocm:install/rocm>`. Use the
selector panel on that page to view instructions appropriate for your system
environment.

.. _install-base:

Install ROCm DNN libraries on Linux
===================================

Alternatively, if you want to install hipDNN as part of the ROCm
DNN package (a subset of the ROCm Core SDK ``amdrocm-core-sdk``) without
additional ROCm libraries and tools, install the ``amdrocm-dnn`` package.

1. Complete the :doc:`ROCm installation prerequisites <rocm:install/rocm>` to
   install dependencies and configure GPU access permissions.

2. Install the ROCm DNN package that matches your desired ROCm version,
   development package needs, and AMD GPU architecture. Package names use the
   following format:

   .. code-block:: shell-session

      amdrocm-dnn<-dev/-devel><rocm_version><-llvm_target>

   Where:

   * ``<-dev/-devel>`` specifies whether to install library files and
     headers. Omit this suffix to only install runtime packages.

     * ``-dev`` is used on Debian-based distributions, including Ubuntu.

     * ``-devel`` is used on RPM-based distributions, including RHEL and SLES.

   * ``<rocm_version>`` is the ROCm Core SDK version to install. Omit this
     suffix to install the latest available version.

   * ``<-llvm_target>`` (starting with ``gfx``) is used if you are installing
     for a single AMD GPU architecture. Omit this suffix to install for all
     architectures at the cost of disk space.

   For example: ``amdrocm-dnn-dev10.2-gfx950``

   Use the following command to install the latest DNN development package
   release for supported GPU architectures:

   .. tab-set::

      .. tab-item:: Debian-based distros

         .. code-block:: bash

            sudo apt install amdrocm-dnn-dev

      .. tab-item:: RHEL-based distros

         .. code-block:: bash

            sudo dnf install amdrocm-dnn-devel

      .. tab-item:: SLES

         .. code-block:: bash

            sudo zypper install amdrocm-dnn-devel

.. _install-nightly:

Install a nightly build (TheRock wheels)
========================================

The `TheRock <https://github.com/ROCm/TheRock>`__ build system publishes nightly ROCm Core SDK Python wheels (and tarballs) for Linux and Windows.
Select your GPU architecture with the ``device-<arch>`` extra (for example, ``gfx942`` or ``gfx950``):

.. code-block:: bash

   pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx942]"
   python -m rocm_sdk init
   python -m rocm_sdk path --root

See `TheRock RELEASES.md <https://github.com/ROCm/TheRock/blob/main/RELEASES.md>`__ for version pinning and architecture availability.

Build from source (superbuild)
==============================

To build hipDNN together with its provider plugins from the ``rocm-libraries`` repository root, use the checked-in superbuild CMake presets (see `Building.md <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/Building.md>`__ for full standalone and superbuild instructions):

.. code-block:: bash

   cmake --preset hipdnn-providers-all -DROCM_LIBS_ENABLE_ROOT_CTEST=ON
   cmake --build build

Common superbuild presets:

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Preset
     - Components enabled
   * - ``hipdnn``
     - hipDNN core only (frontend, backend, SDKs)
   * - ``hipdnn-providers``
     - hipDNN core + integration tests + MIOpen and hipBLASLt providers
   * - ``hipdnn-providers-all``
     - ``hipdnn-providers`` + HIP Kernel provider
   * - ``hipdnn-samples``
     - ``hipdnn-providers`` + sample executables
   * - ``hipdnn-python``
     - hipDNN core + Python frontend bindings
   * - ``hipdnn-dev-all``
     - All providers, integration tests, samples, and Python bindings

Key CMake feature flags
-----------------------

ROCm packages ship with FlyDSL kernels and MX GEMM enabled. When building directly from source, pass ``-D<FLAG>=ON`` for options whose CMake source-build default is ``OFF``:

.. list-table::
   :widths: 4 3 5
   :header-rows: 1

   * - Flag
     - Default
     - Description
   * - ``HIPDNN_ENABLE_KERNEL_INGESTOR``
     - ``ON``
     - Enable the generic kernel ingestor (RFC 0017) used by ``hip-kernel-provider``.
   * - ``HIPKERNELPROVIDER_ENABLE_FLYDSL``
     - **ON** in ROCm releases (``OFF`` in source builds)
     - Enable FlyDSL kernel engines in ``hip-kernel-provider``.
   * - ``HIPBLASLTPROVIDER_ENABLE_MX_GEMM``
     - **ON** in ROCm releases (``OFF`` in source builds)
     - Enable block-scale MX GEMM support in ``hipblaslt-provider``.
   * - ``HIPDNN_ENABLE_SDPA``
     - ``OFF`` in source builds
     - Enable Scaled Dot-Product Attention (SDPA) frontend APIs.
   * - ``HIPDNN_ENABLE_CUDNN_COMPATIBILITY``
     - ``OFF`` in source builds
     - Install cuDNN compatibility shim headers and build its tests/samples.

Windows notes
-------------

Windows 10 and Windows 11 are supported; **Windows 11 is recommended**.
Enable Windows long paths and symlinks, install the ROCm SDK via TheRock Python wheels, and add the ROCm ``bin`` directory to ``PATH``.
When configuring presets that include ``hip-kernel-provider`` on a machine without an AMD GPU (or when targeting a specific architecture), pass ``-DGPU_TARGETS=<arch>`` (for example, ``-DGPU_TARGETS=gfx1103``).
See the `Windows section of Building.md <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/Building.md#windows>`__ for full setup steps.

Verify hipDNN installation
==========================

hipDNN ships unit test executables and GPU sample executables that can be run individually or with ``ctest``.

Run hipDNN unit tests
---------------------

The core unit test suites (covering ``data_sdk``, ``flatbuffers_sdk``, ``plugin_sdk``, ``test_sdk``, ``backend``, ``frontend``, and public API tests) do not require GPU hardware:

.. code-block:: shell-session

   $ ctest --test-dir /opt/rocm/bin/hipdnn --output-on-failure

Replace ``/opt/rocm`` with your ROCm install folder. The exact set of tests depends on the hipDNN version and build options.

Run hipDNN samples
------------------

The sample programs require AMD GPU hardware and installed provider plugins. Sample families include ``batchnorm``, ``convolution``, ``sdpa``, ``knobs``, ``autotune``, ``serialization``, ``dynamic`` (runtime-loaded backend), and ``cudnn_shim`` (when built with ``HIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON``):

.. code-block:: shell-session

   $ ctest --test-dir /opt/rocm/bin/hipdnn_samples --output-on-failure

Replace ``/opt/rocm`` with your ROCm install folder.
See `hipDNN Samples <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/samples/README.md>`_ for details on running individual samples.
