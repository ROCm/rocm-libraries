.. meta::
  :description: rocThrust installation
  :keywords: install, rocThrust, AMD, ROCm, installation, prerequisites, dependencies, requirements

.. _installation:

*****************
Install rocThrust
*****************

rocThrust is part of :doc:`hipCCL <hipccl:index>`, which also includes rocPRIM and hipCUB. Install it with the ROCm Core SDK, or on Linux, install the hipCCL package on its own. For the package, see :ref:`install-base`.

If you're upgrading from a standalone rocThrust package, see :doc:`Migrate to hipCCL 3.x <hipccl:how-to/cccl-3.0-migration-guide>`.

Before you begin, verify that your system is supported. For more information,
see :ref:`ROCm Core SDK components <rocm:release-components>`.

For advanced workflows, source builds, or custom configurations, see
:doc:`Build from source <./source-build>`.

.. note::

   To build `HYPRE <https://github.com/hypre-space/hypre>`__ with HIP support
   against rocThrust, use HYPRE 3.2.0 or later. Earlier HYPRE versions fail to
   compile with ROCm 7.1.0 and later.

.. _install-rocm:

Install the ROCm Core SDK
=========================

rocThrust is included with the ROCm Core SDK on Linux and Windows. For the most
complete installation on Linux, we recommend that developers use the
``amdrocm-core-sdk`` meta package.

For instructions, see :doc:`Install AMD ROCm <rocm:install/rocm>`. Use the
selector panel on that page to view instructions appropriate for your system
environment.

.. _install-base:

Install ROCm primitives libraries on Linux
==========================================

Alternatively, if you want to install rocThrust as part of the hipCCL package
(a subset of the ROCm Core SDK ``amdrocm-core-sdk``) without additional ROCm
libraries and tools, install the ``amdrocm-hipccl`` package.
This includes rocThrust, hipCUB, and rocPRIM.

1. Complete the :doc:`ROCm installation prerequisites <rocm:install/rocm>` to
   install dependencies and configure GPU access permissions.

2. Install the hipCCL package that matches your desired ROCm version,
   development package needs, and AMD GPU architecture. Package names use the
   following format:

   .. code-block:: shell-session

      amdrocm-hipccl<dev/devel><rocm_version>-<llvm_target>

   Where:

   * ``<rocm_version>`` is the ROCm Core SDK version to install. Omit this
     suffix to install the latest available version.

   * ``<dev/devel>`` specifies whether to install the library files and
     headers. Omit this suffix to only install runtime packages.

     * ``-dev`` is used on Debian-based distributions, including Ubuntu.

     * ``-devel`` is used on RPM-based distributions, including RHEL and SLES.

   * ``<llvm_target>`` (starting with ``gfx``) is used if you are installing
     for a single AMD GPU architecture. Omit this suffix to install for all
     architectures at the cost of disk space.

   For example, to install the latest hipCCL development package release for
   supported GPU architectures:

   .. tab-set::

      .. tab-item:: Debian-based distros

         .. code-block:: bash

            sudo apt install amdrocm-hipccl-dev

      .. tab-item:: RHEL-based distros

         .. code-block:: bash

            sudo dnf install amdrocm-hipccl-devel

      .. tab-item:: SLES

         .. code-block:: bash

            sudo zypper install amdrocm-hipccl-devel

.. _install-nightly:

Install a nightly build
=======================

The `TheRock <https://github.com/ROCm/TheRock>`__ build system also publishes
nightly builds for the ROCm Core SDK and its components, including rocThrust.
See `Nightly release status
<https://github.com/ROCm/TheRock#nightly-release-status>`__ for details.

