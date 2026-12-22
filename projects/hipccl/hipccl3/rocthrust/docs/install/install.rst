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
libraries and tools, install the ``amdrocm-ccl-dev`` package
(``amdrocm-ccl-devel`` on RPM-based distributions).
This includes rocThrust, hipCUB, and rocPRIM.

1. Complete the :doc:`ROCm installation prerequisites <rocm:install/rocm>` to
   install dependencies and configure GPU access permissions.

2. Install the hipCCL development package for your distribution.
   Use ``amdrocm-ccl-dev`` on Debian-based distributions, including Ubuntu.
   Use ``amdrocm-ccl-devel`` on RPM-based distributions, including RHEL and
   SLES.

   Run the command for your distribution:

   .. tab-set::

      .. tab-item:: Debian-based distros

         .. code-block:: bash

            sudo apt install amdrocm-ccl-dev

      .. tab-item:: RHEL-based distros

         .. code-block:: bash

            sudo dnf install amdrocm-ccl-devel

      .. tab-item:: SLES

         .. code-block:: bash

            sudo zypper install amdrocm-ccl-devel

.. _install-nightly:

Install a nightly build
=======================

The `TheRock <https://github.com/ROCm/TheRock>`__ build system also publishes
nightly builds for the ROCm Core SDK and its components, including rocThrust.
See `Nightly release status
<https://github.com/ROCm/TheRock#nightly-release-status>`__ for details.

