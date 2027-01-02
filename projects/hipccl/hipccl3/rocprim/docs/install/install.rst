.. meta::
  :description: rocPRIM installation
  :keywords: install, rocPRIM, AMD, ROCm, installation, prerequisites, dependencies, requirements

.. _installation:

***************
Install rocPRIM
***************

rocPRIM is part of :doc:`hipCCL <hipccl:index>`, which also includes hipCUB and rocThrust. Install it with the ROCm Core SDK, or on Linux, install the hipCCL package on its own. For the package, see :ref:`install-base`.

If you're upgrading from a standalone rocPRIM package, see :doc:`Migrate to hipCCL 3.x <hipccl:how-to/cccl-3.0-migration-guide>`.

Before you begin, verify that your system is supported. For more information,
see :ref:`ROCm Core SDK components <rocm:release-components>`.

For advanced workflows, source builds, or custom configurations, see
:doc:`./build`.

.. _install-rocm:

Install the ROCm Core SDK
=========================

rocPRIM is included with the ROCm Core SDK on Linux and Windows. For the most
complete installation on Linux, we recommend that developers use the
``amdrocm-core-sdk`` meta package.

For instructions, see :doc:`Install AMD ROCm <rocm:install/rocm>`. Use the
selector panel on that page to view instructions appropriate for your system
environment.

.. _install-base:

Install ROCm primitives libraries on Linux
==========================================

Alternatively, if you want to install rocPRIM as part of the hipCCL package
(a subset of the ROCm Core SDK ``amdrocm-core-sdk``) without additional ROCm
libraries and tools, install the ``amdrocm-ccl-dev`` package
(``amdrocm-ccl-devel`` on RPM-based distributions).
This includes rocPRIM, hipCUB, and rocThrust.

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
nightly builds for the ROCm Core SDK and its components, including rocPRIM.
See `Nightly release status
<https://github.com/ROCm/TheRock#nightly-release-status>`__ for details.

