.. meta::
  :description: Troubleshooting rocThrust build errors
  :keywords: rocThrust, ROCm, troubleshooting, libhipcxx, include path, build error, hipccl

.. _rocthrust-troubleshooting:

*******************************************
Troubleshooting
*******************************************

This page describes problems that you might encounter when building with rocThrust, and how to resolve them.

Could not find libhipcxx!
=========================

When you compile code that includes rocThrust headers, the build might stop with the following error:

.. code::

    thrust/detail/config/libcxx.h: error: Could not find libhipcxx!

Background
----------

rocThrust depends on `libhipcxx <https://rocm.docs.amd.com/projects/libhipcxx/en/latest/>`_, the HIP implementation of the C++ standard library features that rocThrust uses on the device. rocThrust cannot be used without it.

In current ROCm releases, rocThrust and libhipcxx are installed together under the ``hipccl`` subdirectory of the ROCm include directory (``/opt/rocm/include/hipccl`` by default), rather than directly in ``/opt/rocm/include``. libhipcxx headers such as ``<cuda/std/version>`` can only be found if ``/opt/rocm/include/hipccl`` is on the compiler's include path.

Build systems that don't add this directory automatically can find the rocThrust headers but not the libhipcxx headers that they include. In that case, rocThrust reports that it could not find libhipcxx.

.. note::

    ROCm compilers are expected to add ``<rocm>/include/hipccl`` to their default include search path in a future release. After that change, the steps on this page will no longer be needed for most builds.

When the error occurs
---------------------

The error occurs when libhipcxx is not visible to the compiler. The most common cases are:

* You build without CMake, for example with a Makefile or another build system, or by calling ``hipcc`` or ``amdclang++`` directly, and your include path is ``-I/opt/rocm/include`` only.
* You use CMake but don't link the ``roc::rocthrust`` target. For example, you add the rocThrust include directory to your target by hand instead of using ``target_link_libraries``.

The error can also occur when libhipcxx is found but cannot be used:

* The libhipcxx version that the compiler finds is older than 3.4. rocThrust requires libhipcxx 3.4 or later in the 3.x series.
* Headers named ``<cuda/std/...>`` from another library, such as an older libcudacxx, are found earlier on the include path than the ones installed with ROCm.
* The ``USE_LIBHIPCXX`` or ``USE_LIBCUDACXX`` macro is defined as ``0`` in your build.

How to resolve the error
------------------------

Using CMake
^^^^^^^^^^^

Find rocThrust with ``find_package`` and link the ``roc::rocthrust`` target to your target. The target carries the libhipcxx include directory with it, so you don't need to add it yourself:

.. code::

    find_package(rocthrust REQUIRED CONFIG PATHS "/opt/rocm")

    target_link_libraries(<your_target> roc::rocthrust)

For more information, see :doc:`Add rocThrust to a CMake project <../how-to/use-rocThrust-in-a-project>`.

Without CMake
^^^^^^^^^^^^^

Add the ``hipccl`` include directory to your compiler command line, in addition to your existing include paths:

.. code::

    hipcc -I/opt/rocm/include -I/opt/rocm/include/hipccl my_app.cpp -o my_app

Replace ``/opt/rocm`` with your ROCm installation path if it is different. The same flag applies to build-system variables such as ``CXXFLAGS`` or ``HIPFLAGS``.

If you still see the error
^^^^^^^^^^^^^^^^^^^^^^^^^^

* Confirm that ``/opt/rocm/include/hipccl/cuda/std/version`` exists. If it doesn't, libhipcxx isn't installed, or an older version is installed. Install or update it with the ROCm packages for your distribution.
* Check your include paths for other directories that contain a ``cuda/std`` folder, and make sure that the ROCm one comes first.
* Check that your build doesn't define ``USE_LIBHIPCXX=0`` or ``USE_LIBCUDACXX=0``.
