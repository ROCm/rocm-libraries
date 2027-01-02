.. meta::
  :description: Learn how to include hipDNN in a CMake project.
  :keywords: hipDNN, ROCm, install, CMake

.. _add-project:

**************************
Add hipDNN to your project
**************************

This topic demonstrates how to include hipDNN in a CMake project on a system with ROCm installed.

Prerequisites
==============

ROCm and hipDNN must be installed along with the dependencies. See :ref:`prerequisites`.

.. _add-hipdnn-steps:

Steps
=====

1. Add ``hipdnn_frontend`` in your ``CMakeLists.txt`` file:

   .. code:: cmake

     project(my_app LANGUAGES CXX)
     set(CMAKE_CXX_STANDARD 17)

     find_package(hipdnn_frontend CONFIG REQUIRED)

     add_executable(my_app main.cpp)
     target_link_libraries(my_app PRIVATE hipdnn_frontend)

   - ``find_package(hipdnn_frontend)`` transitively brings in ``hipdnn_backend``, ``hipdnn_data_sdk``, and ``hip``, so only one ``find_package`` call is needed. HIP runtime APIs (``hipMalloc``, ``hipFree``, etc.) are available through the transitive ``hip::host`` link dependency. If your project also uses FlatBuffers graph/plan utilities directly, add ``find_package(hipdnn_flatbuffers_sdk CONFIG REQUIRED)``.
   - Link ``hipdnn_frontend_dynamic`` instead of ``hipdnn_frontend`` (which defines ``HIPDNN_FRONTEND_RUNTIME_LOAD_BACKEND``) when your application should load ``libhipdnn_backend`` at runtime instead of recording a direct link dependency on it. This target uses the same frontend headers and API; the backend package is still required when configuring and must be available at runtime.
   - If you are migrating a cuDNN project and need the cuDNN compatibility shim headers, require the optional ``cudnn_compatibility`` component (installed when hipDNN is built with ``HIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON``; see :ref:`migrate-cudnn`):

     .. code:: cmake

       find_package(hipdnn_frontend CONFIG REQUIRED COMPONENTS cudnn_compatibility)

   - If CMake can't find the packages, set ``CMAKE_PREFIX_PATH`` to the ROCm install location. hipDNN CMake files are installed to ``<ROCM Install Path>/lib/cmake`` by default (for example, ``-DCMAKE_PREFIX_PATH=/opt/rocm/lib/cmake``).

2. Include the frontend header to access the hipDNN graph API:

   .. code:: cpp

     #include <hipdnn_frontend.hpp>

Python projects
===============

If you are using Python (3.12 or later), see :ref:`python-frontend` for installing and using the ``hipdnn-frontend`` Python bindings (Tech Preview).

Next steps
==========

- :ref:`architecture`
- :ref:`build-execute`
- :ref:`migrate-cudnn`
- See `Samples <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/samples/README.md>`_ for complete working examples of building and executing operation graphs.
