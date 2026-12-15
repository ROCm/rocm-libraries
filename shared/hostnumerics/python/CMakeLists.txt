# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# nanobind 3.0.1, used in CI, requires Python 3.10 or newer.
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

find_package(nanobind CONFIG QUIET)
if(NOT nanobind_FOUND)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        RESULT_VARIABLE _hostnumerics_nanobind_result
        OUTPUT_VARIABLE _hostnumerics_nanobind_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_hostnumerics_nanobind_result EQUAL 0)
        list(APPEND CMAKE_PREFIX_PATH "${_hostnumerics_nanobind_dir}")
    endif()
    find_package(nanobind CONFIG REQUIRED)
endif()

nanobind_add_module(
    hostnumerics-python
    NB_STATIC
    src/bindings.cpp
    src/block_dequantization_bindings.cpp
    src/core_bindings.cpp
    src/index_range_bindings.cpp
    src/permutation_bindings.cpp
    src/shape_bindings.cpp
    src/layout_bindings.cpp
    src/comparison_bindings.cpp
    src/generation_bindings.cpp
    src/gemm_bindings.cpp
    src/mx_bindings.cpp
    src/arithmetic_bindings.cpp
    src/operation_bindings.cpp
    src/operation_enum_bindings.cpp
    src/tensor_bindings.cpp
)
target_link_libraries(
    hostnumerics-python
    PRIVATE
        roc::hostnumerics
)
target_include_directories(
    hostnumerics-python
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../src"
)
set_target_properties(
    hostnumerics-python
    PROPERTIES
        OUTPUT_NAME "_hostnumerics"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/hostnumerics"
)

set(hostnumerics_python_files hostnumerics/__init__.py hostnumerics/_numpy.py)
foreach(file IN LISTS hostnumerics_python_files)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/${file}"
        INPUT "${CMAKE_CURRENT_SOURCE_DIR}/${file}")
endforeach()

if(HOSTNUMERICS_BUILD_TESTING)
    add_test(
        NAME hostnumerics-python-tests
        COMMAND
            "${Python_EXECUTABLE}" -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/tests"
            -p "test_*.py"
    )
    set_tests_properties(
        hostnumerics-python-tests
        PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>"
    )
    add_test(
        NAME hostnumerics-python-tutorial
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../examples/tutorial.py"
    )
    set_tests_properties(
        hostnumerics-python-tutorial
        PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>"
    )

    add_executable(hostnumerics-tensor-numpy-probe ../tests/tensor_numpy_probe.cpp)
    target_link_libraries(hostnumerics-tensor-numpy-probe PRIVATE roc::hostnumerics-core)
    add_test(NAME hostnumerics-tensor-numpy
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../tests/tensor_numpy_test.py"
                "$<TARGET_FILE:hostnumerics-tensor-numpy-probe>"
    )
endif()

set(
    HOSTNUMERICS_PYTHON_INSTALL_DIR
    "${CMAKE_INSTALL_LIBDIR}/python${Python_VERSION_MAJOR}.${Python_VERSION_MINOR}/site-packages/hostnumerics"
)
install(
    TARGETS hostnumerics-python
    LIBRARY DESTINATION "${HOSTNUMERICS_PYTHON_INSTALL_DIR}"
    COMPONENT python
)
install(
    FILES ${hostnumerics_python_files}
    DESTINATION "${HOSTNUMERICS_PYTHON_INSTALL_DIR}"
    COMPONENT python
)
