# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# rocm_find_openmp([CONFIG] [MODULE] [REQUIRED] [QUIET]
#                  [COMPONENTS <langs>...] [OPTIONAL_COMPONENTS <langs>...])
#
# CONFIG              search only the ROCm/LLVM OpenMP package
# MODULE              search only CMake's FindOpenMP module
# (neither)           CONFIG, then MODULE if that package was not found
# REQUIRED            fail if the selected search does not succeed.
#                     With CONFIG, there is no MODULE fallback.
# QUIET               suppress find_package status
#
# A CONFIG hit sets ROCM_OPENMP_CONFIG_FOUND and leaves OpenMP::OpenMP_CXX
# and openmp_LIB_INSTALL_DIR for the caller. Link OpenMP::OpenMP_CXX.

function(rocm_find_openmp)
    cmake_parse_arguments(PARSE_ARGV 0 _OMP
        "CONFIG;MODULE;REQUIRED;QUIET" "" "COMPONENTS;OPTIONAL_COMPONENTS")
    if(_OMP_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "rocm_find_openmp: unknown arguments: ${_OMP_UNPARSED_ARGUMENTS}")
    endif()
    if(_OMP_CONFIG AND _OMP_MODULE)
        message(FATAL_ERROR "rocm_find_openmp: pass CONFIG or MODULE, not both")
    endif()

    set(_config_only FALSE)
    set(_module_only FALSE)
    if(_OMP_CONFIG)
        set(_config_only TRUE)
    elseif(_OMP_MODULE)
        set(_module_only TRUE)
    endif()

    set(_config_found FALSE)
    set(_do_search TRUE)

    # openmp-config.cmake already loaded in this directory.
    if(NOT _module_only AND OpenMP_CONFIG AND openmp_LIB_INSTALL_DIR
       AND TARGET OpenMP::OpenMP_CXX)
        set(_config_found TRUE)
        set(_do_search FALSE)
    endif()

    # FindOpenMP already created OpenMP::OpenMP_CXX. CONFIG mode will not run again.
    if(_do_search AND _config_only AND TARGET OpenMP::OpenMP_CXX AND NOT OpenMP_CONFIG)
        message(FATAL_ERROR
            "rocm_find_openmp(CONFIG): OpenMP was already found via FindOpenMP Module mode. "
            "Call rocm_find_openmp(CONFIG ...) before any MODULE search.")
    endif()

    if(_do_search)
        set(_find_args)
        if(_OMP_QUIET)
            list(APPEND _find_args QUIET)
        endif()
        if(_OMP_COMPONENTS)
            list(APPEND _find_args COMPONENTS ${_OMP_COMPONENTS})
        endif()
        if(_OMP_OPTIONAL_COMPONENTS)
            list(APPEND _find_args OPTIONAL_COMPONENTS ${_OMP_OPTIONAL_COMPONENTS})
        endif()

        if(NOT DEFINED ROCM_PATH)
            if(DEFINED ENV{ROCM_PATH})
                set(ROCM_PATH "$ENV{ROCM_PATH}")
            else()
                set(ROCM_PATH "/opt/rocm")
            endif()
        endif()
        # Handle empty ROCM_PATH (TheRock passes -DROCM_PATH=) do not turn it into
        # /lib/llvm
        set(_llvm_prefixes)
        if(ROCM_PATH)
            list(APPEND _llvm_prefixes "${ROCM_PATH}/lib/llvm" "${ROCM_PATH}/llvm")
        endif()
        if(HIP_CLANG_ROOT)
            list(PREPEND _llvm_prefixes "${HIP_CLANG_ROOT}")
        endif()
        set(_hints_arg)
        if(_llvm_prefixes)
            set(_hints_arg HINTS ${_llvm_prefixes})
        endif()

        if(NOT _module_only)
            set(_config_req)
            if(_config_only AND _OMP_REQUIRED)
                set(_config_req REQUIRED)
            endif()
            find_package(OpenMP CONFIG ${_config_req} ${_find_args} ${_hints_arg})
            if(OpenMP_CONFIG AND openmp_LIB_INSTALL_DIR AND TARGET OpenMP::OpenMP_CXX)
                set(_config_found TRUE)
                message(STATUS "Found OpenMP config at ${OpenMP_CONFIG}")
            elseif(_config_only AND _OMP_REQUIRED)
                message(FATAL_ERROR
                    "rocm_find_openmp(CONFIG REQUIRED): OpenMP CONFIG did not provide "
                    "OpenMP::OpenMP_CXX and openmp_LIB_INSTALL_DIR")
            endif()
        endif()

        if(NOT _config_found AND NOT _config_only)
            set(_module_req)
            if(_OMP_REQUIRED)
                set(_module_req REQUIRED)
            endif()
            find_package(OpenMP MODULE ${_module_req} ${_find_args})
            if(OpenMP_FOUND AND TARGET OpenMP::OpenMP_CXX)
                if(OpenMP_CXX_LIBRARIES)
                    message(STATUS "Found OpenMP module at ${OpenMP_CXX_LIBRARIES}")
                elseif(OpenMP_CXX_FLAGS)
                    message(STATUS "Found OpenMP module: ${OpenMP_CXX_FLAGS}")
                else()
                    message(STATUS "Found OpenMP module")
                endif()
            endif()
        endif()
    endif()

    set(ROCM_OPENMP_CONFIG_FOUND "${_config_found}" PARENT_SCOPE)
    get_cmake_property(_rocm_openmp_vars VARIABLES)
    foreach(_rocm_openmp_var IN LISTS _rocm_openmp_vars)
        if(_rocm_openmp_var MATCHES "^(OpenMP_|openmp_)")
            set("${_rocm_openmp_var}" "${${_rocm_openmp_var}}" PARENT_SCOPE)
        endif()
    endforeach()
endfunction()

# Make libomp loadable by an in-tree binary.
#  - CONFIG: embed openmp_LIB_INSTALL_DIR in BUILD_RPATH (stripped on install).
#  - FindOpenMP with a found libomp/libiomp5: embed that file's directory in
#    BUILD_RPATH (stripped on install). CMake does not do this itself when the
#    directory is on the compiler's implicit link path, as with ROCm's clang.
#  - Otherwise (libgomp, a static libomp, or a compiler with no OpenMP library
#    on its link line): nothing is added. No runtime path is needed or known.
function(rocm_openmp_build_rpath target)
    if(NOT TARGET "${target}")
        message(FATAL_ERROR "rocm_openmp_build_rpath: no such target '${target}'")
    endif()
    if(openmp_LIB_INSTALL_DIR)
        set_property(TARGET "${target}" APPEND PROPERTY BUILD_RPATH "${openmp_LIB_INSTALL_DIR}")
    else()
        set(_omp_dir)
        foreach(_lib IN LISTS OpenMP_CXX_LIBRARIES)
            get_filename_component(_name "${_lib}" NAME)
            if(_name MATCHES "^lib(omp|iomp5)\\.(so|dylib)")
                get_filename_component(_omp_dir "${_lib}" DIRECTORY)
                break()
            endif()
        endforeach()
        if(_omp_dir)
            set_property(TARGET "${target}" APPEND PROPERTY BUILD_RPATH "${_omp_dir}")
        endif()
    endif()
endfunction()
