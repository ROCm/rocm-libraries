# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Two-pass instruction-prefetch offset patching
#
# Requires:  -DENABLE_INST_PREFETCH_PATCH=ON
#
# Usage in a target CMakeLists.txt (after add_executable / add_example_executable):
#   ck_inst_prefetch_patch(<target-name> [NORMALIZE])
#
# NORMALIZE is for targets whose requests are INST_PREFETCH_AHEAD: the script runs
# with --normalize, the target is not compiled with --save-temps, and it is compiled
# with CK_TILE_INST_PREFETCH_NORMALIZED, without which the requests are left out.
#
# An OBJECT library has no link step to hook. For one, the call creates the target
# <target-name>_prefetch_patch, which patches the library's object files, and at the
# end of the configure step makes every target that links the library or takes its
# $<TARGET_OBJECTS:...> depend on it.
#
# The PRE_LINK hook runs patch_prefetch_offset.py with --skip-build-round1
# (round 1 = the normal cmake build that just compiled the .o) so the script
# parses the .s file, patches the .o in-place, and the linker then consumes
# the patched .o.  PRE_LINK fires after all sources are compiled but BEFORE
# linking, which is critical — POST_BUILD would run after linking, so the
# executable would contain the original unpatched koffset=0 values.
# ---------------------------------------------------------------------------
if(NOT DEFINED CK_INST_PREFETCH_PATCH_DEFINED)
    set(CK_INST_PREFETCH_PATCH_DEFINED TRUE)
    option(ENABLE_INST_PREFETCH_PATCH
        "Enable two-pass s_prefetch_inst_pc_rel offset patching."
        OFF)
    option(INST_PREFETCH_PATCH_DUMP_INTERMEDIATES
        "Dump intermediate files (merged tables, objdump text) during prefetch patching."
        OFF)

    # Capture at include-time; CMAKE_CURRENT_LIST_DIR inside a function()
    # resolves to the *caller's* directory, not the defining file's directory.
    set(_CK_INST_PREFETCH_SCRIPT_DIR "${CMAKE_CURRENT_LIST_DIR}" CACHE INTERNAL "")

    # Every target under DIR that consumes the OBJECT library LIB waits for its patch.
    function(_ck_inst_prefetch_patch_consumers LIB DIR)
        get_property(_targets DIRECTORY ${DIR} PROPERTY BUILDSYSTEM_TARGETS)
        foreach(_t IN LISTS _targets)
            get_target_property(_uses ${_t} LINK_LIBRARIES)
            get_target_property(_srcs ${_t} SOURCES)
            if(NOT _t STREQUAL LIB AND NOT _t STREQUAL "${LIB}_prefetch_patch" AND
               (LIB IN_LIST _uses OR "$<TARGET_OBJECTS:${LIB}>" IN_LIST _srcs))
                add_dependencies(${_t} ${LIB}_prefetch_patch)
            endif()
        endforeach()
        get_property(_subdirs DIRECTORY ${DIR} PROPERTY SUBDIRECTORIES)
        foreach(_d IN LISTS _subdirs)
            _ck_inst_prefetch_patch_consumers(${LIB} ${_d})
        endforeach()
    endfunction()

    function(ck_inst_prefetch_patch TARGET_NAME)
        if(NOT ENABLE_INST_PREFETCH_PATCH)
            return()
        endif()
        cmake_parse_arguments(PARSE_ARGV 1 _arg "NORMALIZE" "" "")
        if(_arg_NORMALIZE)
            target_compile_definitions(${TARGET_NAME} PRIVATE CK_TILE_INST_PREFETCH_NORMALIZED)
        else()
            # Ensure the target produces .s files needed by the patching script.
            target_compile_options(${TARGET_NAME} PRIVATE --save-temps -Wno-gnu-line-marker)
        endif()
        set(_log_file "${CMAKE_BINARY_DIR}/prefetch_patch_${TARGET_NAME}.log")
        cmake_host_system_information(RESULT _nproc QUERY NUMBER_OF_LOGICAL_CORES)
        set(_extra_args "")
        if(INST_PREFETCH_PATCH_DUMP_INTERMEDIATES)
            list(APPEND _extra_args --dump-intermediates)
        endif()
        if(_arg_NORMALIZE)
            list(APPEND _extra_args --normalize)
        endif()
        # Derive llvm-objdump from the HIP/ROCm compiler's bin directory.
        get_filename_component(_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_program(_llvm_objdump llvm-objdump
            HINTS ${_compiler_dir} /opt/rocm/llvm/bin
            NO_DEFAULT_PATH)
        if(NOT _llvm_objdump)
            find_program(_llvm_objdump llvm-objdump)
        endif()
        set(_patch_command
            ${Python3_EXECUTABLE}
            ${_CK_INST_PREFETCH_SCRIPT_DIR}/../script/patch_prefetch_offset.py
            --build-dir      ${CMAKE_BINARY_DIR}
            --target         ${TARGET_NAME}
            --jobs           ${_nproc}
            --skip-build-round1
            --objdump-path   ${_llvm_objdump}
            ${_extra_args})
        get_target_property(_target_type ${TARGET_NAME} TYPE)
        if(_target_type STREQUAL "OBJECT_LIBRARY")
            # Runs in every build; a run over patched objects writes the same bytes.
            add_custom_target(${TARGET_NAME}_prefetch_patch
                COMMAND ${_patch_command}
                COMMENT "[inst-prefetch-patch] Patching prefetch offsets for ${TARGET_NAME}, log: ${_log_file}"
                VERBATIM
            )
            add_dependencies(${TARGET_NAME}_prefetch_patch ${TARGET_NAME})
            # EVAL: a deferred call expands its arguments when it runs, not here.
            cmake_language(EVAL CODE "cmake_language(DEFER DIRECTORY [[${CMAKE_SOURCE_DIR}]]
                CALL _ck_inst_prefetch_patch_consumers [[${TARGET_NAME}]] [[${CMAKE_SOURCE_DIR}]])")
            return()
        endif()
        add_custom_command(
            TARGET  ${TARGET_NAME}
            PRE_LINK
            COMMAND ${CMAKE_COMMAND} -E echo
                    "[inst-prefetch-patch] Running patch_prefetch_offset.py for ${TARGET_NAME} (log: ${_log_file})"
            COMMAND ${_patch_command}
            COMMENT "[inst-prefetch-patch] Patching prefetch offsets for ${TARGET_NAME} — log: ${_log_file}"
            VERBATIM
        )
    endfunction()
endif()
