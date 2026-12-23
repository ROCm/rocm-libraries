# Omits the TDM wrappers' LDS flush where the compiler inserts its own (docs/hardware/lds-flush.md).
#
# HIPCONV_COMPILER_FLUSHES_LDS on a CDNA 5 object library makes the TDM wrappers in
# bunnies_mi400.hpp omit their flush. The compiler's subtarget feature
# needs-lds-flush-for-async-lds-access defines no macro, so the check asks the compiler whether it
# recognizes the feature. HIP and CXX are checked because a consumer may compile the device sources
# as CXX, as MIOpen does. The result is not cached, and a change to the compiler binary reruns the
# configure step.

# Sets ${out} to TRUE when the `lang` compiler `compiler` has the feature for `gpu`.
#
# Clang reports an unknown target feature with a warning and exit status 0, and only when it sets up
# code generation, so the check emits LLVM IR and searches stderr for the warning.
function(hipconv_compiler_flushes_lds lang compiler gpu out)
    set(${out} FALSE PARENT_SCOPE)
    execute_process(
        COMMAND "${compiler}" -target amdgcn-amd-amdhsa -mcpu=${gpu} -emit-llvm -S -o - -x c -
                -Xclang -target-feature -Xclang -needs-lds-flush-for-async-lds-access
        INPUT_FILE /dev/null
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_VARIABLE errors)
    if(NOT result EQUAL 0)
        if(lang STREQUAL "HIP")
            set(failure WARNING)
        else()
            set(failure STATUS)
        endif()
        message(${failure} "LDS flush check: ${compiler} failed to compile for ${gpu}; "
                           "hipconv flushes LDS itself.\n${errors}")
        return()
    endif()
    if(NOT errors MATCHES "not a recognized feature")
        set(${out} TRUE PARENT_SCOPE)
    endif()
endfunction()

# Runs the check for each GPU of arch library `arch_name` and defines HIPCONV_COMPILER_FLUSHES_LDS
# on the GPU's object library for each language whose compiler flushes.
function(hipconv_check_compiler_lds_flush arch_name)
    if(NOT TARGET hipconv_arch_${arch_name}_src)
        return()
    endif()
    get_target_property(gpus hipconv_arch_${arch_name}_src HIPCONV_ARCH_GPUS)
    foreach(gpu IN LISTS gpus)
        hipconv_gpu_suffix("${gpu}" suffix)
        set(flushing_languages "")
        foreach(lang IN ITEMS HIP CXX)
            if(NOT CMAKE_${lang}_COMPILER_ID STREQUAL "Clang")
                continue()
            endif()
            # A replaced compiler must not keep the previous result.
            file(REAL_PATH "${CMAKE_${lang}_COMPILER}" compiler_file)
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                         "${CMAKE_${lang}_COMPILER}" "${compiler_file}")
            hipconv_compiler_flushes_lds(${lang} "${CMAKE_${lang}_COMPILER}" "${gpu}" flushes)
            if(flushes)
                list(APPEND flushing_languages ${lang})
                target_compile_definitions(hipconv_arch_${arch_name}_${suffix} PRIVATE
                    "$<$<COMPILE_LANGUAGE:${lang}>:HIPCONV_COMPILER_FLUSHES_LDS>")
            endif()
        endforeach()
        if(flushing_languages)
            message(STATUS "LDS flush before TDM operations for ${gpu}: compiler "
                           "(${flushing_languages})")
        else()
            message(STATUS "LDS flush before TDM operations for ${gpu}: hipconv")
        endif()
    endforeach()
endfunction()
