# Sets HIPCONV_<lang>_ASYNCMARK_STAGES for HIP and CXX: whether that compiler's
# __builtin_amdgcn_asyncmark and __builtin_amdgcn_wait_asyncmark take a stage mask.
#
# llvm/llvm-project#220442 added the constant stage-mask argument. Compilers before and after it
# both report Clang 24, so the check compiles the staged form. CXX is checked too because a
# consumer may compile the device sources as CXX, as MIOpen does; only clang compiles HIP.
include(CheckSourceCompiles)

function(hipconv_check_asyncmark_stages)
    set(source "
__attribute__((device)) void probe()
{
    __builtin_amdgcn_asyncmark(0);
    __builtin_amdgcn_wait_asyncmark(0, 0);
}")
    # Keep the consumer's link options away from the archiver.
    #
    # For a static library, try_compile passes CMAKE_REQUIRED_LINK_OPTIONS to the archiver, which
    # rejects linker options such as the -shared-libsan of TheRock's ASAN builds.
    set(CMAKE_REQUIRED_LINK_OPTIONS "")
    set(CMAKE_REQUIRED_LIBRARIES "")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(CMAKE_HIP_ARCHITECTURES gfx950)
    check_source_compiles(HIP "${source}" HIPCONV_HIP_ASYNCMARK_STAGES)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(CMAKE_REQUIRED_FLAGS
            "-x hip --offload-arch=gfx950 --offload-device-only -nogpuinc -nogpulib")
        check_source_compiles(CXX "${source}" HIPCONV_CXX_ASYNCMARK_STAGES)
    endif()
endfunction()
