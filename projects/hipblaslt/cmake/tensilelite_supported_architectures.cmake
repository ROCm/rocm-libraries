# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# All supported architectures including xnack variants - used for validation of GPU_TARGETS
set(SUPPORTED_ARCHITECTURES
    "gfx908"
    "gfx90a"
    "gfx942"
    "gfx950"
    "gfx1100"
    "gfx1101"
    "gfx1102"
    "gfx1103"
    "gfx1150"
    "gfx1151"
    "gfx1152"
    "gfx1153"
    "gfx1170"
    "gfx1171"
    "gfx1200"
    "gfx1201"
    "gfx1250"
    "gfx1250-strict"
    "gfx1251"
    "gfx908:xnack+"
    "gfx908:xnack-"
    "gfx90a:xnack+"
    "gfx90a:xnack-"
    "gfx942:xnack+"
    "gfx950:xnack+"
    "gfx1250:xnack-"
    "gfx1250-strict:xnack-"
    "gfx1250:xnack+"
    "gfx1250-strict:xnack+"
    "gfx1251:xnack+"
)

# Base architectures - used when "all" is specified for GPU_TARGETS
# Different base architectures will be chosen depending on the build mode.
# All base architectures must be in the SUPPORTED_ARCHITECTURES list.
set(BASE_ARCHITECTURES)

# Note:
# gfx10XX architectures (e.g., gfx1010, gfx1011, gfx1030, etc...) are technically supported by tensilelite,
# but are NOT included in the default "all" build in hipBLASLt. This is because "extops" builds are not supported
# for legacy devices. Including these architectures would result in build failures or incomplete feature support.
if(HIPBLASLT_ENABLE_ASAN OR THEROCK_SANITIZER STREQUAL "ASAN")
    # For device address sanitizer builds, "all" is just the architectures that
    # support xnack+.
    set(BASE_ARCHITECTURES
        "gfx908:xnack+"
        "gfx90a:xnack+"
        "gfx942:xnack+"
        "gfx950:xnack+"
        "gfx1250:xnack+"
        "gfx1250-strict:xnack+"
        "gfx1251:xnack+"
        )
else()
    # Host-only ASAN and non-sanitized builds use the regular architecture list.
    set(BASE_ARCHITECTURES
        "gfx908"
        "gfx90a"
        "gfx942"
        "gfx950"
        "gfx1100"
        "gfx1101"
        "gfx1103"
        "gfx1150"
        "gfx1151"
        "gfx1152"
        "gfx1153"
        "gfx1170"
        "gfx1171"
        "gfx1200"
        "gfx1201"
        "gfx1250"
        "gfx1250-strict"
        "gfx1251")
endif()

# Validate that all BASE_ARCHITECTURES are in the SUPPORTED_ARCHITECTURES list
# so that we eagerly fail if these ever get out of sync.
block()
    foreach(_arch ${BASE_ARCHITECTURES})
        if(NOT "${_arch}" IN_LIST SUPPORTED_ARCHITECTURES)
            message(FATAL_ERROR "Assertion failed: ${_arch} not in SUPPORTED_ARCHITECTURES")
        endif()
    endforeach()
endblock()

function(tensilelite_validate_gpu_targets targets)
    set(supported_list ${SUPPORTED_ARCHITECTURES})
    set(target_list ${targets})

    string(REGEX REPLACE ";" " " supported_flat "${supported_list}")
    string(REGEX REPLACE " +" ";" supported_list "${supported_flat}")

    string(REGEX REPLACE ";" " " target_flat "${target_list}")
    string(REGEX REPLACE " +" ";" target_list "${target_flat}")

    tensilelite_sanitizer_requires_xnack(_requires_xnack)
    foreach(target IN LISTS target_list)
        list(FIND supported_list "${target}" idx)
        if(idx EQUAL -1)
            message(FATAL_ERROR "Unsupported GPU target: ${target}\nSupported targets are: ${supported_list}")
        endif()
        # Device ASAN instruments memory accesses that only resolve under XNACK
        # replay, so an xnack- target asks for the two things at once: the
        # sanitizer, and the hardware behaviour it depends on turned off. The
        # list above cannot express this -- it is one list, the same under every
        # sanitizer setting -- so the pairing is refused here instead. Host-only
        # ASAN does not instrument device code and is unaffected; this is gated
        # on the same predicate that decides whether to promote a bare target to
        # xnack+, so the two cannot disagree about what "full ASAN" means.
        if(_requires_xnack AND "${target}" MATCHES ":xnack-")
            message(FATAL_ERROR
                "GPU target ${target} disables XNACK replay, which device "
                "AddressSanitizer requires. Drop the ':xnack-' qualifier, or "
                "build without HIPBLASLT_ENABLE_ASAN/THEROCK_SANITIZER=ASAN.")
        endif()
    endforeach()
endfunction()

function(tensilelite_get_base_architectures output_var)
    set(${output_var} ${BASE_ARCHITECTURES} PARENT_SCOPE)
endfunction()

function(tensilelite_get_supported_architectures output_var)
    set(${output_var} ${SUPPORTED_ARCHITECTURES} PARENT_SCOPE)
endfunction()

function(tensilelite_sanitizer_requires_xnack output_var)
    if(HIPBLASLT_ENABLE_ASAN OR THEROCK_SANITIZER STREQUAL "ASAN")
        set(${output_var} ON PARENT_SCOPE)
    else()
        set(${output_var} OFF PARENT_SCOPE)
    endif()
endfunction()

# The target a device ASAN build offloads an architecture to.
#
# Device ASAN instruments accesses that only resolve under XNACK replay, so a
# bare architecture is promoted to ":xnack+" to ask the loader for it. gfx1250
# and its steppings are promoted too: xnack-any would run under either setting,
# and ASAN needs the one it cannot pick for itself.
#
# The promoted spelling is then put to the compiler rather than assumed. A
# toolchain that does not take ":xnack+" on this architecture gets the bare name
# back, because the alternative is a target ID it refuses outright -- and for an
# xnack-any architecture the bare form still loads under XNACK, so nothing ASAN
# depends on is lost. tensilelite_normalize_xnack_archs is what asks; it keeps
# a spelling both forms are refused for, so a typo stays an error rather than
# degrading to a name the compiler happens to accept.
function(tensilelite_offload_target output_var arch)
    set(_xnack_capable gfx908 gfx90a gfx942 gfx950 gfx1250 gfx1250-strict gfx1251)
    set(_target "${arch}")
    tensilelite_sanitizer_requires_xnack(_requires_xnack)
    if(_requires_xnack AND NOT "${arch}" MATCHES ":" AND "${arch}" IN_LIST _xnack_capable)
        tensilelite_normalize_xnack_archs(_target "${arch}:xnack+")
        # Said out loud: the result is an ASAN build running xnack-any, which
        # is what this used to do unconditionally and is easy to mistake for
        # the mode having been asked for.
        if(NOT "${_target}" MATCHES ":xnack\\+$")
            message(STATUS
                "Device ASAN: ${CMAKE_CXX_COMPILER} does not accept ${arch}:xnack+; "
                "building ${_target} instead.")
        endif()
    endif()
    set(${output_var} "${_target}" PARENT_SCOPE)
endfunction()

function(tensilelite_normalize_targets output_var)
    set(_normalized "")
    foreach(_arch IN LISTS ARGN)
        tensilelite_offload_target(_target "${_arch}")
        list(APPEND _normalized "${_target}")
    endforeach()
    set(${output_var} "${_normalized}" PARENT_SCOPE)
endfunction()

# Whether the compiler driver accepts a target ID. Asked with -###, a driver dry
# run: the target ID is validated but nothing is compiled, so a probe costs ~10ms.
# Answers are remembered for the rest of the configure, so each distinct ID is
# asked once per configure rather than once per call.
#
# A compiler that is not an AMDGPU-aware clang rejects every ID, including bare
# ones. Callers must treat a lone "no" as "cannot judge" rather than as a verdict
# about the qualifier; see tensilelite_normalize_xnack_archs.
function(tensilelite_target_id_supported output_var arch)
    # Remembered in a global property, not a cache entry: the answer is a
    # property of the compiler that happens to be installed, and a cache entry
    # would outlive it. An in-place toolchain upgrade keeps the same
    # CMAKE_CXX_COMPILER path, so nothing would invalidate a cached answer, and
    # the configure would go on stripping a suffix the new compiler accepts --
    # while TensileLite, which probes afresh in every process, would not. A
    # global property is dropped at the end of each configure, so the two cannot
    # drift apart; the cost is one ~10ms probe per distinct target ID.
    string(MAKE_C_IDENTIFIER "_TENSILELITE_TARGET_ID_OK_${arch}" _cache_key)
    get_property(_cached GLOBAL PROPERTY ${_cache_key})
    if(NOT "${_cached}" STREQUAL "")
        set(${output_var} "${_cached}" PARENT_SCOPE)
        return()
    endif()

    # clang needs an input file, but never opens it under -###. Kept empty and
    # reused so the probe does not depend on anything in the source tree.
    set(_probe_src "${CMAKE_BINARY_DIR}/tensilelite_target_id_probe.cpp")
    if(NOT EXISTS "${_probe_src}")
        file(WRITE "${_probe_src}" "")
    endif()

    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}"
                --target=amdgcn-amd-amdhsa "-mcpu=${arch}"
                # Quoted: unquoted, CMake reads the # as a comment and eats the
                # rest of the line, leaving clang to read from stdin and fail.
                "-###" -c -x c++ "${_probe_src}"
        RESULT_VARIABLE _rc
        OUTPUT_QUIET ERROR_QUIET)

    if(_rc EQUAL 0)
        set(_ok ON)
    else()
        set(_ok OFF)
    endif()
    set_property(GLOBAL PROPERTY ${_cache_key} "${_ok}")
    set(${output_var} "${_ok}" PARENT_SCOPE)
endfunction()

# An arch with the xnack qualifier removed, other qualifiers kept in order.
#
# Matched exactly, not by prefix, and for the same reason as _withoutXnack in
# tensilelite/Common/Architectures.py: the xnack token is dropped only to reach
# a target the compiler will take, and anything else is left for the compiler to
# refuse. A prefix match would also eat "xnack-typo", so a misspelling would come
# back as a bare arch the compiler accepts, and the build would go on with the
# replay mode nobody asked for. The two must agree, or hip::device and the
# Tensile code objects part ways.
function(tensilelite_strip_xnack output_var arch)
    string(REPLACE ":" ";" _parts "${arch}")
    list(POP_FRONT _parts _base)
    set(_kept "")
    foreach(_qualifier IN LISTS _parts)
        if(NOT _qualifier STREQUAL "xnack+" AND NOT _qualifier STREQUAL "xnack-")
            list(APPEND _kept "${_qualifier}")
        endif()
    endforeach()
    list(JOIN _kept ":" _quals)
    if(_quals)
        set(${output_var} "${_base}:${_quals}" PARENT_SCOPE)
    else()
        set(${output_var} "${_base}" PARENT_SCOPE)
    endif()
endfunction()

# Drops the xnack qualifier from the targets the compiler will not take it on.
# Each arch is put to the compiler, and if the target ID is refused the bare
# form is tried instead.
#
# Detected rather than tabulated, so no list here tracks which target IDs the
# compiler takes and a change on that side needs no edit. Kept in step with
# compilerTargetOf() in tensilelite/Common/Architectures.py, which asks the same
# question for the TensileLite side -- the two must agree, or hip::device and
# the Tensile code objects end up built for different targets.
#
# Only the xnack token goes, so other qualifiers survive, and an arch refused
# for some other reason -- a typo in the processor name -- has to stay an error
# rather than quietly degrade to its base name. So the stripped form is asked
# about too, and an arch is left exactly as given unless dropping xnack is what
# makes it acceptable.
function(tensilelite_normalize_xnack_archs output_var)
    set(_normalized "")
    foreach(_arch IN LISTS ARGN)
        set(_result "${_arch}")
        tensilelite_target_id_supported(_accepted "${_arch}")
        if(NOT _accepted)
            tensilelite_strip_xnack(_stripped "${_arch}")
            if(NOT _stripped STREQUAL _arch)
                tensilelite_target_id_supported(_stripped_accepted "${_stripped}")
                if(_stripped_accepted)
                    set(_result "${_stripped}")
                endif()
            endif()
        endif()
        list(APPEND _normalized "${_result}")
    endforeach()
    set(${output_var} "${_normalized}" PARENT_SCOPE)
endfunction()

# Settles the ":xnack+" the ASAN list was written with, now that there is a
# function to ask the compiler. Deferred to here because the list is built at
# include time, above the probe.
#
# tensilelite_offload_target cannot do it: it promotes a bare name, and these
# arrive already qualified, so it passes them through. Without this the `all`
# list reached TensileCreateLibrary still spelling a target ID the compiler
# refuses, while hip::device -- normalized later, in CMakeLists.txt -- got the
# bare one. Both halves of the build now ask for the same thing.
#
# BASE only: SUPPORTED says what a target may be called, not what this build
# will ask for, and it already names both spellings.
if(HIPBLASLT_ENABLE_ASAN OR THEROCK_SANITIZER STREQUAL "ASAN")
    tensilelite_normalize_xnack_archs(BASE_ARCHITECTURES ${BASE_ARCHITECTURES})
endif()