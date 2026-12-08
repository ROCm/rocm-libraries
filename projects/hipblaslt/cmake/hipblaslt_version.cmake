# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

include_guard(GLOBAL)

# TheRock's release, rc, nightly, BKC and dev identities, for example 10.4.0,
# 10.4.0rc2, 10.4.0a20261210, 10.4.0a20261210+bkc.20261215 and
# 10.4.0.dev0+<sha>. Keep in sync with tensilelite/tensilelite/_build_rocm.py.
set(HIPBLASLT_ROCM_IDENTITY_REGEX
    "^([0-9]+\\.[0-9]+\\.[0-9]+)((a|b|rc)[0-9]+)?(\\.dev[0-9]+)?(\\+[a-z0-9]+(\\.[a-z0-9]+)*)?$")

# hipblasLtGetBuildVersion callers may size their buffer to this.
set(HIPBLASLT_BUILD_VERSION_MAX_LENGTH 256)

# Builds that set neither HIPBLASLT_PROJECT_VERSION nor ROCM_VERSION report this,
# with a warning. It is not bumped.
set(HIPBLASLT_STANDALONE_VERSION "1.5.1")

# Consumers pack each part into three decimal digits (MIOpen's
# MIOPEN_HIPBLASLT_VERSION_FLAT), so no part may exceed 999.
function(_hipblaslt_check_version version source)
    if(NOT version MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)$")
        message(FATAL_ERROR "hipBLASLt version '${version}' from ${source} is not X.Y.Z.")
    endif()
    foreach(_part IN ITEMS "${CMAKE_MATCH_1}" "${CMAKE_MATCH_2}" "${CMAKE_MATCH_3}")
        if(_part GREATER 999)
            message(FATAL_ERROR "hipBLASLt version '${version}' from ${source} has a part above 999.")
        endif()
    endforeach()
endfunction()

# Sets <output> to TRUE when <package_version> is a TheRock release or release
# candidate, the builds for which a missing keyframe is an error.
function(hipblaslt_is_release_identity package_version output)
    set(_release FALSE)
    if(package_version MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+(rc[0-9]+)?$")
        set(_release TRUE)
    endif()
    set(${output} ${_release} PARENT_SCOPE)
endfunction()

# Sets <output> to the hipBLASLt version for ROCm <rocm_version> from the
# keyframes in <table>. Each row is "<ROCm X.Y[.Z]> <hipBLASLt M.m[.p]>". The
# row with the highest ROCm version not above <rocm_version>, in the same ROCm
# major, applies: a later ROCm minor adds to the hipBLASLt minor and takes the
# ROCm patch as the hipBLASLt patch, and a later ROCm patch of the same minor
# adds to the hipBLASLt patch. With no such row, <strict> (a release or release
# candidate) stops configure; otherwise the newest row applies, one minor up,
# with a warning.
function(hipblaslt_version_from_keyframes table rocm_version strict output)
    if(NOT rocm_version MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)$")
        message(FATAL_ERROR "ROCM_VERSION '${rocm_version}' is not X.Y.Z.")
    endif()
    set(_r_major "${CMAKE_MATCH_1}")
    set(_r_minor "${CMAKE_MATCH_2}")
    set(_r_patch "${CMAKE_MATCH_3}")

    if(NOT EXISTS "${table}")
        message(FATAL_ERROR "hipBLASLt version keyframes not found: ${table}")
    endif()
    file(STRINGS "${table}" _lines)
    set(_best_key "")
    set(_newest_key "")
    foreach(_line IN LISTS _lines)
        string(REGEX REPLACE "#.*$" "" _line "${_line}")
        string(STRIP "${_line}" _line)
        if(_line STREQUAL "")
            continue()
        endif()
        if(NOT _line MATCHES "^([0-9]+\\.[0-9]+(\\.[0-9]+)?)[ \t]+([0-9]+\\.[0-9]+(\\.[0-9]+)?)$")
            message(FATAL_ERROR "Bad hipBLASLt version keyframe in ${table}: '${_line}'. "
                "Expected '<ROCm X.Y[.Z]> <hipBLASLt M.m[.p]>'.")
        endif()
        set(_key "${CMAKE_MATCH_1}")
        set(_value "${CMAKE_MATCH_3}")
        if(_newest_key STREQUAL "" OR _key VERSION_GREATER _newest_key)
            set(_newest_key "${_key}")
            set(_newest_value "${_value}")
        endif()
        string(REGEX MATCH "^[0-9]+" _key_major "${_key}")
        if(_key_major EQUAL _r_major AND _key VERSION_LESS_EQUAL rocm_version
           AND (_best_key STREQUAL "" OR _key VERSION_GREATER _best_key))
            set(_best_key "${_key}")
            set(_best_value "${_value}")
        endif()
    endforeach()
    if(_newest_key STREQUAL "")
        message(FATAL_ERROR "No hipBLASLt version keyframes in ${table}.")
    endif()

    if(_best_key STREQUAL "")
        if(strict)
            message(FATAL_ERROR "No hipBLASLt version keyframe covers ROCm ${rocm_version}. "
                "Add a row for ROCm ${_r_major}.${_r_minor} to ${table}.")
        endif()
        string(REPLACE "." ";" _v "${_newest_value}.0")
        list(GET _v 0 _major)
        list(GET _v 1 _minor)
        math(EXPR _minor "${_minor} + 1")
        set(_version "${_major}.${_minor}.${_r_patch}")
        message(WARNING "No hipBLASLt version keyframe covers ROCm ${rocm_version}; using "
            "${_version} from the newest row (${_newest_key} ${_newest_value}). Add a row for "
            "ROCm ${_r_major}.${_r_minor} to ${table} before this ROCm version is released.")
        set(${output} "${_version}" PARENT_SCOPE)
        return()
    endif()

    string(REPLACE "." ";" _k "${_best_key}.0")
    list(GET _k 1 _k_minor)
    list(GET _k 2 _k_patch)
    string(REPLACE "." ";" _v "${_best_value}.0")
    list(GET _v 0 _major)
    list(GET _v 1 _minor)
    list(GET _v 2 _patch)
    if(_r_minor EQUAL _k_minor)
        math(EXPR _patch "${_patch} + ${_r_patch} - ${_k_patch}")
    else()
        math(EXPR _minor "${_minor} + ${_r_minor} - ${_k_minor}")
        set(_patch "${_r_patch}")
    endif()
    set(${output} "${_major}.${_minor}.${_patch}" PARENT_SCOPE)
endfunction()

# Sets <output> to the hipBLASLt product version, X.Y.Z, from the first of:
# <explicit> (HIPBLASLT_PROJECT_VERSION), or <rocm_version> (ROCM_VERSION from
# TheRock or a packaging recipe) looked up in the keyframes in <table>. A TheRock
# build (<therock>) without either stops configure, so it never ships the
# fallback; any other build without either reports HIPBLASLT_STANDALONE_VERSION
# with a warning.
function(hipblaslt_resolve_project_version explicit rocm_version therock strict table output)
    if(NOT explicit STREQUAL "")
        set(_version "${explicit}")
        set(_source "HIPBLASLT_PROJECT_VERSION")
    elseif(NOT rocm_version STREQUAL "")
        hipblaslt_version_from_keyframes("${table}" "${rocm_version}" "${strict}" _version)
        set(_source "ROCM_VERSION ${rocm_version}")
    elseif(therock)
        message(FATAL_ERROR "A TheRock build of hipBLASLt needs -DROCM_VERSION=X.Y.Z "
            "(TheRock's version.json) or -DHIPBLASLT_PROJECT_VERSION=X.Y.Z.")
    else()
        set(_version "${HIPBLASLT_STANDALONE_VERSION}")
        set(_source "the fallback")
        message(WARNING "No ROCm version given, so hipBLASLt reports the fallback version "
            "${_version}, not the version for a ROCm release. Pass -DROCM_VERSION=X.Y.Z (the "
            "ROCm release this build is for) to get the matching hipBLASLt version.")
    endif()
    _hipblaslt_check_version("${_version}" "${_source}")
    message(STATUS "hipBLASLt version ${_version} (from ${_source})")
    set(${output} "${_version}" PARENT_SCOPE)
endfunction()

# Sets <output> to the PEP 440 build version
# "<project_version>+rocm<identity>.g<revision>". The identity is
# <package_version> (THEROCK_PACKAGE_VERSION) for a TheRock build (<therock>)
# when it is a TheRock version identity, with any "+", "-" or "_" made ".", and
# tagged "devrocm" for a development identity. A TheRock build given anything
# else (other than "git", a local build) warns and records no identity. The
# revision is the git short hash, with ".dirty" for a modified tree.
function(hipblaslt_build_version project_version rocm_version package_version therock revision output)
    set(_label "")
    if(therock AND NOT package_version STREQUAL "" AND NOT package_version STREQUAL "git")
        if(package_version MATCHES "${HIPBLASLT_ROCM_IDENTITY_REGEX}")
            if(NOT rocm_version STREQUAL "" AND NOT CMAKE_MATCH_1 STREQUAL rocm_version)
                message(WARNING "THEROCK_PACKAGE_VERSION ${package_version} does not match "
                    "ROCM_VERSION ${rocm_version}.")
            endif()
            string(TOLOWER "${package_version}" _identity)
            string(REGEX REPLACE "[-_+]+" "." _identity "${_identity}")
            if(_identity MATCHES "\\.dev")
                set(_label "devrocm${_identity}")
            else()
                set(_label "rocm${_identity}")
            endif()
        else()
            message(WARNING "THEROCK_PACKAGE_VERSION '${package_version}' is not a ROCm version "
                "identity; the build version records no ROCm build.")
        endif()
    endif()
    if(NOT revision STREQUAL "")
        string(TOLOWER "${revision}" _revision)
        string(REGEX REPLACE "[-_+]+" "." _revision "${_revision}")
        if(_label STREQUAL "")
            set(_label "g${_revision}")
        else()
            string(APPEND _label ".g${_revision}")
        endif()
    endif()
    set(_value "${project_version}")
    if(NOT _label STREQUAL "")
        string(APPEND _value "+${_label}")
    endif()
    string(LENGTH "${_value}" _length)
    if(NOT _length LESS HIPBLASLT_BUILD_VERSION_MAX_LENGTH)
        message(FATAL_ERROR "hipBLASLt build version '${_value}' is ${_length} characters; "
            "it must be shorter than ${HIPBLASLT_BUILD_VERSION_MAX_LENGTH}.")
    endif()
    set(${output} "${_value}" PARENT_SCOPE)
endfunction()
