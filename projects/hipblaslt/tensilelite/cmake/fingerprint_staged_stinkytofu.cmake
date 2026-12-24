# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Rescan at build time: a restage can change either the library contents or
# which filenames the loader can resolve, without advancing any file mtime.
file(GLOB _backends LIST_DIRECTORIES false ${PATTERNS})
set(_entries "")
foreach(_backend IN LISTS _backends)
    # Keep each filename in the fingerprint, but hash a versioned ELF library
    # only once when several symlinks resolve to it.
    file(REAL_PATH "${_backend}" _real_path)
    string(SHA256 _key "${_real_path}")
    if(NOT DEFINED _digest_${_key})
        file(SHA256 "${_real_path}" _digest_${_key})
    endif()
    string(APPEND _entries "${_backend}\t${_digest_${_key}}\n")
endforeach()

# Rewrite only on a content or membership change, so the build tool can skip
# code generation when the always-run check leaves this byproduct unchanged.
string(SHA256 _fingerprint "${_entries}")
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "${_fingerprint}\n" @ONLY)
