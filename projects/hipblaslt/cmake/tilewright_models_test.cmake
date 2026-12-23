# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Tests tilewright_install_models.cmake and tilewright_check_models.cmake of
# SCRIPTS_DIR on a weights directory and a library directory it writes under
# WORK_DIR: every sidecar suffix is copied, a sidecar the weights directory
# stops shipping leaves the library directory, and the check names a missing,
# changed or stale file. Fails with the first difference.
#
# Invoked as cmake -DSCRIPTS_DIR=<dir> -DWORK_DIR=<dir> -P <this file>.

cmake_minimum_required(VERSION 3.25.2)

if(NOT IS_DIRECTORY "${SCRIPTS_DIR}" OR NOT WORK_DIR)
    message(FATAL_ERROR "SCRIPTS_DIR must name the directory of the scripts and WORK_DIR a scratch directory")
endif()

set(_weights "${WORK_DIR}/weights/gfx1250/gfx1250")
set(_library "${WORK_DIR}/library/gfx1250")
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${_weights}" "${_library}")

# Runs `script` (install or check) on the two directories; sets
# <prefix>_rc and <prefix>_out.
function(_tw_run script prefix)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" "-DWEIGHTS_DIR=${_weights}" "-DLIBRARY_DIR=${_library}" -P
                "${SCRIPTS_DIR}/tilewright_${script}_models.cmake"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    string(REGEX REPLACE "[ \t\r\n]+" " " _all "${_out}${_err}")
    set(${prefix}_rc "${_rc}" PARENT_SCOPE)
    set(${prefix}_out "${_all}" PARENT_SCOPE)
endfunction()

function(_tw_succeeds script what)
    _tw_run(${script} _r)
    if(NOT _r_rc EQUAL 0)
        message(FATAL_ERROR "${what}: ${script} failed: ${_r_out}")
    endif()
endfunction()

function(_tw_check_fails what reason)
    _tw_run(check _r)
    if(_r_rc EQUAL 0)
        message(FATAL_ERROR "${what}: the check passed")
    endif()
    string(FIND "${_r_out}" "${reason}" _at)
    if(_at EQUAL -1)
        message(FATAL_ERROR "${what}: the check does not name ${reason}: ${_r_out}")
    endif()
endfunction()

function(_tw_library_holds what)
    file(GLOB _found LIST_DIRECTORIES false RELATIVE "${_library}" "${_library}/*")
    list(SORT _found)
    set(_want ${ARGN})
    list(SORT _want)
    if(NOT _found STREQUAL _want)
        message(FATAL_ERROR "${what}: the library directory holds ${_found}, not ${_want}")
    endif()
endfunction()

file(WRITE "${_weights}/tilewright_index" "# a comment\nA_gfx1250\ta.tilewright.bin\nB_gfx1250\tb.tilewright.bin\n")
foreach(_name IN ITEMS a.tilewright.bin a.tilewright.blocklist a.tilewright.prior a.tilewright.veto
                       b.tilewright.bin b.tilewright.guards)
    file(WRITE "${_weights}/${_name}" "${_name}\n")
endforeach()
foreach(_name IN ITEMS gone.tilewright.blocklist gone.tilewright.guards gone.tilewright.prior
                       gone.tilewright.veto)
    file(WRITE "${_library}/${_name}" "left by another build\n")
endforeach()
file(WRITE "${_library}/gone.tilewright.bin" "kept\n")

_tw_succeeds(install "a first install")
_tw_library_holds(
    "a first install"
    a.tilewright.bin
    a.tilewright.blocklist
    a.tilewright.prior
    a.tilewright.veto
    b.tilewright.bin
    b.tilewright.guards
    gone.tilewright.bin
    tilewright_index)
foreach(_name IN ITEMS tilewright_index a.tilewright.prior a.tilewright.veto b.tilewright.guards)
    file(SHA256 "${_weights}/${_name}" _shipped)
    file(SHA256 "${_library}/${_name}" _copied)
    if(NOT _shipped STREQUAL _copied)
        message(FATAL_ERROR "a first install: ${_name} differs from its shipped copy")
    endif()
endforeach()
_tw_succeeds(check "a first install")

file(WRITE "${_library}/a.tilewright.prior" "another prior\n")
_tw_check_fails("a changed prior" "a.tilewright.prior (differs)")
file(REMOVE "${_library}/a.tilewright.veto")
_tw_check_fails("a missing veto" "a.tilewright.veto (missing)")
_tw_succeeds(install "an install over a changed prior and a missing veto")
_tw_succeeds(check "an install over a changed prior and a missing veto")

foreach(_suffix IN ITEMS prior veto)
    file(WRITE "${_library}/gone.tilewright.${_suffix}" "left by another build\n")
    _tw_check_fails("a stale ${_suffix}" "gone.tilewright.${_suffix} (not shipped)")
    file(REMOVE "${_library}/gone.tilewright.${_suffix}")
endforeach()

file(REMOVE "${_weights}/a.tilewright.prior" "${_weights}/a.tilewright.veto")
_tw_succeeds(install "an install after the prior and the veto stop shipping")
_tw_library_holds(
    "an install after the prior and the veto stop shipping"
    a.tilewright.bin
    a.tilewright.blocklist
    b.tilewright.bin
    b.tilewright.guards
    gone.tilewright.bin
    tilewright_index)
_tw_succeeds(check "an install after the prior and the veto stop shipping")

file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "tilewright_install_models.cmake and tilewright_check_models.cmake pass")
