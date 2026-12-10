# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Tests hipblaslt_version.cmake. Run as
#   cmake -DWORK_DIR=<dir> -P hipblaslt_version_tests.cmake
# Each case runs this script again with -DCASE=... in a child process, so a case
# that must stop configuration with FATAL_ERROR can be checked too.

cmake_minimum_required(VERSION 3.25)

include("${CMAKE_CURRENT_LIST_DIR}/hipblaslt_version.cmake")

if(DEFINED CASE)
    if(CASE STREQUAL "keyframes")
        hipblaslt_version_from_keyframes("${TABLE}" "${ROCM}" "${STRICT}" _result)
    elseif(CASE STREQUAL "project")
        hipblaslt_resolve_project_version("${EXPLICIT}" "${ROCM}" "${THEROCK}" "${STRICT}"
            "${TABLE}" _result)
    elseif(CASE STREQUAL "release")
        hipblaslt_is_release_identity("${PACKAGE}" _result)
    else()
        hipblaslt_build_version("${PROJECT}" "${ROCM}" "${PACKAGE}" "${THEROCK}" "${REVISION}"
            _result)
    endif()
    message(STATUS "RESULT=[${_result}]")
    return()
endif()

if(NOT DEFINED WORK_DIR)
    message(FATAL_ERROR "hipblaslt_version_tests: WORK_DIR is not set")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# Writes a keyframe table <name>.txt with the given rows and sets <name> to its path.
function(make_table name)
    list(JOIN ARGN "\n" _rows)
    file(WRITE "${WORK_DIR}/${name}.txt" "# test table\n\n${_rows}\n")
    set(${name} "${WORK_DIR}/${name}.txt" PARENT_SCOPE)
endfunction()

make_table(BASE "10.3     1.5")
make_table(NEXT_MAJOR "10.3 1.5" "11.0 1.8")
make_table(POINT_ABI "10.3 1.5" "10.4.2 2.0   # ABI break in a point release")
make_table(HOTFIX "10.3 1.5" "10.4.1 1.6.2")
make_table(BAD_ROW "10.3 1.5" "ten 1.6")
make_table(EMPTY "")

set(_failures 0)

# Runs one case and checks it printed <expected>, or failed when <expected>
# is FATAL. <expect_warning> is TRUE when the case must warn.
function(check name expected expect_warning)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" ${ARGN} -P "${CMAKE_CURRENT_LIST_FILE}"
        RESULT_VARIABLE _rc
        OUTPUT_VARIABLE _out
        ERROR_VARIABLE _err)
    set(_all "${_out}${_err}")
    set(_ok TRUE)
    if(expected STREQUAL "FATAL")
        if(_rc EQUAL 0)
            set(_ok FALSE)
        endif()
    else()
        string(FIND "${_all}" "RESULT=[${expected}]" _at)
        if(NOT _rc EQUAL 0 OR _at EQUAL -1)
            set(_ok FALSE)
        endif()
    endif()
    string(FIND "${_all}" "CMake Warning" _warned)
    if(expect_warning AND _warned EQUAL -1)
        set(_ok FALSE)
    elseif(NOT expect_warning AND NOT _warned EQUAL -1)
        set(_ok FALSE)
    endif()
    if(_ok)
        message(STATUS "PASS ${name}")
    else()
        message(STATUS "FAIL ${name}: expected ${expected} (warning: ${expect_warning}), "
            "exit ${_rc}, output:\n${_all}")
        math(EXPR _failures "${_failures} + 1")
        set(_failures "${_failures}" PARENT_SCOPE)
    endif()
endfunction()

# Keyframe arithmetic: the examples in the RFC.
set(K -DCASE=keyframes -DSTRICT=ON)
check(anchor_release 1.5.0 FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.3.0)
check(anchor_patch 1.5.1 FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.3.1)
check(next_minor 1.6.0 FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.4.0)
check(next_minor_patch 1.6.1 FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.4.1)
check(two_minors_on 1.7.0 FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.5.0)
check(new_rocm_major 1.8.0 FALSE ${K} "-DTABLE=${NEXT_MAJOR}" -DROCM=11.0.0)
check(new_rocm_major_patch 1.8.1 FALSE ${K} "-DTABLE=${NEXT_MAJOR}" -DROCM=11.0.1)
check(minor_reaches_two_digits 1.10.0 FALSE ${K} "-DTABLE=${NEXT_MAJOR}" -DROCM=11.2.0)
check(old_major_rows_still_apply 1.6.0 FALSE ${K} "-DTABLE=${NEXT_MAJOR}" -DROCM=10.4.0)
check(before_point_abi_break 1.6.1 FALSE ${K} "-DTABLE=${POINT_ABI}" -DROCM=10.4.1)
check(point_abi_break 2.0.0 FALSE ${K} "-DTABLE=${POINT_ABI}" -DROCM=10.4.2)
check(after_point_abi_break 2.0.1 FALSE ${K} "-DTABLE=${POINT_ABI}" -DROCM=10.4.3)
check(minor_after_abi_break 2.1.0 FALSE ${K} "-DTABLE=${POINT_ABI}" -DROCM=10.5.0)
check(hotfix_row 1.6.2 FALSE ${K} "-DTABLE=${HOTFIX}" -DROCM=10.4.1)
check(after_hotfix_row 1.6.3 FALSE ${K} "-DTABLE=${HOTFIX}" -DROCM=10.4.2)
check(missing_major_release_is_fatal FATAL FALSE ${K} "-DTABLE=${BASE}" -DROCM=11.0.0)
check(missing_major_nightly_warns 1.6.0 TRUE -DCASE=keyframes -DSTRICT=OFF "-DTABLE=${BASE}" -DROCM=11.0.0)
check(below_first_row_release_is_fatal FATAL FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.2.0)
check(bad_row_is_fatal FATAL FALSE ${K} "-DTABLE=${BAD_ROW}" -DROCM=10.3.0)
check(empty_table_is_fatal FATAL FALSE ${K} "-DTABLE=${EMPTY}" -DROCM=10.3.0)
check(missing_table_is_fatal FATAL FALSE ${K} "-DTABLE=${WORK_DIR}/nope.txt" -DROCM=10.3.0)
check(two_part_rocm_is_fatal FATAL FALSE ${K} "-DTABLE=${BASE}" -DROCM=10.4)

# Which ROCm builds are strict about a missing keyframe.
set(R -DCASE=release)
check(release_is_strict TRUE FALSE ${R} -DPACKAGE=10.4.0)
check(rc_is_strict TRUE FALSE ${R} -DPACKAGE=10.4.0rc2)
check(nightly_is_lenient FALSE FALSE ${R} -DPACKAGE=10.4.0a20261210)
check(bkc_is_lenient FALSE FALSE ${R} -DPACKAGE=10.4.0a20261210+bkc.20261215)
check(dev_is_lenient FALSE FALSE ${R} -DPACKAGE=10.4.0.dev0+abc123)
check(local_is_lenient FALSE FALSE ${R} -DPACKAGE=git)

# Where the version comes from.
set(P -DCASE=project "-DTABLE=${BASE}" -DSTRICT=OFF)
check(explicit_wins 1.2.3 FALSE ${P} -DEXPLICIT=1.2.3 -DROCM=10.4.0 -DTHEROCK=ON)
check(rocm_version_uses_keyframes 1.6.0 FALSE ${P} -DEXPLICIT= -DROCM=10.4.0 -DTHEROCK=ON)
check(standalone_with_rocm_version 1.6.0 FALSE ${P} -DEXPLICIT= -DROCM=10.4.0 -DTHEROCK=OFF)
check(standalone_fallback_warns 1.5.1 TRUE ${P} -DEXPLICIT= -DROCM= -DTHEROCK=OFF)
check(therock_without_rocm_version_is_fatal FATAL FALSE ${P} -DEXPLICIT= -DROCM= -DTHEROCK=ON)
check(explicit_zero_is_allowed 0.0.0 FALSE ${P} -DEXPLICIT=0.0.0 -DROCM= -DTHEROCK=OFF)
check(two_parts_is_fatal FATAL FALSE ${P} -DEXPLICIT=10.3 -DROCM= -DTHEROCK=OFF)
check(part_above_999_is_fatal FATAL FALSE ${P} -DEXPLICIT=1.1000.0 -DROCM= -DTHEROCK=OFF)
check(part_999_is_allowed 999.999.999 FALSE ${P} -DEXPLICIT=999.999.999 -DROCM= -DTHEROCK=OFF)

# The PEP 440 build version.
set(B -DCASE=build -DPROJECT=1.6.0 -DROCM=10.4.0 -DTHEROCK=ON -DREVISION=f4e24d58b)
check(release "1.6.0+rocm10.4.0.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0)
check(release_candidate "1.6.0+rocm10.4.0rc2.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0rc2)
check(nightly "1.6.0+rocm10.4.0a20261210.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0a20261210)
check(bkc "1.6.0+rocm10.4.0a20261210.bkc.20261215.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0a20261210+bkc.20261215)
check(dev "1.6.0+devrocm10.4.0.dev0.abc123.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0.dev0+abc123)
check(sanitizer "1.6.0+rocm10.4.0a20261210.asan.gf4e24d58b" FALSE ${B} -DPACKAGE=10.4.0a20261210+asan)
check(local_therock "1.6.0+gf4e24d58b" FALSE ${B} -DPACKAGE=git)
check(no_package_version "1.6.0+gf4e24d58b" FALSE ${B} -DPACKAGE=)
check(not_an_identity_warns "1.6.0+gf4e24d58b" TRUE ${B} -DPACKAGE=ADHOCBUILD)
check(mismatched_rocm_warns "1.6.0+rocm10.5.0a20261210.gf4e24d58b" TRUE ${B} -DPACKAGE=10.5.0a20261210)
check(standalone_ignores_package "1.6.0+gf4e24d58b" FALSE -DCASE=build -DPROJECT=1.6.0 -DROCM=10.4.0
    -DTHEROCK=OFF -DREVISION=f4e24d58b -DPACKAGE=10.4.0)
check(dirty_tree "1.6.0+rocm10.4.0.gf4e24d58b.dirty" FALSE -DCASE=build -DPROJECT=1.6.0 -DROCM=10.4.0
    -DTHEROCK=ON -DREVISION=f4e24d58b-dirty -DPACKAGE=10.4.0)
check(no_revision "1.6.0+rocm10.4.0" FALSE -DCASE=build -DPROJECT=1.6.0 -DROCM=10.4.0 -DTHEROCK=ON
    -DREVISION= -DPACKAGE=10.4.0)
check(no_identity_no_revision "1.5.1" FALSE -DCASE=build -DPROJECT=1.5.1 -DROCM= -DTHEROCK=OFF
    -DREVISION= -DPACKAGE=)
string(REPEAT "a" 250 _long)
check(too_long_is_fatal FATAL FALSE -DCASE=build -DPROJECT=1.6.0 -DROCM= -DTHEROCK=OFF
    "-DREVISION=${_long}" -DPACKAGE=)

if(_failures GREATER 0)
    message(FATAL_ERROR "${_failures} hipblaslt_version case(s) failed")
endif()
message(STATUS "All hipblaslt_version cases passed")
