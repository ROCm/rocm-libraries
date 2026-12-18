# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# ============================================================================
# jitkc AOT catalogs for the production descriptor root
# ============================================================================
# hkp_add_jitkc_aot()
#   Compiles each jitkc engine's catalog at build time (jitkc_add_aot_catalog, from the
#   jitkc subproject) and hands the generated trees to the product pack as extra roots:
#   each tree packs as if it sat at jitkc/<name>/ in the production root. The packer turns
#   the AOT objects (`hsaco` UKDs) into entries of the per-arch kpack, ships the JIT UKDs
#   (`jitkc`) as they are, and stages the descriptor bundle beside them.
#
#   Call it after add_subdirectory(jitkc) and include(HkpPackaging), and before
#   add_subdirectory(descriptor-packaging), whose hkp_add_packaging() reads what this sets.
#
#   An engine compiles for the concrete arches that are in all three of:
#     - hkp_selected_arches (this build's GPU_TARGETS, concrete only);
#     - JITKC_TARGETS (what the jitkc CLI accepts);
#     - the engine's own set (below).
#   An engine with no arch left gets no catalog.
#
#   Sets in the caller's scope:
#     HKP_PRODUCT_EXTRA_ROOTS    `jitkc/<name>=<dir>` per catalog
#     HKP_PRODUCT_EXTRA_DEPENDS  each catalog's manifest and target
#     HKP_JITKC_AOT_ARCHS_<name> the arches each engine compiled for (empty when none);
#                                the integration lanes read it
#
# hkp_add_jitkc_test_fixtures()
#   Compiles the jitkc test fixtures (below) into a test root of their own; nothing ships
#   them. See its own header.
# ============================================================================

# The jitkc engines this provider ships, one entry per engine:
#   <name>|<descriptor, relative to jitkc/>|<AOT_SELECT>|<ARTIFACT_FIELDS>|<arch set variable or ALL>
set(HKP_JITKC_AOT_ENGINES "")

# The jitkc test fixtures, one entry per fixture:
#   <name>|<descriptor, relative to jitkc/>|<AOT_SELECT>
# rownorm is jitkc's own test kernel: the adapter's device cases (TestJitkcPrebuilt.cpp) run
# its packed AOT objects and JIT-compile its descriptor.
set(HKP_JITKC_TEST_FIXTURES
    "rownorm|tests/kernels/rownorm/rownorm.jitkcd.json|defaults"
)

# hkp_add_jitkc_test_fixtures()
#   With HIPKERNELPROVIDER_ENABLE_TESTS and HIPKERNELPROVIDER_JITKC_TESTS, adds one catalog per
#   entry of HKP_JITKC_TEST_FIXTURES for the arches this build and jitkc both have. They are
#   packed into a test root of their own (HkpPackaging.cmake, `jitkc_fixtures`) that no
#   Container loads; the unit binary reads the packed tree. Nothing ships them. Sets in the
#   caller's scope (all empty without those options):
#     HKP_TEST_JITKC_EXTRA_ROOTS     `jitkc/<name>=<dir>` per fixture
#     HKP_TEST_JITKC_EXTRA_DEPENDS   each fixture's manifest and target
#     HKP_JITKC_FIXTURE_ARCHS_<name> the arches each fixture compiled for
function(hkp_add_jitkc_test_fixtures)
    set(_roots "")
    set(_depends "")
    set(_archs "")
    if(HIPKERNELPROVIDER_ENABLE_TESTS AND HIPKERNELPROVIDER_JITKC_TESTS)
        hkp_selected_arches(_selected _selected_source)
        foreach(_arch IN LISTS _selected)
            if(_arch IN_LIST JITKC_TARGETS)
                list(APPEND _archs "${_arch}")
            endif()
        endforeach()
    endif()
    foreach(_entry IN LISTS HKP_JITKC_TEST_FIXTURES)
        string(REPLACE "|" ";" _fields "${_entry}")
        list(GET _fields 0 _name)
        list(GET _fields 1 _descriptor)
        list(GET _fields 2 _select)
        set(HKP_JITKC_FIXTURE_ARCHS_${_name} "${_archs}" PARENT_SCOPE)
        if(NOT _archs)
            continue()
        endif()
        set(_target "jitkc_fixture_${_name}")
        set(_out "${PROJECT_BINARY_DIR}/jitkc_fixtures/${_name}")
        set(_manifest "${PROJECT_BINARY_DIR}/jitkc_aot_stamps/fixture_${_name}.manifest.json")
        set(_aot_args "")
        if(NOT _select STREQUAL "none")
            set(_aot_args TEST_NAME "jitkc_aot_verify_fixture_${_name}" ARTIFACT_FIELDS ON VERIFY)
        endif()
        jitkc_add_aot_catalog(
            NAME ${_target}
            DESCRIPTOR "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/${_descriptor}"
            ARCHS ${_archs}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT ${_select}
            ${_aot_args})
        message(STATUS "hkp: jitkc test fixture ${_name} for ${_archs}")
        list(APPEND _roots "jitkc/${_name}=${_out}")
        list(APPEND _depends "${_manifest}" ${_target})
    endforeach()
    set(HKP_TEST_JITKC_EXTRA_ROOTS "${_roots}" PARENT_SCOPE)
    set(HKP_TEST_JITKC_EXTRA_DEPENDS "${_depends}" PARENT_SCOPE)
endfunction()

# hkp_add_jitkc_aot()
#   Adds one jitkc AOT catalog per engine in HKP_JITKC_AOT_ENGINES for the arches this
#   build, jitkc and the engine all have, and sets HKP_PRODUCT_EXTRA_ROOTS,
#   HKP_PRODUCT_EXTRA_DEPENDS and HKP_JITKC_AOT_ARCHS_<name> in the caller's scope. See the
#   header of this file for the call order.
function(hkp_add_jitkc_aot)
    if(NOT COMMAND jitkc_add_aot_catalog)
        message(FATAL_ERROR
            "hkp_add_jitkc_aot: jitkc_add_aot_catalog is not defined; call it after "
            "add_subdirectory(jitkc)")
    endif()
    if(NOT JITKC_TARGETS)
        message(FATAL_ERROR
            "hkp_add_jitkc_aot: JITKC_TARGETS is empty; the jitkc subproject exports it")
    endif()
    hkp_selected_arches(_selected _selected_source)

    set(_extra_roots "")
    set(_extra_depends "")
    foreach(_entry IN LISTS HKP_JITKC_AOT_ENGINES)
        string(REPLACE "|" ";" _fields "${_entry}")
        list(GET _fields 0 _name)
        list(GET _fields 1 _descriptor)
        list(GET _fields 2 _select)
        list(GET _fields 3 _artifact_fields)
        list(GET _fields 4 _set)

        set(_archs "")
        foreach(_arch IN LISTS _selected)
            if(NOT _arch IN_LIST JITKC_TARGETS)
                continue()
            endif()
            if(NOT _set STREQUAL "ALL" AND NOT _arch IN_LIST ${_set})
                continue()
            endif()
            list(APPEND _archs "${_arch}")
        endforeach()
        set(HKP_JITKC_AOT_ARCHS_${_name} "${_archs}" PARENT_SCOPE)
        if(NOT _archs)
            message(STATUS
                "hkp: jitkc:${_name} has no AOT catalog; none of this build's arches "
                "(${_selected}) is one it compiles for")
            continue()
        endif()

        set(_target "jitkc_aot_${_name}")
        set(_out "${PROJECT_BINARY_DIR}/jitkc_aot/${_name}")
        set(_manifest "${PROJECT_BINARY_DIR}/jitkc_aot_stamps/${_name}.manifest.json")
        jitkc_add_aot_catalog(
            NAME ${_target}
            TEST_NAME "jitkc_aot_verify_${_name}"
            DESCRIPTOR "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/${_descriptor}"
            ARCHS ${_archs}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT ${_select}
            ARTIFACT_FIELDS ${_artifact_fields}
            VERIFY)
        message(STATUS "hkp: jitkc:${_name} AOT catalog for ${_archs}")

        list(APPEND _extra_roots "jitkc/${_name}=${_out}")
        list(APPEND _extra_depends "${_manifest}" ${_target})
    endforeach()

    set(HKP_PRODUCT_EXTRA_ROOTS "${_extra_roots}" PARENT_SCOPE)
    set(HKP_PRODUCT_EXTRA_DEPENDS "${_extra_depends}" PARENT_SCOPE)
endfunction()
