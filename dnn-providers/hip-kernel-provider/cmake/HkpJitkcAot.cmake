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
#     HKP_JITKC_CONTENT_ARCHS_<name> the arches each engine has a catalog for in any build:
#                                its own set and JITKC_TARGETS, not this build's GPU_TARGETS.
#                                The unit tests read it: a multi-arch build compiles them in one
#                                architecture's shard and runs them on every other, so whether
#                                the device's shard is staged is a run-time question
# ============================================================================

# The gfx11 processors with WMMA (the igemm descriptor's `target.wmma_layout == "gfx11"`).
set(HKP_JITKC_GFX11_WMMA_ARCHS gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153)
# The arches FlyDSL's CDNA SDPA catalog covers.
set(HKP_JITKC_SDPA_CDNA_ARCHS gfx90a gfx942 gfx950)

# The jitkc engines this provider ships, one entry per engine:
#   <name>|<descriptor, relative to jitkc/>|<AOT_SELECT>|<ARTIFACT_FIELDS>|<arch set variable or ALL>
set(HKP_JITKC_AOT_ENGINES
    "rmsnorm|kernels/norm/rmsnorm/rmsnorm.jitkcd.json|all|ON|ALL"
    "conv_fwd_dw_rowtile|ported/hipdnn/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json|defaults|ON|ALL"
    "conv_fwd_igemm_wmma|ported/hipdnn/conv_fwd_igemm_wmma/conv_fwd_igemm_wmma.jitkcd.json|defaults|ON|HKP_JITKC_GFX11_WMMA_ARCHS"
    "flydsl_sdpa_cdna|kernels/attention/fwd_prefill_flydsl/flydsl_sdpa_cdna.jitkcd.json|all|OFF|HKP_JITKC_SDPA_CDNA_ARCHS"
)

# _hkp_jitkc_sdpa_generator_checks(<out_var>)
#   The build-failing checks that flydsl_sdpa_cdna's generated descriptor and catalog match
#   their generators: a hand edit of either fails the build before the catalog compiles.
#   The catalog check needs FlyDSL's instance lists, so it runs only where they are present.
function(_hkp_jitkc_sdpa_generator_checks out_var)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(_dir "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/kernels/attention/fwd_prefill_flydsl")
    set(_flydsl "${CMAKE_CURRENT_SOURCE_DIR}/flydsl")
    set(_commands
        COMMAND "${Python3_EXECUTABLE}" "${_dir}/gen_descriptor.py" --check)
    set(_inputs "${_dir}/gen_descriptor.py" "${_dir}/flydsl_sdpa_cdna.jitkcd.json")
    if(EXISTS "${_flydsl}/generators/_instances.py")
        list(APPEND _commands
            COMMAND "${Python3_EXECUTABLE}" "${_dir}/gen_catalog.py" --flydsl "${_flydsl}" --check)
        list(APPEND _inputs
            "${_dir}/gen_catalog.py" "${_dir}/flydsl_sdpa_cdna.catalog.json"
            "${_flydsl}/generators/_instances.py")
    else()
        message(STATUS
            "hkp: jitkc:flydsl_sdpa_cdna's catalog is not checked against FlyDSL's instance "
            "lists: ${_flydsl}/generators/_instances.py is absent")
    endif()
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/jitkc_aot_stamps/flydsl_sdpa_cdna.generated.checked")
    add_custom_command(
        OUTPUT "${_stamp}"
        ${_commands}
        COMMAND ${CMAKE_COMMAND} -E touch "${_stamp}"
        DEPENDS ${_inputs}
        COMMENT "jitkc: checking flydsl_sdpa_cdna's descriptor and catalog against their generators"
        VERBATIM)
    add_custom_target(hkp_jitkc_flydsl_sdpa_cdna_generated_check
        DEPENDS "${_stamp}"
        COMMENT "Check flydsl_sdpa_cdna's generated descriptor and catalog")
    set(${out_var} hkp_jitkc_flydsl_sdpa_cdna_generated_check PARENT_SCOPE)
endfunction()

# _hkp_jitkc_content_archs(<out_var> <arch set variable or ALL>)
#   The arches of JITKC_TARGETS in the engine's set: what it has a catalog for in any build.
function(_hkp_jitkc_content_archs out_var set_name)
    set(_content "")
    foreach(_arch IN LISTS JITKC_TARGETS)
        if(set_name STREQUAL "ALL" OR _arch IN_LIST ${set_name})
            list(APPEND _content "${_arch}")
        endif()
    endforeach()
    set(${out_var} "${_content}" PARENT_SCOPE)
endfunction()

# _hkp_jitkc_engine_in_root(<out_var> <engine name>)
#   The UED under the production source root that names <engine name>, or empty. The UHD
#   evaluation branch checks in jitkc's generated JIT trees (jitkc_uhd_descriptors/) so the UHD
#   pipeline can resolve the engines, and the pipeline packs an engine from its checked-in
#   bundle by pointing HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT at a copy of it. The engine's
#   name, not the file name, decides: hipkernel:flydsl_sdpa_cdna's UED shares
#   jitkc:flydsl_sdpa_cdna's file name.
function(_hkp_jitkc_engine_in_root out_var engine)
    set(${out_var} "" PARENT_SCOPE)
    if(DEFINED HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT)
        set(_root "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}")
    else()
        set(_root "${HIPKERNELPROVIDER_PRODUCTION_DESCRIPTOR_SOURCE_ROOT}")
    endif()
    if(NOT _root OR NOT IS_DIRECTORY "${_root}")
        return()
    endif()
    file(GLOB_RECURSE _ueds "${_root}/*.ued.json")
    foreach(_ued IN LISTS _ueds)
        file(READ "${_ued}" _text)
        string(JSON _name ERROR_VARIABLE _error GET "${_text}" name)
        if(NOT _error AND _name STREQUAL engine)
            set(${out_var} "${_ued}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

# _hkp_jitkc_build_archs(<out_var> <arch set variable or ALL> <selected arches>)
#   The arches an engine compiles an AOT catalog for in this build: those of <selected
#   arches> that are in JITKC_TARGETS and in the engine's set.
function(_hkp_jitkc_build_archs out_var set_name selected)
    set(_archs "")
    foreach(_arch IN LISTS selected)
        if(NOT _arch IN_LIST JITKC_TARGETS)
            continue()
        endif()
        if(NOT set_name STREQUAL "ALL" AND NOT _arch IN_LIST ${set_name})
            continue()
        endif()
        list(APPEND _archs "${_arch}")
    endforeach()
    set(${out_var} "${_archs}" PARENT_SCOPE)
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

        _hkp_jitkc_content_archs(_content "${_set}")
        set(HKP_JITKC_CONTENT_ARCHS_${_name} "${_content}" PARENT_SCOPE)

        # The production root already holds this engine's descriptors: mounting its generated
        # catalog too would define every descriptor id twice (hkp_pack: duplicate descriptor id).
        # Its variants then all compile at plan build, in jitkc-worker.
        _hkp_jitkc_engine_in_root(_checked_in "jitkc:${_name}")
        if(_checked_in)
            set(HKP_JITKC_AOT_ARCHS_${_name} "" PARENT_SCOPE)
            message(STATUS
                "hkp: jitkc:${_name} has no AOT catalog; the production root holds its "
                "descriptors (${_checked_in})")
            continue()
        endif()

        _hkp_jitkc_build_archs(_archs "${_set}" "${_selected}")
        set(HKP_JITKC_AOT_ARCHS_${_name} "${_archs}" PARENT_SCOPE)
        if(NOT _archs)
            message(STATUS
                "hkp: jitkc:${_name} has no AOT catalog; none of this build's arches "
                "(${_selected}) is one it compiles for")
            continue()
        endif()

        set(_depends "")
        if(_name STREQUAL "flydsl_sdpa_cdna")
            _hkp_jitkc_sdpa_generator_checks(_depends)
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
            VERIFY
            DEPENDS ${_depends})
        message(STATUS "hkp: jitkc:${_name} AOT catalog for ${_archs}")

        list(APPEND _extra_roots "jitkc/${_name}=${_out}")
        list(APPEND _extra_depends "${_manifest}" ${_target})
    endforeach()

    set(HKP_PRODUCT_EXTRA_ROOTS "${_extra_roots}" PARENT_SCOPE)
    set(HKP_PRODUCT_EXTRA_DEPENDS "${_extra_depends}" PARENT_SCOPE)
endfunction()
