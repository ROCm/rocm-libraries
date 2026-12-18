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
#     HKP_JITKC_ENGINE_FILE_ENGINES  the engines declared by hkp_engine.cmake files (below)
#     HKP_JITKC_ENGINE_BUNDLES_<name>  their integration bundles (src/CMakeLists.txt)
#
#   Besides the list below, every
#   src/engines/kernel_ingestor_engine/descriptors/jitkc/conv/<family>/<kernel>/hkp_engine.cmake
#   (with HIPKERNELPROVIDER_ENABLE_JITKC_CONV) declares one
#   engine with hkp_jitkc_engine(), so a new engine edits no shared file.
# ============================================================================

# The jitkc engines this provider ships, one entry per engine:
#   <name>|<descriptor, relative to jitkc/ or absolute>|<AOT_SELECT>|<ARTIFACT_FIELDS>|<arch set variable or ALL>
# AOT_SELECT none ships JIT descriptors only (compiled at plan build; nothing is compiled at build
# time and nothing to verify); its ARTIFACT_FIELDS is `-`.
set(HKP_JITKC_AOT_ENGINES
    "rmsnorm|kernels/norm/rmsnorm/rmsnorm.jitkcd.json|all|ON|ALL"
)

# _hkp_jitkc_engine_in_root(<out_var> <engine name>)
#   The UED under the production source root that names <engine name>, or empty. The UHD
#   evaluation branch checks in jitkc's generated JIT trees (jitkc_uhd_descriptors/) so the UHD
#   pipeline can resolve the engines, and the pipeline packs an engine from its checked-in
#   bundle by pointing HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT at a copy of it. The engine's
#   name, not the file name, decides.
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

# hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
#                  [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...> BUNDLES <bundle>...)
#   Declares one jitkc engine from its hkp_engine.cmake. DESCRIPTOR is relative to that file, or
#   absolute: the conv engines' registrations name ${HKP_JITKC_CONV_DIR}/<family>/kernels/.... ARTIFACT_FIELDS applies to an AOT catalog only (AOT_SELECT other than
#   none; default ON). ARCHS is the engine's own arch set (ALL: every arch jitkc and the build
#   have). BUNDLES are the integration test bundles its engine-pinned lane runs
#   (ConvolutionFwd, ConvolutionBwd, ...). Call it only from an hkp_engine.cmake, which
#   hkp_add_jitkc_aot() includes.
function(hkp_jitkc_engine)
    cmake_parse_arguments(PARSE_ARGV 0 _e "" "NAME;DESCRIPTOR;AOT_SELECT;ARTIFACT_FIELDS" "ARCHS;BUNDLES")
    set(_where "${CMAKE_CURRENT_LIST_FILE}")
    if(_e_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine: unknown arguments ${_e_UNPARSED_ARGUMENTS}")
    endif()
    foreach(_required IN ITEMS NAME DESCRIPTOR AOT_SELECT ARCHS BUNDLES)
        if(NOT _e_${_required})
            message(FATAL_ERROR "${_where}: hkp_jitkc_engine needs ${_required}")
        endif()
    endforeach()
    if(NOT _e_NAME MATCHES "^[a-z0-9_]+$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine NAME '${_e_NAME}' is not [a-z0-9_]+")
    endif()
    if(_e_NAME IN_LIST HKP_JITKC_ENGINE_FILE_ENGINES)
        message(FATAL_ERROR "${_where}: jitkc engine ${_e_NAME} is declared twice")
    endif()
    if(NOT _e_AOT_SELECT MATCHES "^(none|defaults|all)$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine AOT_SELECT is none, defaults or all")
    endif()
    # Relative to the hkp_engine.cmake, or absolute (${HKP_JITKC_CONV_DIR}/...).
    get_filename_component(_descriptor "${_e_DESCRIPTOR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    if(NOT EXISTS "${_descriptor}")
        message(FATAL_ERROR "${_where}: no descriptor ${_e_DESCRIPTOR}")
    endif()
    if(_e_AOT_SELECT STREQUAL "none")
        set(_fields "-")
    elseif(DEFINED _e_ARTIFACT_FIELDS)
        set(_fields "${_e_ARTIFACT_FIELDS}")
    else()
        set(_fields ON)
    endif()
    if(_e_ARCHS STREQUAL "ALL")
        set(_set ALL)
    else()
        set(_set "HKP_JITKC_ENGINE_ARCHS_${_e_NAME}")
        set(${_set} ${_e_ARCHS} PARENT_SCOPE)
    endif()
    set(HKP_JITKC_AOT_ENGINES ${HKP_JITKC_AOT_ENGINES}
        "${_e_NAME}|${_descriptor}|${_e_AOT_SELECT}|${_fields}|${_set}" PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_FILE_ENGINES ${HKP_JITKC_ENGINE_FILE_ENGINES} ${_e_NAME} PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_BUNDLES_${_e_NAME} ${_e_BUNDLES} PARENT_SCOPE)
endfunction()

# _hkp_jitkc_read_engine_files()
#   A macro for hkp_add_jitkc_aot(): with HIPKERNELPROVIDER_ENABLE_JITKC_CONV, includes every
#   src/engines/kernel_ingestor_engine/descriptors/jitkc/conv/<family>/<kernel>/hkp_engine.cmake, in
#   path order, in the function's scope, and hands HKP_JITKC_ENGINE_FILE_ENGINES and each engine's
#   HKP_JITKC_ENGINE_BUNDLES_<name> on to the function's caller. Each file names its descriptor under
#   HKP_JITKC_CONV_DIR (src/engines/jitkc/conv/<family>/kernels/<kernel>/).
macro(_hkp_jitkc_read_engine_files)
    set(HKP_JITKC_CONV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/jitkc/conv")
    set(HKP_JITKC_ENGINE_FILE_ENGINES "")
    set(_hkp_engine_files "")
    if(HIPKERNELPROVIDER_ENABLE_JITKC_CONV)
        file(GLOB _hkp_engine_files CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/kernel_ingestor_engine/descriptors/jitkc/conv/*/*/hkp_engine.cmake")
    endif()
    list(SORT _hkp_engine_files)
    foreach(_hkp_engine_file IN LISTS _hkp_engine_files)
        include("${_hkp_engine_file}")
    endforeach()
    set(HKP_JITKC_ENGINE_FILE_ENGINES "${HKP_JITKC_ENGINE_FILE_ENGINES}" PARENT_SCOPE)
    foreach(_hkp_engine IN LISTS HKP_JITKC_ENGINE_FILE_ENGINES)
        set(HKP_JITKC_ENGINE_BUNDLES_${_hkp_engine} "${HKP_JITKC_ENGINE_BUNDLES_${_hkp_engine}}"
            PARENT_SCOPE)
    endforeach()
endmacro()

# hkp_add_jitkc_test_fixtures()
#   The jitkc test fixtures (src/tests/engines/jitkc/conv/common/jitkc_fixtures/<name>/, with
#   HIPKERNELPROVIDER_ENABLE_JITKC_CONV: a conv plan fixture), JIT
#   descriptors only, for the arches this build and jitkc both have. They are packed into a test root
#   of their own (HkpPackaging.cmake, `jitkc_fixtures`) that no engine list loads; the unit binary
#   reads the packed tree. Nothing ships them. Sets HKP_TEST_JITKC_EXTRA_ROOTS (`jitkc/<name>=<dir>`)
#   and HKP_TEST_JITKC_EXTRA_DEPENDS in the caller's scope; both stay empty without tests.
function(hkp_add_jitkc_test_fixtures)
    set(HKP_TEST_JITKC_EXTRA_ROOTS "" PARENT_SCOPE)
    set(HKP_TEST_JITKC_EXTRA_DEPENDS "" PARENT_SCOPE)
    if(NOT HIPKERNELPROVIDER_ENABLE_TESTS)
        return()
    endif()
    hkp_selected_arches(_selected _selected_source)
    _hkp_jitkc_engine_archs(_archs "${_selected}" ALL)
    if(NOT _archs)
        return()
    endif()
    set(_fixtures "")
    if(HIPKERNELPROVIDER_ENABLE_JITKC_CONV)
        file(GLOB _fixtures CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/engines/jitkc/conv/common/jitkc_fixtures/*/*.jitkcd.json")
    endif()
    set(_roots "")
    set(_depends "")
    foreach(_descriptor IN LISTS _fixtures)
        get_filename_component(_name "${_descriptor}" NAME)
        string(REGEX REPLACE "\\.jitkcd\\.json$" "" _name "${_name}")
        set(_out "${PROJECT_BINARY_DIR}/jitkc_fixtures/${_name}")
        set(_manifest "${PROJECT_BINARY_DIR}/jitkc_aot_stamps/fixture_${_name}.manifest.json")
        jitkc_add_aot_catalog(
            NAME jitkc_fixture_${_name}
            DESCRIPTOR "${_descriptor}"
            ARCHS ${_archs}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT none)
        list(APPEND _roots "jitkc/${_name}=${_out}")
        list(APPEND _depends "${_manifest}" jitkc_fixture_${_name})
    endforeach()
    set(HKP_TEST_JITKC_EXTRA_ROOTS "${_roots}" PARENT_SCOPE)
    set(HKP_TEST_JITKC_EXTRA_DEPENDS "${_depends}" PARENT_SCOPE)
endfunction()

# _hkp_jitkc_engine_archs(<out_var> <selected> <name of the engine's arch set variable, or ALL>)
#   The arches of <selected> (this build's) that JITKC_TARGETS and the engine's set both have.
function(_hkp_jitkc_engine_archs out_var selected set_name)
    set(_archs "")
    foreach(_arch IN LISTS selected)
        if(_arch IN_LIST JITKC_TARGETS AND (set_name STREQUAL "ALL" OR _arch IN_LIST ${set_name}))
            list(APPEND _archs "${_arch}")
        endif()
    endforeach()
    set(${out_var} "${_archs}" PARENT_SCOPE)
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

    _hkp_jitkc_read_engine_files()

    set(_extra_roots "")
    set(_extra_depends "")
    foreach(_entry IN LISTS HKP_JITKC_AOT_ENGINES)
        string(REPLACE "|" ";" _fields "${_entry}")
        list(GET _fields 0 _name)
        list(GET _fields 1 _descriptor)
        # The list's own entries name descriptors under jitkc/; an hkp_engine.cmake gives an absolute path.
        if(NOT IS_ABSOLUTE "${_descriptor}")
            set(_descriptor "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/${_descriptor}")
        endif()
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

        _hkp_jitkc_engine_archs(_archs "${_selected}" "${_set}")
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
        # A JIT-only engine (AOT_SELECT none) compiles nothing at build time: no artifact
        # fields and nothing to verify.
        set(_aot_args TEST_NAME "jitkc_aot_verify_${_name}" ARTIFACT_FIELDS ${_artifact_fields} VERIFY)
        set(_kind "AOT catalog")
        if(_select STREQUAL "none")
            set(_aot_args "")
            set(_kind "JIT descriptors")
        endif()
        jitkc_add_aot_catalog(
            NAME ${_target}
            DESCRIPTOR "${_descriptor}"
            ARCHS ${_archs}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT ${_select}
            ${_aot_args})
        message(STATUS "hkp: jitkc:${_name} ${_kind} for ${_archs}")

        list(APPEND _extra_roots "jitkc/${_name}=${_out}")
        list(APPEND _extra_depends "${_manifest}" ${_target})
    endforeach()

    set(HKP_PRODUCT_EXTRA_ROOTS "${_extra_roots}" PARENT_SCOPE)
    set(HKP_PRODUCT_EXTRA_DEPENDS "${_extra_depends}" PARENT_SCOPE)
endfunction()
