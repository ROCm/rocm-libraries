# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# ============================================================================
# jitkc engines: registration, AOT catalogs and test fixtures
# ============================================================================
# Everything here runs only with HIPKERNELPROVIDER_ENABLE_JITKC; no other option gates a jitkc
# engine. jitkc itself ships no engine: every engine is registered by a file of its own,
# found by directory convention (docs/jitkc-engines.md):
#
#   src/engines/jitkc/<family>/.../<engine>/hkp_engine.cmake
#       a product engine. The directory holds its host code, DESIGN.md and its kernels
#       (kernels/<kernel>/...); its tests are under src/tests/engines/jitkc/<family>/...
#   src/tests/engines/jitkc/test/<engine>/hkp_engine.cmake
#       a test-only engine, read only with HIPKERNELPROVIDER_ENABLE_TESTS and
#       HIPKERNELPROVIDER_JITKC_TESTS. Its catalog is packed into the `jitkc_fixtures` test
#       root, which no Container loads and nothing installs; it gets no integration lane.
#
# Each hkp_engine.cmake calls hkp_jitkc_engine() once per engine whose descriptor it ships,
# and hkp_jitkc_pack() for the host code it builds into the plugin (an engine family may share
# one pack among several engines). Adding an engine edits no shared file.
#
# hkp_add_jitkc_aot()
#   Reads every hkp_engine.cmake (paths sorted), compiles each product engine's catalog at
#   build time (jitkc_add_aot_catalog, from the jitkc subproject) and hands the generated
#   trees to the product pack as extra roots: each tree packs as if it sat at jitkc/<name>/
#   in the production root. The packer turns the AOT objects (`hsaco` UKDs) into entries of
#   the per-arch kpack, ships the JIT UKDs (`jitkc`) as they are, and stages the descriptor
#   bundle beside them.
#
#   Call it after add_subdirectory(jitkc) and include(HkpPackaging), and before
#   add_subdirectory(descriptor-packaging), whose hkp_add_packaging() reads what this sets.
#
#   An engine compiles for the concrete arches that are in all three of:
#     - hkp_selected_arches (this build's GPU_TARGETS, concrete only);
#     - JITKC_TARGETS (what the jitkc CLI accepts);
#     - the engine's own ARCHS.
#   An engine with no arch left gets no catalog.
#
#   Sets in the caller's scope:
#     HKP_PRODUCT_EXTRA_ROOTS          `jitkc/<name>=<dir>` per product catalog
#     HKP_PRODUCT_EXTRA_DEPENDS        each catalog's manifest and target
#     HKP_JITKC_ENGINES                the product engines, in registration order
#     HKP_JITKC_AOT_ARCHS_<name>       the arches each product engine compiled for (empty
#                                      when none); the integration lanes read it
#     HKP_JITKC_ENGINE_BUNDLES_<name>, HKP_JITKC_ENGINE_CATEGORIES_<name>,
#     HKP_JITKC_ENGINE_LANE_TOML_<name>, HKP_JITKC_ENGINE_LANE_ENVIRONMENT_<name>
#                                      each product engine's lane (src/CMakeLists.txt)
#     HKP_JITKC_TEST_ENGINES           the test-only engines, in registration order
#     HKP_JITKC_ENGINE_DIR_<name>      the directory of each engine's hkp_engine.cmake (product
#                                      and test-only)
#     HKP_JITKC_TEST_FIXTURES          `<name>|<descriptor>|<AOT_SELECT>` per test-only engine
#     HKP_JITKC_PACKS                  every pack, in label order; HKP_JITKC_PACK_SOURCES_<Pack>
#                                      and HKP_JITKC_PACK_INCLUDE_DIRS_<Pack> its host code,
#                                      HKP_JITKC_PACK_LABEL_<Pack> its label
#                                      (src/engines/kernel_ingestor_engine/CMakeLists.txt)
#
# hkp_add_jitkc_test_fixtures()
#   Compiles the test-only engines' catalogs into a test root of their own; nothing ships
#   them. See its own header.
#
# hkp_jitkc_engine_test_definitions(<target>)
#   Gives a test binary that compiles jitkc engine tests each engine's directory and arches
#   as compile definitions. See its own header.
#
# hkp_add_jitkc_kernel_trees()
#   Adds every family's kernel-tree tests (src/tests/engines/jitkc/<family>/kernel_trees/)
#   with HIPKERNELPROVIDER_JITKC_TESTS. See its own header.
# ============================================================================

# hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
#                  [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
#                  [BUNDLES <bundle>... CATEGORIES <yaml>]
#                  [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])
#   Declares one jitkc engine. Call it only from an hkp_engine.cmake.
#   NAME         [a-z0-9_]+, unique among all engines. The descriptor's `hipdnn.engine` must
#                be `jitkc:<NAME>` (a test-only engine: `test:<NAME>`).
#   DESCRIPTOR   the engine's jitkc descriptor (.jitkcd.json): absolute, or relative to the
#                hkp_engine.cmake.
#   AOT_SELECT   none: JIT descriptors only (compiled at plan build; nothing compiled at build
#                time, nothing to verify). defaults / all: an AOT catalog of the vectors whose
#                tuning knobs are at their defaults / of every shipped vector, the rest as JIT
#                UKDs (jitkc_add_aot_catalog).
#   ARTIFACT_FIELDS  AOT catalogs only (default ON): the AOT UKDs carry jitkc_artifact and
#                jitkc_descriptor, so the adapter can JIT-compile the same vector for a fused
#                plan or another target.
#   ARCHS        the engine's own arch set; ALL is every arch jitkc and the build have.
#   BUNDLES      the integration test bundles its engine-pinned lane runs (ConvolutionFwd,
#                RMSNorm, ...), one lane per arch it compiled for. Product engines only; without
#                BUNDLES the engine gets no lane.
#   CATEGORIES   with BUNDLES: the lane's test-categories YAML (absolute, or relative to the
#                hkp_engine.cmake). Each lane gets a copy that keeps only the engine's bundles.
#   LANE_TOML    optional: a TOML fragment appended to each of its lanes' configuration
#                (tolerance tables, test skips), relative to the hkp_engine.cmake or absolute.
#   LANE_ENVIRONMENT  optional: VAR=value entries added to its lanes' environment. Every lane
#                sets HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1 already (src/CMakeLists.txt).
# One validation per argument, so the checks stay in one place:
# cmake-lint: disable=R0912,R0915
function(hkp_jitkc_engine)
    cmake_parse_arguments(PARSE_ARGV 0 _e ""
        "NAME;DESCRIPTOR;AOT_SELECT;ARTIFACT_FIELDS;CATEGORIES;LANE_TOML"
        "ARCHS;BUNDLES;LANE_ENVIRONMENT")
    set(_where "${CMAKE_CURRENT_LIST_FILE}")
    if(NOT DEFINED _HKP_JITKC_READING_ENGINE_FILES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine is called only from an hkp_engine.cmake")
    endif()
    if(_e_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine: unknown arguments ${_e_UNPARSED_ARGUMENTS}")
    endif()
    foreach(_required IN ITEMS NAME DESCRIPTOR AOT_SELECT ARCHS)
        if(NOT _e_${_required})
            message(FATAL_ERROR "${_where}: hkp_jitkc_engine needs ${_required}")
        endif()
    endforeach()
    if(NOT _e_NAME MATCHES "^[a-z0-9_]+$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine NAME '${_e_NAME}' is not [a-z0-9_]+")
    endif()
    if(_e_NAME IN_LIST HKP_JITKC_ENGINES OR _e_NAME IN_LIST HKP_JITKC_TEST_ENGINES)
        message(FATAL_ERROR "${_where}: jitkc engine ${_e_NAME} is declared twice")
    endif()
    if(NOT _e_AOT_SELECT MATCHES "^(none|defaults|all)$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine AOT_SELECT is none, defaults or all")
    endif()
    if(DEFINED _e_ARTIFACT_FIELDS AND _e_AOT_SELECT STREQUAL "none")
        message(FATAL_ERROR "${_where}: ARTIFACT_FIELDS applies to an AOT catalog only (AOT_SELECT none)")
    endif()
    get_filename_component(_descriptor "${_e_DESCRIPTOR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    if(NOT EXISTS "${_descriptor}")
        message(FATAL_ERROR "${_where}: no descriptor ${_e_DESCRIPTOR} (${_descriptor})")
    endif()
    file(READ "${_descriptor}" _json)
    string(JSON _engine ERROR_VARIABLE _json_error GET "${_json}" hipdnn engine)
    set(_prefix "jitkc")
    if(_HKP_JITKC_READING_TEST_ENGINES)
        set(_prefix "test")
    endif()
    if(_json_error OR NOT _engine STREQUAL "${_prefix}:${_e_NAME}")
        message(FATAL_ERROR
            "${_where}: the descriptor ${_e_DESCRIPTOR} must name the engine ${_prefix}:${_e_NAME} "
            "(hipdnn.engine); it names '${_engine}'")
    endif()
    if(_e_BUNDLES AND NOT _e_CATEGORIES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine BUNDLES needs CATEGORIES (a test-categories YAML)")
    endif()
    if(_e_CATEGORIES AND NOT _e_BUNDLES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine CATEGORIES applies with BUNDLES only")
    endif()
    set(HKP_JITKC_ENGINE_DIR_${_e_NAME} "${CMAKE_CURRENT_LIST_DIR}" PARENT_SCOPE)

    if(_HKP_JITKC_READING_TEST_ENGINES)
        if(_e_BUNDLES OR _e_LANE_TOML OR _e_LANE_ENVIRONMENT)
            message(FATAL_ERROR
                "${_where}: a test-only engine gets no integration lane (BUNDLES, CATEGORIES, "
                "LANE_TOML and LANE_ENVIRONMENT are product-engine arguments)")
        endif()
        if(NOT _e_ARCHS STREQUAL "ALL")
            message(FATAL_ERROR "${_where}: a test-only engine compiles for ARCHS ALL")
        endif()
        set(HKP_JITKC_TEST_ENGINES ${HKP_JITKC_TEST_ENGINES} ${_e_NAME} PARENT_SCOPE)
        set(HKP_JITKC_TEST_FIXTURES ${HKP_JITKC_TEST_FIXTURES}
            "${_e_NAME}|${_descriptor}|${_e_AOT_SELECT}" PARENT_SCOPE)
        return()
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
    foreach(_file IN ITEMS CATEGORIES LANE_TOML)
        set(_path "")
        if(_e_${_file})
            get_filename_component(_path "${_e_${_file}}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
            if(NOT EXISTS "${_path}")
                message(FATAL_ERROR "${_where}: no ${_file} file ${_e_${_file}} (${_path})")
            endif()
        endif()
        set(HKP_JITKC_ENGINE_${_file}_${_e_NAME} "${_path}" PARENT_SCOPE)
    endforeach()
    set(HKP_JITKC_AOT_ENGINES ${HKP_JITKC_AOT_ENGINES}
        "${_e_NAME}|${_descriptor}|${_e_AOT_SELECT}|${_fields}|${_set}" PARENT_SCOPE)
    set(HKP_JITKC_ENGINES ${HKP_JITKC_ENGINES} ${_e_NAME} PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_BUNDLES_${_e_NAME} ${_e_BUNDLES} PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_LANE_ENVIRONMENT_${_e_NAME} ${_e_LANE_ENVIRONMENT} PARENT_SCOPE)
endfunction()

# hkp_jitkc_pack(PACK <Pack> SOURCES <file>... [INCLUDE_DIRECTORIES <dir>...])
#   Builds host code into the plugin and registers one pack. Call it only from an
#   hkp_engine.cmake; an engine family may call it once for all its engines.
#   PACK      [A-Z][A-Za-z0-9]*, unique. One of SOURCES defines, inside namespace
#             hip_kernel_provider::kernel_ingestor_engine and on a line of its own,
#                 JitkcEnginePack jitkcEnginePack<Pack>()
#             (JitkcEnginePacks.hpp): the pack's label, symbol registration and module-cache
#             reset, the dispatch symbols it registers, and the order rules its engines state.
#             The label is derived from PACK: jitkc:<pack lower-cased>; a test-only pack is
#             named Test<Name> and labelled test:<name lower-cased>. Every source of the pack
#             gets it as the string-literal definition HKP_JITKC_PACK_LABEL, which the pack
#             passes to jitkcFamilyPack() (JitkcFamilyPack.hpp); nothing spells it by hand.
#   SOURCES   .cpp files, absolute or relative to the hkp_engine.cmake. A source belongs to one
#             pack: configure fails when two packs list it. A family keeps one pack listing
#             every engine's sources and its <family>/common/*.cpp.
#   INCLUDE_DIRECTORIES  extra include directories for the plugin's sources (absolute or
#             relative to the hkp_engine.cmake).
function(hkp_jitkc_pack)
    cmake_parse_arguments(PARSE_ARGV 0 _p "" "PACK" "SOURCES;INCLUDE_DIRECTORIES")
    set(_where "${CMAKE_CURRENT_LIST_FILE}")
    if(NOT DEFINED _HKP_JITKC_READING_ENGINE_FILES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_pack is called only from an hkp_engine.cmake")
    endif()
    if(_p_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "${_where}: hkp_jitkc_pack: unknown arguments ${_p_UNPARSED_ARGUMENTS}")
    endif()
    if(NOT _p_PACK MATCHES "^[A-Z][A-Za-z0-9]*$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_pack PACK '${_p_PACK}' is not [A-Z][A-Za-z0-9]*")
    endif()
    if(_p_PACK IN_LIST HKP_JITKC_PACKS)
        message(FATAL_ERROR "${_where}: jitkc pack ${_p_PACK} is declared twice")
    endif()
    # The label is derived, never written: jitkc:<pack lower-cased>, or for a test-only pack
    # (Test<Name>) test:<name lower-cased>, matching its engines' `test:` prefix.
    if(_HKP_JITKC_READING_TEST_ENGINES)
        if(NOT _p_PACK MATCHES "^Test([A-Z][A-Za-z0-9]*)$")
            message(FATAL_ERROR "${_where}: a test-only pack is named Test<Name>; '${_p_PACK}' is not")
        endif()
        string(TOLOWER "test:${CMAKE_MATCH_1}" _label)
    elseif(_p_PACK MATCHES "^Test[A-Z]")
        message(FATAL_ERROR
            "${_where}: a product pack's name does not start with Test (test-only packs do): ${_p_PACK}")
    else()
        string(TOLOWER "jitkc:${_p_PACK}" _label)
    endif()
    if(NOT _p_SOURCES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_pack needs SOURCES")
    endif()
    set(_sources "")
    set(_defined FALSE)
    foreach(_source IN LISTS _p_SOURCES)
        get_filename_component(_path "${_source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
        if(NOT EXISTS "${_path}")
            message(FATAL_ERROR "${_where}: no source ${_source} (${_path})")
        endif()
        # A source in two packs would be compiled into the plugin twice (duplicate symbols at
        # link time, or two packs registering one engine's symbols).
        foreach(_other IN LISTS HKP_JITKC_PACKS)
            if(_path IN_LIST HKP_JITKC_PACK_SOURCES_${_other})
                message(FATAL_ERROR
                    "${_where}: ${_path} is listed in jitkc packs ${_other} "
                    "(${HKP_JITKC_PACK_FILE_${_other}}) and ${_p_PACK}; a source belongs to one "
                    "pack: one hkp_jitkc_pack() per family lists every engine's sources and the "
                    "family's common/ (docs/jitkc-engines.md)")
            endif()
        endforeach()
        file(STRINGS "${_path}" _defines REGEX "^JitkcEnginePack jitkcEnginePack${_p_PACK}\\(\\)$")
        if(_defines)
            set(_defined TRUE)
        endif()
        list(APPEND _sources "${_path}")
    endforeach()
    if(NOT _defined)
        message(FATAL_ERROR
            "${_where}: no source of pack ${_p_PACK} defines `JitkcEnginePack "
            "jitkcEnginePack${_p_PACK}()` (on a line of its own, inside namespace "
            "hip_kernel_provider::kernel_ingestor_engine)")
    endif()
    set(_includes "")
    foreach(_dir IN LISTS _p_INCLUDE_DIRECTORIES)
        get_filename_component(_path "${_dir}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
        list(APPEND _includes "${_path}")
    endforeach()
    set(HKP_JITKC_PACKS ${HKP_JITKC_PACKS} ${_p_PACK} PARENT_SCOPE)
    set(HKP_JITKC_PACK_SOURCES_${_p_PACK} ${_sources} PARENT_SCOPE)
    set(HKP_JITKC_PACK_INCLUDE_DIRS_${_p_PACK} ${_includes} PARENT_SCOPE)
    set(HKP_JITKC_PACK_FILE_${_p_PACK} "${_where}" PARENT_SCOPE)
    set(HKP_JITKC_PACK_LABEL_${_p_PACK} "${_label}" PARENT_SCOPE)
endfunction()

# _hkp_jitkc_read_engine_files()
#   A macro for hkp_add_jitkc_aot(): includes every product hkp_engine.cmake and, with
#   HIPKERNELPROVIDER_ENABLE_TESTS and HIPKERNELPROVIDER_JITKC_TESTS, every test-only one, each
#   set in path order, in the function's scope.
macro(_hkp_jitkc_read_engine_files)
    set(HKP_JITKC_ENGINES "")
    set(HKP_JITKC_TEST_ENGINES "")
    set(HKP_JITKC_AOT_ENGINES "")
    set(HKP_JITKC_TEST_FIXTURES "")
    set(HKP_JITKC_PACKS "")
    set(_HKP_JITKC_READING_ENGINE_FILES TRUE)
    set(_HKP_JITKC_READING_TEST_ENGINES FALSE)
    # GLOB_RECURSE with a plain file name finds that name at any depth below the directory.
    file(GLOB_RECURSE _hkp_engine_files CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/jitkc/hkp_engine.cmake")
    list(SORT _hkp_engine_files)
    foreach(_hkp_engine_file IN LISTS _hkp_engine_files)
        include("${_hkp_engine_file}")
    endforeach()
    if(HIPKERNELPROVIDER_ENABLE_TESTS AND HIPKERNELPROVIDER_JITKC_TESTS)
        set(_HKP_JITKC_READING_TEST_ENGINES TRUE)
        file(GLOB_RECURSE _hkp_engine_files CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/engines/jitkc/test/hkp_engine.cmake")
        list(SORT _hkp_engine_files)
        foreach(_hkp_engine_file IN LISTS _hkp_engine_files)
            include("${_hkp_engine_file}")
        endforeach()
    endif()
    unset(_HKP_JITKC_READING_ENGINE_FILES)
    unset(_HKP_JITKC_READING_TEST_ENGINES)
    # Label order, which is the order the packs register in; two packs whose names differ only
    # in case would share a label.
    set(_hkp_by_label "")
    foreach(_hkp_pack IN LISTS HKP_JITKC_PACKS)
        foreach(_hkp_other IN LISTS _hkp_by_label)
            if(_hkp_other MATCHES "^${HKP_JITKC_PACK_LABEL_${_hkp_pack}}\\|(.*)$")
                message(FATAL_ERROR
                    "jitkc packs ${CMAKE_MATCH_1} and ${_hkp_pack} share the label "
                    "${HKP_JITKC_PACK_LABEL_${_hkp_pack}} (${HKP_JITKC_PACK_FILE_${_hkp_pack}})")
            endif()
        endforeach()
        list(APPEND _hkp_by_label "${HKP_JITKC_PACK_LABEL_${_hkp_pack}}|${_hkp_pack}")
    endforeach()
    list(SORT _hkp_by_label)
    list(TRANSFORM _hkp_by_label REPLACE "^[^|]*\\|" "")
    set(HKP_JITKC_PACKS ${_hkp_by_label})
endmacro()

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

# hkp_add_jitkc_aot()
#   Reads the engine files, adds one jitkc catalog per product engine for the arches this
#   build, jitkc and the engine all have, and sets the variables the header of this file
#   lists in the caller's scope.
# cmake-lint: disable=R0915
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
        list(GET _fields 2 _select)
        list(GET _fields 3 _artifact_fields)
        list(GET _fields 4 _set)

        _hkp_jitkc_engine_archs(_archs "${_selected}" "${_set}")
        set(HKP_JITKC_AOT_ARCHS_${_name} "${_archs}" PARENT_SCOPE)
        if(NOT _archs)
            message(STATUS
                "hkp: jitkc:${_name} has no catalog; none of this build's arches "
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
    set(HKP_JITKC_ENGINES "${HKP_JITKC_ENGINES}" PARENT_SCOPE)
    foreach(_name IN LISTS HKP_JITKC_ENGINES)
        foreach(_field IN ITEMS BUNDLES CATEGORIES LANE_TOML LANE_ENVIRONMENT)
            set(HKP_JITKC_ENGINE_${_field}_${_name} "${HKP_JITKC_ENGINE_${_field}_${_name}}" PARENT_SCOPE)
        endforeach()
    endforeach()
    set(HKP_JITKC_TEST_ENGINES "${HKP_JITKC_TEST_ENGINES}" PARENT_SCOPE)
    foreach(_name IN LISTS HKP_JITKC_ENGINES HKP_JITKC_TEST_ENGINES)
        set(HKP_JITKC_ENGINE_DIR_${_name} "${HKP_JITKC_ENGINE_DIR_${_name}}" PARENT_SCOPE)
    endforeach()
    set(HKP_JITKC_TEST_FIXTURES "${HKP_JITKC_TEST_FIXTURES}" PARENT_SCOPE)
    set(HKP_JITKC_PACKS "${HKP_JITKC_PACKS}" PARENT_SCOPE)
    foreach(_pack IN LISTS HKP_JITKC_PACKS)
        set(HKP_JITKC_PACK_SOURCES_${_pack} "${HKP_JITKC_PACK_SOURCES_${_pack}}" PARENT_SCOPE)
        set(HKP_JITKC_PACK_INCLUDE_DIRS_${_pack} "${HKP_JITKC_PACK_INCLUDE_DIRS_${_pack}}" PARENT_SCOPE)
        set(HKP_JITKC_PACK_LABEL_${_pack} "${HKP_JITKC_PACK_LABEL_${_pack}}" PARENT_SCOPE)
    endforeach()
    list(LENGTH HKP_JITKC_ENGINES _engines)
    list(LENGTH HKP_JITKC_TEST_FIXTURES _test_engines)
    list(LENGTH HKP_JITKC_PACKS _packs)
    message(STATUS
        "hkp: jitkc engines: ${_engines} product, ${_test_engines} test-only; ${_packs} pack(s)")
endfunction()

# hkp_add_jitkc_test_fixtures()
#   Call it after hkp_add_jitkc_aot(). With HIPKERNELPROVIDER_ENABLE_TESTS and
#   HIPKERNELPROVIDER_JITKC_TESTS, adds one catalog per test-only engine
#   (HKP_JITKC_TEST_FIXTURES) for the arches this build and jitkc both have. They are packed
#   into a test root of their own (HkpPackaging.cmake, `jitkc_fixtures`) that no Container
#   loads; the unit binary reads the packed tree. Nothing ships them. Sets in the caller's
#   scope (all empty without those options):
#     HKP_TEST_JITKC_EXTRA_ROOTS     `jitkc/<name>=<dir>` per fixture
#     HKP_TEST_JITKC_EXTRA_DEPENDS   each fixture's manifest and target
#     HKP_JITKC_FIXTURE_ARCHS_<name> the arches each fixture compiled for
function(hkp_add_jitkc_test_fixtures)
    set(_roots "")
    set(_depends "")
    set(_archs "")
    if(HIPKERNELPROVIDER_ENABLE_TESTS AND HIPKERNELPROVIDER_JITKC_TESTS)
        hkp_selected_arches(_selected _selected_source)
        _hkp_jitkc_engine_archs(_archs "${_selected}" ALL)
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
            DESCRIPTOR "${_descriptor}"
            ARCHS ${_archs}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT ${_select}
            ${_aot_args})
        message(STATUS "hkp: jitkc test-only engine ${_name}: fixture catalog for ${_archs}")
        list(APPEND _roots "jitkc/${_name}=${_out}")
        list(APPEND _depends "${_manifest}" ${_target})
    endforeach()
    set(HKP_TEST_JITKC_EXTRA_ROOTS "${_roots}" PARENT_SCOPE)
    set(HKP_TEST_JITKC_EXTRA_DEPENDS "${_depends}" PARENT_SCOPE)
endfunction()

# hkp_jitkc_engine_test_definitions(<target>)
#   Call it after hkp_add_jitkc_test_fixtures(), on every test binary that compiles jitkc engine
#   tests (src/tests/engines/jitkc/<family>/...). Adds to <target> one set of compile definitions
#   per registered engine, product and test-only, so no engine's tests hand-write a path or an
#   arch list. <NAME> is the engine's NAME upper-cased (a C identifier: NAME is [a-z0-9_]+):
#     HKP_JITKC_ENGINES_DIR            the product engine tree root, src/engines/jitkc
#     HKP_JITKC_ENGINE_DIR_<NAME>      the directory of the engine's hkp_engine.cmake
#     HKP_JITKC_AOT_ARCHS_<NAME>       the arches its catalog compiled for, comma-separated
#                                      (empty when none): a product engine's
#                                      HKP_JITKC_AOT_ARCHS_<name>, a test-only engine's
#                                      HKP_JITKC_FIXTURE_ARCHS_<name>
#   All are string literals.
function(hkp_jitkc_engine_test_definitions target)
    get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/engines/jitkc" ABSOLUTE)
    set(_definitions "HKP_JITKC_ENGINES_DIR=\"${_root}\"")
    foreach(_name IN LISTS HKP_JITKC_ENGINES HKP_JITKC_TEST_ENGINES)
        string(TOUPPER "${_name}" _upper)
        string(MAKE_C_IDENTIFIER "${_upper}" _upper)
        if(_name IN_LIST HKP_JITKC_TEST_ENGINES)
            set(_archs "${HKP_JITKC_FIXTURE_ARCHS_${_name}}")
        else()
            set(_archs "${HKP_JITKC_AOT_ARCHS_${_name}}")
        endif()
        string(REPLACE ";" "," _archs "${_archs}")
        list(APPEND _definitions
            "HKP_JITKC_ENGINE_DIR_${_upper}=\"${HKP_JITKC_ENGINE_DIR_${_name}}\""
            "HKP_JITKC_AOT_ARCHS_${_upper}=\"${_archs}\"")
    endforeach()
    target_compile_definitions(${target} PRIVATE ${_definitions})
endfunction()

# hkp_add_jitkc_kernel_trees()
#   Call it from the provider's top-level CMakeLists.txt, after add_subdirectory(jitkc). With
#   HIPKERNELPROVIDER_JITKC_TESTS (the option that builds jitkc's own tests), adds every
#   src/tests/engines/jitkc/<family>/kernel_trees/CMakeLists.txt (paths sorted) with
#   add_subdirectory, so a family's kernel-tree tests (its kernels/ tested like any external
#   kernel tree, through the jitkc package interface) need no shared file edited. Each tree
#   builds in <build>/jitkc_kernel_trees/<family> and sees the variables find_package(jitkc)
#   would set (JITKC_TOOLS_DIR, JITKC_ROOT, JITKC_ROCM_PATH; the functions and targets are
#   global already) plus HKP_JITKC_ENGINES_DIR, the product engine tree root.
function(hkp_add_jitkc_kernel_trees)
    if(NOT HIPKERNELPROVIDER_JITKC_TESTS)
        return()
    endif()
    if(NOT TARGET jitkc_cli)
        message(FATAL_ERROR "hkp_add_jitkc_kernel_trees: call it after add_subdirectory(jitkc)")
    endif()
    file(GLOB _trees CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/engines/jitkc/*/kernel_trees/CMakeLists.txt")
    list(SORT _trees)
    if(NOT _trees)
        return()
    endif()
    set(JITKC_TOOLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/tools")
    get_target_property(JITKC_ROOT jitkc_cli BINARY_DIR)
    set(JITKC_ROCM_PATH "${ROCM_PATH}")
    set(HKP_JITKC_ENGINES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/jitkc")
    foreach(_tree IN LISTS _trees)
        get_filename_component(_dir "${_tree}" DIRECTORY)
        get_filename_component(_family_dir "${_dir}" DIRECTORY)
        get_filename_component(_family "${_family_dir}" NAME)
        add_subdirectory("${_dir}" "${PROJECT_BINARY_DIR}/jitkc_kernel_trees/${_family}")
        message(STATUS "hkp: jitkc kernel-tree tests of ${_family}")
    endforeach()
endfunction()
