# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# ============================================================================
# jitkc in the hip kernel provider: every jitkc CMake function of the provider
# ============================================================================
# Used only with HIPKERNELPROVIDER_ENABLE_JITKC; the provider's CMakeLists.txt calls the two entry points, and no
# other CMake file of the provider names jitkc (src/tests/scripts/check_jitkc_isolation.py checks it). The provider
# uses jitkc as a package only: the jitkc:: targets, its CMake functions (jitkc_add_aot_catalog, jitkc_host_worker,
# jitkc_add_kernel_tests, ...) and the variables it exports (JITKC_TARGETS, JITKC_TOOLS_DIR, JITKC_KB_DIR,
# JITKC_ROOT, JITKC_ROCM_PATH, JITKC_TEST_KERNELS_DIR). add_subdirectory(jitkc) provides the package in this tree;
# find_package(jitkc) against an install provides the same interface.
#
#   hkp_jitkc_configure()   [macro] after the kernel-ingestor block (descriptor-packaging wired), before
#       add_subdirectory(src):
#       - adds the jitkc package (its own tests with HIPKERNELPROVIDER_JITKC_TESTS);
#       - reads every engine's hkp_engine.cmake (src/engines/jitkc/<family>/.../hkp_engine.cmake, paths sorted);
#       - compiles each engine's catalog at build time for the arches this build, jitkc and the engine share
#         (jitkc_add_aot_catalog), an RDNA arch as its plugin SDK generic target (_hkp_jitkc_catalog_targets);
#       - stages each catalog into the product arch content root after the product pack (_hkp_jitkc_stage);
#       - adds every family's kernel-tree tests (src/tests/engines/jitkc/<family>/kernel_trees/);
#       - registers hkp_jitkc_register_lanes() as a lane registrar that src/CMakeLists.txt calls.
#   hkp_jitkc_attach()      after add_subdirectory(src):
#       - builds the adapter (src/engines/jitkc/adapter/) and every pack's host code into hip_kernel_provider_impl,
#         links jitkc::client and generates JitkcEnginePacks.inc;
#       - stages jitkc-worker beside the plugin and installs it there (jitkc_host_worker);
#       - adds the jitkc tests (src/tests/engines/jitkc/**/Test*.cpp) to hip_kernel_provider_tests with their
#         definitions, and their CTest prerequisites (_hkp_jitkc_add_tests).
#
# An engine declares itself in an hkp_engine.cmake of its own directory (docs/jitkc-engines.md): hkp_jitkc_engine()
# once per descriptor it ships, and hkp_jitkc_pack() for the host code it builds into the plugin (a family may share
# one pack). Adding an engine edits no shared file.
#
# Variables hkp_jitkc_configure() sets in the provider's scope (src/ inherits them):
#   HKP_JITKC_ENGINES                the engines, in registration order
#   HKP_JITKC_ENGINE_DIR_<name>      the directory of each engine's hkp_engine.cmake
#   HKP_JITKC_AOT_ARCHS_<name>       the arches each engine's catalog is staged for (empty when none)
#   HKP_JITKC_ENGINE_BUNDLES_<name>, HKP_JITKC_ENGINE_CATEGORIES_<name>, HKP_JITKC_ENGINE_LANE_TOML_<name>,
#   HKP_JITKC_ENGINE_LANE_ENVIRONMENT_<name>   each engine's integration lane (hkp_jitkc_register_lanes)
#   HKP_JITKC_PACKS                  every pack, in label order; HKP_JITKC_PACK_SOURCES_<Pack>,
#                                    HKP_JITKC_PACK_INCLUDE_DIRS_<Pack> its host code, HKP_JITKC_PACK_LABEL_<Pack>
#                                    its label
#   HKP_JITKC_STAGE_TARGETS          the staging targets, one per engine with a catalog
# ============================================================================

include_guard(GLOBAL)

# hkp_jitkc_engine(NAME <name> DESCRIPTOR <path> AOT_SELECT <none|defaults|all>
#                  [ARTIFACT_FIELDS <ON|OFF>] ARCHS <ALL|<arch>...>
#                  [BUNDLES <bundle>... CATEGORIES <yaml>]
#                  [LANE_TOML <file>] [LANE_ENVIRONMENT <VAR=value>...])
#   Declares one jitkc engine. Call it only from an hkp_engine.cmake.
#   NAME         [a-z0-9_]+, unique among all engines. The descriptor's `hipdnn.engine` must be `jitkc:<NAME>`.
#   DESCRIPTOR   the engine's jitkc descriptor (.jitkcd.json): absolute, or relative to the hkp_engine.cmake.
#   AOT_SELECT   none: JIT UKDs only (compiled at plan build; nothing compiled at build time, nothing to verify).
#                defaults / all: prebuilt objects of the vectors whose tuning knobs are at their defaults / of every
#                shipped vector, the rest as JIT UKDs (jitkc_add_aot_catalog).
#   ARTIFACT_FIELDS  with prebuilt objects only (default ON): their UKDs carry jitkc_artifact and jitkc_descriptor, so
#                the adapter can JIT-compile the same vector for a fused plan or another target.
#   ARCHS        the engine's own arch set; ALL is every arch jitkc and the build have.
#   BUNDLES      the integration test bundles its engine-pinned lanes run (RMSNorm, ...), one lane per arch it
#                compiled for. Without BUNDLES the engine gets no lane.
#   CATEGORIES   with BUNDLES: the lanes' test-categories YAML (absolute, or relative to the hkp_engine.cmake). Each
#                lane gets a copy that keeps only the engine's bundles.
#   LANE_TOML    optional: a TOML fragment appended to each of its lanes' configuration (tolerance tables, test
#                skips), relative to the hkp_engine.cmake or absolute.
#   LANE_ENVIRONMENT  optional: VAR=value entries added to its lanes' environment.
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
    if(_e_NAME IN_LIST HKP_JITKC_ENGINES)
        message(FATAL_ERROR "${_where}: jitkc engine ${_e_NAME} is declared twice")
    endif()
    if(NOT _e_AOT_SELECT MATCHES "^(none|defaults|all)$")
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine AOT_SELECT is none, defaults or all")
    endif()
    if(DEFINED _e_ARTIFACT_FIELDS AND _e_AOT_SELECT STREQUAL "none")
        message(FATAL_ERROR "${_where}: ARTIFACT_FIELDS applies to prebuilt objects only (AOT_SELECT none)")
    endif()
    get_filename_component(_descriptor "${_e_DESCRIPTOR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_LIST_DIR}")
    if(NOT EXISTS "${_descriptor}")
        message(FATAL_ERROR "${_where}: no descriptor ${_e_DESCRIPTOR} (${_descriptor})")
    endif()
    file(READ "${_descriptor}" _json)
    string(JSON _engine ERROR_VARIABLE _json_error GET "${_json}" hipdnn engine)
    if(_json_error OR NOT _engine STREQUAL "jitkc:${_e_NAME}")
        message(FATAL_ERROR
            "${_where}: the descriptor ${_e_DESCRIPTOR} must name the engine jitkc:${_e_NAME} "
            "(hipdnn.engine); it names '${_engine}'")
    endif()
    if(_e_BUNDLES AND NOT _e_CATEGORIES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine BUNDLES needs CATEGORIES (a test-categories YAML)")
    endif()
    if(_e_CATEGORIES AND NOT _e_BUNDLES)
        message(FATAL_ERROR "${_where}: hkp_jitkc_engine CATEGORIES applies with BUNDLES only")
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
    set(HKP_JITKC_ENGINE_DIR_${_e_NAME} "${CMAKE_CURRENT_LIST_DIR}" PARENT_SCOPE)
    set(HKP_JITKC_AOT_ENGINES ${HKP_JITKC_AOT_ENGINES}
        "${_e_NAME}|${_descriptor}|${_e_AOT_SELECT}|${_fields}|${_set}" PARENT_SCOPE)
    set(HKP_JITKC_ENGINES ${HKP_JITKC_ENGINES} ${_e_NAME} PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_BUNDLES_${_e_NAME} ${_e_BUNDLES} PARENT_SCOPE)
    set(HKP_JITKC_ENGINE_LANE_ENVIRONMENT_${_e_NAME} ${_e_LANE_ENVIRONMENT} PARENT_SCOPE)
endfunction()

# hkp_jitkc_pack(PACK <Pack> SOURCES <file>... [INCLUDE_DIRECTORIES <dir>...])
#   Builds host code into the plugin and registers one pack. Call it only from an hkp_engine.cmake; an engine family
#   may call it once for all its engines.
#   PACK      [A-Z][A-Za-z0-9]*, unique. One of SOURCES defines, inside namespace
#             hip_kernel_provider::kernel_ingestor_engine and on a line of its own,
#                 JitkcEnginePack jitkcEnginePack<Pack>()
#             (src/engines/jitkc/adapter/JitkcEnginePacks.hpp): the pack's label, symbol registration and module-cache
#             reset, and the dispatch symbols it registers. The label is jitkc:<pack lower-cased>; every source of
#             the pack gets it as the string-literal definition HKP_JITKC_PACK_LABEL, which the pack passes to
#             jitkcFamilyPack() (JitkcFamilyPack.hpp); nothing spells it by hand.
#   SOURCES   .cpp files, absolute or relative to the hkp_engine.cmake. A source belongs to one pack: configure fails
#             when two packs list it. A family keeps one pack listing every engine's sources and its common/*.cpp.
#   INCLUDE_DIRECTORIES  extra include directories for the plugin's sources (absolute or relative to the
#             hkp_engine.cmake).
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
    string(TOLOWER "jitkc:${_p_PACK}" _label)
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
        # A source in two packs would be compiled into the plugin twice (duplicate symbols at link time, or two
        # packs registering one engine's symbols).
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
#   Includes every hkp_engine.cmake under src/engines/jitkc in path order, in the caller's scope, and sorts the packs
#   by label (the order they register in).
macro(_hkp_jitkc_read_engine_files)
    set(HKP_JITKC_ENGINES "")
    set(HKP_JITKC_AOT_ENGINES "")
    set(HKP_JITKC_PACKS "")
    set(_HKP_JITKC_READING_ENGINE_FILES TRUE)
    # GLOB_RECURSE with a plain file name finds that name at any depth below the directory.
    file(GLOB_RECURSE _hkp_engine_files CONFIGURE_DEPENDS
        "${HIPKERNELPROVIDER_SOURCE_DIR}/src/engines/jitkc/hkp_engine.cmake")
    list(SORT _hkp_engine_files)
    foreach(_hkp_engine_file IN LISTS _hkp_engine_files)
        include("${_hkp_engine_file}")
    endforeach()
    unset(_HKP_JITKC_READING_ENGINE_FILES)
    # Two packs whose names differ only in case would share a label.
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

# _hkp_jitkc_catalog_targets(<out_var> <processors> <name of the engine's arch set variable, or ALL>)
#   The targets an engine's catalog compiles for. An RDNA processor that is a member of a generic target in the
#   plugin SDK's table (HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON) becomes that generic target, when jitkc compiles
#   for it (JITKC_TARGETS) and the engine's set admits it (ALL, or the set lists it); one object then serves every
#   member, and staging places it in each member's shard. Every other processor stays itself: CDNA is compiled per
#   processor, and an engine that lists an RDNA processor but not its generic target gets a processor-specific
#   catalog. Order follows <processors>; each target appears once.
function(_hkp_jitkc_catalog_targets out_var processors set_name)
    file(READ "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}" _table)
    string(JSON _generics GET "${_table}" generics)
    string(JSON _count LENGTH "${_generics}")
    set(_targets "")
    foreach(_processor IN LISTS processors)
        set(_target "${_processor}")
        if(_processor MATCHES "^gfx1[0-9]" AND _count GREATER 0)
            math(EXPR _last "${_count} - 1")
            # cmake-lint: disable=E1120
            foreach(_i RANGE ${_last})
                string(JSON _generic MEMBER "${_generics}" ${_i})
                if(NOT _generic IN_LIST JITKC_TARGETS
                   OR NOT (set_name STREQUAL "ALL" OR _generic IN_LIST ${set_name}))
                    continue()
                endif()
                string(JSON _members GET "${_generics}" "${_generic}")
                string(JSON _n LENGTH "${_members}")
                math(EXPR _n_last "${_n} - 1")
                # cmake-lint: disable=E1120
                foreach(_j RANGE ${_n_last})
                    string(JSON _member GET "${_members}" ${_j})
                    if(_member STREQUAL _processor)
                        set(_target "${_generic}")
                    endif()
                endforeach()
            endforeach()
        endif()
        if(NOT _target IN_LIST _targets)
            list(APPEND _targets "${_target}")
        endif()
    endforeach()
    set(${out_var} "${_targets}" PARENT_SCOPE)
endfunction()

# _hkp_jitkc_stage(<name> <archs> <catalog dir> <catalog manifest> <catalog target>)
#   Stages one engine's catalog into the product arch content root (src/engines/jitkc/tools/hkp_jitkc_stage.py): its
#   prebuilt objects packed by the descriptor packer as develop ships it (archive group jitkc_<name>), its JIT KDPs
#   and descriptor bundle beside them. The product pack wipes that root, so the step depends on the product pack's
#   stamp and reruns after every product repack. Its own stamp and the record of what it staged live outside the
#   root, which installs as it is. Appends the step's target to HKP_JITKC_STAGE_TARGETS in the caller's scope.
function(_hkp_jitkc_stage name archs catalog manifest catalog_target)
    get_property(_product_stamp GLOBAL PROPERTY HKP_PACK_STAMP_product)
    get_property(_content_root GLOBAL PROPERTY HKP_PACK_OUT_ROOT_product)
    if(NOT _product_stamp OR NOT _content_root)
        message(FATAL_ERROR "hkp: jitkc:${name} is staged into the product root, which this build does not pack")
    endif()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    hkp_resolve_kpack(_kpack_dir "${Python3_EXECUTABLE}")
    get_filename_component(_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    set(_packaging "${HIPKERNELPROVIDER_SOURCE_DIR}/descriptor-packaging")
    set(_pack_tool "${_packaging}/tools/hkp_pack.py")
    set(_script "${HIPKERNELPROVIDER_SOURCE_DIR}/src/engines/jitkc/tools/hkp_jitkc_stage.py")
    file(GLOB _packer_sources CONFIGURE_DEPENDS "${_packaging}/python/hkp_pack/*.py" "${_kpack_dir}/rocm_kpack/*.py")
    set(_work "${PROJECT_BINARY_DIR}/jitkc_stage/${name}")
    set(_stamp "${PROJECT_BINARY_DIR}/jitkc_stage/${name}.stamp")
    string(REPLACE ";" "," _arch_csv "${archs}")
    add_custom_command(
        OUTPUT "${_stamp}"
        COMMAND "${Python3_EXECUTABLE}" "${_script}"
                --catalog "${catalog}"
                --name ${name}
                --arches "${_arch_csv}"
                --work "${_work}"
                --content-root "${_content_root}"
                --record "${PROJECT_BINARY_DIR}/jitkc_stage/${name}.staged.txt"
                --stamp "${_stamp}"
                --python "${Python3_EXECUTABLE}"
                --pack-tool "${_pack_tool}"
                --generic-targets-json "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}"
                --
                --hip-compiler "${CMAKE_CXX_COMPILER}"
                --hip-path "${ROCM_PATH}"
                --hip-device-lib-path "${_compiler_dir}/../amdgcn/bitcode"
                --kpack-python-dir "${_kpack_dir}"
                --op-schema-registry "${HIPKERNELPROVIDER_OP_SCHEMA_REGISTRY}"
        DEPENDS "${_product_stamp}" "${manifest}" "${_script}" "${_pack_tool}" ${_packer_sources}
                "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}" ${catalog_target} hkp_packaging_product
        COMMENT "hkp: staging jitkc:${name} into the product root (${_arch_csv})"
        VERBATIM)
    add_custom_target(hkp_jitkc_stage_${name} ALL DEPENDS "${_stamp}"
                      COMMENT "hkp: jitkc:${name} staged into the product root")
    if(TARGET generate_hipdnn_op_schema_registry)
        add_dependencies(hkp_jitkc_stage_${name} generate_hipdnn_op_schema_registry)
    endif()
    set(HKP_JITKC_STAGE_TARGETS ${HKP_JITKC_STAGE_TARGETS} hkp_jitkc_stage_${name} PARENT_SCOPE)
endfunction()

# _hkp_jitkc_add_catalogs()
#   One catalog per engine for the arches this build, jitkc and the engine all have, each staged into the product
#   root; sets HKP_JITKC_AOT_ARCHS_<name> and HKP_JITKC_STAGE_TARGETS in the caller's scope.
function(_hkp_jitkc_add_catalogs)
    hkp_selected_arches(_selected _selected_source)
    set(HKP_JITKC_STAGE_TARGETS "")
    foreach(_entry IN LISTS HKP_JITKC_AOT_ENGINES)
        string(REPLACE "|" ";" _fields "${_entry}")
        list(GET _fields 0 _name)
        list(GET _fields 1 _descriptor)
        list(GET _fields 2 _select)
        list(GET _fields 3 _artifact_fields)
        list(GET _fields 4 _set)

        _hkp_jitkc_engine_archs(_archs "${_selected}" "${_set}")
        # The shards it is staged into (and its lanes and tests) are the processors; the catalog compiles for
        # their targets, an RDNA processor's generic target where the table has one.
        set(HKP_JITKC_AOT_ARCHS_${_name} "${_archs}" PARENT_SCOPE)
        if(NOT _archs)
            message(STATUS "hkp: jitkc:${_name} has no catalog; none of this build's arches (${_selected}) is one "
                           "it compiles for")
            continue()
        endif()
        set(_target "jitkc_aot_${_name}")
        set(_out "${PROJECT_BINARY_DIR}/jitkc_aot/${_name}")
        set(_manifest "${PROJECT_BINARY_DIR}/jitkc_aot_stamps/${_name}.manifest.json")
        set(_aot_args TEST_NAME "jitkc_aot_verify_${_name}" ARTIFACT_FIELDS ${_artifact_fields} VERIFY)
        if(_select STREQUAL "none")
            set(_aot_args "")
        endif()
        _hkp_jitkc_catalog_targets(_targets "${_archs}" "${_set}")
        jitkc_add_aot_catalog(
            NAME ${_target}
            DESCRIPTOR "${_descriptor}"
            ARCHS ${_targets}
            OUTPUT_DIR "${_out}"
            MANIFEST "${_manifest}"
            AOT_SELECT ${_select}
            ${_aot_args})
        _hkp_jitkc_stage(${_name} "${_archs}" "${_out}" "${_manifest}" ${_target})
        message(STATUS "hkp: jitkc:${_name} catalog (AOT_SELECT ${_select}) for ${_targets}, staged for ${_archs}")
    endforeach()
    set(HKP_JITKC_STAGE_TARGETS "${HKP_JITKC_STAGE_TARGETS}" PARENT_SCOPE)
endfunction()

# _hkp_jitkc_add_kernel_trees()
#   With HIPKERNELPROVIDER_JITKC_TESTS, adds every src/tests/engines/jitkc/<family>/kernel_trees/CMakeLists.txt
#   (paths sorted): a family's kernels tested like any kernel tree, through the jitkc package interface. Each tree
#   builds in <build>/jitkc_kernel_trees/<family> and sees HKP_JITKC_ENGINES_DIR, the engine tree root.
function(_hkp_jitkc_add_kernel_trees)
    if(NOT HIPKERNELPROVIDER_JITKC_TESTS)
        return()
    endif()
    file(GLOB _trees CONFIGURE_DEPENDS
        "${HIPKERNELPROVIDER_SOURCE_DIR}/src/tests/engines/jitkc/*/kernel_trees/CMakeLists.txt")
    list(SORT _trees)
    set(HKP_JITKC_ENGINES_DIR "${HIPKERNELPROVIDER_SOURCE_DIR}/src/engines/jitkc")
    foreach(_tree IN LISTS _trees)
        get_filename_component(_dir "${_tree}" DIRECTORY)
        get_filename_component(_family_dir "${_dir}" DIRECTORY)
        get_filename_component(_family "${_family_dir}" NAME)
        add_subdirectory("${_dir}" "${PROJECT_BINARY_DIR}/jitkc_kernel_trees/${_family}")
        message(STATUS "hkp: jitkc kernel-tree tests of ${_family}")
    endforeach()
endfunction()

# hkp_jitkc_configure()
#   A macro, so the variables the header lists land in the provider's scope, which src/ inherits.
macro(hkp_jitkc_configure)
    if(NOT HIPDNN_ENABLE_KERNEL_INGESTOR)
        message(FATAL_ERROR "HIPKERNELPROVIDER_ENABLE_JITKC needs HIPDNN_ENABLE_KERNEL_INGESTOR=ON")
    endif()
    set(HIPKERNELPROVIDER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    set(JITKC_BUILD_TESTS ${HIPKERNELPROVIDER_JITKC_TESTS} CACHE BOOL "" FORCE)
    # jitkc's GPU tests compile for and run on the first concrete arch this build targets that jitkc compiles for
    # (JITKC_HOST_ARCHS, an input of the jitkc package).
    hkp_selected_arches(JITKC_HOST_ARCHS _hkp_jitkc_arches_source)
    # SYSTEM, as hipDNN marks its other dependencies' targets: jitkc is a separate component whose own sources carry
    # its clang-tidy checks, so the provider's warnings and clang-tidy checks stop at its headers.
    add_subdirectory(jitkc SYSTEM)
    _hkp_jitkc_read_engine_files()
    _hkp_jitkc_add_catalogs()
    _hkp_jitkc_add_kernel_trees()
    # The engines' integration lanes are registered from src/CMakeLists.txt, before the census is finalized.
    set_property(GLOBAL APPEND PROPERTY HKP_LANE_REGISTRARS hkp_jitkc_register_lanes)
    list(LENGTH HKP_JITKC_ENGINES _hkp_jitkc_engine_count)
    list(LENGTH HKP_JITKC_PACKS _hkp_jitkc_pack_count)
    message(STATUS "hkp: jitkc engines: ${_hkp_jitkc_engine_count}; ${_hkp_jitkc_pack_count} pack(s)")
endmacro()

# _hkp_jitkc_stage_test_data()
#   The files the jitkc test cases read, copied into jitkc/ of the provider's test descriptor tree, which the
#   provider installs beside the test binary: jitkc's test kernels rownorm and vadd as test_kernels/<kernel>, from
#   the package (JITKC_TEST_KERNELS_DIR), and each engine's kernels/ directory, where it has one, as
#   engines/<engine>/kernels. The tests find them from their own binary (HKP_JITKC_TEST_DATA_RELDIR), so they read
#   the same files in the build tree and in an install, where no source tree is beside the binary. Adds the target
#   hkp_jitkc_test_data.
function(_hkp_jitkc_stage_test_data)
    set(_data "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/jitkc")
    set(_copies "")
    set(_inputs "")
    foreach(_kernel IN ITEMS rownorm vadd)
        file(GLOB _files CONFIGURE_DEPENDS "${JITKC_TEST_KERNELS_DIR}/${_kernel}/*")
        if(NOT _files)
            message(FATAL_ERROR "hkp: jitkc's test kernel ${_kernel} is missing from ${JITKC_TEST_KERNELS_DIR}")
        endif()
        list(APPEND _inputs ${_files})
        list(APPEND _copies COMMAND "${CMAKE_COMMAND}" -E copy_directory "${JITKC_TEST_KERNELS_DIR}/${_kernel}"
             "${_data}/test_kernels/${_kernel}")
    endforeach()
    foreach(_name IN LISTS HKP_JITKC_ENGINES)
        # Engines whose sources live elsewhere (several engines registered from one family directory) have no
        # kernels/ of their own; a test that reads an engine's kernels fails on the missing data.
        set(_kernels "${HKP_JITKC_ENGINE_DIR_${_name}}/kernels")
        if(NOT IS_DIRECTORY "${_kernels}")
            continue()
        endif()
        file(GLOB_RECURSE _files CONFIGURE_DEPENDS "${_kernels}/*")
        list(APPEND _inputs ${_files})
        list(APPEND _copies COMMAND "${CMAKE_COMMAND}" -E copy_directory "${_kernels}" "${_data}/engines/${_name}/kernels")
    endforeach()
    # The stamp lives outside the tree that installs.
    set(_stamp "${PROJECT_BINARY_DIR}/jitkc_test_data.stamp")
    add_custom_command(
        OUTPUT "${_stamp}"
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${_data}"
        ${_copies}
        COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
        DEPENDS ${_inputs}
        COMMENT "hkp: staging the jitkc test data into ${_data}"
        VERBATIM)
    add_custom_target(hkp_jitkc_test_data DEPENDS "${_stamp}" COMMENT "hkp: jitkc test data staged")
endfunction()

# _hkp_jitkc_add_tests()
#   The jitkc tests of hip_kernel_provider_tests: every Test*.cpp and JitkcTestEnvironment.cpp under
#   src/tests/engines/jitkc, the engines' definitions (_hkp_jitkc_engine_test_definitions), and their CTest
#   prerequisites. The tests also run in the provider's category suites; the CTest entries here carry the
#   prerequisites (FIXTURES_REQUIRED), which a category suite cannot:
#     hkp_jitkc_prerequisite_worker   fixture hkp_jitkc_worker  jitkc-worker beside the plugin compiles a kernel
#     hkp_jitkc_prerequisite_gpu      fixture hkp_jitkc_gpu     a usable GPU
#     hkp_jitkc_host_tests            the host cases (labels quick, jitkc, nogpu), require hkp_jitkc_worker
#     hkp_jitkc_device_tests          the Standard/ device cases (labels standard, jitkc, gpu), require both
function(_hkp_jitkc_add_tests)
    set(_tests "${HIPKERNELPROVIDER_SOURCE_DIR}/src/tests/engines/jitkc")
    file(GLOB_RECURSE _sources CONFIGURE_DEPENDS "${_tests}/Test*.cpp" "${_tests}/JitkcTestEnvironment.cpp")
    # Globbing ignores case on Windows, where Test*.cpp also finds the kernel trees' test_*.cpp programs
    # (jitkc_add_kernel_tests builds those); the regex keeps the case-sensitive match on every platform.
    list(FILTER _sources INCLUDE REGEX "/(Test[^/]*|JitkcTestEnvironment)\\.cpp$")
    list(SORT _sources)
    target_sources(hip_kernel_provider_tests PRIVATE ${_sources})
    _hkp_jitkc_engine_test_definitions(hip_kernel_provider_tests)
    # The offset from the test binary to the plugin engine directory, where jitkc-worker is staged
    # (JitkcTestEnvironment.cpp), and the offset to the test data the jitkc cases read (_hkp_jitkc_stage_test_data).
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}"
        HKP_JITKC_TEST_DATA_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/jitkc")
    _hkp_jitkc_stage_test_data()
    add_dependencies(hip_kernel_provider_tests hip_kernel_provider_jitkc_worker hkp_jitkc_test_data
                     ${HKP_JITKC_STAGE_TARGETS})

    # The environment the provider's own suites of this binary run with (src/tests publishes it to src/).
    get_directory_property(_environment DIRECTORY "${HIPKERNELPROVIDER_SOURCE_DIR}/src"
                           DEFINITION hip_kernel_provider_tests_TEST_ENVIRONMENT)
    set(_binary $<TARGET_FILE:hip_kernel_provider_tests>)
    set(_device "Standard/*Jitkc*OnDevice*")
    add_test(NAME hkp_jitkc_prerequisite_worker
             COMMAND ${_binary} --gtest_filter=TestJitkcPrerequisites.WorkerCompilesBesideThePlugin)
    # The GPU prerequisite is DISABLED_ in gtest, so whole-binary runs and the category suites, which also run on
    # runners without a GPU, leave it out; this gpu-labelled entry opts in. A filter matching no test exits 0, so
    # the entry requires gtest's line for exactly one passed test.
    add_test(NAME hkp_jitkc_prerequisite_gpu
             COMMAND ${_binary} --gtest_also_run_disabled_tests
                     --gtest_filter=TestGpuJitkcPrerequisites.DISABLED_ADeviceIsUsable)
    add_test(NAME hkp_jitkc_host_tests
             COMMAND ${_binary} "--gtest_filter=*Jitkc*:-${_device}:*JitkcPrerequisites.*")
    add_test(NAME hkp_jitkc_device_tests COMMAND ${_binary} "--gtest_filter=${_device}")
    set(_all hkp_jitkc_prerequisite_worker hkp_jitkc_prerequisite_gpu hkp_jitkc_host_tests hkp_jitkc_device_tests)
    set_tests_properties(${_all} PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:hip_kernel_provider_tests>"
                         TIMEOUT 1800)
    if(_environment)
        set_tests_properties(${_all} PROPERTIES ENVIRONMENT "${_environment}")
    endif()
    set_tests_properties(hkp_jitkc_prerequisite_worker PROPERTIES FIXTURES_SETUP hkp_jitkc_worker
                         LABELS "quick;jitkc;nogpu;prerequisite")
    set_tests_properties(hkp_jitkc_prerequisite_gpu PROPERTIES FIXTURES_SETUP hkp_jitkc_gpu
                         LABELS "standard;jitkc;gpu;prerequisite"
                         PASS_REGULAR_EXPRESSION "\\[  PASSED  \\] 1 test\\.")
    set_tests_properties(hkp_jitkc_host_tests PROPERTIES FIXTURES_REQUIRED hkp_jitkc_worker
                         LABELS "quick;jitkc;nogpu")
    set_tests_properties(hkp_jitkc_device_tests PROPERTIES FIXTURES_REQUIRED "hkp_jitkc_worker;hkp_jitkc_gpu"
                         LABELS "standard;jitkc;gpu")
endfunction()

# _hkp_jitkc_engine_test_definitions(<target>)
#   One set of compile definitions per engine, so no engine's tests hand-write a path or an arch list. <NAME> is the
#   engine's NAME upper-cased (a C identifier: NAME is [a-z0-9_]+). All are string literals:
#     HKP_JITKC_ENGINES_DIR            the engine tree root, src/engines/jitkc
#     HKP_JITKC_ENGINE_DIR_<NAME>      the directory of the engine's hkp_engine.cmake
#     HKP_JITKC_AOT_ARCHS_<NAME>       the arches its catalog compiled for, comma-separated (empty when none)
function(_hkp_jitkc_engine_test_definitions target)
    set(_definitions "HKP_JITKC_ENGINES_DIR=\"${HIPKERNELPROVIDER_SOURCE_DIR}/src/engines/jitkc\"")
    foreach(_name IN LISTS HKP_JITKC_ENGINES)
        string(TOUPPER "${_name}" _upper)
        string(MAKE_C_IDENTIFIER "${_upper}" _upper)
        string(REPLACE ";" "," _archs "${HKP_JITKC_AOT_ARCHS_${_name}}")
        list(APPEND _definitions
            "HKP_JITKC_ENGINE_DIR_${_upper}=\"${HKP_JITKC_ENGINE_DIR_${_name}}\""
            "HKP_JITKC_AOT_ARCHS_${_upper}=\"${_archs}\"")
    endforeach()
    target_compile_definitions(${target} PRIVATE ${_definitions})
endfunction()

# hkp_jitkc_attach()
function(hkp_jitkc_attach)
    set(_adapter "${HIPKERNELPROVIDER_SOURCE_DIR}/src/engines/jitkc/adapter")
    # Kernels shipped prebuilt or compiled at plan build from descriptor and kernel files.
    target_sources(hip_kernel_provider_impl PRIVATE "${_adapter}/JitkcKernelCode.cpp" "${_adapter}/JitkcEnginePacks.cpp")
    # The packs' host code builds into the same library. JitkcEnginePacks.inc, generated here with one
    # HKP_JITKC_ENGINE_PACK(<Pack>, "<label>") line per pack, lists them for the pack table (IngestorPacks.cpp),
    # JitkcEnginePacks.cpp and the tests. Each pack's sources get its label as HKP_JITKC_PACK_LABEL. Nothing is
    # checked in; with no engine the list is empty.
    set(_packs_inc "")
    foreach(_pack IN LISTS HKP_JITKC_PACKS)
        string(APPEND _packs_inc "HKP_JITKC_ENGINE_PACK(${_pack}, \"${HKP_JITKC_PACK_LABEL_${_pack}}\")\n")
        target_sources(hip_kernel_provider_impl PRIVATE ${HKP_JITKC_PACK_SOURCES_${_pack}})
        set_property(SOURCE ${HKP_JITKC_PACK_SOURCES_${_pack}}
            TARGET_DIRECTORY hip_kernel_provider_impl APPEND PROPERTY
            COMPILE_DEFINITIONS "HKP_JITKC_PACK_LABEL=\"${HKP_JITKC_PACK_LABEL_${_pack}}\"")
        if(HKP_JITKC_PACK_INCLUDE_DIRS_${_pack})
            target_include_directories(hip_kernel_provider_impl PUBLIC ${HKP_JITKC_PACK_INCLUDE_DIRS_${_pack}})
        endif()
    endforeach()
    set(_generated "${PROJECT_BINARY_DIR}/jitkc_generated")
    # Written through a copy, so an unchanged list leaves the file (and its users) untouched.
    file(WRITE "${_generated}/JitkcEnginePacks.inc.in" "${_packs_inc}")
    configure_file("${_generated}/JitkcEnginePacks.inc.in" "${_generated}/JitkcEnginePacks.inc" COPYONLY)
    # PUBLIC: the tests include JitkcEnginePacks.hpp and read HIPDNN_ENGINE_JITKC too.
    target_include_directories(hip_kernel_provider_impl PUBLIC "${_generated}")
    target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENGINE_JITKC=1)
    target_link_libraries(hip_kernel_provider_impl PUBLIC jitkc::client)
    # The plugin is built from $<TARGET_OBJECTS:hip_kernel_provider_impl>, which carries no link dependencies, so
    # the client is linked onto the plugin itself. It links no LLVM: every compile runs in jitkc-worker, beside the
    # plugin.
    target_link_libraries(hip_kernel_provider PRIVATE jitkc::client)
    jitkc_host_worker(TARGET hip_kernel_provider
                      BUILD_DIR "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}"
                      INSTALL_DIR "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}")
    # The plugin's own tests and its census read the staged product root.
    foreach(_stage IN LISTS HKP_JITKC_STAGE_TARGETS)
        add_dependencies(hip_kernel_provider ${_stage})
    endforeach()
    if(TARGET hip_kernel_provider_tests)
        _hkp_jitkc_add_tests()
    endif()
    # The isolation lint (also a pre-commit hook): jitkc only behind its gate, and only as a package.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME hkp_jitkc_isolation
             COMMAND "${Python3_EXECUTABLE}" "${HIPKERNELPROVIDER_SOURCE_DIR}/src/tests/scripts/check_jitkc_isolation.py")
    set_tests_properties(hkp_jitkc_isolation PROPERTIES LABELS "quick;jitkc;nogpu" TIMEOUT 120)
    # The staging step's logic (src/engines/jitkc/tools/hkp_jitkc_stage.py), with a stub in place of the packer.
    add_test(NAME hkp_jitkc_stage_tests
             COMMAND "${Python3_EXECUTABLE}" -I
                     "${HIPKERNELPROVIDER_SOURCE_DIR}/src/tests/engines/jitkc/tools/test_hkp_jitkc_stage.py")
    set_tests_properties(hkp_jitkc_stage_tests PROPERTIES LABELS "quick;jitkc;nogpu" TIMEOUT 300)
endfunction()

# _hkp_jitkc_lane_categories_yaml(<out_var> <name> <source yaml> <bundle>...)
#   A lane's category suites take their GTest patterns from the categories YAML, not from the lane's GTEST_FILTER,
#   so each lane gets its own copy of the engine's CATEGORIES YAML keeping only its bundles' patterns.
function(_hkp_jitkc_lane_categories_yaml out_var name source_yaml)
    set(_bundles ${ARGN})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_yaml}")
    file(STRINGS "${source_yaml}" _lines ENCODING UTF-8)
    get_filename_component(_source_name "${source_yaml}" NAME)
    set(_text "# Generated by cmake/HkpJitkc.cmake from ${_source_name}: jitkc:${name}'s bundles only.\n")
    foreach(_line IN LISTS _lines)
        if(_line MATCHES "^ *- \"(quick|standard|comprehensive|full|\\*)_([A-Za-z0-9]+)_\\*\\.\\*\"$")
            if(NOT CMAKE_MATCH_2 IN_LIST _bundles)
                continue()
            endif()
        endif()
        string(APPEND _text "${_line}\n")
    endforeach()
    set(_yaml "${CMAKE_CURRENT_BINARY_DIR}/jitkc_integration/jitkc_${name}_categories.yaml")
    # Written beside, then copied only when it changed, so a reconfigure keeps its timestamp.
    file(WRITE "${_yaml}.in" "${_text}")
    configure_file("${_yaml}.in" "${_yaml}" COPYONLY)
    set(${out_var} "${_yaml}" PARENT_SCOPE)
endfunction()

# hkp_jitkc_register_lanes()
#   A lane registrar (HKP_LANE_REGISTRARS): src/CMakeLists.txt calls it in its own scope, with the external
#   integration tests found or not, before the census is finalized. One engine-pinned lane per engine that declares
#   BUNDLES and arch its catalog compiled for, routed into that arch's census shard like the provider's other
#   engine-pinned lanes. The configure-time probe never sees the staged catalogs, so the arch lists come from the
#   catalog wiring. Each lane's TOML skips every other arch the engine compiled for, then appends the engine's
#   LANE_TOML. HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1 makes a missing or unrunnable jitkc-worker fail the case that
#   needs it instead of declining it, which a lane would report as a skip: a lane's category suites are generated,
#   so they carry no CTest prerequisite. Without the external integration tests (hipdnn_integration_tests) no lane
#   is registered, and configure says so.
function(hkp_jitkc_register_lanes)
    set(_engines "")
    foreach(_name IN LISTS HKP_JITKC_ENGINES)
        if(HKP_JITKC_ENGINE_BUNDLES_${_name} AND HKP_JITKC_AOT_ARCHS_${_name})
            list(APPEND _engines "${_name}")
        endif()
    endforeach()
    if(NOT _engines)
        return()
    endif()
    if(NOT TARGET hipdnn_integration_tests)
        message(STATUS "hkp: hipdnn_integration_tests not found - no lane for the jitkc engines ${_engines}")
        return()
    endif()
    set(_registered 0)
    foreach(_name IN LISTS _engines)
        set(_archs "${HKP_JITKC_AOT_ARCHS_${_name}}")
        set(_bundles ${HKP_JITKC_ENGINE_BUNDLES_${_name}})
        set(_toml_trailer "")
        if(HKP_JITKC_ENGINE_LANE_TOML_${_name})
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HKP_JITKC_ENGINE_LANE_TOML_${_name}}")
            file(READ "${HKP_JITKC_ENGINE_LANE_TOML_${_name}}" _toml_trailer)
            string(PREPEND _toml_trailer "\n")
        endif()
        set(_engine "jitkc:${_name}")
        string(REPLACE "_" "-" _name_dash "${_name}")
        set(_filter "")
        foreach(_tier IN ITEMS quick standard comprehensive full)
            foreach(_bundle IN LISTS _bundles)
                list(APPEND _filter "${_tier}_${_bundle}_*.*")
            endforeach()
        endforeach()
        list(JOIN _filter ":" _filter)
        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
            _hkp_jitkc_lane_categories_yaml(_lane_yaml ${_name} "${HKP_JITKC_ENGINE_CATEGORIES_${_name}}" ${_bundles})
        endif()
        foreach(_arch IN LISTS _archs)
            set(_toml "${CMAKE_CURRENT_BINARY_DIR}/jitkc_integration/jitkc_${_name}_${_arch}.toml")
            hkp_flydsl_arch_toml("${_toml}"
                ENGINE "${_engine}"
                ARCH "${_arch}"
                GENERATED_BY "cmake/HkpJitkc.cmake"
                ARCHS ${_archs}
                TRAILER "${_toml_trailer}")
            _hkp_census_external_test_file(_shard_ctest ${_arch})
            hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_toml}")
            if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
                set(_category_args
                    TEST_CATEGORIES_YAML "${_lane_yaml}"
                    INSTALL_TEST_FILE "${_shard_ctest}"
                    TEST_NAME_PREFIX ${PROJECT_NAME}-jitkc-${_name_dash}-${_arch}-external-integration)
            endif()
            add_external_integration_test_target(
                TARGET_NAME    ${PROJECT_NAME}-jitkc-${_name_dash}-${_arch}-external-integration-check
                PLUGIN_TARGET  hip_kernel_provider
                ENGINE_NAME    "${_engine}"
                INSTALL_SUBDIR hip_kernel_provider
                INSTALL_DESTINATION "${_shard_dest}"
                INSTALL_STAGING_KEY hkp_census_${_arch}
                TEST_CONFIG    "${_toml}"
                REFERENCE_EXECUTOR gpu
                GTEST_FILTER   "${_filter}"
                ENVIRONMENT    ${TEST_ENVIRONMENT} HIPKERNELPROVIDER_JITKC_REQUIRE_JIT=1
                               ${HKP_JITKC_ENGINE_LANE_ENVIRONMENT_${_name}}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                ${_category_args})
            math(EXPR _registered "${_registered} + 1")
        endforeach()
    endforeach()
    message(STATUS "hkp: ${_registered} jitkc external integration target(s), one per engine and arch")
endfunction()
