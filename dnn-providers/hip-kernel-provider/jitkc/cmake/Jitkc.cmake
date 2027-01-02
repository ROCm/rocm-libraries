# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Build-time AOT for jitkc kernels (part of the jitkc CMake package: find_package(jitkc) includes it).
#
#   jitkc_add_aot_catalog(NAME <target> DESCRIPTOR <path.jitkcd.json> ARCHS <arch>... OUTPUT_DIR <dir>
#                       [MANIFEST <file>] [AOT_SELECT all|defaults|none] [ARTIFACT_FIELDS ON|OFF] [VERIFY]
#                       [TEST_NAME <ctest name>] [DEPENDS <target or file>...] [JITKC <path or target>]
#                       [CACHE_DIR <dir>])
#
# Runs `jitkc hipdnn --aot` at build time (docs/cli.md): each arch gets `<kernel>.<arch>.kdp.json`, whose UKDs
# are `{"kind": "hsaco", "file", "symbol"}` naming content-keyed `<kernel>-<key>.co` files beside it -- the
# form a hipDNN host's descriptor packer packs into its per-arch kpack.
# - AOT_SELECT (default all): `defaults` compiles only the vectors whose tuning knobs are at their defaults;
#   the rest ship as JIT UKDs in `<kernel>.kdp.json`. `none` compiles nothing: `jitkc hipdnn` without `--aot`
#   writes every shipped vector as a JIT UKD in `<kernel>.kdp.json`, with the descriptor bundle, for an engine
#   that compiles at plan build only. It takes neither ARTIFACT_FIELDS nor VERIFY (both describe AOT objects).
# - ARTIFACT_FIELDS (default ON): the AOT UKDs carry the KMD fields jitkc_artifact and jitkc_descriptor, the
#   descriptor bundle ships beside them, and every arch must be a processor (no -generic target). OFF leaves
#   the fields out.
# - MANIFEST: where the manifest goes, outside OUTPUT_DIR (a hipDNN descriptor tree takes no manifest).
#   Default: `<OUTPUT_DIR>/<kernel>.manifest.json`.
# - VERIFY: `--verify` checks the output after each build (a failure fails the build and leaves no manifest), and
#   the ctest TEST_NAME (default `jitkc_aot_verify_<NAME>`; labels nogpu;jitkc) checks it again with
#   `--verify-only`, compiling nothing.
# - DEPENDS: targets or files the rule runs after (generator checks, for instance).
# The generic descriptors (`<kernel>.{kmd,ued,umd,uhd,udd}.json`) are byproducts: deleting them reruns the rule.
# The rule's output is the manifest (written last); jitkc's depfile lists the descriptor, kernel file,
# catalog and modules, so the rule reruns only when one of those (or jitkc) changes. Every run gives the
# manifest and the generic descriptors the time jitkc started reading its inputs as their mtime, so an input
# saved while jitkc runs reruns the rule on the next build, with any Ninja (_jitkc_aot_byproducts says why).
# Outputs are deterministic: unchanged inputs give identical bytes and paths, the other files whose bytes do
# not change keep their timestamps, and code objects and KDPs that an earlier run wrote but this one did not
# are removed.
#
# Sets <NAME>_MANIFEST and <NAME>_DIR in the caller's scope, and the target properties JITKC_AOT_DIR and
# JITKC_AOT_MANIFEST on <NAME>.
function(jitkc_add_aot_catalog)
  cmake_parse_arguments(JITKC "VERIFY"
                        "NAME;DESCRIPTOR;OUTPUT_DIR;JITKC;CACHE_DIR;MANIFEST;AOT_SELECT;ARTIFACT_FIELDS;TEST_NAME"
                        "ARCHS;DEPENDS" ${ARGN})
  _jitkc_aot_check_args()
  _jitkc_aot_select_args(select_args fields_arg)
  set(aot_arg --aot)
  set(mode AOT)
  if(JITKC_AOT_SELECT STREQUAL "none")
    set(aot_arg)
    set(mode JIT)
  endif()
  get_filename_component(desc "${JITKC_DESCRIPTOR}" ABSOLUTE)
  file(READ "${desc}" desc_json)
  string(JSON kernel_name GET "${desc_json}" name)
  # Re-configure when the descriptor changes (the kernel name could).
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${desc}")
  _jitkc_aot_command(jitkc_cmd jitkc_dep)
  _jitkc_aot_paths("${kernel_name}" out manifest manifest_arg)
  _jitkc_aot_optional_args(cache_args verify_arg)
  _jitkc_aot_byproducts("${kernel_name}" "${out}" byproducts)
  set(depfile "${CMAKE_CURRENT_BINARY_DIR}/${JITKC_NAME}.jitkc.d")
  string(REPLACE ";" "," archs "${JITKC_ARCHS}")
  add_custom_command(
    OUTPUT "${manifest}"
    BYPRODUCTS ${byproducts}
    COMMAND "${jitkc_cmd}" hipdnn "${desc}" -o "${out}" --arch "${archs}" ${aot_arg} ${select_args} ${manifest_arg}
            ${verify_arg} --depfile "${depfile}" ${cache_args}
    DEPENDS "${desc}" ${jitkc_dep} ${JITKC_DEPENDS}
    DEPFILE "${depfile}"
    COMMENT "jitkc ${mode}: ${kernel_name} for ${archs}"
    VERBATIM)
  add_custom_target(${JITKC_NAME} ALL DEPENDS "${manifest}" COMMENT "jitkc ${mode} catalog ${JITKC_NAME}")
  set_target_properties(${JITKC_NAME} PROPERTIES JITKC_AOT_DIR "${out}" JITKC_AOT_MANIFEST "${manifest}")
  if(JITKC_VERIFY)
    _jitkc_aot_verify_test("${jitkc_cmd}" "${desc}" "${out}" "${archs}" "${select_args};${manifest_arg}")
  endif()
  set(${JITKC_NAME}_MANIFEST "${manifest}" PARENT_SCOPE)
  set(${JITKC_NAME}_DIR "${out}" PARENT_SCOPE)
endfunction()

# _jitkc_aot_check_args(): fails configure on a missing required argument, an unknown argument, or an
# AOT_SELECT other than all/defaults/none, ARTIFACT_FIELDS other than ON/OFF, or AOT_SELECT none with
# ARTIFACT_FIELDS or VERIFY. Reads the caller's parsed JITKC_* variables.
function(_jitkc_aot_check_args)
  foreach(req NAME DESCRIPTOR OUTPUT_DIR ARCHS)
    if(NOT JITKC_${req})
      message(FATAL_ERROR "jitkc_add_aot_catalog: ${req} is required")
    endif()
  endforeach()
  if(JITKC_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "jitkc_add_aot_catalog: unknown arguments: ${JITKC_UNPARSED_ARGUMENTS}")
  endif()
  if(DEFINED JITKC_AOT_SELECT AND NOT JITKC_AOT_SELECT MATCHES "^(all|defaults|none)$")
    message(FATAL_ERROR
            "jitkc_add_aot_catalog: AOT_SELECT must be all, defaults or none, not '${JITKC_AOT_SELECT}'")
  endif()
  if(DEFINED JITKC_ARTIFACT_FIELDS AND NOT JITKC_ARTIFACT_FIELDS MATCHES "^(ON|OFF)$")
    message(FATAL_ERROR "jitkc_add_aot_catalog: ARTIFACT_FIELDS must be ON or OFF, not '${JITKC_ARTIFACT_FIELDS}'")
  endif()
  if(JITKC_AOT_SELECT STREQUAL "none" AND (DEFINED JITKC_ARTIFACT_FIELDS OR JITKC_VERIFY))
    message(FATAL_ERROR
            "jitkc_add_aot_catalog: AOT_SELECT none compiles no object, so it takes neither ARTIFACT_FIELDS "
            "nor VERIFY")
  endif()
endfunction()

# _jitkc_aot_select_args(<out select args> <out fields arg>): the --aot-select and --[no-]artifact-fields
# arguments from AOT_SELECT (default all) and ARTIFACT_FIELDS (default ON). The select args include the fields arg.
# AOT_SELECT none gives neither (a JIT-only run passes no --aot either: see jitkc_add_aot_catalog).
function(_jitkc_aot_select_args out_select out_fields)
  set(select all)
  if(DEFINED JITKC_AOT_SELECT)
    set(select ${JITKC_AOT_SELECT})
  endif()
  if(select STREQUAL "none")
    set(${out_select} "" PARENT_SCOPE)
    set(${out_fields} "" PARENT_SCOPE)
    return()
  endif()
  set(fields --artifact-fields)
  if(JITKC_ARTIFACT_FIELDS STREQUAL "OFF")
    set(fields --no-artifact-fields)
  endif()
  set(${out_select} --aot-select ${select} ${fields} PARENT_SCOPE)
  set(${out_fields} ${fields} PARENT_SCOPE)
endfunction()

# _jitkc_aot_command(<out command> <out dependencies>): the jitkc to run (JITKC, else this build's jitkc_cli,
# else the package's jitkc::jitkc_cli, else jitkc on the path) and what the rule depends on for it, including
# jitkc-worker: a rebuilt worker reruns the rule too.
function(_jitkc_aot_command out_cmd out_dep)
  set(cmd "${JITKC_JITKC}")
  if(NOT cmd)
    if(TARGET jitkc_cli)
      set(cmd jitkc_cli)
    elseif(TARGET jitkc::jitkc_cli)
      # find_package(jitkc): the installed jitkc.
      set(cmd jitkc::jitkc_cli)
    else()
      find_program(jitkc_found jitkc REQUIRED)
      set(cmd "${jitkc_found}")
    endif()
  endif()
  set(dep "${cmd}")
  if(TARGET "${cmd}")
    if(cmd STREQUAL "jitkc::jitkc_cli")
      set(dep "$<TARGET_FILE:jitkc::jitkc_cli>")
    endif()
    set(cmd "$<TARGET_FILE:${cmd}>")
  endif()
  if(TARGET jitkc-worker)
    list(APPEND dep jitkc-worker)
  elseif(TARGET jitkc::jitkc-worker)
    list(APPEND dep "$<TARGET_FILE:jitkc::jitkc-worker>")
  endif()
  set(${out_cmd} "${cmd}" PARENT_SCOPE)
  set(${out_dep} "${dep}" PARENT_SCOPE)
endfunction()

# _jitkc_aot_paths(<kernel name> <out dir> <out manifest> <out manifest arg>): the absolute output directory and
# manifest (MANIFEST, else <OUTPUT_DIR>/<kernel>.manifest.json), and the --manifest argument when MANIFEST is given.
function(_jitkc_aot_paths kernel_name out_out out_manifest out_manifest_arg)
  get_filename_component(out "${JITKC_OUTPUT_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
  set(manifest "${out}/${kernel_name}.manifest.json")
  set(manifest_arg)
  if(JITKC_MANIFEST)
    get_filename_component(manifest "${JITKC_MANIFEST}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    set(manifest_arg --manifest "${manifest}")
  endif()
  set(${out_out} "${out}" PARENT_SCOPE)
  set(${out_manifest} "${manifest}" PARENT_SCOPE)
  set(${out_manifest_arg} "${manifest_arg}" PARENT_SCOPE)
endfunction()

# _jitkc_aot_optional_args(<out cache args> <out verify arg>): --cache for CACHE_DIR and --verify for VERIFY,
# each empty when not requested.
function(_jitkc_aot_optional_args out_cache out_verify)
  set(cache)
  if(JITKC_CACHE_DIR)
    set(cache --cache "${JITKC_CACHE_DIR}")
  endif()
  set(verify)
  if(JITKC_VERIFY)
    set(verify --verify)
  endif()
  set(${out_cache} "${cache}" PARENT_SCOPE)
  set(${out_verify} "${verify}" PARENT_SCOPE)
endfunction()

# _jitkc_aot_verify_test(<jitkc> <descriptor> <dir> <archs> <extra args>): registers the CTest TEST_NAME (default
# jitkc_aot_verify_<NAME>; labels nogpu;jitkc), which checks the objects and descriptors as they are now against
# the manifest and the descriptor with --verify-only: it catches an object changed after the build. <extra args>
# is the list of the AOT-selection, artifact-fields and manifest arguments the build step passes.
function(_jitkc_aot_verify_test jitkc_cmd desc out archs extra_args)
  set(test_name "jitkc_aot_verify_${JITKC_NAME}")
  if(JITKC_TEST_NAME)
    set(test_name "${JITKC_TEST_NAME}")
  endif()
  add_test(NAME ${test_name}
           COMMAND "${jitkc_cmd}" hipdnn "${desc}" -o "${out}" --arch "${archs}" --verify-only ${extra_args})
  set_tests_properties(${test_name} PROPERTIES LABELS "nogpu;jitkc" TIMEOUT 600)
endfunction()

# _jitkc_aot_byproducts(<kernel name> <dir> <out list>): the files every run writes into <dir> whatever the
# variants: the UED, KMD, UMD, UHD and UDD. Declared as byproducts, so deleting the output tree reruns the rule.
# A `<kernel>.<arch>.kdp.json` is not listed: an arch with no AOT variant has none, and a byproduct that is
# never written would rerun the rule on every build.
# Byproducts make the rule a Ninja restat rule. jitkc gives these files and the manifest, the rule's outputs, a
# new mtime on every run (the time it started reading its inputs), so Ninja never finds one unchanged and logs
# that time for the rule. Ninja before 1.12 would otherwise log the newest input or depfile mtime after the
# run, losing an input edit saved while jitkc ran. This list and jitkc's (runHipdnn) must stay equal.
function(_jitkc_aot_byproducts kernel_name out out_list)
  set(files)
  foreach(kind kmd ued umd uhd udd)
    list(APPEND files "${out}/${kernel_name}.${kind}.json")
  endforeach()
  set(${out_list} "${files}" PARENT_SCOPE)
endfunction()

# JITKC_TARGETS: every target jitkc compiles for (`--arch` accepts these), the table in src/desc/descriptor.cpp.
# The jitkc_targets_sync test keeps the two equal.
set(JITKC_TARGETS
    gfx906 gfx908 gfx90a gfx942 gfx950 gfx9-4-generic
    gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
    gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153
    gfx1200 gfx1201 gfx1250 gfx11-generic gfx12-generic)

# jitkc_host_worker(TARGET <host> BUILD_DIR <dir> [INSTALL_DIR <dir relative to the install prefix>])
#   For a host that links jitkc::client into its own library: every compile runs in jitkc-worker, which the client
#   finds beside the library that links it, so the worker has to sit beside <host>.
#   - BUILD_DIR: copies jitkc-worker there before <host> builds (target <host>_jitkc_worker), so the build tree
#     runs as installed.
#   - INSTALL_DIR: installs jitkc-worker there. jitkc's own build gives the installed worker a RUNPATH that finds the
#     SDK's LLVM and comgr from that directory (jitkc_set_install_rpath); an installed jitkc package installs the
#     worker it ships.
#   Sets JITKC_HOST_WORKER (the staged worker's path) in the caller's scope.
function(jitkc_host_worker)
  cmake_parse_arguments(PARSE_ARGV 0 _w "" "TARGET;BUILD_DIR;INSTALL_DIR" "")
  if(NOT _w_TARGET OR NOT _w_BUILD_DIR OR _w_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "jitkc_host_worker(TARGET <host> BUILD_DIR <dir> [INSTALL_DIR <dir>])")
  endif()
  set(_staged "${_w_BUILD_DIR}/jitkc-worker${CMAKE_EXECUTABLE_SUFFIX}")
  # jitkc's own build: the worker target, so the copy reruns whenever it relinks.
  set(_depends jitkc::jitkc-worker)
  if(TARGET jitkc-worker)
    set(_depends jitkc-worker)
  endif()
  add_custom_command(
    OUTPUT "${_staged}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_w_BUILD_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:jitkc::jitkc-worker>" "${_staged}"
    DEPENDS ${_depends} "$<TARGET_FILE:jitkc::jitkc-worker>"
    COMMENT "Staging jitkc-worker beside ${_w_TARGET}"
    VERBATIM)
  add_custom_target(${_w_TARGET}_jitkc_worker ALL DEPENDS "${_staged}" COMMENT "jitkc-worker beside ${_w_TARGET}")
  add_dependencies(${_w_TARGET} ${_w_TARGET}_jitkc_worker)
  if(_w_INSTALL_DIR)
    if(TARGET jitkc-worker)
      install(TARGETS jitkc-worker RUNTIME DESTINATION "${_w_INSTALL_DIR}")
      jitkc_set_install_rpath(jitkc-worker "${_w_INSTALL_DIR}")
      # A superproject that sets every executable's install RUNPATH from where it assumes executables go (TheRock:
      # bin/) reads this property for the worker's actual directory.
      set_target_properties(jitkc-worker PROPERTIES THEROCK_INSTALL_RPATH_ORIGIN "${_w_INSTALL_DIR}")
    else()
      install(PROGRAMS "$<TARGET_FILE:jitkc::jitkc-worker>" DESTINATION "${_w_INSTALL_DIR}")
    endif()
  endif()
  set(JITKC_HOST_WORKER "${_staged}" PARENT_SCOPE)
endfunction()
