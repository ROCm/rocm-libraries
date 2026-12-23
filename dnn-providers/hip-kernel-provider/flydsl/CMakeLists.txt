# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
#
# FlyDSL kernel set.
#
# The checked-in AOT objects and their descriptors are a bundle of the
# provider's production descriptor root, at <root>/FlyDSL/, beside rocKE's. The
# shared packer packs them like every other bundle there: it resolves each
# authored `hsaco` UKD's object, packs it into the per-arch
# hip_kernel_provider_<arch>.kpack, rewrites the UKD to kpack form, and stages
# the shard into arch_content/hip-kernel-provider/, which is installed and found
# beside the plugin with no further configuration. The FlyDSL family folder is
# switched on and off by HIPKERNELPROVIDER_ENABLE_FLYDSL through
# HKP_DESCRIPTOR_FAMILIES (descriptor-packaging/cmake/HkpPackaging.cmake).
#
# Nothing here compiles, packs or installs. This file answers one question --
# does this build ship FlyDSL kernels at all -- for the engine and test gates,
# and checks before the pack that the descriptors still agree with the objects.

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(FLYDSL_GEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/gen_descriptors.py")

# Read from the root the packer is actually packing. A build that points the
# production root elsewhere -- the superbuild CI lane packs the examples tree --
# ships no FlyDSL descriptors, and must not compile an engine whose kernels it
# does not ship.
set(FLYDSL_CONTENT_DIR "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}/FlyDSL")

# ============================================================================
# Architecture selection
# ============================================================================
# Two lists, for the two kinds of output (TheRock RFC 0008, multi-arch packaging):
#
#  * The CONTENT arch set: every architecture FlyDSL has objects for, read from the
#    git-tracked `<op>/<target>.dvc` pointers (and any pulled directory). It does not
#    depend on GPU_TARGETS. It decides whether the FlyDSL engines and their tests are
#    compiled, and the arch lists the tests compile in. Those are host artifacts: a
#    multi-arch build compiles each architecture separately and ships the generic
#    (host) half of whichever shard it picks, so anything compiled into them must
#    come out the same in every shard.
#  * The SHIPPED arch set: the content set intersected with GPU_TARGETS, restricted
#    to directories actually pulled. It decides what this build packs, checks and
#    censuses -- device content, which is per architecture by construction. An empty
#    GPU_TARGETS states no preference, so it takes everything pulled.
#
# A content directory is named for the target its objects were compiled for.
# An LLVM generic target (gfx11-generic) stands for every member of its family:
# the descriptors under it list them all and the packer ships the same bytes into
# each member's shard. Membership comes from generators/arch_families.json, the
# table the descriptor generator reads, so the two cannot disagree.
#
# GPU_TARGETS entries may carry target features (gfx942:sramecc+:xnack-). The
# content tree keys on the bare arch, so match on the part before the first colon.
include("${CMAKE_CURRENT_SOURCE_DIR}/FlydslArchFamilies.cmake")

# Each content directory is a DVC output (git holds <op>/<target>.dvc). The
# provider's top-level CMakeLists.txt checks every pointer against what was
# pulled, as it does rocKE's, and warns -- or with
# HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS fails -- when one is missing. A
# directory that was not pulled is absent below: it adds to the content set
# through its pointer but ships nothing.

file(GLOB _flydsl_pointers RELATIVE "${FLYDSL_CONTENT_DIR}"
     CONFIGURE_DEPENDS "${FLYDSL_CONTENT_DIR}/*/gfx*.dvc")
file(GLOB _flydsl_arch_dirs LIST_DIRECTORIES true RELATIVE "${FLYDSL_CONTENT_DIR}"
     CONFIGURE_DEPENDS "${FLYDSL_CONTENT_DIR}/*/gfx*")
set(FLYDSL_AVAILABLE_ARCHS "")
set(_flydsl_ops "")
foreach(_entry IN LISTS _flydsl_pointers _flydsl_arch_dirs)
    string(REGEX REPLACE "\\.dvc$" "" _content "${_entry}")
    set(_pulled FALSE)
    if(_content STREQUAL _entry)
        if(NOT IS_DIRECTORY "${FLYDSL_CONTENT_DIR}/${_entry}")
            continue()
        endif()
        set(_pulled TRUE)
    endif()
    get_filename_component(_target "${_content}" NAME)
    get_filename_component(_op "${_content}" DIRECTORY)
    list(APPEND _flydsl_ops "${_op}")
    _flydsl_target_members("${_target}" "${_entry}" _members)
    list(APPEND "_flydsl_content_archs_${_op}" ${_members})
    if(_pulled)
        list(APPEND FLYDSL_AVAILABLE_ARCHS ${_members})
        list(APPEND "_flydsl_op_archs_${_op}" ${_members})
        foreach(_member IN LISTS _members)
            list(APPEND "_flydsl_dirs_for_${_member}" "${_target}")
        endforeach()
    endif()
endforeach()
list(REMOVE_DUPLICATES FLYDSL_AVAILABLE_ARCHS)
list(REMOVE_DUPLICATES _flydsl_ops)

if(NOT _flydsl_ops)
    message(STATUS
        "flydsl: not built -- the production descriptor root has no FlyDSL content "
        "(${FLYDSL_CONTENT_DIR})")
    return()
endif()

# Past this point the FlyDSL engines and their tests are compiled, whatever
# GPU_TARGETS asks for: they are host code, the same in every shard of a
# multi-arch build. src/ and src/tests/ read this rather than the option. INTERNAL
# implies FORCE, and the root cleared ACTIVE to FALSE before adding this directory.
set(HIPKERNELPROVIDER_FLYDSL_ACTIVE TRUE CACHE INTERNAL
    "The FlyDSL engines and tests are compiled (the production root has FlyDSL content)")
foreach(_op IN LISTS _flydsl_ops)
    list(REMOVE_DUPLICATES "_flydsl_content_archs_${_op}")
    set("HIPKERNELPROVIDER_FLYDSL_CONTENT_ARCHS_${_op}" "${_flydsl_content_archs_${_op}}"
        CACHE INTERNAL "Architectures FlyDSL has ${_op} objects for, independent of GPU_TARGETS")
    # The pulled subset of the content set above: archs whose objects this op actually has on
    # disk (a .dvc pointer alone does not reach FLYDSL_AVAILABLE_ARCHS, see the loop that fills
    # it). Host/test gates that must agree across every shard of a multi-arch build read this,
    # not HIPKERNELPROVIDER_FLYDSL_ARCHS_${_op} below: that one is further filtered by
    # GPU_TARGETS and by whether this configuration packs a product at all, so it is
    # shard-specific and wrong for anything compiled once and shared by every shard.
    list(REMOVE_DUPLICATES "_flydsl_op_archs_${_op}")
    set("HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_${_op}" "${_flydsl_op_archs_${_op}}" CACHE INTERNAL
        "Architectures whose pulled FlyDSL objects exist for ${_op}, independent of GPU_TARGETS")
endforeach()

# The shipped objects are compiled from Apache-2.0 and MIT sources, whose licenses ask
# that their notices go with them in object form. Installed by every shard, as generic
# content, whether or not this shard packs FlyDSL objects.
install(
    FILES "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_LICENSES.md"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/hip-kernel-provider/flydsl"
)

set(_flydsl_archs "${FLYDSL_AVAILABLE_ARCHS}")
if(GPU_TARGETS)
    set(_flydsl_requested "")
    foreach(_target IN LISTS GPU_TARGETS)
        string(REGEX REPLACE ":.*$" "" _bare "${_target}")
        list(APPEND _flydsl_requested "${_bare}")
    endforeach()
    set(_flydsl_archs "")
    foreach(_arch IN LISTS FLYDSL_AVAILABLE_ARCHS)
        if("${_arch}" IN_LIST _flydsl_requested)
            list(APPEND _flydsl_archs "${_arch}")
        endif()
    endforeach()
endif()

if(NOT TARGET hkp_packaging_product)
    set(_flydsl_archs "")
endif()
set(HIPKERNELPROVIDER_FLYDSL_ARCHS "${_flydsl_archs}" CACHE INTERNAL
    "Architectures this build's product pack ships FlyDSL kernels for")
# Per op, since ops differ in the architectures they ship for (the RDNA and CDNA
# attention engines share none): a suite over one op's objects reads only the
# shards that carry them. Empty for an op with nothing for the requested targets.
foreach(_op IN LISTS _flydsl_ops)
    set(_flydsl_op_shipped "")
    foreach(_arch IN LISTS _flydsl_archs)
        if("${_arch}" IN_LIST "_flydsl_op_archs_${_op}")
            list(APPEND _flydsl_op_shipped "${_arch}")
        endif()
    endforeach()
    set("HIPKERNELPROVIDER_FLYDSL_ARCHS_${_op}" "${_flydsl_op_shipped}" CACHE INTERNAL
        "Architectures this build's product pack ships FlyDSL ${_op} kernels for")
endforeach()

if(NOT _flydsl_archs)
    string(REPLACE ";" ", " _flydsl_have "${FLYDSL_AVAILABLE_ARCHS}")
    string(REPLACE ";" ", " _flydsl_want "${GPU_TARGETS}")
    message(STATUS
        "flydsl: engines built, no objects packed -- no pulled FlyDSL kernels for the "
        "requested targets in the production descriptor root (pulled: ${_flydsl_have}; "
        "GPU_TARGETS: ${_flydsl_want}). If they were not pulled: dvc pull -r ingestor "
        "${FLYDSL_CONTENT_DIR}/*/*.dvc")
    return()
endif()

# ============================================================================
# Descriptors agree with the objects, before the pack reads either
# ============================================================================
# The packer packs what a UKD names into every shard its `arch` lists, and checks
# neither the object's bytes nor the processor it was built for. So this does,
# before every pack: each object hashes to its manifest's SHA256, targets the
# processor its directory names (and, for a generic target, carries that generic
# machine in its ELF header), and each descriptor's metadata, priority, symbol and
# arch list agree with the manifest. Runs whenever any file in the FlyDSL folder
# changes, which is exactly when they can start disagreeing. One run per content
# directory a shipped arch draws on.
file(GLOB_RECURSE _flydsl_content CONFIGURE_DEPENDS "${FLYDSL_CONTENT_DIR}/*")
set(_flydsl_check_dirs "")
foreach(_arch IN LISTS _flydsl_archs)
    list(APPEND _flydsl_check_dirs ${_flydsl_dirs_for_${_arch}})
endforeach()
list(REMOVE_DUPLICATES _flydsl_check_dirs)
set(_flydsl_bwd_inputs "")
if("gfx1250" IN_LIST _flydsl_check_dirs
   AND EXISTS "${FLYDSL_CONTENT_DIR}/sdpa_bwd_prep/gfx1250/manifest.json")
    # The concrete BWD digest includes the isolated sources and the legacy
    # donor inputs. Source edits must invalidate an existing validation stamp.
    file(GLOB_RECURSE _flydsl_bwd_inputs CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/generators/*.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels_src/kernels/*.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels_src/kernels/*.json")
endif()
set(_flydsl_check_commands "")
foreach(_target IN LISTS _flydsl_check_dirs)
    list(APPEND _flydsl_check_commands
        COMMAND ${Python3_EXECUTABLE} "${FLYDSL_GEN_SCRIPT}"
                --content-dir "${FLYDSL_CONTENT_DIR}" --arch ${_target} --check
                --generic-targets-json "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}")
endforeach()

set(_flydsl_check_stamp "${CMAKE_CURRENT_BINARY_DIR}/flydsl-descriptors.checked")
add_custom_command(
    OUTPUT "${_flydsl_check_stamp}"
    ${_flydsl_check_commands}
    COMMAND ${CMAKE_COMMAND} -E touch "${_flydsl_check_stamp}"
    DEPENDS ${_flydsl_content} "${FLYDSL_GEN_SCRIPT}" "${_flydsl_families_json}"
            ${_flydsl_bwd_inputs}
            "${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON}"
    COMMENT "flydsl: checking descriptors against the checked-in objects"
    VERBATIM
)
add_custom_target(flydsl_descriptor_check
    DEPENDS "${_flydsl_check_stamp}"
    COMMENT "Check FlyDSL descriptors against the checked-in objects")
add_dependencies(hkp_packaging_product flydsl_descriptor_check)

# ============================================================================
# The pack shipped what is checked in, into every shard that should have it
# ============================================================================
# The other half of the check above: after the product pack, every arch in the
# intersection must have a shard holding one shipped UKD per checked-in object,
# packed from that object and carrying its SHA256. For a generic target that is
# what shows each member ships the one shared object set. Fails the build, as
# the descriptor check does, rather than leaving it to a test someone has to run.
get_property(_flydsl_product_root GLOBAL PROPERTY HKP_PACK_OUT_ROOT_product)
if(_flydsl_product_root)
    add_custom_target(flydsl_shard_check ALL
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_shards.py"
                --content-dir "${FLYDSL_CONTENT_DIR}"
                --out-root "${_flydsl_product_root}"
                --arches ${_flydsl_archs}
        COMMENT "flydsl: checking the packed shards against the checked-in objects"
        VERBATIM
    )
    add_dependencies(flydsl_shard_check hkp_packaging_product)

    # The two checks above stop the build on drift, so a check that stopped checking
    # would pass silently. These tests copy the content tree and one packed shard, break
    # one thing at a time, and require each check to refuse it. The pytest suite is two
    # entries over disjoint marker sets, as hkp-pack's is
    # (HKP_PACK_test_categories_external.yaml): `quick` holds only the basic device-free
    # tests (no DVC content, no staged shard, no compile, each a couple of seconds at
    # most), `not quick` holds the rest, including the content-backed ones.
    if(HIPKERNELPROVIDER_ENABLE_TESTS)
        list(GET _flydsl_archs 0 _flydsl_shard_arch)
        add_test(NAME hip-kernel-provider-flydsl-drift-guards-quick
                 COMMAND "${Python3_EXECUTABLE}" -m pytest "${CMAKE_CURRENT_SOURCE_DIR}/tests"
                         -m quick -v -p no:cacheprovider)
        add_test(NAME hip-kernel-provider-flydsl-drift-guards
                 COMMAND "${Python3_EXECUTABLE}" -m pytest "${CMAKE_CURRENT_SOURCE_DIR}/tests"
                         -m "not quick" -v -p no:cacheprovider)
        # Both entries carry the quick tier's labels, set here too so they survive a tree
        # where YAML categorization is off, as the census entries' do.
        set_tests_properties(hip-kernel-provider-flydsl-drift-guards-quick
                             hip-kernel-provider-flydsl-drift-guards PROPERTIES
            LABELS "unit_test;hip-kernel-provider;host")
        # The quick entry needs no content and no shard, so its environment is only the
        # bytecode guard.
        set_tests_properties(hip-kernel-provider-flydsl-drift-guards-quick PROPERTIES
            ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
        set_tests_properties(hip-kernel-provider-flydsl-drift-guards PROPERTIES
            ENVIRONMENT
                "FLYDSL_PRODUCT_OUT_ROOT=${_flydsl_product_root};FLYDSL_SHARD_ARCH=${_flydsl_shard_arch};HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON=${HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON};PYTHONDONTWRITEBYTECODE=1")
        # test_installed_models.py checks the generator against uhd_gen promote itself, which
        # needs uhd_gen's requirements; like uhd_gen's own suites it skips without them,
        # unless the build requires those suites to run.
        if(HIPDNN_REQUIRE_UHD_GEN_TESTS)
            set_property(TEST hip-kernel-provider-flydsl-drift-guards APPEND PROPERTY
                ENVIRONMENT "HIPDNN_REQUIRE_UHD_GEN_TESTS=1")
        endif()
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED AND COMMAND apply_ctest_category_labels)
            apply_ctest_category_labels("${HKP_PACK_CTEST_CATEGORIES_YAML}")
        endif()
    endif()
endif()

string(REPLACE ";" ", " _flydsl_arch_csv "${_flydsl_archs}")
message(STATUS "flydsl: shipping through the product pack for ${_flydsl_arch_csv}")
