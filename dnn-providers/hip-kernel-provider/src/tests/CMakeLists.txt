# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

add_compile_definitions(__HIP_PLATFORM_AMD__)
find_package(hip REQUIRED)
find_package(Threads REQUIRED)

# hipdnn SDK dependencies - use targets directly if available (superbuild),
# otherwise find installed packages (true standalone)
if(NOT TARGET hipdnn_test_sdk)
    find_package(hipdnn_test_sdk CONFIG REQUIRED)
endif()
if(NOT TARGET hipdnn_plugin_sdk)
    find_package(hipdnn_plugin_sdk CONFIG REQUIRED)
endif()

add_executable(
    hip_kernel_provider_tests
    main.cpp
    core/TestApplicabilityManager.cpp
    core/TestContainer.cpp
    core/TestHandle.cpp
    core/TestContext.cpp
    core/TestUtils.cpp
    core/TestPluginPublic.cpp
    compilation/TestProgramAndKernel.cpp
    compilation/TestKernelCompileOptions.cpp
    compilation/TestModuleCache.cpp
    compilation/TestHiprtcKernelCompiler.cpp
    compilation/TestHiprtcModuleCache.cpp
    device/TestScopedDevice.cpp
    utilities/TestDigest.cpp
)

# Add the dummy kernel for running the tests
include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/KernelEmbedding.cmake")
add_kernels_for_embedding(TARGET hip_kernel_provider_tests FILES ${CMAKE_CURRENT_SOURCE_DIR}/kernels/vector_add.cpp
                                                                 ${CMAKE_CURRENT_SOURCE_DIR}/kernels/two_entry_points.cpp)

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # The kernel sources the ingestor engine's unit descriptor set names. Each key is the
    # `source_file` its descriptor authors, which is the string the runtime looks up.
    # hkp_verify_embedded_sources() compares this list against the staged descriptors.
    set(_ingestor_kernel_dir
        "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/test_descriptors/unit/pointwise/kernels")
    add_kernels_for_embedding(
        TARGET hip_kernel_provider_tests
        FILES "${_ingestor_kernel_dir}/PointwiseAdd.cpp"
              "${_ingestor_kernel_dir}/PointwiseMul.cpp"
              "${_ingestor_kernel_dir}/PointwiseSub.cpp"
        KEYS kernels/PointwiseAdd.cpp
             kernels/PointwiseMul.cpp
             kernels/PointwiseSub.cpp
    )
    add_kernels_for_embedding(
        TARGET hip_kernel_provider_tests
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/test_descriptors/unit/batchnorm_inference_pointwise/kernels/BatchnormInferencePointwise.cpp"
        KEYS kernels/BatchnormInferencePointwise.cpp
    )
    # This binary discovers the production HipMlops bundles too, and resolves embedded sources
    # from its own table, so it registers the plugin's HipMlops keys again.
    set(_hip_mlops_dir "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/descriptors/HipMlops")
    add_kernels_for_embedding(
        TARGET hip_kernel_provider_tests
        FILES "${_hip_mlops_dir}/resample_fwd/kernels/ResampleFwd.cpp"
              "${_hip_mlops_dir}/prelu/kernels/Prelu.cpp"
              "${_hip_mlops_dir}/resample_bwd/kernels/ResampleBwd.cpp"
              "${_hip_mlops_dir}/layernorm_fwd/kernels/LayernormFwd.cpp"
              "${_hip_mlops_dir}/layernorm_bwd/kernels/LayernormBwd.cpp"
              "${_hip_mlops_dir}/include/layernorm/LayernormCommon.hpp"
              "${_hip_mlops_dir}/rms_norm_fwd/kernels/RMSNormFwd.cpp"
              "${_hip_mlops_dir}/rms_norm_bwd/kernels/RMSNormBwd.cpp"
              "${_hip_mlops_dir}/batchnorm_inference/kernels/BatchNormFwdInferSpatial.cpp"
              "${_hip_mlops_dir}/batchnorm_training/kernels/BatchNormFwdTrainSpatial.cpp"
              "${_hip_mlops_dir}/batchnorm_backward/kernels/BatchNormBwdSpatial.cpp"
              "${_hip_mlops_dir}/include/batchnorm/Configuration.hpp"
              "${_hip_mlops_dir}/include/batchnorm/BatchnormFunctions.hpp"
              "${_hip_mlops_dir}/include/batchnorm/ReductionFunctions.hpp"
              "${_hip_mlops_dir}/include/batchnorm/StaticUnroll.hpp"
              "${_hip_mlops_dir}/include/types/VectorTypes.hpp"
              "${_hip_mlops_dir}/include/common/FixedWidthTypes.hpp"
              "${_hip_mlops_dir}/include/common/TypeTraits.hpp"
              "${_hip_mlops_dir}/include/common/HipKernelActivation.hpp"
              "${_hip_mlops_dir}/include/common/HipKernelMath.hpp"
        KEYS kernels/ResampleFwd.cpp
             kernels/Prelu.cpp
             kernels/ResampleBwd.cpp
             kernels/LayernormFwd.cpp
             kernels/LayernormBwd.cpp
             LayernormCommon.hpp
             kernels/RMSNormFwd.cpp
             kernels/RMSNormBwd.cpp
             kernels/BatchNormFwdInferSpatial.cpp
             kernels/BatchNormFwdTrainSpatial.cpp
             kernels/BatchNormBwdSpatial.cpp
             Configuration.hpp
             BatchnormFunctions.hpp
             ReductionFunctions.hpp
             StaticUnroll.hpp
             VectorTypes.hpp
             FixedWidthTypes.hpp
             TypeTraits.hpp
             HipKernelActivation.hpp
             HipKernelMath.hpp
    )

    # The unified-attention metadata fill kernel the plugin embeds and compiles with hipRTC
    # when a plan is built. This binary links the engine statically but embeds its own
    # source table (the plugin's is not pulled from the archive), so the same files and
    # keys register here too, or the cases that compile it find no source.
    # The directory is normalized, so each file keeps the one spelling the engine's own
    # CMakeLists gives it.
    get_filename_component(_metadata_fill_dir
        "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/helpers" ABSOLUTE)
    add_kernels_for_embedding(
        TARGET hip_kernel_provider_tests
        FILES "${_metadata_fill_dir}/UnifiedAttentionMetadataFill.cpp"
              "${_metadata_fill_dir}/UnifiedAttentionMetadataFillContract.hpp"
        KEYS kernel_ingestor_engine/helpers/UnifiedAttentionMetadataFill.cpp
             UnifiedAttentionMetadataFillContract.hpp
    )
endif()
embed_kernel_sources(
    TARGET hip_kernel_provider_tests
    OUTPUT_SRCS_CPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.cpp
    OUTPUT_SRCS_HPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.hpp
    OUTPUT_INCS_CPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.cpp
    OUTPUT_INCS_HPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.hpp
)
set(HIP_KERNEL_PROVIDER_GENERATED_TEST_SOURCES
    ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.cpp)

set_source_files_properties(${HIP_KERNEL_PROVIDER_GENERATED_TEST_SOURCES} TARGET_DIRECTORY hip_kernel_provider_tests PROPERTIES COMPILE_OPTIONS "-Wno-overlength-strings")

target_sources(hip_kernel_provider_tests PRIVATE "${HIP_KERNEL_PROVIDER_GENERATED_TEST_SOURCES}")

target_compile_options(hip_kernel_provider_tests PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})

target_link_libraries(
    hip_kernel_provider_tests PUBLIC GTest::gtest GTest::gmock hip::host
                                   hip_kernel_provider_private hipdnn_test_sdk hipdnn_plugin_sdk Threads::Threads
)

# make it so tests inside folders can find files without having to use a relative path.
target_include_directories(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_LIST_DIR}/../../include ${CMAKE_CURRENT_BINARY_DIR}/engines)

# Where the engines' CMakeLists.txt write their selector dumps; the shipped-model gates
# name this build's dump in their failure message.
target_compile_definitions(hip_kernel_provider_tests PRIVATE
    HKP_SELECTOR_DUMP_DIR="${CMAKE_BINARY_DIR}/selector_revisions")

# Every trained model the provider's source tree ships, with the feature semantics revision
# it records, for TestShippedFeatureSemantics: read here because the binary may run where no
# checkout exists. It covers every engine family whether or not this build enables it.
include(HkpShippedModels)
hkp_write_feature_semantics_header(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/engines/ShippedFeatureSemantics.hpp"
    NAMESPACE shipped_feature_semantics
    ROOT "${PROJECT_SOURCE_DIR}/src/engines")
target_sources(hip_kernel_provider_tests PRIVATE engines/TestShippedFeatureSemantics.cpp)

if(ENABLE_ASM_SDPA_ENGINE)
    # Gates its SDPA graph tests on HIPDNN_ENABLE_SDPA itself; the kernel archive tests
    # build either way.
    add_subdirectory(engines/asm_sdpa_engine)
endif()

if(ENABLE_HIP_FLASH2_ENGINE)
    add_subdirectory(engines/hip_flash2_engine)
endif()
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # The descriptor census, in its own binary.
    #
    # A census suite is not an ordinary unit: it states the inventory of ONE pack
    # target's shard for ONE architecture, both of which the caller supplies through the
    # environment. Left in hip_kernel_provider_tests those suites run in every bare
    # invocation of it with neither supplied -- against the unit shard on a build that
    # may not even pack their bundle -- where they can only fail or skip, and say nothing
    # about the descriptors either way.
    #
    # Same main() as the ordinary binary, so the census listener, the cache redirect and
    # the compiled-in descriptor root behave identically, and the same embedded-source
    # table, so TestPointwisePacks resolves the keys its descriptors name.
    add_executable(
        hip_kernel_provider_census_tests
        main.cpp
        ${HIP_KERNEL_PROVIDER_GENERATED_TEST_SOURCES}
    )

    set_source_files_properties(${HIP_KERNEL_PROVIDER_GENERATED_TEST_SOURCES}
        TARGET_DIRECTORY hip_kernel_provider_census_tests
        PROPERTIES COMPILE_OPTIONS "-Wno-overlength-strings")

    target_compile_options(hip_kernel_provider_census_tests PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})

    target_link_libraries(
        hip_kernel_provider_census_tests PUBLIC GTest::gtest GTest::gmock hip::host
                                       hip_kernel_provider_private hipdnn_test_sdk hipdnn_plugin_sdk Threads::Threads
    )

    target_include_directories(hip_kernel_provider_census_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_LIST_DIR}/../../include ${CMAKE_CURRENT_BINARY_DIR}/engines)

    # Whether the `product` root ships the HipMlops bundles, the descriptors of the HIP MLOps
    # engines. The provider compiles those engines whenever the ingestor is built, but a root
    # that ships other descriptors (the superbuild CI's example descriptor tree) loads none of
    # them, so the suites that read their descriptors or run them ride this, as FlyDSL's ride
    # HIPKERNELPROVIDER_FLYDSL_ACTIVE: engines/kernel_ingestor_engine/ adds the HipMlops pack
    # suites, TestContainer.cpp checks the engines are offered, and the binary reads the
    # production root (below) only when it holds. The shared HIP MLOps code's own unit tests
    # (packs/hip_mlops/<family>/) read no descriptors and are always built.
    # All nine or none: the suites expect every engine.
    set(HKP_HIP_MLOPS_SHIPPED TRUE)
    foreach(_hkp_hip_mlops_engine IN ITEMS
            ResampleFwd ResampleBwd LayernormFwd LayernormBwd RmsNormFwd RmsNormBwd
            BatchnormInference BatchnormTraining BatchnormBackward)
        hkp_product_offers_engine(_hkp_offers "hipkernel:${_hkp_hip_mlops_engine}")
        if(NOT _hkp_offers)
            set(HKP_HIP_MLOPS_SHIPPED FALSE)
        endif()
    endforeach()
    if(HKP_HIP_MLOPS_SHIPPED)
        target_compile_definitions(hip_kernel_provider_tests PRIVATE HKP_HIP_MLOPS_SHIPPED=1)
    else()
        message(STATUS
            "hkp: this configuration's production descriptor root ships no HipMlops bundle, so "
            "the HIP MLOps pack suites are not built and TestContainer skips their engines.")
    endif()

    add_subdirectory(engines/kernel_ingestor_engine)

    # descriptorSearchDirectory()'s tests assert which of its three sources answered, and
    # the only way to tell branch 2 or 3 from a failed lookup is that both end in this
    # fixed offset. Same value the provider is compiled with, so the test cannot drift
    # into asserting a path the provider never builds.
    #
    # One define per descriptor set. A single define cannot serve both: the discovery set is
    # the whole unit root, and the kpack cases need the one subtree under it that carries an
    # archive.
    #
    # Binary-relative, never an absolute build path. The offset holds in the build tree and
    # the install tree alike, so these cases read the descriptors beside whichever copy of
    # the binary is running instead of reaching back into the tree that configured it -- an
    # installed run would otherwise find nothing, enumerate nothing, and pass.
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR="${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
        HIPKERNELPROVIDER_TEST_SET_UNIT_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_TEST_SET_UNIT}"
        HIPKERNELPROVIDER_UNIT_KPACK_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_TEST_SET_UNIT}/${HIPKERNELPROVIDER_TEST_SET_SHARED}"
        # The packed multi-launch set, which sits beside the unit root instead of under it:
        # the Container never loads it, and the case that reads it builds its own descriptor
        # tree around the archive. Binary-relative for the reason the defines above are.
        HIPKERNELPROVIDER_MULTI_LAUNCH_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_TEST_SET_MULTI_LAUNCH}")

    # The production descriptor tree, as the same binary-relative offset the integration
    # binary uses. Tests of shipped kernels read it separately from the unit discovery root.
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}")

    # The same descriptor defines the ordinary binary carries, minus the kpack reldir, so
    # the shared main() resolves its root identically in both. The archive cases that read
    # the kpack reldir stay in the ordinary binary, and a define no source here consumes
    # would only invite a census case to start depending on one.
    target_compile_definitions(hip_kernel_provider_census_tests PRIVATE
        HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR="${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
        HIPKERNELPROVIDER_TEST_SET_UNIT_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_TEST_SET_UNIT}"
        # The ModelBinding and engine-predictor census suites write each engine's selector
        # document here, beside the ASM SDPA engine's, and name it in their failure message.
        HKP_SELECTOR_DUMP_DIR="${CMAKE_BINARY_DIR}/selector_revisions")

    # The kpack adapter's tests. Gated with the sources they exercise, and kept together
    # here -- including the dispatch ones, which sit under engines/ -- so they sit between
    # the two defines they read. Those are HIPKERNELPROVIDER_UNIT_KPACK_RELDIR above, under
    # which the device cases find the archive this build packed for the local arch, and
    # HIPKERNELPROVIDER_TEST_KPACK_ARCHIVE_RELPATH below, which the parse-level cases open
    # because they need a real container rather than a matching device.
    target_sources(hip_kernel_provider_tests PRIVATE
        compilation/TestCodeObjectLoad.cpp
        compilation/TestKpackArchSelection.cpp
        compilation/TestKpackArchive.cpp
        compilation/TestKpackCodeObjectRead.cpp
        compilation/TestKpackGenericArchive.cpp
        compilation/TestKpackKernelLoader.cpp
        compilation/TestKpackModuleCache.cpp
        core/TestPluginSerialization.cpp
        engines/kernel_ingestor_engine/TestIngestorPlanCapture.cpp
        engines/kernel_ingestor_engine/TestIngestorPlanRoundTrip.cpp
        engines/kernel_ingestor_engine/packs/TestPointwiseKpackDispatch.cpp
        ingestor/TestPackedDescriptorLoad.cpp
    )

    # This binary's own packed copy of the archive_fixture Pointwise set. The save cases
    # need a packed Pointwise kernel, and the unit root packs none: its Pointwise set is
    # embedded_source. The copy stages outside the unit root, so the engine does not
    # discover it. Binary-relative, like the defines above.
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_ARCHIVE_FIXTURE_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_UNIT_ARCHIVE_FIXTURE_SUBDIR}")
    if(TARGET hkp_packaging_unit_archive_fixture)
        add_dependencies(hip_kernel_provider_tests hkp_packaging_unit_archive_fixture)
    endif()

    # A real archive to open, so the arch-mismatch and missing-toc_key cases meet the
    # actual reader rather than a hand-forged header. Vendored from rocm-kpack's own
    # test assets: the reader is now the platform's shared library, so there is no
    # fetched source tree to take it from, and a 518-byte container is cheaper to carry
    # than a build-time dependency on one.
    #
    # Staged into the test descriptor tree and named by a path relative to this binary,
    # as the descriptor sets are, so the cases open the archive that ships with whichever
    # copy of this binary runs. That binary also runs from a packaged artifact carrying no
    # checkout, where a relative path is the only form that resolves. install(DIRECTORY)
    # on that tree ships the archive with the descriptors.
    set(_hkp_test_kpack_subdir "test_kpack_binary")
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/test_zstd.kpack"
        "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${_hkp_test_kpack_subdir}/test_zstd.kpack"
        COPYONLY)
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_TEST_KPACK_ARCHIVE_RELPATH="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${_hkp_test_kpack_subdir}/test_zstd.kpack")

    # Install the vendored kpack test fixture beside the test binary so it is
    # available in installed / repackaged layouts (e.g. TheRock CI) where the
    # source tree is absent. The test code falls back to this exe-relative path
    # when the compile-time source path does not exist.
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/test_zstd.kpack"
            DESTINATION "${CMAKE_INSTALL_BINDIR}/fixtures")

    # The lazy runtime's proxy engines (RFC 0028), and the LazyDecline fixture root: two UEDs
    # that pass the UED stage and decline when they complete, one naming a KMD no file
    # defines and one with no pack. Staged unpacked beside the test descriptor roots, never
    # under one, so no Container reads it unless HIPDNN_DESCRIPTOR_PATH names it; only the
    # hip-kernel-provider-lazy-decline entries below do, and the TestLazyDecline cases skip
    # anywhere else. install(DIRECTORY) on that tree ships it with the descriptors.
    target_sources(hip_kernel_provider_tests PRIVATE
        engines/kernel_ingestor_engine/TestLazyIngestorEngine.cpp)
    set(_hkp_lazy_decline_subdir "lazy_decline_descriptors")
    set(_hkp_lazy_decline_build_dir
        "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${_hkp_lazy_decline_subdir}")
    foreach(_hkp_lazy_decline_file IN ITEMS
            missing_kmd/missing_kmd.ued.json
            no_pack/no_pack.ued.json
            no_pack/no_pack.kmd.json)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/${_hkp_lazy_decline_subdir}/${_hkp_lazy_decline_file}"
            "${_hkp_lazy_decline_build_dir}/${_hkp_lazy_decline_file}"
            COPYONLY)
    endforeach()
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_LAZY_DECLINE_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${_hkp_lazy_decline_subdir}")
    # The integration binary's reload entry (../integration_tests/CMakeLists.txt) puts the
    # same fixture root on its descriptor path.
    set(HKP_LAZY_DECLINE_BUILD_DIR "${_hkp_lazy_decline_build_dir}" PARENT_SCOPE)

    # The TestLazyDecline cases (TestLazyIngestorEngine.cpp, TestLazyEngineSelection.cpp),
    # with the LazyDecline fixture root staged above added to the descriptor path. The roots a
    # process searches are fixed at its first discovery, so the root has to be on the path
    # when the binary starts. HIPDNN_DESCRIPTOR_PATH is the additive root, so the unit root
    # main() resolves stays loaded. Everywhere else those cases skip; here
    # HKP_REQUIRE_LAZY_DECLINE_ROOT turns a missing root into a failure instead.
    add_test(NAME hip-kernel-provider-lazy-decline
             COMMAND hip_kernel_provider_tests "--gtest_filter=*LazyDecline*"
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set(_hkp_lazy_decline_environment
        ${TEST_ENVIRONMENT}
        "HIPDNN_DESCRIPTOR_PATH=${_hkp_lazy_decline_build_dir}"
        "HKP_REQUIRE_LAZY_DECLINE_ROOT=1")
    set(_hkp_lazy_decline_labels "unit_test;hip-kernel-provider;host")
    set_tests_properties(hip-kernel-provider-lazy-decline PROPERTIES
        LABELS "${_hkp_lazy_decline_labels}"
        ENVIRONMENT "${_hkp_lazy_decline_environment}")
    if(TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties(hip-kernel-provider-lazy-decline PROPERTIES
            ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()

    # The same entry for the installed CTest file (bin/hip_kernel_provider/CTestTestfile.cmake),
    # which TheRock's test jobs run. ctest runs an installed entry from that directory, so the
    # descriptor path is the fixture tree install(DIRECTORY) ships, relative to it. The
    # rediscovery case writes a file into the fixture tree, which an installed tree need not
    # allow, so it runs from the build-tree entry only.
    #
    # Tier: the build-tree entry is quick because it needs nothing installed and no device.
    # This one runs from the standard tier up, the tier of TheRock's pull-request test jobs,
    # so it runs on every pull request and nightly without adding to the quick tier. Its
    # labels are written here because no YAML applied to the installed file names this
    # entry; the tier labels are the ones the provider's standard category gives its installed
    # entries (HIP_KERNEL_PROVIDER_test_categories_external.yaml), and the descriptive labels
    # are the build-tree entry's.
    #
    # Environment: an installed tree runs on a machine other than the one that built it, so
    # only the TEST_ENVIRONMENT entries whose value is not an absolute path are forwarded (the
    # ASAN HSA_XNACK switch). The symbolizer path, the MIOpen cache under the build tree and
    # the TEST_ENVIRONMENT_MODIFICATION PATH prepends all name directories of the build
    # machine, so they are not.
    #
    # Staged into the property ../CMakeLists.txt drains into that file, as ONE value: several
    # value arguments would be joined with ";", which ctest cannot parse.
    set(_hkp_lazy_decline_installed_root
        "../${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${_hkp_lazy_decline_subdir}")
    set(_hkp_installed_test_environment "")
    foreach(_hkp_env_entry IN LISTS TEST_ENVIRONMENT)
        string(REGEX REPLACE "^[^=]*=" "" _hkp_env_value "${_hkp_env_entry}")
        if(NOT IS_ABSOLUTE "${_hkp_env_value}")
            list(APPEND _hkp_installed_test_environment "${_hkp_env_entry}")
        endif()
    endforeach()
    # The integration binary's installed reload entry (../integration_tests/CMakeLists.txt)
    # uses the same fixture root and the same forwarded environment.
    set(HKP_LAZY_DECLINE_INSTALLED_ROOT "${_hkp_lazy_decline_installed_root}" PARENT_SCOPE)
    set(HKP_INSTALLED_TEST_ENVIRONMENT "${_hkp_installed_test_environment}" PARENT_SCOPE)
    set(_hkp_lazy_decline_installed_environment
        ${_hkp_installed_test_environment}
        "HIPDNN_DESCRIPTOR_PATH=${_hkp_lazy_decline_installed_root}"
        "HKP_REQUIRE_LAZY_DECLINE_ROOT=1")
    string(CONCAT _hkp_lazy_decline_installed_entry
        "\n# The TestLazyDecline cases with the LazyDecline fixture root on the descriptor path\n"
        "add_test(hip-kernel-provider-lazy-decline \"../hip_kernel_provider_tests\" "
        "\"--gtest_filter=*LazyDecline*:-TestLazyDeclineRediscovery.*\")\n"
        "set_tests_properties(hip-kernel-provider-lazy-decline PROPERTIES "
        "LABELS \"standard;comprehensive;full;pr;precheckin;${_hkp_lazy_decline_labels}\" "
        "TIMEOUT 300 "
        "ENVIRONMENT \"${_hkp_lazy_decline_installed_environment}\")\n")
    set_property(GLOBAL APPEND_STRING PROPERTY
        "EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider"
        "${_hkp_lazy_decline_installed_entry}")

    # The installed CTest file has to parse: one malformed line stops ctest reading the whole
    # file, taking every installed hip-kernel-provider entry with it. This entry copies the
    # file ../CMakeLists.txt installs, complete once configuration ends, into a scratch
    # directory as CTestTestfile.cmake and lists it with ctest -N, as ctest reads it in an
    # installed tree. With YAML categorization that file is install_CTestTestfile.cmake,
    # otherwise the CTestTestfile.cmake.install install_provider_ctest_files() writes; both
    # sit in ../CMakeLists.txt's binary directory. It passes only when the listing names every
    # installed hip-kernel-provider entry this build stages: hip-kernel-provider-lazy-decline
    # above and hip-kernel-provider-lazy-reload (../integration_tests/CMakeLists.txt), which is
    # staged under the same HIPDNN_ENABLE_KERNEL_INGESTOR block as this entry, behind the
    # HKP_LAZY_DECLINE_BUILD_DIR this block always sets. The script exits non-zero naming each
    # missing entry, so an empty listing fails too. Host-only and quick: it needs no
    # device and no installed tree. HKP_PACK_test_categories_external.yaml does not name it,
    # so its tier labels are written here: the ones that file's quick and ffm-quick
    # categories give the other host entries of this directory.
    get_filename_component(_hkp_src_binary_dir "${CMAKE_CURRENT_BINARY_DIR}" DIRECTORY)
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
        set(_hkp_installed_ctest_file "${_hkp_src_binary_dir}/install_CTestTestfile.cmake")
    else()
        set(_hkp_installed_ctest_file "${_hkp_src_binary_dir}/CTestTestfile.cmake.install")
    endif()
    set(_hkp_list_installed_ctest_script
        "${CMAKE_CURRENT_BINARY_DIR}/hkp_list_installed_ctest_file.cmake")
    file(WRITE "${_hkp_list_installed_ctest_script}" [=[
# Lists INSTALLED_CTEST_FILE with CTEST_COMMAND -N from SCRATCH_DIR, under the name ctest reads.
if(NOT EXISTS "${INSTALLED_CTEST_FILE}")
    message(FATAL_ERROR "The installed CTest file was not generated: ${INSTALLED_CTEST_FILE}")
endif()
file(REMOVE_RECURSE "${SCRATCH_DIR}")
file(MAKE_DIRECTORY "${SCRATCH_DIR}")
file(COPY_FILE "${INSTALLED_CTEST_FILE}" "${SCRATCH_DIR}/CTestTestfile.cmake")
execute_process(
    COMMAND "${CTEST_COMMAND}" -N
    WORKING_DIRECTORY "${SCRATCH_DIR}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _output
    ERROR_VARIABLE _output)
message("${_output}")
if(NOT _result EQUAL 0)
    message(FATAL_ERROR "ctest -N exited with ${_result}")
endif()
# REQUIRED_TESTS is a comma-separated list of entry names the listing has to show.
if(NOT REQUIRED_TESTS)
    message(FATAL_ERROR "REQUIRED_TESTS names no entry to look for")
endif()
string(REPLACE "," ";" _required "${REQUIRED_TESTS}")
set(_missing "")
foreach(_name IN LISTS _required)
    if(NOT _output MATCHES "Test +#[0-9]+: ${_name}(\r?\n|$)")
        list(APPEND _missing "${_name}")
    endif()
endforeach()
if(_missing)
    string(REPLACE ";" ", " _missing "${_missing}")
    message(FATAL_ERROR "The installed CTest file does not list: ${_missing}")
endif()
]=])
    string(JOIN "," _hkp_installed_required_tests
        hip-kernel-provider-lazy-decline
        hip-kernel-provider-lazy-reload)
    add_test(NAME hip-kernel-provider-installed-ctest-file-parses
             COMMAND ${CMAKE_COMMAND}
                     "-DINSTALLED_CTEST_FILE=${_hkp_installed_ctest_file}"
                     "-DSCRATCH_DIR=${CMAKE_CURRENT_BINARY_DIR}/installed_ctest_file_listing"
                     "-DCTEST_COMMAND=${CMAKE_CTEST_COMMAND}"
                     "-DREQUIRED_TESTS=${_hkp_installed_required_tests}"
                     -P "${_hkp_list_installed_ctest_script}")
    set(_hkp_installed_ctest_parse_tiers "quick;standard;comprehensive;full;ffm-quick;ffm-full")
    set_tests_properties(hip-kernel-provider-installed-ctest-file-parses PROPERTIES
        LABELS "${_hkp_installed_ctest_parse_tiers};${_hkp_lazy_decline_labels}"
        FAIL_REGULAR_EXPRESSION "Parse error;CMake Error"
        TIMEOUT 60)

    # The cross-cutting cases of the lazy runtime over the engines this build ships (RFC 0028
    # § 7.1): the census, the mis-tag guard, applicability-path parity, concurrent first use,
    # by-id and restore. The census holds the engines loaded from the production root equal
    # to the UEDs staged in it, and cross-checks each staged shard against
    # HKP_PRODUCT_ENGINES_BY_ARCH, the `<arch>=<engine>` pairs of hkp_product_engines_by_arch()
    # (arch-agnostic, so the binary stays target-neutral); a shard that answer does not name
    # (one only wildcard packs reach), or every shard when HKP_PRODUCT_ENGINES_BY_ARCH_KNOWN
    # is 0, is reported as not cross-checked. HKP_SHIPPED_UED_NAMES, every UED of the shipped
    # descriptor tree, lets a shipped engine the root does not load be reported as not covered.
    target_sources(hip_kernel_provider_tests PRIVATE core/TestLazyEngineSelection.cpp)
    file(GLOB_RECURSE _hkp_shipped_ued_files CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/descriptors/*.ued.json")
    set(_hkp_shipped_ued_names "")
    foreach(_hkp_ued_file IN LISTS _hkp_shipped_ued_files)
        file(READ "${_hkp_ued_file}" _hkp_ued_text)
        # Authored descriptors are strict JSON (hkp_pack rejects comments), so this parse
        # matches what ships.
        string(JSON _hkp_ued_name ERROR_VARIABLE _hkp_ued_err GET "${_hkp_ued_text}" name)
        if(_hkp_ued_err)
            message(FATAL_ERROR
                "${_hkp_ued_file}: cannot read `name` (${_hkp_ued_err}); a UED must be strict "
                "JSON with no // or /* */ comments (RFC 0020 § 4.4)")
        endif()
        list(APPEND _hkp_shipped_ued_names "${_hkp_ued_name}")
    endforeach()
    string(REPLACE ";" "," _hkp_shipped_ued_names "${_hkp_shipped_ued_names}")
    hkp_product_engines_by_arch(_hkp_lazy_census_known _hkp_lazy_census_pairs)
    if(_hkp_lazy_census_known)
        set(_hkp_lazy_census_known 1)
    else()
        set(_hkp_lazy_census_known 0)
    endif()
    string(REPLACE ";" "," _hkp_lazy_census_pairs "${_hkp_lazy_census_pairs}")
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HKP_SHIPPED_UED_NAMES="${_hkp_shipped_ued_names}"
        HKP_PRODUCT_ENGINES_BY_ARCH="${_hkp_lazy_census_pairs}"
        HKP_PRODUCT_ENGINES_BY_ARCH_KNOWN=${_hkp_lazy_census_known})

    # RFC 0028 § 7.1 host-only completion. The case interposes HIP's allocation, code-object
    # load and unload, synchronization and device-query entry points and HIPRTC's program
    # entry points, forwarding each to libamdhip64 or libhiprtc; the binary exports exactly
    # those interposers so a call from inside a shared library reaches them too (ELF only; the
    # cases skip elsewhere).
    target_sources(hip_kernel_provider_tests PRIVATE core/TestLazyHostOnlyCompletion.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_hkp_hip_interposers "${CMAKE_CURRENT_SOURCE_DIR}/core/HipCallInterposers.list")
        target_link_options(hip_kernel_provider_tests PRIVATE
            "LINKER:--dynamic-list=${_hkp_hip_interposers}")
        set_property(TARGET hip_kernel_provider_tests APPEND PROPERTY
            LINK_DEPENDS "${_hkp_hip_interposers}")
        target_link_libraries(hip_kernel_provider_tests PRIVATE ${CMAKE_DL_LIBS})
    endif()

    # The hipkernel:AttentionGeneralBwd replay corpus: graphs with the verdict and plan
    # rocKE's Python reaches on them. Staged in the test descriptor tree beside the kpack
    # fixture, outside every discovery root, and named binary-relative for the same reason.
    set(_hkp_general_bwd_corpus_subdir "attention_general_bwd_corpus")
    foreach(_corpus_arch gfx942 gfx950)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/attention_general_bwd/corpus_${_corpus_arch}.jsonl"
            "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${_hkp_general_bwd_corpus_subdir}/corpus_${_corpus_arch}.jsonl"
            COPYONLY)
        # The reference plans of the alternate main kernels, joined to the corpus on entry id.
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/attention_general_bwd/alternates_${_corpus_arch}.jsonl"
            "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${_hkp_general_bwd_corpus_subdir}/alternates_${_corpus_arch}.jsonl"
            COPYONLY)
    endforeach()
    target_compile_definitions(hip_kernel_provider_tests PRIVATE
        HIPKERNELPROVIDER_GENERAL_BWD_CORPUS_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${_hkp_general_bwd_corpus_subdir}")

    # This binary reads the per-arch descriptors and archives the packing roots stage under
    # test_arch_content/, and each packing target is reachable only through ALL.
    # Building this binary by name -- what `ninja check` does -- otherwise runs the cases
    # against a directory that does not exist yet, and they skip rather than fail.
    # Each descriptor set has its own staging target. Name each one individually.
    foreach(_hkp_set hkp_packaging_unit hkp_packaging_unit_shared)
        if(TARGET ${_hkp_set})
            add_dependencies(hip_kernel_provider_tests ${_hkp_set})
            add_dependencies(hip_kernel_provider_census_tests ${_hkp_set})
        endif()
    endforeach()

    # The multi-launch set is read by this binary alone, and by no census entry.
    if(TARGET hkp_packaging_multi_launch)
        add_dependencies(hip_kernel_provider_tests hkp_packaging_multi_launch)
    endif()

    # FlyDSL's kernels, and the HipMlops bundles (HKP_HIP_MLOPS_SHIPPED above), ship in the
    # production shard, which the unit root main() resolves does not reach,
    # so their device cases would find no descriptor for their engine. The binary
    # therefore names the production root as an ADDITIVE one, as the integration binary
    # does, and is built after the pack that fills it.
    #
    # The ordinary binary only. A census addresses exactly one shard through an explicit
    # HIPDNN_DESCRIPTOR_DIR, and a second root reachable from that process would put
    # kernels in its inventory that the entry running it never named.
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE OR HKP_HIP_MLOPS_SHIPPED)
        if(TARGET hkp_packaging_product)
            add_dependencies(hip_kernel_provider_tests hkp_packaging_product)
        endif()
        target_compile_definitions(hip_kernel_provider_tests PRIVATE
            HIPKERNELPROVIDER_ADDITIVE_PRODUCT_DESCRIPTOR_RELDIR="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}")

        # The shipped-tree cases of the lazy runtime (TestLazyShippedEngineSelection: census,
        # mis-tag guard, zero-non-UED-at-load, applicability-path parity, by-id and concurrent
        # first use) over the production root named above. The tier suites run them too, but
        # only the host label reaches a runner without a GPU, so they get an entry of their
        # own, which hipdnn-linux-l1-census runs over its multi-arch shards. Each case skips
        # when the root is absent, and a skip is a ctest pass, so a skipped case fails this
        # entry, as does a filter that selects nothing. Left out: the not-covered report,
        # which skips whenever the build packs fewer engines than the tree ships (rocKE off),
        # and, off Linux, the host-only completion case, which needs ELF symbol interposition.
        # Registered only where the product pack stages the root. Its tier comes from
        # HKP_PACK_test_categories_external.yaml.
        if(TARGET hkp_packaging_product)
            set(_hkp_lazy_shipped_excluded
                "TestLazyShippedEngineSelection.EveryShippedEngineThisBuildDoesNotPackIsReportedNotCovered")
            if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
                string(APPEND _hkp_lazy_shipped_excluded
                    ":TestLazyShippedEngineSelection.CompletingEveryShippedEngineByIdMakesNoCountedHipCall")
            endif()
            add_test(NAME hip-kernel-provider-lazy-shipped-host
                     COMMAND hip_kernel_provider_tests
                             "--gtest_filter=TestLazyShippedEngineSelection.*-${_hkp_lazy_shipped_excluded}"
                     WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
            # TIMEOUT: every case walks the whole multi-arch product root, and the mis-tag
            # guard also builds each shipped engine eagerly per claimed architecture.
            set_tests_properties(hip-kernel-provider-lazy-shipped-host PROPERTIES
                LABELS "unit_test;hip-kernel-provider;host"
                ENVIRONMENT "${TEST_ENVIRONMENT}"
                FAIL_REGULAR_EXPRESSION "\\[  SKIPPED \\];\\[==========\\] 0 tests from"
                TIMEOUT 900)
            if(TEST_ENVIRONMENT_MODIFICATION)
                set_tests_properties(hip-kernel-provider-lazy-shipped-host PROPERTIES
                    ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
            endif()
        endif()
    endif()

    # The ASM SDPA engine's L1 models ship loose in the production tree, under asm_sdpa/,
    # which the unit root does not reach. EachDeclaredModelEstimatesOnItsArchitecture asks
    # the engine for estimates from them, so main() names that one folder as an additive root
    # (not the whole production tree, whose packs every other suite here would then load) and
    # the binary is built after whichever step stages it: the product pack, or the provider's
    # own copy when production packaging is dormant.
    #
    # The case also gets the directory the binary is built into. It only compares that with
    # its own directory, to tell the build tree (where every model is staged) from an install
    # (which TheRock splits per GPU family); it never reads descriptors from it.
    if(asm_sdpa IN_LIST HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES)
        if(TARGET hkp_packaging_product)
            add_dependencies(hip_kernel_provider_tests hkp_packaging_product)
        else()
            add_dependencies(hip_kernel_provider_tests asm_sdpa_engine_descriptors)
        endif()
        target_compile_definitions(hip_kernel_provider_tests PRIVATE
            HIPKERNELPROVIDER_ASM_SDPA_DESCRIPTOR_RELDIR="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}/asm_sdpa"
            HIPKERNELPROVIDER_ASM_SDPA_TEST_BUILD_DIR="$<TARGET_FILE_DIR:hip_kernel_provider_tests>")
    endif()

    # The packed-load test also reads the slotted fixtures' shards (RFC 0021), beside the
    # unit tree. The fixed-arch roots pack only for their arch (_hkp_wire_fixed_arch_root);
    # the test decides from the staged shards, so no define follows GPU_TARGETS. rocKE is
    # the only thing it is told.
    foreach(_hkp_slotted hkp_packaging_slotted hkp_packaging_slotted_hsaco
                         hkp_packaging_slotted_multi_launch)
        if(TARGET ${_hkp_slotted})
            add_dependencies(hip_kernel_provider_tests ${_hkp_slotted})
        endif()
    endforeach()
    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        target_compile_definitions(hip_kernel_provider_tests PRIVATE
            HIPKERNELPROVIDER_ENABLE_ROCKE)
    endif()

    # The census binary additionally reads the production shard, which is wired only
    # where a production root holds descriptors this build packs for. Absent, there is
    # nothing to depend on and no entry is registered against it either.
    if(TARGET hkp_packaging_product)
        add_dependencies(hip_kernel_provider_census_tests hkp_packaging_product)
    endif()

    # The parent of the unit descriptor sets, and the only root this binary reads.
    # A walk of a parent reaches every subtree staged under it, so a further pack
    # there comes under the check with no edit here.
    hkp_verify_embedded_sources(
        TARGET hip_kernel_provider_tests
        STAGED_DESCRIPTOR_ROOTS ${HIPKERNELPROVIDER_UNIT_BUILD_DIR}
        PACK_NAMES unit unit_shared
    )

    # One census entry per architecture the `unit` pack was wired for, each running this
    # binary against that pack's own shard. A census entry names one shard and the listener
    # requires every case in the suite to pass without skipping, so only a single-pack suite
    # qualifies: every TestPointwisePacks case reads loadedSet("hipkernel:Pointwise"), which
    # the `unit` root holds, while TestConvFwdPack reaches across unit and unit_shared and
    # is censused nowhere.
    #
    # EXPECTED_CASES pins the suite's case-name set: the listener builds its obligations
    # from the suite itself, so a dropped case takes its obligation with it and the pin is
    # what notices. Each entry is registered with three controls -- the suite with every
    # case filtered out, a root that does not exist, and a pin naming an unregistered case
    # -- each matched against the diagnostic it must provoke.
    hkp_register_census_tests(
        TARGET hip_kernel_provider_census_tests
        PACK_NAME unit
        SUITES TestPointwisePacks
        EXPECTED_CASES
            EachPackShipsThreeKernelsCoveringTwoBlockSizesAndTwoDataTypes
            EveryKernelNamesItsPacksEmbeddedSource
            EveryEmbeddedSourceKeyResolvesInTheCompiledInTable
            EveryPackNamesTheArchitectureItWasPackedFor
            EveryPackSharesTheEngineDispatchAndAllButOneMatcher
            ExposesBlockSizeAsAKnobAndDtypeAsInternal
            MatchersCoverBothScopes
            SubtractsInTheRightDirection
    )

    hkp_product_offers_engine(_standalone_pointwise_available "hipkernel:StandalonePointwise")
    if(_standalone_pointwise_available)
        if(TARGET hkp_packaging_product)
            add_dependencies(hip_kernel_provider_tests hkp_packaging_product)
        endif()
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            SUITES TestStandalonePointwisePacks
            EXPECTED_CASES
                ShipsOneShapeDynamicKernelPerArchitecture
                EveryKernelDeclaresTheDynamicLaunchSignature
        )
    endif()

    # FlyDSL's kernels ship in the production shard, so their census addresses that
    # pack, narrowed to the architectures FlyDSL ships for: the product pack may be
    # wired for an architecture FlyDSL has no objects for, where these suites would find
    # no set. ACTIVE rather than the option: with the option ON for an architecture no
    # kernels are checked in for, FlyDSL stands down and there is nothing to census.
    #
    # The TestFlydsl*Packs suites are the FlyDSL suites that qualify, and they have files
    # of their own in the census binary for that reason. FlyDSL's GPU suites skip, which a
    # census entry treats as a failure; its matcher-acceptance suites are TEST_P; and its
    # remaining host suites build graphs in-process instead of reading loadedSet(), so
    # censusing one would stay green against an empty shard -- the exact miss the census
    # exists to catch. Every case below opens by reading the staged set.
    #
    # Each op's census reads only the shards that op ships objects for
    # (HIPKERNELPROVIDER_FLYDSL_ARCHS_<op>): ops ship for different architectures, and a
    # suite addressing a shard its op is absent from would fail.
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_rmsnorm)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_rmsnorm}
            SUITES TestFlydslRmsNormPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsTheGenericTierPerFormAndBakedTiersFor16Bit
                UnderstandsRuntimeEpsilonGraphsButNotAlignedOnes
                EveryKernelDeclaresTheNineSlotSignature
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_rmsnorm_bwd)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_rmsnorm_bwd}
            SUITES TestFlydslRmsNormBwdPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsTheGenericTiersPerFormAndBakedWidthsFor16Bit
                EveryKernelDeclaresThePartialKernelsSignature
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna}
            SUITES TestFlydslSdpaCdnaPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsUniqueObjectsAndOneTopServeAllPerClass
                ShipsTheF32Objects
                RanksTheNarrowerBucketFirst
                RanksDefaultTilesAboveShortQueryCompanionsAtLongSeq
                ShipsTheWideAndPairBuckets
                StagesTheHeadDim256KeysInChunksOn64KiBParts
                EveryKernelDeclaresItsFamilysSignature
        )
        # The knob-tuple sweep is its own suite so its entries can sit in a slower tier than the
        # rest of the census (HKP_PACK_test_categories_external.yaml). That file keys the
        # comprehensive tier on the suite name's KnobTuples suffix, so a rename moves it to quick.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna}
            SUITES TestFlydslSdpaCdnaKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_dualwave)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_dualwave}
            SUITES TestFlydslSdpaCdnaDualwavePacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsUniqueObjectsAndOneTopServeAllPerClass
                EveryKernelDeclaresItsFamilysSignature
                ServesHeadDim256OnFourWaves
                DeclaresItsNumericalNotes
        )
        # Comprehensive tier by the KnobTuples suffix, as above.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_dualwave}
            SUITES TestFlydslSdpaCdnaDualwaveKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_decode)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_decode}
            SUITES TestFlydslSdpaCdnaDecodePacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsUniqueObjectsAndOneTopServeAllPerClass
                EveryKernelDeclaresItsFamilysSignature
                DeclaresItsNumericalNotes
        )
        # Comprehensive tier by the KnobTuples suffix, as the sweeps above.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_cdna_decode}
            SUITES TestFlydslSdpaCdnaDecodeKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna)
        # A second suite over the same shard: one EXPECTED_CASES list pins one suite.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna}
            SUITES TestFlydslSdpaRdnaPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsEverySpecializedAndGenericVariantOnce
                RanksTheNarrowestServingObjectFirst
                RanksNarrowerTiersAboveWiderPreferredTiles
                EveryKernelDeclaresTheFiftyFiveSlotSignature
        )
        # Comprehensive tier by the KnobTuples suffix, as the CDNA engines' sweeps above.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna}
            SUITES TestFlydslSdpaRdnaKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_aiw)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_aiw}
            SUITES TestFlydslSdpaAiwPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsEveryVariantOnce
                RanksNarrowerTiersAboveWiderPreferredTiles
                EveryKernelDeclaresTheFiftyEightSlotSignature
        )
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_aiw}
            SUITES TestFlydslSdpaAiwKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250}
            SUITES TestFlydslSdpaGfx1250Packs
            EXPECTED_CASES
                CumulativeLengthsReachTheMatcher
                InstalledCatalogCoversIndependentPairsAndArbitraryGqa
                InstalledCatalogPreservesScaleDropoutBiasPaddingAndHeadPadCoverage
                InstalledCatalogServesExpandedBiasInBothBiasPrecisions
                InstalledFloatCatalogBoundsEachWidthIndependently
                InstalledMlaCatalogCoversRuntimeWidthsAndRejectsOutOfTierPairs
        )
        # Comprehensive tier by the KnobTuples suffix, as the other forward SDPA sweeps above.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250}
            SUITES TestFlydslSdpaGfx1250KnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250_prefill)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250_prefill}
            SUITES TestFlydslSdpaGfx1250PrefillPacks
            EXPECTED_CASES
                InstalledPerformanceCohortsHonorExactPairsRatiosAndMasks
        )
        # Comprehensive tier by the KnobTuples suffix, as the other forward SDPA sweeps above.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_gfx1250_prefill}
            SUITES TestFlydslSdpaGfx1250PrefillKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_bwd_merged)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_bwd_merged}
            SUITES TestFlydslSdpaBwdPacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsEveryMergedRowOnce
                EveryKernelDeclaresTheMergedSignature
                DeclaresASchemaAtLeastTheRaggedOffsetMultiplierFloor
                ServesStampedRaggedGraphsAndDeclinesTheFieldsTheMatcherRejects
                ReportsThePlanSerializationNote
                DeclaresItsNumericalNotes
        )
    endif()
    # The split engine's slots are ops of their own (prep, dkdv, dq); its descriptor-only
    # engine folder has none. Register only where all three slots ship. The census uses
    # concrete inventories on gfx950, gfx942, gfx90a and gfx1250 and generic inventories
    # on the other RDNA members. The merged engine above ships only on gfx950.
    set(_hkp_split_arches)
    foreach(_arch IN LISTS HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_bwd_dq)
        if(_arch IN_LIST HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_bwd_prep
           AND _arch IN_LIST HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_bwd_dkdv)
            list(APPEND _hkp_split_arches ${_arch})
        endif()
    endforeach()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND _hkp_split_arches)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_split_arches}
            SUITES TestFlydslSdpaBwdSplitPacks
            EXPECTED_CASES
                IsOneSlottedEngineWithANativeGraphMatchAndAKernelMatcherPerSlot
                ShipsEverySplitRowOnceAndNoKernelInTwoSlots
                EveryKernelDeclaresItsSlotsSignature
                EveryVerdictRowIsServedOrDeclinedAsTheTableSays
                EveryServedRowsSlotCatalogsHaveUniqueEnrolledKnobTuples
                DeclaresASchemaAtLeastTheRaggedOffsetMultiplierFloor
                ServesStampedRaggedGraphsAndDeclinesTheFieldsTheMatcherRejects
                SerializationRequiresPacksForEverySlot
                ReportsThePlanSerializationNote
                TheChunkContractKeepsAnAlignedBiasOffDirectRowsWithAStagedAlternative
                PrepVecTailIsOneOnTheCdna9RowsAndTheKmdDefaultElsewhere
                EveryProbeGraphIsServedByTheRowsTheModelNames
                TheCoverageConstantsAreTheHeadDimsTheShippedParityRowsServe
                DeclaresItsNumericalNotes
                ServesFloatUnequalHeadDimsOnPaddedRows
        )
        if("gfx1250" IN_LIST _hkp_split_arches)
            hkp_register_census_tests(
                TARGET hip_kernel_provider_census_tests
                PACK_NAME product
                ARCHES gfx1250
                SUITES TestFlydslSdpaBwdGfx1250FixedSchedules
                EXPECTED_CASES
                    ServesExplicitAlignmentAtItsSchemaFloor
            )
        endif()
    endif()
    # The host half of the split engine's parity cases checks the gfx11, gfx12, gfx90a and gfx942
    # shards against the matcher contract. The suite is compiled into the census binary whatever GPU_TARGETS
    # holds: TheRock installs one copy of that binary for every family's test job, so a
    # copy built without gfx11 targets must still contain the suite a gfx11 entry runs. The
    # suite skips, which a census entry reports as a failure, when the shard it is handed
    # holds no pack of the entry's family. Only the registration is per arch: an entry for each
    # gfx11, gfx12, gfx90a and gfx942 arch the three slot ops ship for, and none in a configuration
    # without one.
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
        target_sources(hip_kernel_provider_census_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestFlydslSdpaBwdParityGraphs.cpp
        )
    endif()
    set(_hkp_parity_split_arches)
    foreach(_arch IN LISTS _hkp_split_arches)
        if(_arch MATCHES "^gfx11" OR _arch MATCHES "^gfx12" OR _arch STREQUAL "gfx90a" OR _arch STREQUAL "gfx942")
            list(APPEND _hkp_parity_split_arches ${_arch})
        endif()
    endforeach()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND _hkp_parity_split_arches)
        # The pin names the parameterised cases of FlydslSdpaBwdParityCases.hpp, one per
        # case of the shared list the device half also launches.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_parity_split_arches}
            SUITES TestFlydslSdpaBwdParityGraphs
            EXPECTED_CASES
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesBottomRightCausalCrossAttentionWithFewerQueriesThanKeys
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesBottomRightCausalCrossAttentionWithMoreQueriesThanKeys
                IsServedOrDeclinedAsTheMatcherContractStates/AppliesASlidingWindowNarrowerThanATile
                IsServedOrDeclinedAsTheMatcherContractStates/AppliesALeftOnlyWindow
                IsServedOrDeclinedAsTheMatcherContractStates/AppliesABandToTheRightOfTheDiagonal
                IsServedOrDeclinedAsTheMatcherContractStates/AppliesAWideBandWithMoreQueriesThanKeys
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAValueHeadDimNarrowerThanTheQueryOne
                IsServedOrDeclinedAsTheMatcherContractStates/ServesANarrowerValueHeadDimOverGroupedCrossAttention
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAValueHeadDimWiderThanTheQueryOne
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAWiderValueHeadDimWithABias
                IsServedOrDeclinedAsTheMatcherContractStates/ZeroesRowsNoKeyReaches
                IsServedOrDeclinedAsTheMatcherContractStates/ZeroesRowsATopLeftCausalWindowStartsPastTheKeys
                IsServedOrDeclinedAsTheMatcherContractStates/ZeroesRowsALeftOnlyWindowStartsPastTheKeys
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsAtTheLowestFiniteValueInBf16
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsAtTheLowestFiniteValueInF16
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsAtTheLowestFiniteValueInFp32
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsWithMinusInfinityInBf16
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsWithMinusInfinityInF16
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksWholeRowsWithMinusInfinityInFp32
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksLeadingKeysWithMinusInfinityInBf16
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasThatMasksLeadingKeysWithMinusInfinityInFp32
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim256CausalGroupedQueryAttention
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim256NonCausal
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesAGenericHeadDim40
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesAGenericHeadDim80
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesAGenericHeadDim152
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesAGenericHeadDim192
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesAGenericHeadDim240
                IsServedOrDeclinedAsTheMatcherContractStates/AddsAPerHeadBiasAtHeadDim128
                IsServedOrDeclinedAsTheMatcherContractStates/AddsABiasInTheQueryDtype
                IsServedOrDeclinedAsTheMatcherContractStates/AddsAnFp32BiasToAnFp32Query
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAnFp32BiasBesideAHalfQuery
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAnFp32BiasBesideABf16Query
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAnFp32BiasAndDbiasBesideAHalfQuery
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesADbiasWhoseRowsAreNotAWholeVectorApart
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesABiasPitchThatLeavesTheDbiasUnaligned
                IsServedOrDeclinedAsTheMatcherContractStates/ReadsKAndVThroughTheirHeadGroups
                IsServedOrDeclinedAsTheMatcherContractStates/ReadsKAndVThroughOneHeadForAMultiQueryGroup
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAVWithHeadsOfItsOwn
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAVWithMoreHeadsThanKUnderGroupedQueries
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAVWithFewerHeadsThanKUnderCausalGroupedQueries
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesVHeadsOfItsOwnWithABias
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesVHeadsOfItsOwnUnderFp32
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesVHeadsOfItsOwnWithRaggedKeys
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesQueryHeadsThatAreNotAMultipleOfTheValueHeads
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadMajorStrides
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesSequenceMajorStrides
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesPackedQkvViews
                IsServedOrDeclinedAsTheMatcherContractStates/ReadsVAndDoAndTheLseThroughTheirOwnLayouts
                IsServedOrDeclinedAsTheMatcherContractStates/ReadsARuntimeScaleAtExecute
                IsServedOrDeclinedAsTheMatcherContractStates/AppliesTheDefaultScaleWhenTheGraphGivesNone
        )
    endif()
    # The generic RDNA4 wide ladder is not the concrete gfx1250 catalog. The
    # latter's width boundaries are pinned by its split-pack probes.
    set(_hkp_parity_gfx12_arches)
    foreach(_arch IN LISTS _hkp_parity_split_arches)
        if(_arch MATCHES "^gfx12" AND NOT _arch STREQUAL "gfx1250")
            list(APPEND _hkp_parity_gfx12_arches ${_arch})
        endif()
    endforeach()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND _hkp_parity_gfx12_arches)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_parity_gfx12_arches}
            SUITES TestFlydslSdpaBwdParityGraphsGfx12Wide
            EXPECTED_CASES
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim300OnTheDkdv320AndDq384Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim320OnTheDkdv320AndDq384Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim384OnTheDkdv384AndDq384Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim400OnTheDkdv448AndDq512Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim448OnTheDkdv448AndDq512Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim512OnTheDkdv512AndDq512Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesHeadDim512NonCausal
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAValueHeadDimNarrowerThanAWideQueryOne
                IsServedOrDeclinedAsTheMatcherContractStates/ServesAValueHeadDimWiderThanTheQueryOneOnAWideRung
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesFp32HeadDim512
                IsServedOrDeclinedAsTheMatcherContractStates/ComputesFp32HeadDim300OnTheDkdv512AndDq512Rungs
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesHeadDim513
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesHeadDim640
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesAQueryHeadDimPast512
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesAValueHeadDimPast512
                IsServedOrDeclinedAsTheMatcherContractStates/DeclinesFp32HeadDim768
        )
    endif()
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna_decode)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna_decode}
            SUITES TestFlydslSdpaRdnaDecodePacks
            EXPECTED_CASES
                IsOnePackWithAGraphMatchAndOneKernelScopedMatcher
                ShipsEveryDecodeVariantOnce
                RanksTheNarrowestServingObjectFirst
                EveryKernelDeclaresTheFortyFourSlotSignature
                DeclaresItsNumericalNotes
        )
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${HIPKERNELPROVIDER_FLYDSL_ARCHS_sdpa_rdna_decode}
            SUITES TestFlydslSdpaRdnaDecodeKnobTuples
            EXPECTED_CASES
                EveryGraphsCandidatesHaveDistinctKnobTuples
        )
    endif()
    # The trained rankers (L2) of every FlyDSL engine, over every architecture a FlyDSL op
    # ships for: one suite, because each case checks whichever FlyDSL engines the shard
    # holds. Their engine predictors (L1) are TestShippedEnginePredictors' below.
    # HKP_REQUIRE_DVC_DESCRIPTORS is set on the file with the rocKE ModelBinding files below.
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
        set(_hkp_flydsl_model_arches "")
        foreach(_hkp_op rmsnorm rmsnorm_bwd sdpa_aiw sdpa_cdna sdpa_cdna_decode sdpa_cdna_dualwave
                        sdpa_rdna sdpa_rdna_decode sdpa_gfx1250 sdpa_gfx1250_prefill
                        sdpa_bwd_merged sdpa_bwd_split)
            list(APPEND _hkp_flydsl_model_arches ${HIPKERNELPROVIDER_FLYDSL_ARCHS_${_hkp_op}})
        endforeach()
        list(REMOVE_DUPLICATES _hkp_flydsl_model_arches)
        if(_hkp_flydsl_model_arches)
            hkp_register_census_tests(
                TARGET hip_kernel_provider_census_tests
                PACK_NAME product
                ARCHES ${_hkp_flydsl_model_arches}
                SUITES TestFlydslModelBinding
                EXPECTED_CASES
                    EveryBoundL2KernelRankerLoads
            )
        endif()
    endif()

    # Every engine-prediction (L1) model the product shard ships, for every kernel-ingestor
    # engine whatever its family: each must load and record the selector revision this build
    # computes, or GenericEngine refuses it at runtime with one log line and ranks the engine
    # without an estimate. One entry per architecture the product pack stages a shard for
    # (an architecture no enabled engine ships for has none to read); a shard that binds no
    # L1 has nothing to refuse, and engines this build does not pack are named, not checked.
    # The ASM SDPA engine's L1s are not descriptor sets: TestAsmSdpaEngine checks theirs.
    hkp_product_shard_arches(_hkp_product_shard_arches)
    if(_hkp_product_shard_arches)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_product_shard_arches}
            SUITES TestShippedEnginePredictors
            EXPECTED_CASES
                EveryEnginePredictorThisShardShipsMatchesThisBuild
        )
    else()
        message(STATUS
            "hkp: the product pack stages no shard in this configuration, so "
            "TestShippedEnginePredictors is not registered.")
    endif()

    # The cases every generated Test<Engine>Packs suite below registers, shared by the
    # attention and RDNA calls.
    set(_hkp_generated_packs_cases
        LoadsExactlyTheEmittedPacks
        LoadsExactlyTheEmittedKernels
        EveryLoadedDescriptorCoversTheRequestedArch
        EveryKernelDeclaresTheEmittedRuntimeSourceKind
        DeclaresTheConfiguredSdkVersion
        ExposesTheConfiguredKnobs
        RanksThroughItsRegisteredScoreSymbol
        CarriesNoGraphScopedMatcher
        CarriesExactlyOneSharedKernelScopedMatcher
    )

    # A suite whose engine config declares behavior_notes renders one more case. The list
    # names those suites; keep it in step with the configs' engine.behavior_notes.
    set(_hkp_behavior_notes_suites
        TestGfx950AttentionDensePacks
        TestGfx1151WmmaAttentionPacks
        TestGfx1151WmmaAttentionDecodePacks
    )
    # A suite whose engine config declares numerical_notes, an empty list included, renders
    # one more case. The list names those suites; keep it in step with the configs'
    # engine.numerical_notes.
    set(_hkp_numerical_notes_suites
        TestGfx950AttentionDensePacks
        TestGfx942AttentionDensePacks
        TestGfx942AttentionUnified2DPacks
        TestGfx942AttentionUnified3dPacks
        TestGfx950AttentionUnified2DPacks
        TestGfx950AttentionUnified3DPacks
        TestGfx1151WmmaAttentionPacks
        TestGfx1151WmmaAttentionDecodePacks
    )
    # _hkp_generated_packs_cases_for(<out> <suite>): the cases <suite> registers.
    function(_hkp_generated_packs_cases_for out_var suite)
        set(_cases ${_hkp_generated_packs_cases})
        if(suite IN_LIST _hkp_behavior_notes_suites)
            list(APPEND _cases DeclaresItsConfiguredBehaviorNotes)
        endif()
        if(suite IN_LIST _hkp_numerical_notes_suites)
            list(APPEND _cases DeclaresItsNumericalNotes)
        endif()
        set(${out_var} ${_cases} PARENT_SCOPE)
    endfunction()

    # Census for each HKP_PINNED_ATTENTION_ENGINES engine's production pack (the table is in
    # ../CMakeLists.txt). Each reads only the product shard, so it is eligible for census
    # registration.
    #
    # The predicate and ARCHES narrow independently -- whether `product` carries THIS
    # bundle at all, and which of its wired architectures the bundle emits for. Either
    # alone lets a census address a shard its suite has nothing to say about.
    #
    # The Pointwise call above needs neither: its fixtures are the unit root itself, and
    # they cover every architecture it is wired for.
    #
    # An engine with hand-written companion suites lists each one's cases below under
    # _hkp_<stem>_cases_<arch>_<snake slug>, the companion's suite being
    # Test<local><Suite> for each <Suite> <stem> pair in _hkp_companion_suites. Each gets its
    # own call because a pin names one suite's cases. _hkp_<arch>_attention_<snake slug> is
    # left set for the cross-engine suite below.
    #   CatalogTiles checks every shipped kernel against the engine's own launchability rule.
    #   ModelBinding fails the build when a shipped trained ranker would be refused at
    #   runtime, which the engine otherwise only logs before ranking on priority. A model
    #   whose model.bin was not pulled is packed without its UHD, with a warning and an entry
    #   in hkp-unpulled-models.record; the suite tolerates an absent UHD only when that record
    #   names it, and never when HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS is ON, which it
    #   learns from the compile definition below.
    set(_hkp_companion_suites CatalogTiles catalog_tiles ModelBinding model_binding)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestGfx942AttentionUnified2DModelBinding.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestGfx942AttentionUnified3dModelBinding.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestGfx942AttentionDenseModelBinding.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestGfx1250ConvDgradAotModelBinding.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestFlydslModelBinding.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestShippedEnginePredictors.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestModelBindingSupport.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestEnginePredictorCensus.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engines/kernel_ingestor_engine/packs/TestAttentionGeneralBwdModelBinding.cpp"
        PROPERTIES COMPILE_DEFINITIONS
            "HKP_REQUIRE_DVC_DESCRIPTORS=$<BOOL:${HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS}>")
    set(_hkp_catalog_tiles_cases_gfx950_dense EveryShippedKernelsTileIsOneTheEngineLaunches
        EveryShippedKernelTakesTheArgumentsTheEngineLaunches
        EveryShippedKernelReadsItsStridesAsRockeSaysItDoes)
    set(_hkp_catalog_tiles_cases_gfx950_unified_2d
        EveryShippedKernelsGeometryIsOneTheEngineLaunches)
    set(_hkp_catalog_tiles_cases_gfx950_unified_3d
        EveryShippedKernelsGeometryIsOneTheEngineLaunches
        EveryEntryLaunchesItsSegmentAndReduceKernels)
    set(_hkp_catalog_tiles_cases_gfx942_dense EveryShippedKernelsTileIsOneTheEngineLaunches
        EveryShippedKernelTakesTheArgumentsTheEngineLaunches
        EveryShippedKernelReadsItsStridesAsRockeSaysItDoes)
    set(_hkp_catalog_tiles_cases_gfx942_unified_2d
        EveryShippedKernelsGeometryIsOneTheEngineLaunches
        EveryCellShipsItsHeadSizesDefaultGeometry
        EveryCellShipsAProductionStackKernel
        EveryShippedKernelIsBottomRightCausalWithoutAWindow
        TheShippedGqaRatioListIsTheCatalogsRatios)
    set(_hkp_model_binding_cases_gfx942_unified_2d
        TheBoundL2TflopsRankerLoads
        TheBoundL1EnginePredictorLoadsAndMatchesThisBuild)
    set(_hkp_model_binding_cases_gfx942_unified_3d
        TheBoundL2KernelRankerLoads
        TheBoundL1EnginePredictorLoadsAndMatchesThisBuild)
    set(_hkp_model_binding_cases_gfx942_dense
        TheBoundL2KernelRankerLoads
        TheBoundL1EnginePredictorLoadsAndMatchesThisBuild)

    set(_engines ${HKP_PINNED_ATTENTION_ENGINES})
    while(_engines)
        list(POP_FRONT _engines _arch _snake _local _filter_var _toml _categories_var)
        hkp_product_ships_engine_for_arch(_hkp_${_arch}_attention_${_snake}
                                          "hipkernel:${_local}" ${_arch})
        if(_hkp_${_arch}_attention_${_snake})
            _hkp_generated_packs_cases_for(_hkp_cases Test${_local}Packs)
            hkp_register_census_tests(
                TARGET hip_kernel_provider_census_tests
                PACK_NAME product
                ARCHES ${_arch}
                SUITES Test${_local}Packs
                EXPECTED_CASES ${_hkp_cases}
            )
        else()
            message(STATUS
                "hkp: this configuration does not ship hipkernel:${_local} for "
                "${_arch}, so its census is not registered.")
        endif()
        set(_companions ${_hkp_companion_suites})
        while(_companions)
            list(POP_FRONT _companions _suite _stem)
            if(_hkp_${_arch}_attention_${_snake}
               AND DEFINED _hkp_${_stem}_cases_${_arch}_${_snake})
                hkp_register_census_tests(
                    TARGET hip_kernel_provider_census_tests
                    PACK_NAME product
                    ARCHES ${_arch}
                    SUITES Test${_local}${_suite}
                    EXPECTED_CASES ${_hkp_${_stem}_cases_${_arch}_${_snake}}
                )
            endif()
            unset(_hkp_${_stem}_cases_${_arch}_${_snake})
        endwhile()
    endwhile()
    # The loop unsets each row's entries, so one left set names no row and its census would
    # silently never register.
    set(_hkp_companion_stems "")
    set(_companions ${_hkp_companion_suites})
    while(_companions)
        list(POP_FRONT _companions _suite _stem)
        list(APPEND _hkp_companion_stems ${_stem})
    endwhile()
    list(JOIN _hkp_companion_stems "|" _hkp_companion_stems)
    get_directory_property(_hkp_unmatched VARIABLES)
    list(FILTER _hkp_unmatched INCLUDE REGEX "^_hkp_(${_hkp_companion_stems})_cases_")
    if(_hkp_unmatched)
        message(FATAL_ERROR
            "hkp: ${_hkp_unmatched} names no HKP_PINNED_ATTENTION_ENGINES row's <arch> and "
            "<snake slug>, so its companion census would never register.")
    endif()

    # Census for the shape-generic AOT-instance pack, hipkernel:Gfx950ConvFwdAot.
    hkp_gfx950_conv_fwd_aot_available(_hkp_gfx950_conv_fwd_aot)
    if(_hkp_gfx950_conv_fwd_aot)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx950
            SUITES TestGfx950ConvFwdAotPacks
            EXPECTED_CASES
                LoadsExactlyTheEmittedPacks
                LoadsExactlyTheEmittedKernels
                EveryLoadedDescriptorCoversTheRequestedArch
                EveryKernelDeclaresTheEmittedRuntimeSourceKind
                DeclaresTheConfiguredSdkVersion
                ExposesTheConfiguredKnobs
                RanksThroughItsRegisteredScoreSymbol
                CarriesNoGraphScopedMatcher
                CarriesExactlyOneSharedKernelScopedMatcher
        )
    else()
        message(STATUS
            "hkp: this configuration does not ship hipkernel:Gfx950ConvFwdAot for "
            "gfx950, so its census is not registered.")
    endif()

    # Census for hipkernel:Gfx950ConvFwdAotSeed, the test-only seed catalog the
    # integration root carries. It reads that root's own shard, which this binary
    # otherwise never loads, so it also needs that pack built.
    hkp_gfx950_conv_fwd_aot_seed_available(_hkp_gfx950_conv_fwd_aot_seed)
    if(_hkp_gfx950_conv_fwd_aot_seed)
        add_dependencies(hip_kernel_provider_census_tests hkp_packaging_integration)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME integration
            ARCHES gfx950
            SUITES TestGfx950ConvFwdAotSeedPacks
            EXPECTED_CASES
                LoadsExactlyTheEmittedPacks
                LoadsExactlyTheEmittedKernels
                EveryLoadedDescriptorCoversTheRequestedArch
                EveryKernelDeclaresTheEmittedRuntimeSourceKind
                DeclaresTheConfiguredSdkVersion
                ExposesTheConfiguredKnobs
                RanksThroughItsRegisteredScoreSymbol
                CarriesNoGraphScopedMatcher
                CarriesExactlyOneSharedKernelScopedMatcher
        )
    else()
        message(STATUS
            "hkp: the integration root does not ship hipkernel:Gfx950ConvFwdAotSeed "
            "for gfx950, so its census is not registered.")
    endif()

    # Unified2D hands decode to Unified3D by a static rule, so with both engines shipped,
    # every 2D cell that rule hands off must have a 3D kernel.
    if(_hkp_gfx950_attention_unified_2d AND _hkp_gfx950_attention_unified_3d)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx950
            SUITES TestGfx950AttentionUnified2DDecodeHandoff
            EXPECTED_CASES
                EveryDecodeCellHandedToUnified3DHasAUnified3DKernel
        )
    endif()

    # The same boundary on gfx942: Unified2D hands decode at every (head size, GQA group) cell
    # Unified3d ships to Unified3d, so with both engines shipped each such 2D cell must have a 3D
    # kernel.
    if(_hkp_gfx942_attention_unified_2d AND _hkp_gfx942_attention_unified_3d)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx942
            SUITES TestGfx942AttentionUnified2DDecodeHandoff
            EXPECTED_CASES
                EveryDecodeCellHandedToUnified3dHasAUnified3dKernel
        )
    endif()

    # The general SDPA backward engine ships one prep and one or two main packs per
    # architecture into the product shard; each wired architecture's census checks its own.
    set(_hkp_general_bwd_arches "")
    foreach(_arch IN ITEMS gfx942 gfx950)
        hkp_product_ships_engine_for_arch(_hkp_ships "hipkernel:AttentionGeneralBwd" ${_arch})
        if(_hkp_ships)
            list(APPEND _hkp_general_bwd_arches ${_arch})
        endif()
    endforeach()
    if(_hkp_general_bwd_arches)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_general_bwd_arches}
            SUITES TestAttentionGeneralBwdPacks
            EXPECTED_CASES
                DeclaresThePrepAndMainSlotsAndTheSharedWorkspace
                LoadsExactlyThePacksOfTheRequestedArch
                EveryMainKernelDeclaresTheFourMainLaunches
                EveryKernelIsOneCatalogRowAndEveryRowShips
                EveryLaunchIsTheSymbolThePlanNames
                EveryLaunchRecordsTheAbiTheHandlerMarshals
                AsmSdpaRanksAheadOfThisEngine
        )
        # Its trained main-slot rankers, as the ModelBinding companions above check the other
        # engines': the bound model survives the loader's pre-flight.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES ${_hkp_general_bwd_arches}
            SUITES TestAttentionGeneralBwdModelBinding
            EXPECTED_CASES
                TheNativeScoreIsBoundAsTheMainSlotsDefault
                TheBoundMainSlotRankerLoads
        )
    else()
        message(STATUS
            "hkp: this configuration does not ship hipkernel:AttentionGeneralBwd, so its "
            "census is not registered.")
    endif()

    # One generic kernel set per RDNA family ships in every RDNA3/3.5 and RDNA4 shard,
    # as two engines: the prefill objects and the split-KV decode objects (the wide-Q
    # prefill and D256 decode geometries differ per family). The census checks each wired
    # shard against its own inventory. Gated per arch like the attention engines above.
    foreach(_engine_suite IN ITEMS
            "hipkernel:Gfx1151WmmaAttention|TestGfx1151WmmaAttentionPacks"
            "hipkernel:Gfx1151WmmaAttentionDecode|TestGfx1151WmmaAttentionDecodePacks")
        string(REPLACE "|" ";" _engine_suite "${_engine_suite}")
        list(GET _engine_suite 0 _hkp_engine)
        list(GET _engine_suite 1 _hkp_suite)
        set(_hkp_rdna_wmma_attention_arches "")
        foreach(_arch IN ITEMS gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153
                               gfx1200 gfx1201)
            hkp_product_ships_engine_for_arch(_hkp_ships "${_hkp_engine}" ${_arch})
            if(_hkp_ships)
                list(APPEND _hkp_rdna_wmma_attention_arches ${_arch})
            endif()
        endforeach()
        if(_hkp_rdna_wmma_attention_arches)
            _hkp_generated_packs_cases_for(_hkp_cases ${_hkp_suite})
            hkp_register_census_tests(
                TARGET hip_kernel_provider_census_tests
                PACK_NAME product
                ARCHES ${_hkp_rdna_wmma_attention_arches}
                SUITES ${_hkp_suite}
                EXPECTED_CASES ${_hkp_cases}
            )
            # The prefill engine's page sizes and architectures, stated once in
            # Gfx1151WmmaAttentionCatalog.hpp for the matcher and the GPU suites, are
            # checked against the loaded objects. The suite is registered at every wired
            # arch the header lists, read from the header itself, not only where the
            # engine ships: a listed arch the catalog drops then loads no set and fails, as
            # an object shipped outside the list does.
            if(_hkp_engine STREQUAL "hipkernel:Gfx1151WmmaAttention")
                set(_hkp_catalog_hpp
                    "${CMAKE_CURRENT_SOURCE_DIR}/../engines/kernel_ingestor_engine/packs/Gfx1151WmmaAttentionCatalog.hpp")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hkp_catalog_hpp}")
                file(READ "${_hkp_catalog_hpp}" _hkp_stated_arches)
                string(REGEX MATCH "GFX1151_WMMA_ATTENTION_ARCHS\\{[^}]*\\}" _hkp_stated_arches
                       "${_hkp_stated_arches}")
                string(REGEX MATCHALL "gfx[0-9a-f]+" _hkp_stated_arches "${_hkp_stated_arches}")
                if(NOT _hkp_stated_arches)
                    message(FATAL_ERROR
                        "hkp: no GFX1151_WMMA_ATTENTION_ARCHS list found in ${_hkp_catalog_hpp}")
                endif()
                hkp_register_census_tests(
                    TARGET hip_kernel_provider_census_tests
                    PACK_NAME product
                    ARCHES ${_hkp_stated_arches}
                    SUITES TestGfx1151WmmaAttentionCatalog
                    EXPECTED_CASES
                        ShipsPagedObjectsForExactlyTheMatchersPageSizes
                        ShipsForNoArchitectureOutsideTheStatedList
                        EveryObjectWithoutSinksShipsEachBiasKind
                )
            endif()
        else()
            message(STATUS
                "hkp: this configuration does not ship ${_hkp_engine} for any RDNA arch, "
                "so its census is not registered.")
        endif()
    endforeach()

    # Census for the shape-generic backward-data AOT-instance pack,
    # hipkernel:Gfx950ConvDgradAot.
    hkp_product_ships_engine_for_arch(_hkp_gfx950_conv_dgrad_aot
                                      "hipkernel:Gfx950ConvDgradAot" gfx950)
    if(_hkp_gfx950_conv_dgrad_aot)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx950
            SUITES TestGfx950ConvDgradAotPacks
            EXPECTED_CASES ${_hkp_generated_packs_cases}
        )
    else()
        message(STATUS
            "hkp: this configuration does not ship hipkernel:Gfx950ConvDgradAot for "
            "gfx950, so its census is not registered.")
    endif()

    # ... and its gfx1250 sibling, hipkernel:Gfx1250ConvDgradAot.
    hkp_product_ships_engine_for_arch(_hkp_gfx1250_conv_dgrad_aot
                                      "hipkernel:Gfx1250ConvDgradAot" gfx1250)
    if(_hkp_gfx1250_conv_dgrad_aot)
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx1250
            SUITES TestGfx1250ConvDgradAotPacks
            EXPECTED_CASES ${_hkp_generated_packs_cases}
        )
        # Its trained ranker, as the ModelBinding companion above checks the attention
        # engine's: the bound model loads and scores every shipped kernel.
        hkp_register_census_tests(
            TARGET hip_kernel_provider_census_tests
            PACK_NAME product
            ARCHES gfx1250
            SUITES TestGfx1250ConvDgradAotModelBinding
            EXPECTED_CASES
                TheBoundL2KernelRankerLoads
                TheBoundL2KernelRankerScoresEveryShippedKernel
        )
    else()
        message(STATUS
            "hkp: this configuration does not ship hipkernel:Gfx1250ConvDgradAot for "
            "gfx1250, so its census is not registered.")
    endif()

endif()

clang_tidy_check(hip_kernel_provider_tests)

# No ENVIRONMENT for the descriptors: main() applies the compiled-in path, so the binary
# runs standalone and nothing machine-specific reaches the generated CTest files. The
# install-time file is written from this same list, where a build-tree path would name a
# directory that does not exist on the machine running the installed suite.
# The TestLazyDecline* cases skip in this entry by design: only hip-kernel-provider-lazy-decline
# puts their fixture root on the descriptor path.
add_unit_test_target(hip_kernel_provider_tests ${CMAKE_CURRENT_BINARY_DIR})

# The FlyDSL backward suites that build graphs and match rows in-process, with no device
# (the device cases are the TestGpuFlydslSdpaBwd* suites, which the host label excludes).
# The tier suites above run them too, but only the host label reaches a runner without a
# GPU, so they get an entry of their own. Registered beside the drift-guard entry
# (flydsl/CMakeLists.txt), with the same labels and the same YAML tier entry. The Philox
# forward case is left out: it reads the loaded aiw pack set and the staged shard, so it
# runs in the standard tier, not in quick.
if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
    add_test(NAME hip-kernel-provider-flydsl-sdpa-bwd-host
             COMMAND hip_kernel_provider_tests
                     "--gtest_filter=TestFlydslSdpaBwd*-TestFlydslSdpaBwdPhiloxForward*")
    set_tests_properties(hip-kernel-provider-flydsl-sdpa-bwd-host PROPERTIES
        LABELS "unit_test;hip-kernel-provider;host"
        ENVIRONMENT "${TEST_ENVIRONMENT}"
        TIMEOUT 600)
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED AND COMMAND apply_ctest_category_labels)
        apply_ctest_category_labels("${HKP_PACK_CTEST_CATEGORIES_YAML}")
    endif()
endif()

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    clang_tidy_check(hip_kernel_provider_census_tests)

    # Every entry for this binary comes from hkp_register_census_tests() above, each naming
    # one shard, one architecture and one filtered suite; a bare run supplies none of those.
    # That is the no-correct-bare-invocation case EXPLICIT_REGISTRATION exists for.
    add_unit_test_target(hip_kernel_provider_census_tests ${CMAKE_CURRENT_BINARY_DIR}
                         EXPLICIT_REGISTRATION)

    # The tier of hip-kernel-provider-lazy-decline (registered above) comes from
    # HKP_PACK_test_categories_external.yaml. With FlyDSL active the label pass of the FlyDSL
    # host entry above already covered it; a second pass would append its labels twice.
    # The pass labels every exact name the YAML lists that is registered here, so
    # hip-kernel-provider-lazy-shipped-host, where HipMlops alone wires the product root,
    # takes its tier from it too.
    if(NOT HIPKERNELPROVIDER_FLYDSL_ACTIVE
       AND HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
       AND COMMAND apply_ctest_category_labels)
        apply_ctest_category_labels("${HKP_PACK_CTEST_CATEGORIES_YAML}"
                                    EXPLICIT_TESTS hip-kernel-provider-lazy-decline)
    endif()
endif()

# Published one scope up for the same reason the integration tests do it: under YAML
# categorization the raw test name is never registered, so the tiered suites created by
# apply_test_category_labels() in ../CMakeLists.txt are the only place the ambient test
# environment -- an ASAN symbolizer path, a coverage profile destination -- can land.
if(DEFINED hip_kernel_provider_tests_TEST_ENVIRONMENT)
    set(hip_kernel_provider_tests_TEST_ENVIRONMENT
        "${hip_kernel_provider_tests_TEST_ENVIRONMENT}" PARENT_SCOPE)
endif()
