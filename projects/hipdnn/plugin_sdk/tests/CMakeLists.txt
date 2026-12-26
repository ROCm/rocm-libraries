# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

include(GoogleTest)

if(HIPDNN_SKIP_TESTS)
    message(STATUS "Skipping Plugin SDK tests")
    return()
endif()

add_compile_definitions(__HIP_PLATFORM_AMD__)
find_package(hip REQUIRED)
find_package(Threads REQUIRED)

# TestUhdGenArtifact runs tools/uhd_gen and loads its output, so it needs the trainer's Python
# dependencies. Build it only when they import, and warn otherwise so the gap stays visible;
# HIPDNN_REQUIRE_UHD_GEN_TESTS makes the gap a configure error instead.
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(_uhd_gen_missing_severity ${HIPDNN_UHD_GEN_MISSING_SEVERITY})
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import ${HIPDNN_UHD_GEN_PYTHON_MODULES}"
            RESULT_VARIABLE _uhd_gen_deps_missing
            OUTPUT_QUIET ERROR_QUIET)
        if(_uhd_gen_deps_missing EQUAL 0)
            set(HIPDNN_UHD_GEN_RUNNABLE ON)
        else()
            message(${_uhd_gen_missing_severity}
                    "TestUhdGenArtifact NOT built: uhd_gen's dependencies are not importable "
                    "by ${Python3_EXECUTABLE}. Nothing then checks that a real uhd_gen "
                    "artifact loads at run time. Install "
                    "projects/hipdnn/tools/uhd_gen/requirements.txt into that interpreter.")
        endif()
    else()
        message(${_uhd_gen_missing_severity}
                "TestUhdGenArtifact NOT built: no Python3 interpreter found")
    endif()
endif()

add_executable(hipdnn_plugin_sdk_tests
    main.cpp
    TestArchMatch.cpp
    TestDeviceQuery.cpp
    TestPluginDataTypeHelpers.cpp
    TestPluginException.cpp
    TestPluginHelpers.cpp
    TestPluginLastErrorManager.cpp
    TestKnobFactory.cpp
    TestEngineManager.cpp
    TestEnginePluginContainer.cpp
    TestEnginePluginImpl.cpp
    TestKnobSettingFactory.cpp
    TestGlobalKnobDefines.cpp
    TestSdkLogging.cpp
    TestVersion.cpp
    TestPluginDeviceBuffers.cpp
    TestRuntimePassByValue.cpp
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestJsonExpression.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestJsonDataSource.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestJsonValue.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestLruCache.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestNativeRegistry.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestKernelHeuristic.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestCategoricalEncoding.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestCustomLibraryAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestInlineExpressions.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestFeatureExtractor.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestKernelFeatureRows.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestLinearDataAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestMlpDataAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestNativeAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestScoreTransform.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestTableAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestTreeDataAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestTreeDataAdapterSplitLeaf.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestTreeDataAdapterScoring.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestSha256.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestUhdAdapters.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_UHD_ONNX}>:heuristics/uhd/TestOnnxAdapter.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestEnginePredictor.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestUhdParser.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/uhd/TestUhdCandidateOrdering.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:heuristics/TestEngineFeatures.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/uhd/TestUhdKernelHeuristic.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/uhd/TestUhdGeneratedModel.cpp>
    $<$<BOOL:${HIPDNN_UHD_GEN_RUNNABLE}>:ingestor/uhd/TestUhdGenArtifact.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestMatchContext.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestBindingPublication.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestDescriptors.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestArchGate.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestGenericTargets.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestKernelDefinition.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestKernelIngestorStateManager.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestSlottedStateManager.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestSlottedWinnerRecords.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestGenericPlan.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestGenericEngine.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestGenericPlanBuilder.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestStagedApplicability.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestSlottedEngine.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestSlotProgramBenchmark.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestBenchmarkPlan.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestDescriptorLoader.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestDeviceKey.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestWinnerCache.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestCompiledGraphPattern.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestGraphPatternMatcher.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestUedFixtureParity.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:ingestor/TestWinnerLineGolden.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:TestKernelIngestorConcurrency.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_KERNEL_INGESTOR}>:DigitGroupingLocale.cpp>
)

target_compile_options(hipdnn_plugin_sdk_tests PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS} ${HIPDNN_NO_RTTI_OPTIONS})
# The standard library looks a locale facet up through its type information, so the one
# source that defines a facet is built with RTTI; the code under test stays RTTI-free.
set_source_files_properties(
    DigitGroupingLocale.cpp
    PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/GR,-frtti>"
)

# Test resources are found from the test binary (TestResourcePaths.hpp): the build and
# install trees keep them at the same offset from it, and TheRock runs the installed
# binary on a runner that has neither the build nor the source tree.
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # Loaded by the custom_library adapter tests.
    add_library(hipdnn_test_scorer_lib SHARED heuristics/uhd/test_scorer_lib.cpp)
    set_target_properties(hipdnn_test_scorer_lib PROPERTIES CXX_VISIBILITY_PRESET hidden)
    target_compile_options(hipdnn_test_scorer_lib PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})
    add_dependencies(hipdnn_plugin_sdk_tests hipdnn_test_scorer_lib)

    set_target_properties(
        hipdnn_test_scorer_lib
        PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${HIPDNN_TEST_PLUGIN_DIR}"
            RUNTIME_OUTPUT_DIRECTORY "${HIPDNN_TEST_PLUGIN_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY "${HIPDNN_TEST_PLUGIN_DIR}"
            THEROCK_INSTALL_RPATH_ORIGIN "${HIPDNN_TEST_PLUGIN_INSTALL_DIR}"
    )

    install(TARGETS hipdnn_test_scorer_lib LIBRARY DESTINATION ${HIPDNN_TEST_PLUGIN_INSTALL_DIR}
            RUNTIME DESTINATION ${HIPDNN_TEST_PLUGIN_INSTALL_DIR}
    )

    # The committed uhd_gen output TestUhdGeneratedModel loads, and the trained_against
    # conformance corpus TestUhdParser runs. Only what the tests read; the training inputs
    # beside them stay in the source tree.
    set(_uhd_fixture_subdir "uhd_generated_fixtures")
    set(_uhd_fixture_files
        tile_selector.uhd.json
        model.bin
        dtype_selector/dtype_selector.uhd.json
        dtype_selector/model.bin
        conformance/trained_against_slots.json
    )
    set(_uhd_fixture_outputs "")
    foreach(_file IN LISTS _uhd_fixture_files)
        set(_source "${CMAKE_CURRENT_SOURCE_DIR}/ingestor/uhd/fixtures/${_file}")
        set(_staged "${HIPDNN_TEST_DATA_DIR}/${_uhd_fixture_subdir}/${_file}")
        get_filename_component(_staged_dir "${_staged}" DIRECTORY)
        add_custom_command(
            OUTPUT "${_staged}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_staged_dir}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_source}" "${_staged}"
            DEPENDS "${_source}"
            COMMENT "Staging UHD test fixture ${_file}"
            VERBATIM
        )
        list(APPEND _uhd_fixture_outputs "${_staged}")

        get_filename_component(_subdir "${_file}" DIRECTORY)
        install(FILES "${_source}"
                DESTINATION "${HIPDNN_TEST_DATA_INSTALL_DIR}/${_uhd_fixture_subdir}/${_subdir}"
        )
    endforeach()
    add_custom_target(
        hipdnn_plugin_sdk_test_uhd_fixtures
        DEPENDS ${_uhd_fixture_outputs}
        COMMENT "Staging UHD test fixtures beside the test data"
    )
    add_dependencies(hipdnn_plugin_sdk_tests hipdnn_plugin_sdk_test_uhd_fixtures)

    # The golden winner shard TestWinnerLineGolden decodes. The IngestorGenerator's
    # variant_reduce tests read the same file from the source tree.
    set(_winner_golden_subdir "winner_line_golden")
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../tools/cmake/StageFiles.cmake)
    hipdnn_tools_stage_files(hipdnn_plugin_sdk_test_winner_golden
        "${HIPDNN_TEST_DATA_DIR}/${_winner_golden_subdir}"
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/IngestorGenerator/tests/fixtures/winner_lines_golden.jsonl"
        INSTALL_DESTINATION "${HIPDNN_TEST_DATA_INSTALL_DIR}/${_winner_golden_subdir}")
    add_dependencies(hipdnn_plugin_sdk_tests hipdnn_plugin_sdk_test_winner_golden)

    # The ONNX models the `onnx` adapter tests load, written by
    # heuristics/uhd/fixtures/onnx/make_onnx_fixtures.py.
    if(HIPDNN_ENABLE_UHD_ONNX)
        set(_onnx_fixture_subdir "onnx_fixtures")
        set(_onnx_fixture_files "")
        foreach(_file IN ITEMS
                good.onnx
                good_test_hash.onnx
                float_io.onnx
                multi_arch.onnx
                wrong_width.onnx
                two_inputs.onnx
                two_output_columns.onnx
                rank3_input.onnx
                int64_input.onnx
                fixed_batch.onnx
                fixed_output_batch.onnx
                missing_features_hash.onnx
                wrong_features_hash.onnx
                wrong_metric.onnx
                bad_format.onnx
                no_format.onnx
                garbage.onnx
                truncated.onnx
                expected_scores.json)
            list(APPEND _onnx_fixture_files
                 "${CMAKE_CURRENT_SOURCE_DIR}/heuristics/uhd/fixtures/onnx/${_file}")
        endforeach()
        hipdnn_tools_stage_files(hipdnn_plugin_sdk_test_onnx_fixtures
            "${HIPDNN_TEST_DATA_DIR}/${_onnx_fixture_subdir}"
            FILES ${_onnx_fixture_files}
            INSTALL_DESTINATION "${HIPDNN_TEST_DATA_INSTALL_DIR}/${_onnx_fixture_subdir}")
        add_dependencies(hipdnn_plugin_sdk_tests hipdnn_plugin_sdk_test_onnx_fixtures)
        # HIPDNN_UHD_ENABLE_ONNX and the ONNX Runtime link come from hipdnn_plugin_sdk_uhd_onnx.
        target_compile_definitions(hipdnn_plugin_sdk_tests PRIVATE
            HIPDNN_UHD_ONNX_FIXTURE_SUBDIR="${_onnx_fixture_subdir}")
    endif()

    target_compile_definitions(hipdnn_plugin_sdk_tests PRIVATE
        HIPDNN_TEST_PLUGIN_RELDIR="${HIPDNN_TEST_PLUGIN_RELDIR}"
        HIPDNN_TEST_DATA_RELDIR="${HIPDNN_TEST_DATA_RELDIR}"
        HIPDNN_UHD_GENERATED_FIXTURE_SUBDIR="${_uhd_fixture_subdir}"
        HIPDNN_WINNER_GOLDEN_SUBDIR="${_winner_golden_subdir}")
endif()

target_link_libraries(
    hipdnn_plugin_sdk_tests
    GTest::gtest
    GTest::gmock
    Threads::Threads
    hipdnn_plugin_sdk
    hipdnn_plugin_sdk_uhd_onnx
    hipdnn_test_sdk
    hip::host
)

# ContentCarryingTestGraph.hpp lives in flatbuffers_sdk's test tree (plugin_sdk depends on
# flatbuffers_sdk, not the reverse, so the shared fixture cannot live here). No existing
# include path exposes cross-SDK test headers, so add it explicitly.
target_include_directories(hipdnn_plugin_sdk_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../flatbuffers_sdk/tests)
if(HIPDNN_UHD_GEN_RUNNABLE)
    # The interpreter that passed the probe above, and the directory `python -m uhd_gen`
    # imports from (the tool is a source tree, not an installed package). Both are paths on
    # this machine, so the test skips where they do not exist. It finds hipdnn_uhd_features
    # beside itself: both are built into and installed to the same bin directory.
    get_filename_component(_uhd_gen_tools_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../tools" ABSOLUTE)
    # Forward slashes: these become C string literals, where a Windows path's `\r` or `\t`
    # would be an escape.
    string(REPLACE "\\" "/" _uhd_gen_python "${Python3_EXECUTABLE}")
    string(REPLACE "\\" "/" _uhd_gen_tools_dir "${_uhd_gen_tools_dir}")
    target_compile_definitions(hipdnn_plugin_sdk_tests
        PRIVATE HIPDNN_UHD_GEN_PYTHON="${_uhd_gen_python}"
                HIPDNN_UHD_GEN_TOOLS_DIR="${_uhd_gen_tools_dir}")

    add_dependencies(hipdnn_plugin_sdk_tests hipdnn_uhd_features)
endif()


# Fault the HIP boundary without adding hooks to the installed SDK.
if(HIPDNN_ENABLE_KERNEL_INGESTOR AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(hipdnn_plugin_sdk_tests PRIVATE HIPDNN_TEST_HIP_STREAM_WAIT_FAILURES)
    target_link_options(hipdnn_plugin_sdk_tests PRIVATE
        "LINKER:--wrap=hipStreamWaitValue32"
        "LINKER:--wrap=hipDeviceGetAttribute"
        "LINKER:--wrap=hipEventElapsedTime")
endif()

clang_tidy_check(hipdnn_plugin_sdk_tests)
add_hipdnn_test(hipdnn_plugin_sdk_tests ${CMAKE_CURRENT_BINARY_DIR})

# TestUedFixtureParity loads the UED fixtures and a copy of the UED schema from
# share/hipdnn_plugin_sdk/test_fixtures next to the binary's bin/ directory. Stage the build tree
# with the same layout an install produces. The test reads its own copy of the schema, not the
# one plugin_sdk installs for authors, so an install of only the test files can run it.
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(_ued_test_fixtures_dir "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/hipdnn_plugin_sdk/test_fixtures")
    set(_ued_schema "${CMAKE_CURRENT_SOURCE_DIR}/../schemas/universal_engine_descriptor.schema.json")
    file(GLOB _ued_fixtures CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ingestor/ued_fixtures/*.json")
    # Removing a fixture makes no input newer than the stamp, so the fixture list itself is an
    # input: file(CONFIGURE) rewrites this manifest only when the list changes, and the newer
    # manifest forces a restage that drops the removed file.
    list(SORT _ued_fixtures)
    string(REPLACE ";" "\n" _ued_fixture_manifest_body "${_ued_fixtures}")
    set(_ued_fixture_manifest "${CMAKE_CURRENT_BINARY_DIR}/ued-fixture-inputs.txt")
    # cmake-lint: disable=E1126
    #   cmake-lint carries no form spec for file(CONFIGURE) and reports it as an
    #   invalid discriminator. It is valid CMake from 3.18.
    file(CONFIGURE OUTPUT "${_ued_fixture_manifest}" CONTENT "${_ued_fixture_manifest_body}\n" @ONLY)
    # Copy the directory, not each file, so the command line does not grow with the corpus
    # (cmd.exe limits it to 8191 characters on Windows).
    add_custom_command(
        OUTPUT "${_ued_test_fixtures_dir}/ued.stamp"
        COMMAND ${CMAKE_COMMAND} -E rm -rf "${_ued_test_fixtures_dir}/ued"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_ued_test_fixtures_dir}/schemas"
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/ingestor/ued_fixtures"
                "${_ued_test_fixtures_dir}/ued"
        COMMAND ${CMAKE_COMMAND} -E copy "${_ued_schema}" "${_ued_test_fixtures_dir}/schemas"
        COMMAND ${CMAKE_COMMAND} -E touch "${_ued_test_fixtures_dir}/ued.stamp"
        DEPENDS ${_ued_fixtures} "${_ued_schema}" "${_ued_fixture_manifest}"
        COMMENT "Staging the UED fixture corpus and schema for hipdnn_plugin_sdk_tests"
        VERBATIM
    )
    add_custom_target(stage_hipdnn_plugin_sdk_ued_fixtures
        DEPENDS "${_ued_test_fixtures_dir}/ued.stamp"
        COMMENT "UED fixture corpus and schema for hipdnn_plugin_sdk_tests")
    add_dependencies(hipdnn_plugin_sdk_tests stage_hipdnn_plugin_sdk_ued_fixtures)
    install(FILES ${_ued_fixtures}
            DESTINATION ${CMAKE_INSTALL_DATADIR}/hipdnn_plugin_sdk/test_fixtures/ued)
    install(FILES "${_ued_schema}"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/hipdnn_plugin_sdk/test_fixtures/schemas)
endif()

# The installed CTestTestfile.cmake does not carry this, so an installed test on a runner
# without the source tree still skips TestUhdGenArtifact rather than failing it.
if(HIPDNN_UHD_GEN_RUNNABLE AND HIPDNN_REQUIRE_UHD_GEN_TESTS)
    set_property(TEST hipdnn_plugin_sdk_tests APPEND PROPERTY ENVIRONMENT
                 "HIPDNN_REQUIRE_UHD_GEN_TESTS=1")
endif()

# Cross-process coverage: one process writes a winner record, a SECOND process reads it
# back. Two ctest invocations of the same binary, sequenced with
# FIXTURES_SETUP/FIXTURES_REQUIRED, following the shape hipdnn/cmake/Tests.cmake's
# MIOpen-cache fixture already uses. A single-process double-compute proves nothing here:
# the in-memory map would satisfy it without the file being read at all.
#
# Both halves are DISABLED_ in gtest so a bare developer run of the suite skips them --
# neither is meaningful alone -- and ctest opts in with --gtest_also_run_disabled_tests.
# RUN_SERIAL because they share one shard file, and the shared HIPDNN_CACHE_DIR lives
# under the build tree so a clean build starts from an empty cache.
#
# The category labels are not optional decoration: CI selects tests by label tier, so an
# unlabelled test is invisible to every tier and would never run there while passing
# locally. _apply_hipdnn_test_category_labels() is what add_hipdnn_test() applies to every
# other test in this tree; these are registered by hand (one binary, three ctest entries,
# which add_hipdnn_test() cannot express) so they must apply it themselves.
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(_disk_cache_cross_process_dir "${CMAKE_CURRENT_BINARY_DIR}/disk_cache_cross_process")
    set(_disk_cache_cross_process_env
        "HIPDNN_CACHE_DIR=${_disk_cache_cross_process_dir};HIPDNN_DISABLE_CACHE=")

    # Single source of truth for the two DISABLED_ test names and the pass regex, so a
    # rename or a regex change is a one-line edit instead of two hand-typed copies (build
    # tree below, installed-tree snippet further down) silently drifting apart.
    set(_disk_cache_writer_filter
        "TestIngestorWinnerCacheCrossProcess.DISABLED_WriterLeavesARecordOnDisk")
    set(_disk_cache_reader_filter
        "TestIngestorWinnerCacheCrossProcess.DISABLED_ReaderServesTheRecordTheWriterLeft")
    # A filter matching zero tests still exits 0 ("[  PASSED  ] 0 tests"), so a rename or
    # move of either DISABLED_ test above would silently turn its half into a no-op pass.
    # Require gtest's own "ran exactly one" summary line instead of trusting the exit code.
    set(_disk_cache_pass_regex "\\[==========\\] 1 test from 1 test suite ran\\.")

    add_test(NAME hipdnn_plugin_sdk_disk_cache_cross_process_setup
             COMMAND ${CMAKE_COMMAND} -E rm -rf "${_disk_cache_cross_process_dir}")
    set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_setup PROPERTIES
                         FIXTURES_SETUP DiskCacheCrossProcessClean)

    add_test(NAME hipdnn_plugin_sdk_disk_cache_cross_process_writer
             COMMAND hipdnn_plugin_sdk_tests
                     --gtest_also_run_disabled_tests
                     --gtest_filter=${_disk_cache_writer_filter})
    set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_writer PROPERTIES
                         RUN_SERIAL TRUE
                         FIXTURES_REQUIRED DiskCacheCrossProcessClean
                         FIXTURES_SETUP DiskCacheCrossProcessWritten
                         ENVIRONMENT "${_disk_cache_cross_process_env}"
                         PASS_REGULAR_EXPRESSION "${_disk_cache_pass_regex}")

    add_test(NAME hipdnn_plugin_sdk_disk_cache_cross_process_reader
             COMMAND hipdnn_plugin_sdk_tests
                     --gtest_also_run_disabled_tests
                     --gtest_filter=${_disk_cache_reader_filter})
    set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_reader PROPERTIES
                         RUN_SERIAL TRUE
                         FIXTURES_REQUIRED "DiskCacheCrossProcessClean;DiskCacheCrossProcessWritten"
                         ENVIRONMENT "${_disk_cache_cross_process_env}"
                         PASS_REGULAR_EXPRESSION "${_disk_cache_pass_regex}")

    # One call per test: the helper forwards its arguments positionally to the parser,
    # which takes a single explicit test name.
    _apply_hipdnn_test_category_labels(hipdnn_plugin_sdk_disk_cache_cross_process_setup)
    _apply_hipdnn_test_category_labels(hipdnn_plugin_sdk_disk_cache_cross_process_writer)
    _apply_hipdnn_test_category_labels(hipdnn_plugin_sdk_disk_cache_cross_process_reader)

    # install_hipdnn_ctest_files() (cmake/Tests.cmake) writes the installed
    # CTestTestfile.cmake only from one bare add_test() per HIPDNN_TEST_TARGETS entry, so
    # these three hand-registered, fixture-sequenced entries never ship. Stage the same
    # three add_test()/set_tests_properties() pairs as text on a global property, which
    # install_hipdnn_ctest_files() appends into that one file ahead of its category-label
    # pass -- so these entries carry the same test_categories.yaml labels as every other
    # installed test. Only what genuinely differs between trees is retyped here: a
    # relative command (matching the relative form install_hipdnn_ctest_files() already
    # emits for every other test) and a cache directory relative to ctest's installed
    # working directory (${CMAKE_INSTALL_BINDIR}/hipdnn). The filter names, the pass regex
    # and the fixture names all come from the variables the build-tree entries above use.
    #
    # Escaping note: _disk_cache_pass_regex holds single backslashes, and this staged text
    # is reparsed as ctest script syntax when ctest loads the installed
    # CTestTestfile.cmake -- so anything containing a backslash must be re-escaped once
    # more, or that reparse strips it. string(REPLACE) makes this explicit instead of
    # hand-counting backslashes.
    string(REPLACE "\\" "\\\\" _disk_cache_pass_regex_for_file "${_disk_cache_pass_regex}")

    # A bare "cmake" (not the configure-time absolute ${CMAKE_COMMAND}) so the installed
    # tree keeps working on a host where CMake lives at a different path than the one
    # this project was configured on.
    set(_disk_cache_installed_tests "")
    string(APPEND _disk_cache_installed_tests
           "\n"
           "# Installed-tree copies of the hipdnn_plugin_sdk_disk_cache_cross_process_* entries registered in\n"
           "# projects/hipdnn/plugin_sdk/tests/CMakeLists.txt.\n"
           "add_test(hipdnn_plugin_sdk_disk_cache_cross_process_setup \"cmake\" -E rm -rf disk_cache_cross_process)\n"
           "set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_setup PROPERTIES FIXTURES_SETUP DiskCacheCrossProcessClean)\n\n")

    string(APPEND _disk_cache_installed_tests
           "add_test(hipdnn_plugin_sdk_disk_cache_cross_process_writer \"../hipdnn_plugin_sdk_tests\" --gtest_also_run_disabled_tests --gtest_filter=${_disk_cache_writer_filter})\n"
           "set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_writer PROPERTIES\n"
           "    RUN_SERIAL TRUE\n"
           "    FIXTURES_REQUIRED DiskCacheCrossProcessClean\n"
           "    FIXTURES_SETUP DiskCacheCrossProcessWritten\n"
           "    ENVIRONMENT \"HIPDNN_CACHE_DIR=disk_cache_cross_process;HIPDNN_DISABLE_CACHE=\"\n"
           "    PASS_REGULAR_EXPRESSION \"${_disk_cache_pass_regex_for_file}\")\n\n")

    string(APPEND _disk_cache_installed_tests
           "add_test(hipdnn_plugin_sdk_disk_cache_cross_process_reader \"../hipdnn_plugin_sdk_tests\" --gtest_also_run_disabled_tests --gtest_filter=${_disk_cache_reader_filter})\n"
           "set_tests_properties(hipdnn_plugin_sdk_disk_cache_cross_process_reader PROPERTIES\n"
           "    RUN_SERIAL TRUE\n"
           "    FIXTURES_REQUIRED \"DiskCacheCrossProcessClean;DiskCacheCrossProcessWritten\"\n"
           "    ENVIRONMENT \"HIPDNN_CACHE_DIR=disk_cache_cross_process;HIPDNN_DISABLE_CACHE=\"\n"
           "    PASS_REGULAR_EXPRESSION \"${_disk_cache_pass_regex_for_file}\")\n")

    set_property(GLOBAL APPEND_STRING PROPERTY
                 HIPDNN_INSTALLED_CTEST_STAGING "${_disk_cache_installed_tests}")
endif()

# Validator tests for data/gpu_generic_targets.json; build tree only (not staged into the
# installed CTestTestfile.cmake). PASS_REGULAR_EXPRESSION rather than WILL_FAIL so a crash
# does not pass. CMake wraps messages at spaces, so spaces match any whitespace run.
set(_generic_targets_check "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckGpuGenericTargets.cmake")

add_test(
    NAME hipdnn_gpu_generic_targets_accepts_real_table
    COMMAND ${CMAKE_COMMAND} -DGENERIC_TARGETS_JSON=${HIPDNN_GPU_GENERIC_TARGETS_JSON_SOURCE} -P
            ${_generic_targets_check}
)
set_tests_properties(
    hipdnn_gpu_generic_targets_accepts_real_table PROPERTIES PASS_REGULAR_EXPRESSION
                                                             "gpu_generic_targets: valid"
)
_apply_hipdnn_test_category_labels(hipdnn_gpu_generic_targets_accepts_real_table)

# Registers a build-tree test: mutate the real table, expect the validator to reject it with expected_text.
function(_hipdnn_add_generic_targets_rejection_test case op path value expected_text)
    string(REPLACE " " "[ \n]+" expected_regex "${expected_text}")
    set(test_name hipdnn_gpu_generic_targets_rejects_${case})
    add_test(
        NAME ${test_name}
        COMMAND
            ${CMAKE_COMMAND} -DGENERIC_TARGETS_JSON=${HIPDNN_GPU_GENERIC_TARGETS_JSON_SOURCE}
            -DMUTATION_OP=${op} -DMUTATION_PATH=${path} "-DMUTATION_VALUE=${value}"
            -DMUTATED_JSON=${CMAKE_CURRENT_BINARY_DIR}/generic_targets_cases/${case}.json -P
            ${_generic_targets_check}
    )
    set_tests_properties(
        ${test_name}
        PROPERTIES PASS_REGULAR_EXPRESSION "${expected_regex}" FAIL_REGULAR_EXPRESSION
                   "gpu_generic_targets: valid"
    )
    _apply_hipdnn_test_category_labels(${test_name})
endfunction()

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generic_targets_cases")
_hipdnn_add_generic_targets_rejection_test(not_json RAW "" "{ not json" "not valid JSON")
_hipdnn_add_generic_targets_rejection_test(
    wrong_schema_version SET_JSON schemaVersion 2 "'schemaVersion' must be 1, got '2'"
)
_hipdnn_add_generic_targets_rejection_test(
    empty_generics SET_JSON generics "{}" "'generics' must be non-empty"
)
_hipdnn_add_generic_targets_rejection_test(
    empty_members SET_JSON generics.gfx12-generic "[]"
    "generics.gfx12-generic must list at least one member"
)
_hipdnn_add_generic_targets_rejection_test(
    duplicate_member SET_JSON generics.gfx12-generic "[\"gfx1200\",\"gfx1200\"]"
    "member 'gfx1200' is listed twice in gfx12-generic"
)
_hipdnn_add_generic_targets_rejection_test(
    bad_generic_name SET_JSON generics "{\"gfx12generic\":[\"gfx1200\"]}"
    "generic name 'gfx12generic' does not match"
)
_hipdnn_add_generic_targets_rejection_test(
    bad_member SET_STRING generics.gfx12-generic.0 gfx12zz
    "member 'gfx12zz' of gfx12-generic does not match"
)
