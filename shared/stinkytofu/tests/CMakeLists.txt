# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

find_package(Threads REQUIRED)
find_package(GTest REQUIRED)
include(GoogleTest)

# Common test main entry point
set(TEST_MAIN
    StinkyTofuTestMain.cpp
)
list(TRANSFORM TEST_MAIN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

# Common include directories for all tests
# rocisa public headers (via hipblaslt/tensilelite)
set(_rocisa_root
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../projects/hipblaslt/tensilelite
)
set(_rocisa_include ${_rocisa_root}/rocisa/rocisa/include)
# For private headers (IRLexer.hpp, etc.)
set(_src_include ${CMAKE_CURRENT_SOURCE_DIR}/../src)
# For IRLexer.hpp and parser/lexer private headers
set(_asm_ser_include
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/serialization/asm
)
set(TEST_INCLUDE_DIRS
    ${_rocisa_include}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${_src_include}
    ${_asm_ser_include}
    ${CMAKE_CURRENT_SOURCE_DIR}/../hardware/include
    ${CMAKE_CURRENT_SOURCE_DIR}/unit  # For TestHelpers.hpp
    ${TABLEGEN_OUTPUT_DIR}
)

# Common link libraries for all tests.
# unit_tests links the static lib so all symbols (including non-exported ones)
# are accessible for white-box coverage testing. When BUILD_SHARED_LIBS=OFF,
# stinkytofu itself is already static so no separate target is needed.
if(BUILD_SHARED_LIBS)
    set(_stinkytofu_test_lib stinkytofu_static)
else()
    set(_stinkytofu_test_lib stinkytofu)
endif()
set(TEST_LINK_LIBS
    GTest::gtest
    Threads::Threads
    ${_stinkytofu_test_lib}
)

# =============================================================================
# Unit Tests
# =============================================================================

# Assembly IR Tests
set(UNIT_ASM_TEST_FILES
    unit/asm/WaitCntInsertionTest.cpp
    unit/asm/GirFrameAnalysisTest.cpp
    unit/asm/DAGSchedulerPassTest.cpp
    unit/asm/CDNA5ReadyQueueTest.cpp
    unit/asm/InFlightQueueTest.cpp
    unit/asm/DsSpreadPacerTest.cpp
    unit/asm/ExecMaskGroupingTest.cpp
    unit/asm/DeadCodeEliminationPassTest.cpp
    unit/asm/StinkyUnreachableBlockElimPassTest.cpp
    unit/asm/FlattenCFGPass_test.cpp
    unit/asm/DefUseChainTest.cpp
    unit/asm/InsertPhiTest.cpp
    unit/asm/EstimateAsmCyclesTest.cpp
    unit/asm/InsertVgprMsbPassTest.cpp
    unit/asm/RedundantMovEliminationPassTest.cpp
    unit/asm/AsmMovePropagationPassTest.cpp
    unit/asm/OptimizationPipelineTest.cpp
    unit/asm/ScopeAdaptorTest.cpp
    unit/asm/ModuleAdaptorsTest.cpp
    unit/asm/PeepholeOptimizationPassTest.cpp
    unit/asm/AccumulateInstructionSizePassTest.cpp
    unit/asm/SwInstructionPrefetchRelStaticPassTest.cpp
    unit/asm/SwInstructionPrefetchRelDynamicPassTest.cpp
    unit/asm/SwInstructionPrefetchAbsStaticPassTest.cpp
    unit/asm/SwInstructionPrefetchAbsDynamicPassTest.cpp
    unit/asm/StinkyAsmEmitterTest.cpp
    unit/asm/StinkyModifiersTest.cpp
    unit/asm/VgprMsbTrackerTest.cpp
    unit/asm/LegalizationUtilsTest.cpp
    unit/asm/VirtualRegisterTest.cpp
    unit/ssa/AttachedSSATest.cpp
    unit/ssa/SSALiveIntervalsTest.cpp
    unit/ra/PhysRegMatrixTest.cpp
    unit/ra/AllocationConstraintsTest.cpp
    unit/ra/AllocationScopeTest.cpp
    unit/ra/AllocationVerifierTest.cpp
    unit/ra/AllocatorConformanceTest.cpp
    unit/ra/GreedyAllocatorTest.cpp
    unit/ra/AllocationRulesTest.cpp
    unit/ra/AllocationRulesRegistryTest.cpp
    unit/ra/ExecMaskedWriteTieTest.cpp
    unit/ra/Gfx1250AllocationRulesTest.cpp
    unit/ra/RegisterAllocationConfigTest.cpp
    unit/ra/RegisterAllocationPassTest.cpp
    unit/ra/RegisterBudgetTest.cpp
    unit/ra/RegisterSymbolSyncTest.cpp
    unit/ra/VgprMsbPredictionTest.cpp
    unit/ra/BankCostModelTest.cpp
    unit/ssa/AsmPrinterSSAFormTest.cpp
    unit/ssa/LiftAsmRegistersToSSATest.cpp
    unit/asm/DefUseAnalysisCleanupTest.cpp
    unit/ssa/SSADestructionTest.cpp
    # Parser/Lexer Tests (added for critical testing gaps)
    unit/asm/IRLexerTest.cpp
    unit/asm/IRParserTest.cpp
    unit/asm/PatternParserTest.cpp
    unit/asm/FuzzTest.cpp
    unit/asm/HwInstDescTest.cpp
    unit/asm/ReadWriteOperandTest.cpp
    unit/asm/BarrierTest.cpp
    unit/asm/MergeBarrierPassTest.cpp
    unit/asm/LoopRegionRemarkPassTest.cpp
    unit/asm/BranchHelpersTest.cpp
    unit/asm/SetpcSwappcCfgTest.cpp
    unit/asm/LongBranchLoweringTest.cpp
    unit/asm/MemTokenConsistencyCheckPassTest.cpp
    unit/asm/InsertClusterBarrierPassTest.cpp
    unit/asm/VerifyInstrumentationTest.cpp
    unit/asm/DebugPrintInstrumentation_test.cpp
    unit/asm/AccumulateInstructionSizePassRunTest.cpp
    unit/asm/StinkyWmmaVgprReorderPassTest.cpp
    unit/asm/RemoveInstructionPassTest.cpp
    unit/asm/RemoveDscntPassTest.cpp
    unit/asm/FlattenCalleesPassTest.cpp
    unit/asm/Gfx1250XnackHazardPassTest.cpp
    unit/asm/Gfx1250HazardProfileTest.cpp
    unit/asm/WaitAluTrackerTest.cpp
    unit/asm/BasicBlockTest.cpp
    unit/asm/DumpStinkyModulePassTest.cpp
    unit/asm/StinkySignatureTest.cpp
    unit/asm/HWModelTest.cpp
    unit/asm/SchedulingKnobHeuristicsTest.cpp
    unit/asm/VRegConstraintsTest.cpp
    unit/asm/VRegConflictsTest.cpp
    unit/asm/VRegPlacementTest.cpp
    unit/asm/VRegStrategyTest.cpp
    unit/asm/VRegVerifierTest.cpp
    unit/asm/VRegPlacementPassTest.cpp
)

# High-Level IR Tests
set(UNIT_LOGICAL_TEST_FILES
    unit/logical/LogicalCommutativeTest.cpp
    unit/logical/LogicalHexLiteralTest.cpp
    unit/logical/LogicalPeepholePassTest.cpp
    unit/logical/LogicalBuilderTest.cpp
    unit/logical/LogicalModuleTest.cpp
    unit/logical/LogicalModuleOwnershipTest.cpp
    unit/logical/LogicalOpcodeTest.cpp
    unit/logical/LogicalToAsmPipelineTest.cpp
    unit/logical/LogicalToAsmMultiArchTest.cpp
    unit/logical/LogicalIntrinsicFlowTest.cpp
    unit/logical/LogicalIRVerifierPassTest.cpp
)

# Core Infrastructure Tests
set(UNIT_CORE_TEST_FILES
    unit/core/AnalysisManagerTest.cpp
    unit/core/BackendRegistryTest.cpp
    unit/core/ComgrProbeTest.cpp
    unit/core/PassBuilderTest.cpp
    unit/core/BackendTest.cpp
    unit/core/TimePassesInstrumentation_test.cpp
    unit/core/VersionTest.cpp
)

# Common/Shared Tests
set(UNIT_COMMON_TEST_FILES
    unit/ErrorHandlingTest.cpp
    unit/FunctionDestructionTest.cpp
    unit/IntrusiveListTest.cpp
    unit/ir/AsmSetSymbolMap_test.cpp
    unit/ir/IntrinsicExpansionPassTest.cpp
    unit/ir/RegisterWidthValidationTest.cpp
    unit/ir/SymbolicRegNameTest.cpp
)

# Hardware Encoding Verdict Tests (shared by rocisa + logical-IR lowering)
set(UNIT_HARDWARE_TEST_FILES
    unit/hardware/MFMAEncodingTest.cpp
)

# Combine all unit tests
set(UNIT_TEST_FILES
    ${UNIT_CORE_TEST_FILES}
    ${UNIT_ASM_TEST_FILES}
    ${UNIT_LOGICAL_TEST_FILES}
    ${UNIT_COMMON_TEST_FILES}
    ${UNIT_HARDWARE_TEST_FILES}
)
list(TRANSFORM UNIT_TEST_FILES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

add_executable(unit_tests ${TEST_MAIN} ${UNIT_TEST_FILES})
target_link_libraries(unit_tests PRIVATE stinkytofu-warnings)
target_link_libraries(unit_tests PUBLIC ${TEST_LINK_LIBS})
target_include_directories(unit_tests PRIVATE ${TEST_INCLUDE_DIRS})
add_dependencies(unit_tests tablegen_generated)

# gtest 1.18 uses std::any, whose MSVC header needs static RTTI; overriding the
# library-wide -fno-rtti just for the gtest-linking test targets on Windows.
if(WIN32)
    target_compile_options(unit_tests PRIVATE -frtti)
endif()

# Example-plugin tests are gated by STINKYTOFU_BUILD_EXAMPLES: the plugin
# target only exists when examples are built, so the integration test
# compiles only then. Future example tests slot in under this same flag.
#
# Static build: plugin is an OBJECT lib linked directly into unit_tests.
# Shared build: plugin is a MODULE loaded at runtime via loadPlugin().
# Because the plugin links stinkytofu.dll, the test binary must also use
# the shared lib so both share the same registry instance. Plugin tests
# therefore live in api_tests (which links stinkytofu shared), not
# unit_tests (which links stinkytofu_static). Only the
# STINKYTOFU_BUILD_EXAMPLES compile definition is added to unit_tests so
# non-plugin tests in the same file still compile.
if(STINKYTOFU_BUILD_EXAMPLES)
    if(BUILD_SHARED_LIBS)
        # Shared build: plugin links stinkytofu.dll so the plugin test must
        # run inside api_tests (which also links stinkytofu.dll).
        # unit_tests links stinkytofu_static — two separate registry
        # instances — so the plugin test would not see its registered
        # passes. Leave STINKYTOFU_BUILD_EXAMPLES undefined here;
        # PassBuilderTest.cpp's plugin section is compiled out.
    else()
        target_compile_definitions(unit_tests PRIVATE STINKYTOFU_BUILD_EXAMPLES)
        target_include_directories(unit_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../examples/plugins
        )
        target_link_libraries(unit_tests PRIVATE stinkytofu-plugin-helloworld)
    endif()
endif()

gtest_discover_tests(unit_tests
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    TIMEOUT 60
    PROPERTIES LABELS "unit_tests"
)

# Static link-level guard for #8342: assert libstinkytofu has no DT_NEEDED on a
# plugin. This is an ELF property that a runtime gtest cannot observe (a broken
# libstinkytofu would fail to load before any test starts), so it is checked by
# inspecting the built .so directly. Linux/ELF only and only meaningful for a
# shared libstinkytofu.
if(UNIX AND NOT APPLE AND BUILD_SHARED_LIBS AND CMAKE_READELF)
    add_test(
        NAME LibStinkytofuHasNoPluginDependency
        COMMAND ${CMAKE_COMMAND}
            -DLIB=$<TARGET_FILE:stinkytofu>
            -DREADELF=${CMAKE_READELF}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNoPluginDependency.cmake
    )
    set_tests_properties(LibStinkytofuHasNoPluginDependency
        PROPERTIES LABELS "unit_tests")
endif()

# =============================================================================
# API Export Tests
# Links stinkytofu as a SHARED library (or static when BUILD_SHARED_LIBS=OFF).
# Purpose: verify that every symbol used by real consumers (rocisa,
# stinkytofu-opt) is properly exported. A linker failure here means a symbol
# was accidentally un-exported.
# Only meaningful when BUILD_SHARED_LIBS=ON; skipped otherwise since all
# symbols are always visible in a static build.
# =============================================================================
if(BUILD_SHARED_LIBS)
    add_executable(api_tests
        ${TEST_MAIN}
        ${CMAKE_CURRENT_SOURCE_DIR}/api/ApiExportTest.cpp
        # Address identity of the per-arch HWModel objects. Meaningful
        # only against the shared lib; the unit_tests copy links
        # statically and cannot fail.
        ${CMAKE_CURRENT_SOURCE_DIR}/api/HWModelIdentityTest.cpp
    )
    target_link_libraries(api_tests PRIVATE stinkytofu-warnings)
    target_link_libraries(api_tests PUBLIC
        GTest::gtest
        Threads::Threads
        stinkytofu  # shared lib — only exported symbols visible
    )
    target_include_directories(api_tests PRIVATE ${TEST_INCLUDE_DIRS})
    add_dependencies(api_tests tablegen_generated)

    if(WIN32)
        target_compile_options(api_tests PRIVATE -frtti)
    endif()

    # Plugin integration tests require the shared lib so the plugin and the test
    # binary share the same stinkytofu registry instance at runtime.
    if(STINKYTOFU_BUILD_EXAMPLES)
        target_sources(api_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/unit/core/PassBuilderTest.cpp
        )
        # Plugin path macros must expand to quoted C string literals. Keep each
        # physical line <=80 chars for cmake-lint (C0301) by staging the path.
        set(_plugin_helloworld_path
            "\"$<TARGET_FILE:stinkytofu-plugin-helloworld>\""
        )
        target_compile_definitions(api_tests PRIVATE
            STINKYTOFU_BUILD_EXAMPLES
            "STINKYTOFU_PLUGIN_HELLOWORLD_PATH=${_plugin_helloworld_path}"
        )
        target_include_directories(api_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../examples/plugins
        )
        add_dependencies(api_tests stinkytofu-plugin-helloworld)

        # Test-only plugin that reports a deliberately wrong stinkytofu version,
        # to assert loadPlugin() rejects a version mismatch before calling
        # registerPlugin(). Headers-only, same DT_NEEDED rationale as the
        # example plugin above (see examples/plugins/CMakeLists.txt).
        add_library(stinkytofu-plugin-bad-version MODULE
            ${CMAKE_CURRENT_SOURCE_DIR}/plugins/BadVersionPlugin.cpp
        )
        if(WIN32)
            target_link_libraries(
                stinkytofu-plugin-bad-version PRIVATE stinkytofu
            )
        else()
            target_include_directories(stinkytofu-plugin-bad-version PRIVATE
                $<TARGET_PROPERTY:stinkytofu,INTERFACE_INCLUDE_DIRECTORIES>
            )
        endif()
        set_target_properties(stinkytofu-plugin-bad-version PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugins"
        )
        set(_plugin_bad_version_path
            "\"$<TARGET_FILE:stinkytofu-plugin-bad-version>\""
        )
        target_compile_definitions(api_tests PRIVATE
            "STINKYTOFU_PLUGIN_BAD_VERSION_PATH=${_plugin_bad_version_path}"
        )
        add_dependencies(api_tests stinkytofu-plugin-bad-version)
    endif()

    gtest_discover_tests(api_tests
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        TIMEOUT 60
        PROPERTIES LABELS "api_tests"
    )
endif()

# =============================================================================
# All Tests Target (convenience target to build all test executables)
# =============================================================================
add_custom_target(tests COMMENT "Build all test executables")
add_dependencies(tests unit_tests)
if(BUILD_SHARED_LIBS)
    add_dependencies(tests api_tests)
endif()

# Note: Future test executables can be added here, e.g.:
# add_executable(integration_tests ...)
# add_dependencies(tests integration_tests)

# =============================================================================
# Tablegen Instruction Generation Test (Proof-of-Concept)
# =============================================================================
add_executable(test_gen_instructions
    ${CMAKE_CURRENT_SOURCE_DIR}/../tools/tablegen/test_gen_instructions.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../tools/tablegen/GenInstructions.cpp
)
target_link_libraries(test_gen_instructions PRIVATE stinkytofu-warnings)

target_link_libraries(test_gen_instructions PRIVATE gfxisa)

target_include_directories(test_gen_instructions PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../hardware/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

# Pass the configured arch list so the test checks the same set the build
# declares outputs for, instead of a list of its own that would silently
# stop tracking it.
add_test(NAME GenInstructionsTest
    COMMAND
        $<TARGET_FILE:test_gen_instructions>
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${STINKYTOFU_ARCHS_TO_BUILD}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
)

set_tests_properties(GenInstructionsTest PROPERTIES
    LABELS "unit_tests"
    TIMEOUT 30
)

add_dependencies(tests test_gen_instructions)

# =============================================================================
# Python Tests (pytest)
# =============================================================================

# Only register Python tests if the Python module is being built
if(STINKYTOFU_BUILD_PYTHON)
    # Find Python (also done in python_module, but tests are configured first)
    find_package(Python COMPONENTS Interpreter QUIET)

    if(Python_FOUND)
        # Check if pytest is available
        execute_process(
            COMMAND ${Python_EXECUTABLE} -m pytest --version
            RESULT_VARIABLE PYTEST_NOT_FOUND
            OUTPUT_QUIET
            ERROR_QUIET
        )

        if(NOT PYTEST_NOT_FOUND)
            message(STATUS "pytest found - adding Python tests to CTest")

            # Discover all test files in python_module/tests/
            file(GLOB PYTEST_FILES
                "${CMAKE_SOURCE_DIR}/python_module/tests/test_*.py"
            )

            # Register each test file as a separate CTest entry
            foreach(pytest_file ${PYTEST_FILES})
                # Extract test file name without path and extension
                get_filename_component(TEST_NAME ${pytest_file} NAME_WE)

                # Add test (CTest suppresses output by default, shows on
                # failure)
                add_test(
                    NAME python.${TEST_NAME}
                    COMMAND ${Python_EXECUTABLE} -m pytest
                            ${pytest_file}
                            -v
                            --tb=short
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                )

                # Set PYTHONPATH so pytest can find the module. The
                # staleness-guard test briefly puts a probe .def in the
                # scanned tree, which would make any concurrent
                # `import stinkytofu` raise, so the Python tests share a
                # lock rather than overlapping.
                set_tests_properties(python.${TEST_NAME} PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/lib"
                    LABELS "python;unit_tests"
                    RESOURCE_LOCK "stinkytofu_source_tree"
                )
            endforeach()

            list(LENGTH PYTEST_FILES PYTEST_FILE_COUNT)
            message(STATUS
                "  - Registered ${PYTEST_FILE_COUNT} Python test files"
            )
            message(STATUS "  - Run all: ctest -L python")
            message(STATUS "  - Run one: ctest -R python.test_ir_basic")
            message(STATUS
                "  - Debug: pytest"
                " python_module/tests/test_ir_basic.py"
                "::TestClass::test_func -v"
            )
        else()
            message(WARNING
                "pytest not found - Python tests will not be added to CTest"
            )
            message(STATUS "  - Install pytest with: pip3 install pytest")
        endif()
    else()
        message(WARNING
            "Python interpreter not found - Python tests will not be added"
            " to CTest"
        )
    endif()
else()
    message(STATUS
        "Python module build disabled (STINKYTOFU_BUILD_PYTHON=OFF)"
        " - skipping Python tests"
    )
endif()

##===----------------------------------------------------------------------===##
# FileCheck tests (LLVM-style .stir pattern tests)
##===----------------------------------------------------------------------===##
file(GLOB FILECHECK_TESTS
    "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/*.stir"
    "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/*.s"
)
# These invoke `--arch gfx1250-strict`, which only resolves when that stepping is
# built. It is registered under its C++ identity Gfx1250v0, since "gfx1250-strict"
# is not spellable as an identifier. Registering them conditionally keeps a
# Gfx1250-only test build green.
if("Gfx1250v0" IN_LIST STINKYTOFU_ARCHS_TO_BUILD)
    file(GLOB FILECHECK_STRICT_TESTS
        "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/gfx1250-strict/*.stir"
        "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/gfx1250-strict/*.s"
    )
    list(APPEND FILECHECK_TESTS ${FILECHECK_STRICT_TESTS})
endif()
# These invoke `--arch gfx1251`, which only resolves when Gfx1251 is built.
if("Gfx1251" IN_LIST STINKYTOFU_ARCHS_TO_BUILD)
    file(GLOB FILECHECK_GFX1251_TESTS
        "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/gfx1251/*.stir"
        "${CMAKE_CURRENT_SOURCE_DIR}/filecheck/gfx1251/*.s"
    )
    list(APPEND FILECHECK_TESTS ${FILECHECK_GFX1251_TESTS})
endif()
foreach(test_file ${FILECHECK_TESTS})
    get_filename_component(test_name ${test_file} NAME_WE)
    add_test(
        NAME FileCheck.${test_name}
        COMMAND $<TARGET_FILE:stinkytofu-check>
                ${test_file}
                --stinkytofu-opt $<TARGET_FILE:stinkytofu-opt>
    )
endforeach()
set_property(TARGET unit_tests PROPERTY STINKYTOFU_FILECHECK_FIXTURES "${FILECHECK_TESTS}")
list(LENGTH FILECHECK_TESTS FILECHECK_COUNT)
message(STATUS "  - Registered ${FILECHECK_COUNT} FileCheck tests")
