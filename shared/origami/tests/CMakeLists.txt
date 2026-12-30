# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

find_package(Catch2 3.3 QUIET CONFIG)
if(NOT Catch2_FOUND)
    if(ORIGAMI_ENABLE_FETCH)
        include(FetchContent)
        fetchcontent_declare(
            Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG devel
        )
        fetchcontent_makeavailable(Catch2)
    else()
        message(FATAL_ERROR "Failed to find Catch2")
    endif()
endif()

add_executable(origami-tests)
origami_add_version_resource(origami-tests "AMD Origami Tests")

target_sources(
    origami-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test_attention.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_gemm.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_origami.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_formocast.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_logger.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_streamk.cpp"
                          "${CMAKE_CURRENT_SOURCE_DIR}/test_nn.cpp"
)

if(ORIGAMI_ENABLE_EDIT_DELTA)
    target_sources(origami-tests PRIVATE test_edit_delta.cpp)
endif()
if(ORIGAMI_BUILD_EDIT_DELTA_CLI)
    add_test(NAME origami-edit-delta-json
             COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_edit_delta_cli.py"
                     "${PROJECT_BINARY_DIR}/origami-score")
    set_tests_properties(origami-edit-delta-json PROPERTIES
        ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1")
endif()

if(ORIGAMI_ENABLE_NN)
    # The library hides its internal symbols, so the decoder and the manifest validation under
    # test are compiled in directly.
    target_sources(
        origami-tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src/nn/twrec/b64_decode.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/../src/nn/twrec/load_validate.cpp"
    )
endif()

set(_origami_tw_weights_dir
    "${CMAKE_CURRENT_SOURCE_DIR}/../data/nn/tilewright/gfx950"
)
# Tiny checked-in model (see fixtures/gen_tiny_twrec.py). Unlike the weights above, it is always
# present, so the loader and ranking tests that use it never skip. The tests look for it next to
# their executable, in origami-test-data/tilewright: copied there by the build, installed there
# with the tests, so no source-tree path is baked into the binary.
set(_origami_tw_fixture_src "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tilewright")
add_custom_command(
    TARGET origami-tests
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${_origami_tw_fixture_src}"
            "$<TARGET_FILE_DIR:origami-tests>/origami-test-data/tilewright"
    VERBATIM
)
set(_origami_tw_logic_stem
    "TensileLibrary_BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_ID75a0_gfx950"
)

target_compile_definitions(
    origami-tests
    PRIVATE ORIGAMI_TEST_TW_WEIGHTS_DIR="${_origami_tw_weights_dir}"
            ORIGAMI_TEST_TW_LOGIC_STEM="${_origami_tw_logic_stem}"
)

target_include_directories(origami-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(ORIGAMI_ENABLE_OLC)
    target_sources(
        origami-tests
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test_olc.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_olc_eval.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_olc_library.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_nn_olc.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/test_data.cpp"
    )
    get_filename_component(_origami_source_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    target_compile_definitions(
        origami-tests PRIVATE ORIGAMI_OLC_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data/olc"
                              ORIGAMI_OLC_SHIPPED_MODELS="${_origami_source_root}/data/nn/olc"
    )
endif()

target_link_libraries(origami-tests PRIVATE roc::origami Catch2::Catch2WithMain)

include(CTest)
include(Catch)
catch_discover_tests(origami-tests
    DISCOVERY_MODE PRE_TEST
)

# Install CTestTestfile.cmake for installed Origami tests
set(_ctest_content [=[
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# C++ tests
add_test(origami-tests "../origami-tests")
set_tests_properties(origami-tests PROPERTIES
    LABELS "cpp"
)

]=])

string(CONFIGURE "${_ctest_content}" _ctest_content @ONLY)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake.install" "${_ctest_content}")

if(ORIGAMI_ENABLE_NN)
    rocm_install(
        DIRECTORY "${_origami_tw_fixture_src}/"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/origami-test-data/tilewright"
        COMPONENT tests
    )
endif()

if(ORIGAMI_ENABLE_OLC)
    # Test data the installed origami-tests reads (test_data.cpp: <bindir>/origami/test-data).
    rocm_install(
        DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/data/olc/"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/origami/test-data/olc"
        COMPONENT tests
    )
    rocm_install(
        DIRECTORY "${_origami_source_root}/data/nn/olc/"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/origami/test-data/nn/olc"
        COMPONENT tests
    )
endif()

rocm_install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake.install"
    DESTINATION "${CMAKE_INSTALL_BINDIR}/origami"
    COMPONENT tests
    RENAME CTestTestfile.cmake
)
