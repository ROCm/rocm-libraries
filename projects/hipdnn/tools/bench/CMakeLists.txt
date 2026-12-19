# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Corpus harvest tool (RFC 0019.13 §5.3). It uses the hipdnn_frontend::detail engine-query
# helpers, not the consumer Graph API.
add_library(hipdnn_bench_lib INTERFACE)

target_include_directories(hipdnn_bench_lib
    INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(hipdnn_bench_lib INTERFACE hipdnn_tools_common)

if(HIPDNN_BUILD_FRONTEND AND HIPDNN_BUILD_BACKEND)
    find_package(hip REQUIRED)

    add_executable(hipdnn_bench_tool HipdnnBench.cpp)
    # Prefer adjacent build/install tree libraries ahead of ROCm toolchain paths so installed or
    # wheel-bundled hipDNN libraries cannot shadow freshly built dependencies.
    set(_hipdnn_bench_build_with_install_rpath FALSE)
    if(CMAKE_INSTALL_RPATH_USE_LINK_PATH AND NOT DEFINED THEROCK_SUBPROJECT_TARGET)
        set(_hipdnn_bench_build_with_install_rpath TRUE)
    endif()
    set_target_properties(
        hipdnn_bench_tool
        PROPERTIES
            OUTPUT_NAME hipdnn_bench
            INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
            BUILD_WITH_INSTALL_RPATH ${_hipdnn_bench_build_with_install_rpath}
    )

    target_compile_options(hipdnn_bench_tool PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})
    # detail/EngineQueries.hpp decodes FlatBuffers pages; the frontend does not link the SDK.
    target_link_libraries(hipdnn_bench_tool
        PRIVATE hipdnn_bench_lib hipdnn_tools_common hipdnn_backend hipdnn_frontend hipdnn_flatbuffers_sdk
                hipdnn_data_sdk hipdnn_plugin_sdk hip::host)
    clang_tidy_check(hipdnn_bench_tool)
    install(TARGETS hipdnn_bench_tool RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    # 0 for --help, 1 for arguments it cannot use, decided before any graph or GPU is touched.
    if(NOT HIPDNN_SKIP_TESTS)
        include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CliExitTests.cmake)
        hipdnn_add_cli_exit_tests(hipdnn_bench_cli hipdnn_bench_tool
            "help|--help|0|Usage:"
            # --help after it: a tool that only warned would print the help and exit 0.
            "unknown_flag|--graph,g.fb,--no-such-flag,--help|1|Unknown argument: --no-such-flag"
            "flag_as_value|--problem-id,--no-header,--graph,g.fb|1|--problem-id needs a value"
            "trailing_flag|--graph|1|--graph needs a value"
            "warmup_not_a_number|--graph,g.fb,--warmup,x|1|--warmup needs a number"
            "stability_not_a_number|--graph,g.fb,--stability,5x|1|--stability needs a number"
            "engine_id_not_a_number|--engine-id,ten|1|--engine-id needs a number"
            "error_before_help|--warmup,x,--help|1|--warmup needs a number"
            "warmup_empty|--graph,g.fb,--warmup,{empty},--help|1|--warmup needs a number, not ''"
            "warmup_negative|--warmup,-1,--help|1|--warmup needs a number of at least 0"
            "iterations_past_int|--max-iterations,4294967296,--help|1|--max-iterations needs a number of at most 2147483647"
            "stability_negative|--stability,-0.1,--help|1|--stability needs a number of at least 0"
            # --min-timed-ms extends immediate collection's own loop; a sweep has none.
            "min_timed_not_a_number|--graph,g.fb,--collect-immediate,--min-timed-ms,x|1|--min-timed-ms needs a number"
            "min_timed_negative|--min-timed-ms,-1,--help|1|--min-timed-ms needs a number of at least 0"
            "max_timed_iterations_zero|--max-timed-iterations,0,--help|1|--max-timed-iterations needs a number of at least 1"
            "min_timed_sweep|--graph,g.fb,--sweep,--min-timed-ms,5|1|apply to --collect-immediate only"
            "max_timed_iterations_sweep|--graph,g.fb,--max-timed-iterations,50|1|apply to --collect-immediate only"
            "min_timed_cap_below_loop|--graph,g.fb,--collect-immediate,--min-timed-ms,5,--max-timed-iterations,50|1|must be at least --max-iterations"
            # A cap equal to --max-iterations (default 100) is accepted: parsing goes on to the
            # missing engine.
            "min_timed_cap_equal_loop|--graph,g.fb,--collect-immediate,--min-timed-ms,5,--max-timed-iterations,100|1|--engine-name (or --engine-id) are required"
            "min_timed_predict|--graph,g.fb,--predict-engine,--min-timed-ms,5|1|apply to --collect-immediate only"
            "engine_id_unsigned|--engine-id,18446744073709551615,--help|0|Usage:"
            # A workspace limit is a query constraint, which engine-level queries do not take.
            "workspace_limit_collect|--graph,g.fb,--collect-immediate,--workspace-limit,64|1|--workspace-limit"
            "workspace_limit_predict|--graph,g.fb,--predict-engine,--workspace-limit,64|1|--workspace-limit"
            "workspace_limit_describe|--graph,g.fb,--describe-engine-prediction,--knob,global.workspace_size_limit=64|1|--workspace-limit"
            # A graph list measures each graph at engine level; one-graph options are refused.
            "graph_list_with_graph|--graph-list,l.txt,--graph,g.fb,--collect-immediate|1|takes the place of --graph"
            "graph_list_without_engine_mode|--graph-list,l.txt|1|takes the place of --graph"
            "graph_list_with_problem_id|--graph-list,l.txt,--collect-immediate,--problem-id,p|1|takes the place of --graph"
            "graph_list_with_query|--graph-list,l.txt,--collect-immediate,--query,q.n=1|1|takes the place of --graph")

        # One real --collect-immediate measurement to a timing floor, on a device: the test
        # autotune plugin's first engine (id -18, TestPluginEngineIdMap.hpp) times a device
        # fill on any graph, here a small pointwise one hipdnn_corpus_gen writes. With no GPU
        # visible the driver says so and the test reports Skipped.
        add_test(NAME hipdnn_bench_gpu_collect_immediate_floor
            COMMAND ${CMAKE_COMMAND} "-DBENCH=$<TARGET_FILE:hipdnn_bench_tool>"
                    "-DCORPUS_GEN=$<TARGET_FILE:hipdnn_corpus_gen_tool>"
                    "-DOPERATIONS=${CMAKE_CURRENT_SOURCE_DIR}/../corpus_gen/operations"
                    "-DPLUGIN=$<TARGET_FILE:${TEST_AUTOTUNE_PLUGIN_NAME}>" "-DENGINE_ID=-18"
                    "-DMIN_TIMED_MS=2" "-DMAX_ITERATIONS=20" "-DMAX_TIMED_ITERATIONS=5000"
                    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/hipdnn_bench_gpu_collect_immediate_floor"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/CollectImmediateFloor.cmake")
        set_tests_properties(hipdnn_bench_gpu_collect_immediate_floor PROPERTIES
            TIMEOUT 120 SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available")
        if(DEFINED TEST_ENVIRONMENT)
            set_tests_properties(hipdnn_bench_gpu_collect_immediate_floor PROPERTIES
                ENVIRONMENT "${TEST_ENVIRONMENT}")
        endif()
        if(DEFINED TEST_ENVIRONMENT_MODIFICATION)
            set_tests_properties(hipdnn_bench_gpu_collect_immediate_floor PROPERTIES
                ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
        endif()
        _apply_hipdnn_test_category_labels(hipdnn_bench_gpu_collect_immediate_floor)
        # The tests run CMake driver scripts, so their run-time prerequisites (the tool
        # binaries and the test plugin) are appended to CHECK_DEPENDS_GLOBAL by hand, as for
        # hipdnn_list_engines_smoke. Build-tree only.
        set(CHECK_DEPENDS_GLOBAL ${CHECK_DEPENDS_GLOBAL} hipdnn_bench_tool hipdnn_corpus_gen_tool
            ${TEST_AUTOTUNE_PLUGIN_NAME}
            CACHE INTERNAL "Accumulated global dependencies for test name validation" FORCE
        )
    endif()
endif()

# The tests link hipdnn_frontend, so they need the same guard as the tool.
if(NOT HIPDNN_SKIP_TESTS AND HIPDNN_BUILD_FRONTEND AND HIPDNN_BUILD_BACKEND)
    add_subdirectory(tests)
endif()
