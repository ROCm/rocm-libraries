# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Measures one small pointwise graph, written by CORPUS_GEN into OUTPUT_DIR, with
# `BENCH --collect-immediate --min-timed-ms MIN_TIMED_MS` against ENGINE_ID of the PLUGIN
# library, and checks its JSON line: a valid measurement, the settings it was measured
# under, and timings that add up to the floor. MAX_ITERATIONS and MAX_TIMED_ITERATIONS are
# passed to the bench and must come back as written. With no GPU visible it prints
# "SKIPPED: No GPU devices available" and stops, for the test's SKIP_REGULAR_EXPRESSION.
foreach(required IN ITEMS BENCH CORPUS_GEN OPERATIONS PLUGIN ENGINE_ID OUTPUT_DIR MIN_TIMED_MS
                          MAX_ITERATIONS MAX_TIMED_ITERATIONS)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "${required} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${OUTPUT_DIR}")
set(shapes "${OUTPUT_DIR}/shapes.csv")
file(WRITE "${shapes}" "q.D0,q.D1,q.D2,q.D3,q.mode,q.dtype\n1,4,4,4,ADD,fp32\n")
execute_process(
    COMMAND "${CORPUS_GEN}" --without-engine --operations "${OPERATIONS}" --operation pointwise
            --model-shapes "${shapes}" --model-share 1 --sweep-share 0 --count 1
            --output "${OUTPUT_DIR}/corpus"
    OUTPUT_VARIABLE corpusStdout
    ERROR_VARIABLE corpusStderr
    RESULT_VARIABLE corpusResult
)
file(GLOB graphs "${OUTPUT_DIR}/corpus/graphs/*")
list(LENGTH graphs graphCount)
if(NOT corpusResult EQUAL 0 OR NOT graphCount EQUAL 1)
    message(FATAL_ERROR "${CORPUS_GEN} exited with '${corpusResult}' and wrote ${graphCount} "
                        "graphs, expected one\nstdout:\n${corpusStdout}\nstderr:\n${corpusStderr}")
endif()

execute_process(
    COMMAND "${BENCH}" --plugin-dir "${PLUGIN}" --graph "${graphs}" --engine-id "${ENGINE_ID}"
            --collect-immediate --min-timed-ms "${MIN_TIMED_MS}"
            --max-iterations "${MAX_ITERATIONS}" --max-timed-iterations "${MAX_TIMED_ITERATIONS}"
    OUTPUT_VARIABLE line
    ERROR_VARIABLE benchStderr
    RESULT_VARIABLE benchResult
)
if(NOT benchResult EQUAL 0 AND benchStderr MATCHES "no ROCm-capable device")
    message("SKIPPED: No GPU devices available")
    return()
endif()
if(NOT benchResult EQUAL 0)
    message(FATAL_ERROR "${BENCH} exited with '${benchResult}'\n"
                        "stdout:\n${line}\nstderr:\n${benchStderr}")
endif()

# Each field must hold its value exactly; string(JSON) reads a JSON true as ON.
foreach(expected IN ITEMS "is_valid=ON" "selection_mode=immediate"
                          "max_iterations=${MAX_ITERATIONS}" "stability_window=3"
                          "max_timed_iterations=${MAX_TIMED_ITERATIONS}")
    string(REPLACE "=" ";" expected "${expected}")
    list(GET expected 0 key)
    list(GET expected 1 value)
    string(JSON actual ERROR_VARIABLE missing GET "${line}" ${key})
    if(missing OR NOT "${actual}" STREQUAL "${value}")
        message(FATAL_ERROR "${key} is '${actual}', expected '${value}':\n${line}")
    endif()
endforeach()

string(JSON quality GET "${line}" timing_quality)
if(NOT quality MATCHES "^(device_only|unstalled)$")
    message(FATAL_ERROR "timing_quality is '${quality}':\n${line}")
endif()
# The floor is written as given and the timings add up to at least it.
string(JSON minTimedMs GET "${line}" min_timed_ms)
string(JSON timedTotalMs GET "${line}" timed_total_ms)
string(JSON iterations GET "${line}" iterations)
if(NOT minTimedMs EQUAL MIN_TIMED_MS OR timedTotalMs LESS MIN_TIMED_MS
   OR iterations GREATER MAX_TIMED_ITERATIONS)
    message(FATAL_ERROR "min_timed_ms ${minTimedMs}, timed_total_ms ${timedTotalMs} and "
                        "iterations ${iterations} do not hold a ${MIN_TIMED_MS} ms floor capped "
                        "at ${MAX_TIMED_ITERATIONS} timings:\n${line}")
endif()
message(STATUS "timed_total_ms ${timedTotalMs} over ${iterations} timings (${quality})")
