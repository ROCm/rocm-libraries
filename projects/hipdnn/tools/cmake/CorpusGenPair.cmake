# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Runs hipdnn_corpus_gen more than once and compares the corpora. MODE is
#   exclude  a second corpus excluding the first shares none of its graphs (by their content
#            keys, manifest `benchmark`), and reports holding some of them out;
#   seed     the same seed gives the same graphs, and another seed other graphs;
#   threads  --threads 1 and --threads 4 write the same manifest.json, manifest.csv and
#            commands.txt, byte for byte but for the output directory each names. Both exclude
#            the corpus the same arguments make, so the search threads hold graphs out too.
# CLI_ARGS is comma-separated, as in CliExitStatus.cmake.
cmake_policy(SET CMP0057 NEW) # if(IN_LIST)
if(NOT DEFINED TOOL OR NOT DEFINED CLI_ARGS OR NOT DEFINED OUTPUT_DIR OR NOT DEFINED MODE)
    message(FATAL_ERROR "TOOL, CLI_ARGS, OUTPUT_DIR and MODE are required")
endif()

string(REPLACE "," ";" cliArgs "${CLI_ARGS}")
file(REMOVE_RECURSE "${OUTPUT_DIR}")

# Runs the tool into OUTPUT_DIR/<name> with the extra arguments, and sets <name>_keys to the
# corpus's content keys, in manifest order, and <name>_manifest to its manifest.json.
function(corpus name)
    execute_process(
        COMMAND "${TOOL}" ${cliArgs} ${ARGN} --output "${OUTPUT_DIR}/${name}"
        OUTPUT_VARIABLE toolStdout
        ERROR_VARIABLE toolStderr
        RESULT_VARIABLE toolResult
    )
    if(NOT toolResult EQUAL 0)
        message(FATAL_ERROR "${TOOL} ${cliArgs} ${ARGN} exited with '${toolResult}'\n"
                            "stdout:\n${toolStdout}\nstderr:\n${toolStderr}")
    endif()
    file(READ "${OUTPUT_DIR}/${name}/manifest.json" manifest)
    string(JSON count LENGTH "${manifest}" graphs)
    if(count EQUAL 0)
        message(FATAL_ERROR "corpus ${name} holds no graphs")
    endif()
    set(keys "")
    math(EXPR last "${count} - 1")
    foreach(index RANGE 0 ${last} 1)
        string(JSON key GET "${manifest}" graphs ${index} benchmark)
        list(APPEND keys "${key}")
    endforeach()
    set(${name}_keys "${keys}" PARENT_SCOPE)
    set(${name}_manifest "${manifest}" PARENT_SCOPE)
endfunction()

if(MODE STREQUAL "exclude")
    corpus(first --seed 1)
    corpus(second --seed 1 --exclude-corpus "${OUTPUT_DIR}/first/manifest.json")
    foreach(key IN LISTS second_keys)
        if(key IN_LIST first_keys)
            message(FATAL_ERROR "graph ${key} is in both corpora though the second excluded "
                                "the first")
        endif()
    endforeach()
    # The same seed reaches graphs of the first corpus, and the second says it held them out.
    string(JSON excluded GET "${second_manifest}" reports excluded)
    if(NOT excluded GREATER_EQUAL 1)
        message(FATAL_ERROR "the second corpus reports excluded: ${excluded}, expected at least "
                            "1 of the first corpus's graphs held out")
    endif()
elseif(MODE STREQUAL "seed")
    corpus(first --seed 5)
    corpus(again --seed 5)
    corpus(other --seed 6)
    if(NOT first_keys STREQUAL again_keys)
        message(FATAL_ERROR "one seed gave two corpora:\n${first_keys}\n${again_keys}")
    endif()
    if(first_keys STREQUAL other_keys)
        message(FATAL_ERROR "two seeds gave one corpus: ${first_keys}")
    endif()
elseif(MODE STREQUAL "threads")
    corpus(excluded)
    set(exclude --exclude-corpus "${OUTPUT_DIR}/excluded/manifest.json")
    corpus(one ${exclude} --threads 1)
    corpus(four ${exclude} --threads 4)
    foreach(file IN ITEMS manifest.json manifest.csv commands.txt)
        foreach(run IN ITEMS one four)
            file(READ "${OUTPUT_DIR}/${run}/${file}" text)
            string(REPLACE "${OUTPUT_DIR}/${run}" "<output>" ${run}_text "${text}")
        endforeach()
        if(NOT one_text STREQUAL four_text)
            message(FATAL_ERROR "${file} differs between --threads 1 and --threads 4 (diff "
                                "${OUTPUT_DIR}/one/${file} ${OUTPUT_DIR}/four/${file})")
        endif()
    endforeach()
else()
    message(FATAL_ERROR "unknown MODE '${MODE}'")
endif()
