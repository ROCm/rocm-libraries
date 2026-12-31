# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Colocate the origami::nn model files (TileWright TWREC YAML manifests, Origami Learned
# Correction .orr models) and one origami_nn_index next to the per-arch Tensile libraries so
# ProblemPredictionLibrary can resolve models at deserialize.
#
# Models live in shared/origami/data/nn/<backend>/<arch>/: the TileWright ones are downloaded
# there and are not tracked in git, the OLC ones are tracked. The copy runs at build time, so
# files fetched after configure are still picked up.
# SRC is a list of those directories, one per backend built.

# Resolved at include time. Inside the function CMAKE_CURRENT_LIST_DIR names the caller's
# directory, not this file's.
set(_ORIGAMI_NN_COLOCATE_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/OrigamiNNColocate.cmake")

function(origami_nn_colocate_weights ARCH SRC OUTPUT_ROOT DEPENDENT)
    # A target name cannot hold the ':' of an xnack arch (gfx90a:xnack-, gfx90a:xnack+).
    string(REPLACE ":" "_" _target "origami-nn-colocate-${ARCH}")
    set(_dst "${OUTPUT_ROOT}/library/${ARCH}")
    # One argument through the command line: the script splits it at '|'.
    string(REPLACE ";" "|" _srcs "${SRC}")

    add_custom_target(${_target}
        COMMAND ${CMAKE_COMMAND}
            "-DSRC=${_srcs}"
            "-DDST=${_dst}"
            -P "${_ORIGAMI_NN_COLOCATE_SCRIPT}"
        COMMENT "Colocating origami NN models for ${ARCH}"
        VERBATIM
    )
    if(TARGET "${DEPENDENT}")
        add_dependencies("${DEPENDENT}" ${_target})
    endif()
endfunction()
