#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Janna/Fault_639
    DIMACS10/adaptive
    Janna/ML_Laplace
    Schenk/nlpkkt80
    SNAP/wiki-topcats
    ND/nd24k
    Belcastro/mouse_gene
    DIMACS10/rgg_n_2_21_s0
    JGD_GL7d/GL7d20
    Sinclair/3Dspectralwave
    DIMACS10/coPapersDBLP
    SNAP/soc-Pokec
    DIMACS10/coPapersCiteseer
    Dziekonski/dielFilterV3clx
    Mycielski/mycielskian16
    DIMACS10/road_central
    VLSI/ss
    VLSI/vas_stokes_1M
    DIMACS10/packing-500x100x100-b050
    JGD_GL7d/GL7d18
)

include(MatrixDownloadAndConvert.cmake)
