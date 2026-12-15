#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Janna/Long_Coup_dt0
    Janna/Long_Coup_dt6
    DIMACS10/channel-500x100x100-b050
    DIMACS10/kron_g500-logn20
    Dziekonski/dielFilterV3real
    Schenk/nlpkkt120
    vanHeukelum/cage15
    Mycielski/mycielskian17
    DIMACS10/delaunay_n24
    DIMACS10/europe_osm
    Janna/ML_Geer
    LAW/hollywood-2009
    Janna/Flan_1565
    GenBank/kmer_V2a
    Janna/Cube_Coup_dt6
    Janna/Cube_Coup_dt0
    DIMACS10/rgg_n_2_23_s0
    Janna/Bump_2911
    VLSI/vas_stokes_4M
    GenBank/kmer_U1a
)

include(MatrixDownloadAndConvert.cmake)
