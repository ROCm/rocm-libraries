#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Dziekonski/dielFilterV2real
    DIMACS10/delaunay_n23
    Schenk_AFE/af_shell10
    DIMACS10/hugebubbles-00000
    Gleich/wb-edu
    GAP/GAP-road
    DIMACS10/road_usa
    DIMACS10/hugebubbles-00010
    Janna/Hook_1498
    Freescale/circuit5M
    Janna/Geo_1438
    DIMACS10/rgg_n_2_22_s0
    DIMACS10/hugebubbles-00020
    Janna/Serena
    VLSI/vas_stokes_2M
    SNAP/soc-LiveJournal1
    SNAP/com-LiveJournal
    MAWI/mawi_201512020000
    GHS_psdef/audikw_1
    LAW/ljournal-2008
)

include(MatrixDownloadAndConvert.cmake)
