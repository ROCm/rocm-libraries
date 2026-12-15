#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/hugetric-00020
    Dziekonski/gsm_106857
    SNAP/as-Skitter
    DIMACS10/333SP
    Buss/12month1
    DIMACS10/AS365
    Janna/Transport
    JGD_Relat/rel9
    Belcastro/human_gene1
    DIMACS10/germany_osm
    DIMACS10/NLR
    DIMACS10/delaunay_n22
    Dziekonski/dielFilterV2clx
    DIMACS10/asia_osm
    JGD_GL7d/GL7d17
    Bodendiek/CurlCurl_4
    VLSI/dgreen
    Freescale/FullChip
    Koutsovasilis/F1
    vanHeukelum/cage14
)

include(MatrixDownloadAndConvert.cmake)
