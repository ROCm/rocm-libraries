#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DNVS/troll
    Hardesty/Hardesty1
    DNVS/halfb
    DIMACS10/delaunay_n21
    Zaoui/kkt_power
    Sinclair/3Dspectralwave2
    TSOPF/TSOPF_FS_b300_c3
    BenElechi/BenElechi1
    Freescale/memchip
    Bodendiek/CurlCurl_3
    Harvard_Seismology/JP
    DIMACS10/hugetrace-00000
    DIMACS10/rgg_n_2_20_s0
    DIMACS10/italy_osm
    GHS_psdef/crankseg_2
    ND/nd12k
    Freescale/Freescale2
    JGD_GL7d/GL7d16
    Chen/pkustk14
    SNAP/higgs-twitter
)

include(MatrixDownloadAndConvert.cmake)
