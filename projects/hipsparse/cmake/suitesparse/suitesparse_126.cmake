#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/citationCiteseer
    GHS_psdef/vanbody
    Bova/rma10
    Schenk_IBMNA/c-big
    DIMACS10/fl2010
    FEMLAB/poisson3Db
    TSOPF/TSOPF_FS_b162_c4
    ANSYS/Delor295K
    Chen/pkustk07
    Andrianov/net4-1
    DIMACS10/vsp_msc10848_300sep_100in_1Kout
    DNVS/tsyl201
    JGD_Groebner/c8_mat11_I
    JGD_Groebner/c8_mat11
    Bodendiek/CurlCurl_1
    JGD_Homology/ch7-9-b5
    Chen/pkustk06
    Andrianov/net125
    Boeing/ct20stif
    Williams/cop20k_A
)

include(MatrixDownloadAndConvert.cmake)
