#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/hugetrace-00010
    SNAP/sx-stackoverflow
    GHS_psdef/inline_1
    Janna/PFlow_742
    Gleich/wikipedia-20060925
    JGD_GL7d/GL7d19
    Fluorem/RM07R
    VLSI/nv2
    MAWI/mawi_201512012345
    JGD_Relat/relat9
    Gleich/wikipedia-20061104
    Janna/Emilia_923
    Hardesty/Hardesty3
    Oberwolfach/boneS10
    GHS_psdef/ldoor
    DIMACS10/kron_g500-logn19
    Gleich/wikipedia-20070206
    Mittelmann/spal_004
    Oberwolfach/bone010
    DIMACS10/hugetrace-00020
)

include(MatrixDownloadAndConvert.cmake)
