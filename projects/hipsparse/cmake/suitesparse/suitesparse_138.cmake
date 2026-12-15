#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Schenk_AFE/af_shell3
    Schenk_AFE/af_shell4
    Schenk_AFE/af_shell6
    Schenk_AFE/af_shell8
    Schenk_AFE/af_shell5
    Schenk_AFE/af_shell7
    Schenk_AFE/af_shell9
    Belcastro/human_gene2
    JGD_GL7d/GL7d21
    PARSEC/Ga41As41H72
    INPRO/msdoor
    LAW/eu-2005
    Gleich/wikipedia-20051105
    DIMACS10/hugetric-00010
    Mazaheri/bundle_adj
    Lee/fem_hifreq_circuit
    Rajat/rajat31
    DIMACS10/M6
    Janna/StocF-1465
    DIMACS10/kron_g500-logn18
)

include(MatrixDownloadAndConvert.cmake)
