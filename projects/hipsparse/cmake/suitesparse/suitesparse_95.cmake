#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    GHS_indef/spmsrtls
    Mallya/lhr11
    Mallya/lhr10c
    Mittelmann/fome20
    LPnetlib/lp_pds_20
    Mallya/lhr11c
    Meszaros/stat96v5
    DIMACS10/nh2010
    JGD_Homology/ch7-8-b3
    SNAP/ca-HepPh
    Schenk_ISEI/nmos3
    Rothberg/struct4
    TAMU_SmartGridCenter/ACTIVSg70K
    DIMACS10/luxembourg_osm
    SNAP/sx-mathoverflow
    Newman/cond-mat-2003
    ML_Graph/worms20_10NN
    Newman/astro-ph
    PARSEC/benzene
    DIMACS10/wing
)

include(MatrixDownloadAndConvert.cmake)
