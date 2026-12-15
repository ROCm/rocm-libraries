#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/wv2010
    VanVelzen/Zd_Jac6_db
    VanVelzen/Zd_Jac2_db
    TKK/cbuckle
    Andrianov/ex3sta1
    Norris/heart2
    Norris/heart3
    JGD_BIBD/bibd_17_8
    TSOPF/TSOPF_RS_b39_c19
    DIMACS10/rgg_n_2_16_s0
    Mittelmann/neos2
    Nemeth/nemeth18
    Meszaros/nsct
    DIMACS10/md2010
    JGD_Homology/ch7-8-b4
    GHS_indef/c-72
    Schenk_IBMNA/c-64b
    Schenk_IBMNA/c-64
    Botonakis/thermomech_TC
    Botonakis/thermomech_TK
)

include(MatrixDownloadAndConvert.cmake)
