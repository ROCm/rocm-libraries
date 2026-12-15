#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/vsp_south31_slptsk
    DIMACS10/vsp_model1_crew1_cr42_south31
    Schenk_IBMNA/c-56
    Sanghavi/ecl32
    Quaglino/viscoplastic2
    Mallya/lhr17c
    Schenk_IBMNA/c-54
    Meszaros/fxm3_16
    DIMACS10/delaunay_n16
    Nemeth/nemeth02
    Nemeth/nemeth05
    Nemeth/nemeth04
    Nemeth/nemeth03
    Nemeth/nemeth06
    Nemeth/nemeth07
    Nemeth/nemeth08
    Nemeth/nemeth09
    SNAP/ca-AstroPh
    Andrianov/net25
    Nemeth/nemeth10
)

include(MatrixDownloadAndConvert.cmake)
