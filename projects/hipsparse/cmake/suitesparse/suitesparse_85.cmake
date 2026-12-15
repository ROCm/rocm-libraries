#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Schenk_IBMNA/c-39
    HB/bcsstk15
    Sumner/graphics
    Meszaros/p010
    QCD/conf6_0-4x4-30
    QCD/conf5_0-4x4-22
    QCD/conf5_0-4x4-26
    QCD/conf5_0-4x4-18
    QCD/conf5_0-4x4-10
    QCD/conf6_0-4x4-20
    QCD/conf5_0-4x4-14
    Meszaros/scagr7-2r
    Pajek/foldoc
    Pothen/bodyy4
    Meszaros/sc205-2r
    Schenk_IBMNA/c-43
    DIMACS10/hi2010
    DIMACS10/vsp_c-30_data_data
    ML_Graph/indianpines_10NN
    Okunbor/aft01
)

include(MatrixDownloadAndConvert.cmake)
