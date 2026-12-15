#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Pajek/dictionary28
    DIMACS10/t60k
    GHS_indef/brainpc2
    Schenk_IBMNA/c-50
    Meszaros/nemsemm2
    Goodwin/Goodwin_023
    Hollinger/g7jac060
    Hollinger/g7jac060sc
    Meszaros/sctap1-2r
    SNAP/ca-CondMat
    SNAP/wiki-RfA
    Meszaros/scsd8-2r
    Hollinger/jan99jac100
    Hollinger/jan99jac100sc
    Szczerba/Ill_Stokes
    Meszaros/nemswrld
    Sandia/mult_dcop_03
    Sandia/mult_dcop_02
    Sandia/mult_dcop_01
    Rajat/rajat22
)

include(MatrixDownloadAndConvert.cmake)
