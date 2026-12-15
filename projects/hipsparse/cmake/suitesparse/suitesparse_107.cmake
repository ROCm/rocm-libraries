#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    SNAP/soc-sign-Slashdot090221
    Hohn/sinc15
    GHS_indef/c-58
    Shen/e40r0100
    Oberwolfach/rail_79841
    JGD_Trefethen/Trefethen_20000b
    JGD_Trefethen/Trefethen_20000
    Rajat/rajat23
    GHS_indef/stokes128
    GHS_indef/c-62ghs
    Schenk_IBMNA/c-62
    vanHeukelum/cage11
    GHS_indef/k1_san
    Pajek/patents_main
    Goodwin/Goodwin_040
    Hollinger/g7jac160
    Hollinger/g7jac160sc
    GHS_psdef/wathen120
    GHS_psdef/c-68
    Bydder/mri2
)

include(MatrixDownloadAndConvert.cmake)
