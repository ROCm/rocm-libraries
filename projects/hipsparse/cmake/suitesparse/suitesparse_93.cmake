#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    TSOPF/TSOPF_RS_b162_c1
    CPM/cz20468
    Schenk_IBMSDS/2D_27628_bjtcai
    Meszaros/route
    Cylshell/s3rmt3m3
    Pajek/internet
    Brethour/coater2
    VDOL/lowThrust_6
    TKK/g3rmt3m3
    JGD_Homology/mk12-b3
    GHS_psdef/copter1
    Schenk_IBMNA/c-47
    VDOL/lowThrust_7
    JGD_Homology/ch7-7-b5
    Meszaros/kl02
    Hollinger/mark3jac080sc
    Hollinger/mark3jac080
    JGD_Forest/TF16
    VDOL/lowThrust_8
    DIMACS10/ak2010
)

include(MatrixDownloadAndConvert.cmake)
