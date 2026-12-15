#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    LPnetlib/lp_cre_d
    Toledo/deltaX
    Rajat/rajat26
    HB/bcsstk25
    TSOPF/TSOPF_RS_b39_c7
    UTEP/Dubcova1
    Pothen/tandem_vtx
    GHS_indef/a5esindl
    JGD_BIBD/bibd_81_3
    FIDAP/ex19
    Hollinger/g7jac080
    Hollinger/g7jac080sc
    Engwirda/airfoil_2d
    LPnetlib/lp_cre_b
    Cylshell/s1rmq4m1
    Cylshell/s3rmq4m1
    Cylshell/s2rmq4m1
    Meszaros/rlfddd
    Meszaros/fxm4_6
    Hollinger/mark3jac100sc
)

include(MatrixDownloadAndConvert.cmake)
