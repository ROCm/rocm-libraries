#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Mittelmann/fome21
    Mittelmann/pds-40
    JGD_Homology/ch8-8-b3
    GHS_psdef/wathen100
    Nemeth/nemeth13
    Rajat/rajat16
    Rajat/rajat18
    Rajat/rajat17
    GHS_indef/c-59
    DIMACS10/vsp_c-60_data_cti_cs4
    Schenk_IBMSDS/2D_54019_highK
    Hollinger/g7jac140
    Hollinger/g7jac140sc
    Meszaros/stat96v4
    Norris/lung2
    Nemeth/nemeth14
    Andrianov/fxm4_6
    VanVelzen/std1_Jac2_db
    GHS_indef/ncvxqp3
    SNAP/soc-Epinions1
)

include(MatrixDownloadAndConvert.cmake)
