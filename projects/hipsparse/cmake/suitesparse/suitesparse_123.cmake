#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    JGD_Homology/n4c6-b9
    Rajat/rajat21
    JGD_Homology/ch8-8-b4
    VLSI/power9
    SNAP/loc-Gowalla
    VanVelzen/Zd_Jac3
    QCD/conf5_4-8x8-15
    QCD/conf5_4-8x8-10
    QCD/conf5_4-8x8-05
    QCD/conf5_4-8x8-20
    QCD/conf6_0-8x8-20
    QCD/conf6_0-8x8-30
    QCD/conf6_0-8x8-80
    GHS_psdef/opt1
    Sandia/ASIC_320k
    DNVS/trdheim
    Rajat/rajat24
    DIMACS10/coAuthorsDBLP
    TSOPF/TSOPF_FS_b39_c19
    POLYFLOW/mixtank_new
)

include(MatrixDownloadAndConvert.cmake)
