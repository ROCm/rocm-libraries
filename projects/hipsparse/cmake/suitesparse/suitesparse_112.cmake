#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    GHS_indef/copter2
    GHS_indef/copter2
    Andrews/Andrews
    IPSO/HTC_336_9129
    Mallya/lhr34c
    IBM_EDA/dc1
    IBM_EDA/dc2
    IBM_EDA/dc3
    Lourakis/bundle1
    DIMACS10/ma2010
    DIMACS10/vsp_mod2_pgp2_slptsk
    Dattorro/EternityII_A
    IPSO/HTC_336_4438
    DIMACS10/delaunay_n17
    DIMACS10/ky2010
    JGD_Homology/m133-b3
    JGD_Homology/shar_te2-b3
    Chevron/Chevron2
    Grueninger/windtunnel_evap3d
    PowerSystem/power197k
)

include(MatrixDownloadAndConvert.cmake)
