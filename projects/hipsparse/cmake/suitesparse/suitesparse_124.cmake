#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Precima/analytics
    IPSO/TSC_OPF_1047
    HB/bcsstk32
    vanHeukelum/cage12
    Andrianov/net100
    Rudnyi/water_tank
    HB/bcsstk30
    Mittelmann/neos3
    DIMACS10/pa2010
    Boeing/bcsstk39
    FEMLAB/sme3Db
    Schenk_ISEI/para-10
    Schenk_ISEI/para-5
    Schenk_ISEI/para-7
    Schenk_ISEI/para-9
    Schenk_ISEI/para-6
    Schenk_ISEI/para-8
    GHS_indef/darcy003
    GHS_indef/mario002
    SNAP/com-DBLP
)

include(MatrixDownloadAndConvert.cmake)
