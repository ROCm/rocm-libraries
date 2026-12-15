#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Freescale/circuit5M_dc
    Pajek/patents
    PARSEC/Si41Ge41H72
    DIMACS10/venturiLevel3
    TSOPF/TSOPF_RS_b2383_c1
    TSOPF/TSOPF_RS_b2383
    DIMACS10/great-britain_osm
    SNAP/cit-Patents
    LAW/in-2004
    Freescale/Freescale1
    Janna/CoupCons3D
    DIMACS10/hugetric-00000
    Schenk_AFE/af_3_k101
    Schenk_AFE/af_2_k101
    Schenk_AFE/af_1_k101
    Schenk_AFE/af_0_k101
    Schenk_AFE/af_5_k101
    Schenk_AFE/af_4_k101
    Schenk_AFE/af_shell2
    Schenk_AFE/af_shell1
)

include(MatrixDownloadAndConvert.cmake)
