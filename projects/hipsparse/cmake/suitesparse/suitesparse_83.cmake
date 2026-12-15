#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Meszaros/lpl3
    Kemelmacher/Kemelmacher
    GHS_psdef/ford1
    Schenk_IBMNA/c-41
    Bai/mhd4800a
    YCheng/psse0
    CPM/cz10228
    Nasa/shuttle_eddy
    Pothen/shuttle_eddy
    SNAP/wiki-Vote
    Meszaros/r05
    Nasa/nasa4704
    Boeing/nasa4704
    Boeing/crystm01
    Rajat/rajat09
    SNAP/as-caida
    Hollinger/mark3jac040sc
    Hollinger/mark3jac040
    Meszaros/gen4
    Pothen/barth5
)

include(MatrixDownloadAndConvert.cmake)
