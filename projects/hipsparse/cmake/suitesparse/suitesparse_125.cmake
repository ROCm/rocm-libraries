#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Williams/mc2depi
    AG-Monien/wave
    Schenk_ISEI/barrier2-1
    Schenk_ISEI/barrier2-4
    Schenk_ISEI/barrier2-3
    Schenk_ISEI/barrier2-2
    GHS_psdef/oilpan
    Schenk_ISEI/barrier2-9
    Schenk_ISEI/barrier2-12
    Schenk_ISEI/barrier2-11
    Schenk_ISEI/barrier2-10
    Gupta/gupta1
    DIMACS10/il2010
    JGD_Margulies/wheel_601
    Chen/pkustk05
    PARSEC/H2O
    GHS_indef/exdata_1
    Kamvar/Stanford
    SNAP/web-Stanford
)

include(MatrixDownloadAndConvert.cmake)
