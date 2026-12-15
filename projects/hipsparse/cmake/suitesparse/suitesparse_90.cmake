#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Meszaros/ulevimin
    Schenk_IBMNA/c-48
    Zhao/Zhao2
    Zhao/Zhao1
    Simon/raefsky5
    MathWorks/Muu
    JGD_Groebner/f855_mat9
    JGD_Groebner/f855_mat9_I
    PARSEC/SiH4
    JGD_G5/IG5-14
    GHS_indef/bratu3d
    Boeing/nasa2910
    Nasa/nasa2910
    Schenk_IBMNA/c-45
    Averous/epb2
    Oberwolfach/t2dah_e
    Oberwolfach/t2dah_a
    Oberwolfach/t2dah
    Wang/wang3
    Wang/wang4
)

include(MatrixDownloadAndConvert.cmake)
