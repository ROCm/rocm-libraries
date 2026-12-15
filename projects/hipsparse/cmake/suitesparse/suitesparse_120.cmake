#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/598a
    Simon/raefsky3
    Andrianov/net75
    Mallya/lhr71
    SNAP/web-NotreDame
    GHS_indef/boyd2
    Dattorro/EternityII_E
    Nemeth/nemeth24
    Nemeth/nemeth23
    Nemeth/nemeth25
    Nemeth/nemeth26
    Mittelmann/neos
    Mallya/lhr71c
    GHS_indef/sparsine
    Qaplib/lp_nug30
    DIMACS10/delaunay_n18
    DIMACS10/mi2010
    Chen/pkustk09
    JGD_Homology/ch7-9-b4
    JGD_Forest/TF18
)

include(MatrixDownloadAndConvert.cmake)
