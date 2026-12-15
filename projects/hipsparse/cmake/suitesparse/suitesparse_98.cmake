#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Meszaros/us04
    GHS_psdef/finance256
    Schenk_IBMNA/c-60
    Priebel/208bit
    GHS_indef/dixmaanl
    Cote/vibrobox
    Davis/FX_March2010
    FEMLAB/waveguide3D
    Qaplib/lp_nug20
    PARSEC/Na5
    Mallya/lhr14
    Bomhof/circuit_4
    Mallya/lhr14c
    Schenk_IBMNA/c-61
    JGD_Homology/n4c6-b5
    JGD_Homology/mk12-b4
    Goodwin/Goodwin_030
    Mittelmann/rail516
    Boeing/crystk01
    LPnetlib/lp_osa_14
)

include(MatrixDownloadAndConvert.cmake)
