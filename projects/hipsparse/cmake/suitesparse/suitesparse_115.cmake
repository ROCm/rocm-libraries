#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Hohn/sinc18
    Hamm/scircuit
    DNVS/crplat2
    Freescale/transient
    Boeing/pcrystk02
    Boeing/crystk02
    Nemeth/nemeth20
    DIMACS10/co2010
    Chen/pkustk01
    DIMACS10/or2010
    DIMACS10/la2010
    GHS_indef/cont-300
    JGD_Margulies/kneser_10_4_1
    DIMACS10/preferentialAttachment
    DIMACS10/smallworld
    DIMACS10/G_n_pin_pout
    GHS_indef/dawson5
    VLSI/mosfet2
    Mittelmann/pds-90
    Goodwin/rim
)

include(MatrixDownloadAndConvert.cmake)
