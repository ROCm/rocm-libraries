#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Mancktelow/viscorocks
    Boeing/bcsstk37
    Boeing/msc23052
    Boeing/bcsstk36
    Pereyra/landmark
    Castrillon/denormal
    Meszaros/dbir2
    Dattorro/EternityII_Etilde
    Rothberg/struct3
    Nemeth/nemeth21
    Ronis/xenon1
    HB/bcsstk31
    DIMACS10/tn2010
    DIMACS10/az2010
    NYPA/Maragal_7
    Schenk_IBMSDS/matrix_9
    ATandT/twotone
    Sorensen/Linux_call_graph
    DIMACS10/wi2010
    GHS_indef/boyd1
)

include(MatrixDownloadAndConvert.cmake)
