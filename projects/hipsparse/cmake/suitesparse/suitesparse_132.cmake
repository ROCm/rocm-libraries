#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    QLi/largebasis
    Koutsovasilis/F2
    Muite/Chebyshev4
    Mittelmann/cont11_l
    Hamrle/Hamrle3
    Oberwolfach/boneS01
    VLSI/radiation
    SNAP/roadNet-CA
    Goodwin/Goodwin_127
    ATandT/pre2
    PARSEC/Ga3As3H12
    SNAP/com-Youtube
    Williams/consph
    Springer/ESOC
    JGD_GL7d/GL7d15
    PARSEC/Ga10As10H30
    Rajat/rajat30
    Martin/marine1
    DIMACS10/NACA0015
    DIMACS10/delaunay_n20
)

include(MatrixDownloadAndConvert.cmake)
