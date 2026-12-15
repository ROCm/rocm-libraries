#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    FEMLAB/sme3Da
    PARSEC/Si10H16
    DIMACS10/sc2010
    Schenk_IBMSDS/matrix-new_3
    TKK/tube2
    TKK/tube1
    DIMACS10/ar2010
    Meszaros/nw14
    DIMACS10/fe_tooth
    SNAP/soc-Slashdot0811
    DIMACS10/ne2010
    SNAP/sx-superuser
    Mittelmann/pds-80
    Barabasi/NotreDame_www
    Kim/kim1
    JGD_Groebner/HFE18_96_in
    Sandia/ASIC_100k
    Andrianov/net50
    DIMACS10/wa2010
    SNAP/soc-Slashdot0902
)

include(MatrixDownloadAndConvert.cmake)
