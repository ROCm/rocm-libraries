#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Williams/webbase-1M
    TSOPF/TSOPF_FS_b39_c30
    Andrianov/net150
    Chen/pkustk03
    DIMACS10/delaunay_n19
    FEMLAB/sme3Dc
    SNAP/amazon0312
    Rothberg/3dtube
    LAW/cnr-2000
    Goodwin/Goodwin_095
    Chen/pkustk08
    ND/nd3k
    DNVS/shipsec8
    SNAP/wiki-talk-temporal
    Meszaros/stat96v3
    JGD_BIBD/bibd_19_9
    SNAP/amazon0505
    DIMACS10/m14b
    PARSEC/GaAsH6
    JGD_Homology/ch8-8-b5
)

include(MatrixDownloadAndConvert.cmake)
