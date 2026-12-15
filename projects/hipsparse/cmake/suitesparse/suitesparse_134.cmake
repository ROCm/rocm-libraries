#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    PARSEC/Ge87H76
    Mittelmann/rail2586
    Meszaros/degme
    Fluorem/PR02R
    JGD_GL7d/GL7d22
    JGD_BIBD/bibd_20_10
    PARSEC/Ge99H100
    Norris/torso1
    Schmid/thermal2
    DNVS/x104
    TSOPF/TSOPF_FS_b300_c2
    TSOPF/TSOPF_RS_b678_c2
    Bourchtein/atmosmodd
    Bourchtein/atmosmodj
    PARSEC/Ga19As19H42
    Bodendiek/CurlCurl_2
    JGD_BIBD/bibd_22_8
    Rothberg/gearbox
    Gupta/gupta3
    Andrianov/pattern1
)

include(MatrixDownloadAndConvert.cmake)
