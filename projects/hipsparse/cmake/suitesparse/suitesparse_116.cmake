#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Simon/olafu
    Oberwolfach/gyro
    Oberwolfach/gyro_k
    DIMACS10/ia2010
    UTEP/Dubcova2
    Goodwin/Goodwin_054
    Norris/torso2
    JGD_G5/IG5-17
    QY/case39
    Meszaros/nemsemm1
    Mittelmann/watson_1
    Meszaros/ts-palko
    Meszaros/dbir1
    TSOPF/TSOPF_RS_b39_c30
    Meszaros/dbic1
    Mittelmann/pds-100
    FIDAP/ex11
    DIMACS10/vsp_finan512_scagr7-2c_rlfddd
    DIMACS10/ks2010
    Buss/connectus
)

include(MatrixDownloadAndConvert.cmake)
