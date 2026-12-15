#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    TAMU_SmartGridCenter/ACTIVSg10K
    JGD_Taha/abtaha2
    DRIVCAV/cavity16
    DRIVCAV/cavity26
    DRIVCAV/cavity24
    DRIVCAV/cavity22
    DRIVCAV/cavity20
    DRIVCAV/cavity18
    Oberwolfach/rail_20209
    AG-Monien/cca
    GHS_indef/stokes64s
    GHS_indef/stokes64
    IPSO/OPF_3754
    Cote/mplate
    Mittelmann/fome12
    AG-Monien/shock-9
    Meszaros/pltexpa
    Bindel/ted_B_unscaled
    Bindel/ted_B
    LPnetlib/lp_osa_07
)

include(MatrixDownloadAndConvert.cmake)
