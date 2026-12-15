#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/rgg_n_2_15_s0
    Meszaros/rlfprim
    Boeing/bcsstm36
    HB/cegb2919
    Hollinger/mark3jac120
    Hollinger/mark3jac120sc
    Boeing/crystm02
    JGD_G5/IG5-15
    Gleich/usroads-48
    Goodwin/goodwin
    Pajek/EAT_SR
    Pajek/EAT_RS
    Pothen/pwt
    Nasa/pwt
    GHS_psdef/pwt
    DIMACS10/fe_body
    MaxPlanck/shallow_water2
    MaxPlanck/shallow_water1
    Andrianov/lpl1
    Oberwolfach/inlet
)

include(MatrixDownloadAndConvert.cmake)
