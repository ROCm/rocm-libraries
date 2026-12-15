#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Hollinger/mark3jac100
    Meszaros/rat
    IPSO/OPF_6000
    Grund/bayer01
    LAW/enron
    HB/cegb2802
    Oberwolfach/chipcool1
    Oberwolfach/chipcool0
    DIMACS10/vsp_sctap1-2b_and_seymourl
    Meszaros/rlfdual
    Hohn/sinc12
    Mittelmann/fome13
    Schenk_IBMSDS/3D_28984_Tetra
    TKK/t520
    HB/bcsstk16
    Simon/raefsky1
    Simon/raefsky2
    JGD_SPG/EX6
    JGD_SPG/EX5
    Pajek/Reuters911
)

include(MatrixDownloadAndConvert.cmake)
