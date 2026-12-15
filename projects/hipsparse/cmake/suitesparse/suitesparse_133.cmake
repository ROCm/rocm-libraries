#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Chevron/Chevron4
    Guettel/TEM152078
    DIMACS10/rgg_n_2_19_s0
    Chen/pkustk13
    DIMACS10/auto
    TSOPF/TSOPF_RS_b2052_c1
    Bates/sls
    Schenk_ISEI/ohne2
    ND/nd6k
    Mittelmann/cont1_l
    GHS_psdef/bmw7st_1
    vanHeukelum/cage13
    Chen/pkustk12
    Kamvar/Stanford_Berkeley
    SNAP/web-BerkStan
    Brogan/specular
    AMD/G3_circuit
    PARSEC/CO
    Rucci/Rucci1
    Guettel/TEM181302
)

include(MatrixDownloadAndConvert.cmake)
