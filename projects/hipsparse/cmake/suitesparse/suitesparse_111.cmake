#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Yoshiyasu/image_interp
    VanVelzen/Zd_Jac3_db
    TKK/cyl6
    ACUSIM/Pres_Poisson
    Hollinger/g7jac200
    Hollinger/g7jac200sc
    Mittelmann/pds-60
    Nemeth/nemeth01
    Andrianov/pf2177
    AMD/G2_circuit
    DIMACS10/id2010
    JGD_Homology/n4c6-b6
    TSOPF/TSOPF_FS_b39_c7
    AG-Monien/brack2
    PARSEC/Si5H12
    GHS_indef/olesnik0
    Mallya/lhr34
    Watson/Baumann
    IBM_EDA/trans5
    IBM_EDA/trans4
)

include(MatrixDownloadAndConvert.cmake)
