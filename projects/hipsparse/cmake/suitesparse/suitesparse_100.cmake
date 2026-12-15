#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    JGD_Franz/Franz11
    Shyy/shyy161
    Chevron/Chevron1
    Gleich/usroads
    IBM_EDA/ckt11752_tr_0
    JGD_Homology/n4c6-b12
    IBM_EDA/ckt11752_dc_1
    Graham/graham1
    DIMACS10/me2010
    ATandT/onetone1
    Hollinger/g7jac100
    Hollinger/g7jac100sc
    DIMACS10/ct2010
    MathWorks/Kuu
    Oberwolfach/gyro_m
    Mittelmann/pds-30
    Pajek/HEP-th
    GHS_indef/a2nnsnsl
    GHS_indef/cvxbqp1
    GHS_indef/ncvxbqp1
)

include(MatrixDownloadAndConvert.cmake)
