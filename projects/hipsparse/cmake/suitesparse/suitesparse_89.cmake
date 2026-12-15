#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Hollinger/jan99jac080sc
    JGD_Kocay/Trec12
    ML_Graph/har_10NN
    Meszaros/cari
    Priebel/192bit
    Mallya/lhr07
    Meszaros/nsir
    VDOL/hangGlider_5
    DIMACS10/vt2010
    Meszaros/e18
    Mallya/lhr07c
    ML_Graph/kmnist_norm_10NN
    Schenk_IBMNA/c-49
    ML_Graph/Fashion_MNIST_norm_10NN
    HVDC/hvdc1
    HB/bcsstk24
    HB/lock3491
    Hollinger/mark3jac060sc
    Hollinger/mark3jac060
    VDOL/lowThrust_4
)

include(MatrixDownloadAndConvert.cmake)
