#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    LPnetlib/lp_maros_r7
    Rommes/juba40k
    Rommes/bauru5727
    Shen/shermanACb
    Hollinger/g7jac050sc
    ML_Graph/mnist_test_norm_10NN
    JGD_Homology/D6-6
    AG-Monien/ccc
    SNAP/p2p-Gnutella31
    QY/case9
    TSOPF/TSOPF_FS_b9_c6
    Mittelmann/nug08-3rd
    HB/bcsstk18
    VDOL/hangGlider_4
    GHS_psdef/pds10
    GHS_psdef/bloweya
    Meszaros/model10
    vanHeukelum/cage10
    DIMACS10/wing_nodal
    Hollinger/jan99jac080
)

include(MatrixDownloadAndConvert.cmake)
