#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/vsp_bump2_e18_aa01_model1_crew1
    Rajat/rajat20
    LPnetlib/lp_osa_30
    Rajat/rajat25
    Rajat/rajat28
    TSOPF/TSOPF_FS_b162_c1
    TSOPF/TSOPF_RS_b162_c3
    ML_Graph/k49_norm_10NN
    HB/bcsstk29
    GHS_indef/c-69
    DIMACS10/nd2010
    Nemeth/nemeth17
    DIMACS10/mt2010
    GHS_indef/blockqp1
    Hollinger/g7jac180sc
    Hollinger/g7jac180
    Clark/tomographic1
    ANSYS/Delor64K
    JGD_Kocay/Trec13
    GHS_indef/c-70
)

include(MatrixDownloadAndConvert.cmake)
