#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Chen/pkustk02
    JGD_Homology/mk13-b5
    TSOPF/TSOPF_RS_b162_c4
    Nemeth/nemeth19
    DIMACS10/fe_ocean
    IPSO/TSC_OPF_300
    JGD_Relat/rel8
    DIMACS10/nj2010
    JGD_Homology/n4c6-b11
    DIMACS10/nm2010
    Mittelmann/sgpf5y6
    Mittelmann/pds-70
    MKS/fp
    DIMACS10/ms2010
    SNAP/soc-sign-epinions
    VLSI/ss1
    JGD_Homology/ch7-8-b5
    Yoshiyasu/mesh_deform
    GHS_indef/c-71
    DIMACS10/vsp_vibrobox_scagr7-2c_rlfddd
)

include(MatrixDownloadAndConvert.cmake)
