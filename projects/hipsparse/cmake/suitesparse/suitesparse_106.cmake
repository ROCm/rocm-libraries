#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Oberwolfach/t3dl_a
    Oberwolfach/t3dl
    GHS_psdef/gridgena
    Hamm/hcircuit
    SNAP/soc-sign-Slashdot081106
    Bindel/ted_AB_unscaled
    Bindel/ted_AB
    Schenk_IBMNA/c-67
    Schenk_IBMNA/c-67b
    VanVelzen/std1_Jac3_db
    Schenk_IBMSDS/ibm_matrix_2
    Schenk_IBMSDS/3D_51448_3D
    NYPA/Maragal_6
    Nemeth/nemeth15
    HB/psmigr_2
    GHS_psdef/apache1
    HB/psmigr_3
    HB/psmigr_1
    GHS_psdef/ford2
    SNAP/soc-sign-Slashdot090216
)

include(MatrixDownloadAndConvert.cmake)
