#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Williams/cant
    Hardesty/Hardesty2
    DIMACS10/vsp_bcsstk30_500sep_10in_1Kout
    Meng/iChem_Jacobian
    AG-Monien/debr
    ANSYS/Delor338K
    Chen/pkustk04
    Um/offshore
    Gupta/gupta2
    Chen/pkustk10
    Williams/pdb1HYS
    Oberwolfach/t3dh
    Oberwolfach/t3dh_a
    Oberwolfach/t3dh_e
    JGD_Forest/TF19
    TSOPF/TSOPF_RS_b678_c1
    TSOPF/TSOPF_FS_b300_c1
    TSOPF/TSOPF_FS_b300
    TSOPF/TSOPF_RS_b300_c3
    GHS_psdef/s3dkq4m2
)

include(MatrixDownloadAndConvert.cmake)
