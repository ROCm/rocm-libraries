#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Hollinger/g7jac040
    Hollinger/g7jac040sc
    LPnetlib/lp_pds_10
    DIMACS10/vsp_p0291_seymourl_iiasa
    Grueninger/windtunnel_evap2d
    Meszaros/co9
    GHS_indef/bloweybl
    Schenk_IBMNA/c-42
    Meszaros/scfxm1-2b
    Meszaros/baxter
    DIMACS10/vsp_data_and_seymourl
    Hollinger/jan99jac060sc
    Hollinger/jan99jac060
    Meszaros/south31
    Meszaros/scsd8-2c
    Meszaros/scsd8-2b
    Bodendiek/CurlCurl_0
    GHS_indef/cvxqp3
    YCheng/psse2
    DIMACS10/de2010
)

include(MatrixDownloadAndConvert.cmake)
