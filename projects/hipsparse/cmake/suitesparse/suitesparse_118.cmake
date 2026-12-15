#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Li/li
    Tromble/language
    DIMACS10/caidaRouterLevel
    DIMACS10/mn2010
    Mycielski/mycielskian13
    Boeing/msc10848
    DIMACS10/al2010
    SNAP/amazon0302
    VanVelzen/std1_Jac2
    Williams/mac_econ_fwd500
    DIMACS10/ok2010
    Schenk_IBMNA/c-73b
    Schenk_IBMNA/c-73
    DIMACS10/in2010
    Rajat/Raj1
    JGD_Homology/n4c6-b7
    NYPA/Maragal_8
    Sandia/ASIC_320ks
    Simon/raefsky4
    PARSEC/SiO
)

include(MatrixDownloadAndConvert.cmake)
