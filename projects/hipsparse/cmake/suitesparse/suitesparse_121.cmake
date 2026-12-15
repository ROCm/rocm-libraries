#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    LAW/dblp-2010
    DIMACS10/coAuthorsCiteseer
    VLSI/nv1
    GHS_indef/d_pretok
    VanVelzen/Zd_Jac2
    Andrianov/lp1
    Um/2cubes_sphere
    DIMACS10/mo2010
    Cunningham/qa8fm
    Cunningham/qa8fk
    FEMLAB/ns3Da
    Vavasis/av41092
    GHS_indef/turon_m
    Sandia/ASIC_680ks
    Oberwolfach/gas_sensor
    DIMACS10/ny2010
    VanVelzen/Zd_Jac6
    Simon/venkat25
    Simon/venkat50
    Simon/venkat01
)

include(MatrixDownloadAndConvert.cmake)
