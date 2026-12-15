#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Sandia/ASIC_680k
    Freescale/nxp1
    Nasa/nasasrb
    JGD_GL7d/GL7d23
    Boeing/pct20stif
    Oberwolfach/filter3D
    GHS_indef/helm2d03
    Andrianov/ins2
    Botonakis/thermomech_dK
    Meszaros/stat96v2
    GHS_psdef/ramage02
    JGD_Kocay/Trec14
    Schenk_ISEI/para-4
    TSOPF/TSOPF_RS_b300_c2
    GHS_psdef/srb1
    Norris/stomach
    SNAP/roadNet-PA
    Rothberg/cfd2
    DIMACS10/rgg_n_2_18_s0
    DIMACS10/belgium_osm
)

include(MatrixDownloadAndConvert.cmake)
