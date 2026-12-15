#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/wy2010
    SNAP/loc-Brightkite
    GHS_indef/helm3d01
    HB/bcsstk17
    Botonakis/FEM_3D_thermal1
    Fluorem/GT01R
    Meszaros/t0331-4l
    Meszaros/stormg2-125
    GHS_indef/c-63
    GHS_indef/cont-201
    Guettel/TEM27623
    Rajat/rajat15
    Schenk_IBMNA/c-66b
    Schenk_IBMNA/c-66
    Nemeth/nemeth12
    FIDAP/ex40
    Pothen/tandem_dual
    Bai/af23560
    Bai/qc2534
    Averous/epb3
)

include(MatrixDownloadAndConvert.cmake)
