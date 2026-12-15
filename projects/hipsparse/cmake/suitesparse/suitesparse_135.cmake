#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    VLSI/test1
    DNVS/m_t1
    Gleich/flickr
    GHS_psdef/hood
    DIMACS10/kron_g500-logn17
    Bourchtein/atmosmodm
    Bourchtein/atmosmodl
    Andrianov/mip1
    GHS_psdef/crankseg_1
    GHS_psdef/bmwcra_1
    PARSEC/Si87H76
    Mycielski/mycielskian15
    PARSEC/SiO2
    Mittelmann/rail4284
    GHS_indef/bmw3_2
    DNVS/fcondp2
    Kim/kim2
    Boeing/pwtk
    Meszaros/tp-6
    DNVS/fullb
)

include(MatrixDownloadAndConvert.cmake)
