#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    SNAP/amazon0601
    Chevron/Chevron3
    Mittelmann/stormG2_1000
    Botonakis/FEM_3D_thermal2
    DIMACS10/ca2010
    DNVS/shipsec1
    Embree/ifiss_mat
    UTEP/Dubcova3
    Wissgott/parabolic_fem
    GHS_psdef/s3dkt3m2
    Mycielski/mycielskian14
    TKK/smt
    TKK/s4dkt3m2
    Rajat/rajat29
    DNVS/ship_003
    Pajek/IMDB
    Raju/laminar_duct3D
    SNAP/roadNet-TX
    Ronis/xenon2
    DNVS/ship_001
)

include(MatrixDownloadAndConvert.cmake)
