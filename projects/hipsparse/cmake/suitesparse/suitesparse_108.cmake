#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/ut2010
    Schmid/thermal1
    GHS_indef/ncvxqp7
    Sandia/ASIC_100ks
    Boeing/crystm03
    JGD_Forest/TF17
    Nemeth/nemeth16
    Meszaros/bas1lp
    JGD_G5/IG5-16
    Meszaros/stat96v1
    Bydder/mri1
    Mittelmann/pds-50
    HB/bcsstk33
    LeGresley/LeGresley_87936
    JGD_GL7d/GL7d24
    SNAP/sx-askubuntu
    Mulvey/finan512
    Mulvey/pfinan512
    Mittelmann/neos1
    JGD_Homology/shar_te2-b2
)

include(MatrixDownloadAndConvert.cmake)
