#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Newman/cond-mat-2005
    FEMLAB/poisson3Da
    SNAP/cit-HepTh
    Pajek/HEP-th-new
    GHS_indef/a0nsdsil
    Schenk_IBMNA/c-53
    Boeing/bcsstk38
    JGD_GL7d/GL7d13
    LPnetlib/lp_ken_18
    JGD_BIBD/bibd_16_8
    Schenk_IBMNA/c-65
    Rost/RFdevice
    SNAP/email-Enron
    Garon/garon2
    JGD_Margulies/flower_8_4
    Hamm/bcircuit
    Hollinger/mark3jac140sc
    Hollinger/mark3jac140
    Cunningham/k3plates
    Mallya/lhr17
)

include(MatrixDownloadAndConvert.cmake)
