#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Mittelmann/rail582
    Schenk_IBMNA/c-57
    GHS_indef/c-55
    Dehghani/light_in_tissue
    Mycielski/mycielskian12
    Nemeth/nemeth11
    Mittelmann/rail507
    DIMACS10/sd2010
    CPM/cz40948
    Hollinger/g7jac120sc
    Hollinger/g7jac120
    DIMACS10/nv2010
    Pothen/onera_dual
    SNAP/email-EuAll
    SNAP/cit-HepPh
    JGD_Homology/ch7-9-b3
    Bindel/ted_A
    Bindel/ted_A_unscaled
    GHS_indef/ncvxqp5
    IPSO/OPF_10000
)

include(MatrixDownloadAndConvert.cmake)
