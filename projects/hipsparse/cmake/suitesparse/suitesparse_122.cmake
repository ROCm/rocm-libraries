#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Lee/fem_filter
    JGD_BIBD/bibd_18_9
    QLi/majorbasis
    QLi/crashbasis
    Boeing/pcrystk03
    Boeing/crystk03
    Lin/Lin
    DIMACS10/oh2010
    Meszaros/karted
    Simon/bbmat
    JGD_Homology/n4c6-b8
    JGD_G5/IG5-18
    POLYFLOW/invextr1_new
    Goodwin/Goodwin_071
    TSOPF/TSOPF_FS_b162_c3
    Rothberg/cfd1
    JGD_GL7d/GL7d14
    Mittelmann/watson_2
    SNAP/com-Amazon
    Simon/appu
)

include(MatrixDownloadAndConvert.cmake)
