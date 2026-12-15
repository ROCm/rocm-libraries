#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/ri2010
    Okunbor/aft02
    GHS_indef/aug3dcqp
    Pothen/bodyy5
    LPnetlib/lp_fit2d
    Rajat/rajat10
    Simon/raefsky6
    Schenk_IBMNA/c-46
    Schenk_ISEI/igbt3
    ML_Graph/JapaneseVowelsSmall_10NN
    DRIVCAV/cavity23
    DRIVCAV/cavity25
    DRIVCAV/cavity17
    DRIVCAV/cavity21
    DRIVCAV/cavity19
    JGD_Margulies/cat_ears_4_4
    Pajek/Wordnet3
    Pothen/bodyy6
    Mycielski/mycielskian11
    JGD_BIBD/bibd_15_7
)

include(MatrixDownloadAndConvert.cmake)
