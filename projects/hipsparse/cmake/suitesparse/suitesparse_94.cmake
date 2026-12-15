#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Cylshell/s1rmt3m1
    Cylshell/s3rmt3m1
    Cylshell/s2rmt3m1
    Puri/ABACUS_shell_ud
    Puri/ABACUS_shell_hd
    Puri/ABACUS_shell_ld
    Puri/ABACUS_shell_md
    HB/bcsstk28
    VDOL/lowThrust_9
    Meszaros/scfxm1-2r
    VDOL/lowThrust_10
    ATandT/onetone2
    VDOL/lowThrust_11
    VDOL/lowThrust_12
    VDOL/lowThrust_13
    HB/man_5976
    FIDAP/ex35
    Mallya/lhr10
    Hollinger/jan99jac120
    Hollinger/jan99jac120sc
)

include(MatrixDownloadAndConvert.cmake)
