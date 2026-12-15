#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    JGD_CAG/CAG_mat1916
    DIMACS10/vsp_befref_fxm_2_4_air02
    Nasa/skirt
    Pothen/skirt
    DIMACS10/delaunay_n15
    AG-Monien/bfly
    GHS_psdef/torsion1
    GHS_psdef/obstclae
    VDOL/lowThrust_5
    PARSEC/SiNa
    Meszaros/world
    GHS_psdef/jnlbrng1
    Meszaros/mod2
    Watson/chem_master1
    JGD_Margulies/flower_7_4
    Schenk_IBMNA/c-52
    Schenk_IBMNA/c-51
    DIMACS10/vsp_barth5_1Ksep_50in_5Kout
    GHS_psdef/minsurfo
    GHS_psdef/mario001
)

include(MatrixDownloadAndConvert.cmake)
