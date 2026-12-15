#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    DIMACS10/fe_rotor
    JGD_Relat/relat8
    HVDC/hvdc2
    Li/pli
    Nemeth/nemeth22
    Norris/heart1
    DIMACS10/va2010
    LPnetlib/lp_osa_60
    DIMACS10/nc2010
    DIMACS10/ga2010
    Botonakis/thermomech_dM
    CEMW/vfem
    VLSI/imagesensor
    Boeing/bcsstk35
    VanVelzen/std1_Jac3
    JGD_Homology/n4c6-b10
    DIMACS10/rgg_n_2_17_s0
    Barabasi/NotreDame_actors
    TSOPF/TSOPF_RS_b300_c1
    Oberwolfach/windscreen
)

include(MatrixDownloadAndConvert.cmake)
