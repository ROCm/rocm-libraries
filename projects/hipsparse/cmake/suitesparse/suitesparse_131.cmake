#!/usr/bin/cmake -P
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_MATRICES
    Norris/torso3
    DNVS/thread
    DIMACS10/tx2010
    CEMW/tmt_unsym
    CEMW/t2em
    DNVS/shipsec5
    TKK/engine
    GHS_psdef/apache2
    DIMACS10/netherlands_osm
    DIMACS10/kron_g500-logn16
    Stevenson/LargeRegFile
    McRae/ecology2
    McRae/ecology1
    SNAP/wiki-Talk
    FreeFieldTechnologies/mono_500Hz
    CEMW/tmt_sym
    SNAP/web-Google
    PARSEC/Si34H36
    LAW/amazon-2008
    Chen/pkustk11
)

include(MatrixDownloadAndConvert.cmake)
