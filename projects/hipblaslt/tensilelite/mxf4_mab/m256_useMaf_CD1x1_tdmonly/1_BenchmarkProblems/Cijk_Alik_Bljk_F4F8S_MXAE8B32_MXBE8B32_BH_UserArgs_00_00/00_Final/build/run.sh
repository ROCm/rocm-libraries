#!/bin/bash

set -ex
set +e
ERR1=0
/home/briannwu/rocm-libraries/projects/hipblaslt/tensilelite/build_tmp/tensilelite/client/tensilelite-client --config-file /home/briannwu/rocm-libraries/projects/hipblaslt/tensilelite/mxf4_mab/m256_useMaf_CD1x1_tdmonly/1_BenchmarkProblems/Cijk_Alik_Bljk_F4F8S_MXAE8B32_MXBE8B32_BH_UserArgs_00_00/00_Final/caches/ec3755479d31/source/ClientParameters.ini
ERR2=$?


ERR=0
if [[ $ERR1 -ne 0 ]]
then
    echo one
    ERR=$ERR1
fi
if [[ $ERR2 -ne 0 ]]
then
    echo two
    ERR=$ERR2
fi
exit $ERR
