# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# test:conv_test_copy, a test-only engine (docs/jitkc-engines.md, "Test-only engines"): a pre-pass engine whose
# descriptor declares the naive forward convolution as its auxiliary, then copies the auxiliary's output to y.
# `jitkc hipdnn` bundles the auxiliary under jitkc_aux/ and names it on every UKD; its catalog is packed into the
# `jitkc_fixtures` test root (read only with HIPKERNELPROVIDER_ENABLE_TESTS and HIPKERNELPROVIDER_JITKC_TESTS),
# which no Container loads and nothing installs. TestGpuJitkcConvPackedAux.cpp (src/tests/engines/jitkc/conv/common)
# runs it from the packed tree with its own engine spec; it has no pack and serves no graph.
hkp_jitkc_engine(
    NAME conv_test_copy
    DESCRIPTOR kernels/conv_test_copy/conv_test_copy.jitkcd.json
    AOT_SELECT none
    ARCHS ALL)
