# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# test:rownorm, a test-only engine: jitkc's test kernel rownorm registered through the same
# mechanism as a product engine (docs/jitkc-engines.md). It is read only with
# HIPKERNELPROVIDER_ENABLE_TESTS and HIPKERNELPROVIDER_JITKC_TESTS; its catalog is packed into
# the `jitkc_fixtures` test root (which no Container loads and nothing installs). Its pack
# serves the inference RMS-norm graph rownorm computes through the jitkc adapter, from kernel
# match to launch (TestJitkcRownormGraph.cpp builds the engine over the packed catalog). The
# adapter's device cases (TestJitkcPrebuilt.cpp) run the packed AOT objects;
# TestJitkcEngineRegistration.cpp checks the registration itself. The descriptor path is
# relative to this file.
hkp_jitkc_engine(
    NAME rownorm
    DESCRIPTOR ../../../../../../jitkc/tests/kernels/rownorm/rownorm.jitkcd.json
    AOT_SELECT defaults
    ARCHS ALL)

hkp_jitkc_pack(
    PACK TestRownorm
    SOURCES JitkcTestRownormPack.cpp)
