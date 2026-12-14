# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# The experimental API registry. Every hipblaslt-experimental-<feature>.h must have an entry
# here; configure fails once a feature is past its last release. Policy:
# docs/reference/experimental-api.rst. Helpers: cmake/hipblaslt_experimental.cmake.
#
# A feature's revision is not recorded here: it is the HIPBLASLT_EXPERIMENTAL_<NAME> macro in
# its header, where tools/scripts/check_experimental_api.py reads it.

# A feature may ship in at most this many ROCm releases (cmake/rocm_feature_releases.cmake).
set(HIPBLASLT_EXPERIMENTAL_MAX_RELEASES 4)

# At most this many features may be experimental at once.
set(HIPBLASLT_EXPERIMENTAL_MAX_FEATURES 3)

# hipblaslt_experimental::PartitionedGemm: one GEMM run as slices on the partitions of a
# partitioned GPU (DPX), one stream per partition.
hipblaslt_experimental_feature(PARTITIONED_GEMM
    HEADER       hipblaslt-experimental-partitioned-gemm.h
    OWNER        "@KKyang"
    TRACKING     "https://amd-hub.atlassian.net/browse/AIHPBLAS-5704"
    INTRODUCED   10.3
    LAST_RELEASE 11.0
)

# A GEMM fused with an all-to-all across the ranks of a device communicator: an epilogue that
# redistributes D, or a prologue that gathers B. C API.
hipblaslt_experimental_feature(GEMM_A2A
    HEADER       hipblaslt-experimental-gemm-a2a.h
    OWNER        "@yzhang93"
    TRACKING     "https://amd-hub.atlassian.net/browse/AIHPBLAS-6031"
    INTRODUCED   10.4
    LAST_RELEASE 11.1
)
