# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

if(ENABLE_ASM_SDPA_ENGINE)
    add_subdirectory(asm_sdpa_engine)
endif()

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    add_subdirectory(kernel_ingestor_engine)
endif()

# The jitkc convolution engines, in the kernel ingestor's object library: host code, descriptors and
# kernel files per engine family under jitkc/conv/<family>/.
if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPKERNELPROVIDER_ENABLE_JITKC_CONV)
    add_subdirectory(jitkc/conv)
endif()
