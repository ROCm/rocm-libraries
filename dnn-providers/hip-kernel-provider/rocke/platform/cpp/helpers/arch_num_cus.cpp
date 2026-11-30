// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * arch_num_cus.cpp -- helpers/split_k.py num_cus (see rocke/arch_num_cus.h).
 * Keep the table in step with ARCH_NUM_CUS: test_arch_num_cus.py compares them.
 */
#include "rocke/arch_num_cus.h"

#include <string.h>

namespace
{

struct arch_cus
{
    const char* arch;
    int num_cus;
};

/* Python ARCH_NUM_CUS */
const arch_cus k_arch_num_cus[] = {
    {"gfx942", 304}, /* the 304-CU part: 8 XCDs * 38 CUs */
    {"gfx950", 256}, /* 8 XCDs * 32 CUs */
    {"gfx1151", 64}, /* RDNA gfx1151 (WMMA) */
    {"gfx1201", 64}, /* RDNA4 */
    {"gfx1200", 32}, /* RDNA4 */
    {"gfx12-generic", 64}, /* one binary for gfx1200/gfx1201: the larger part */
    {"gfx1100", 96}, /* RDNA3 */
    {"gfx11-generic", 96}, /* one binary for gfx1100-gfx1153: the largest part */
};

} // namespace

extern "C" int rocke_arch_num_cus(const char* arch)
{
    if(arch != nullptr)
    {
        for(const arch_cus& e : k_arch_num_cus)
        {
            if(strcmp(e.arch, arch) == 0)
                return e.num_cus;
        }
    }
    return ROCKE_DEFAULT_NUM_CUS;
}
