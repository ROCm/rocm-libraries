# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

target_sources(stinkytofu_objs PRIVATE
    PhysRegMatrix.cpp
    AllocationConstraints.cpp
    AllocationRules.cpp
    AllocationRulesRegistry.cpp
    AllocationScope.cpp
    AllocationVerifier.cpp
    AllocatorRegistry.cpp
    LegacyColoring.cpp
    LiveRangeSplit.cpp
    LoopPressure.cpp
    RegisterAllocationConfig.cpp
    RegisterAllocationPass.cpp
    RegisterBudget.cpp
    RegisterSymbolSync.cpp
    VgprMsbPrediction.cpp
    VgprMsbStreamModel.cpp
    allocators/LegacyIdentityAllocator.cpp
    allocators/BankPlanner.cpp
    allocators/GreedyAllocator.cpp
    allocators/FreedomOrderedGreedyAllocator.cpp
    allocators/OrderedGreedyAllocators.cpp
)

add_subdirectory(target)
