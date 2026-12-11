################################################################################
#
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the
# Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

from functools import lru_cache
from .ValidParameters import validParameters


@lru_cache
def getRequiredParametersFull() -> set:
    return frozenset(validParameters.keys())


@lru_cache
def getRequiredParametersMin() -> set:
    return frozenset({
        '1LDSBuffer',
        'ActivationFuncCall',
        'AdaptiveGemm',
        'BufferLoad',
        'BufferStore',
        'AdaptiveGemmGSUA',
        'AdaptiveGemmNTAB',
        'AssertFree0ElementMultiple',
        'AssertFree1ElementMultiple',
        'AssertSummationElementMultiple',
        'ClusterLocalRead',
        'ClusterLocalReadA',
        'ClusterLocalReadB',
        'VgprGroupA',
        'VgprGroupB',
        'VgprAllocA',
        'VgprAllocB',
        'ConvertAfterDS',
        'CompactLoopStore',
        'DirectToVgprA',
        'DirectToVgprB',
        'DirectToVgprSparseMetadata',
        'DirectToLdsA',
        'DirectToLdsB',
        'DirectToLdsMetadata',
        'DirectToVgprMXSA',
        'DirectToVgprMXSB',
        'ExpandPointerSwap',
        'ExtraLatencyForLR',
        'ExtraMiLatencyLeft',
        'ForceDisableShadowInit',
        'GlobalReadPerMfma',
        'GlobalReadVectorWidthA',
        'GlobalReadVectorWidthB',
        'GlobalSplitUAlgorithm',
        'GroupLoadStore',
        'ISA',
        'InitCIterWmma',
        'InnerUnroll',
        # InterleaveAlpha=2 defers the alpha multiply into the per-element pack, so it
        # produces different assembly than 0/1. It must be in the kernel name, otherwise
        # 0 and 2 kernels collide and one is dropped as a duplicate (see Naming._getName).
        'InterleaveAlpha',
        'Kernel',
        'LdsBlockSizePerPadA',
        'LdsBlockSizePerPadB',
        'LdsBlockSizePerPadMetadata',
        'LdsBlockSizePerPadMXSA',
        'LdsBlockSizePerPadMXSB',
        'LdsPadA',
        'LdsPadB',
        'LdsPadMetadata',
        'LdsPadMXSA',
        'LdsPadMXSB',
        'LDSSegmentBRotate',
        'LDSSegmentInterleave',
        'LDSTrInst',
        'LocalReadVectorWidth',
        'LocalWritePerMfma',
        'MIArchVgpr',
        'MaxOccupancy',
        # Named only when True (Naming.py drops the default False): the scale region may then grow past
        # the default VGPR span, which produces different assembly.
        'MXScaleVgprInterleaveExtraVgpr',
        'NonTemporal',
        'NonTemporalA',
        'NonTemporalB',
        'NonTemporalC',
        'NonTemporalD',
        'NonTemporalE',
        'NonTemporalGate',
        'NonTemporalMetadata',
        'NonTemporalMXSA',
        'NonTemporalMXSB',
        'NonTemporalWS',
        'NonVolatile',
        'NonVolatileA',
        'NonVolatileB',
        'NonVolatileC',
        'NonVolatileD',
        'NonVolatileE',
        'NonVolatileGate',
        'NonVolatileMetadata',
        'NonVolatileMXSA',
        'NonVolatileMXSB',
        'NonVolatileWS',
        'NumElementsPerBatchStore',
        'NumLoadsCoalescedA',
        'NumLoadsCoalescedB',
        'OptNoLoadLoop',
        'PostLoopStoreInNll',
        'PrefetchAcrossPersistent',
        'PrefetchGlobalRead',
        'PrefetchGlobalReadA',
        'PrefetchGlobalReadB',
        'PrefetchLocalRead',
        'PrefetchLocalReadA',
        'PrefetchLocalReadB',
        'PrefetchGL2',
        'PrefetchGL2Inc64Bit',
        'PrefetchGL2SAddr',
        'PreloadKernArgs',
        'ReuseAcrossPersistent',
        'ScheduleIterAlg',
        'ScheduleGROverBarrier',
        'SourceSwap',
        'UseDualFMAC',
        'SpaceFillingAlgo',
        'StorePriorityOpt',
        'StoreRemapVectorWidth',
        'StoreSyncOpt',
        'StoreVectorWidth',
        'TileProcessingStrategy',
        'WorkAssignment',
        'WorkQueueStealing',
        'PersistentXCCMapping',
        'StreamKFixupTreeReduction',
        'SuppressNoLoadLoop',
        'SwapGlobalReadOrder',
        'TailloopInNll',
        'TransposeLDS',
        'TransposeLDSMetadata',
        'TDMFuse',
        'TDMInst',
        "TDMSplitA",
        "TDMSplitB",
        "TDMLoadWaveSync",
        "TDMIterateMode",
        "TDMStoreInst",
        "MXScaleFormat",
        "MXLoadInst",
        'SwInstructionPrefetch',
        'StinkyTofuRegisterAllocation',
        'HalfPLR',
        'TemporalHint',
        'TemporalHintA',
        'TemporalHintB',
        'TemporalHintC',
        'TemporalHintD',
        'TemporalHintE',
        'TemporalHintGate',
        'TemporalHintMetadata',
        'TemporalHintMXSA',
        'TemporalHintMXSB',
        'TemporalHintWS',
        'UnrollLoopSwapGlobalReadOrder',
        'Use64bShadowLimit',
        'Use64bShadowLimitMX',
        'UseInstOffsetForGRO',
        'UseLoopModel',
        'WmmaInnerOrder',
        'WmmaOuterOrder',
        'WmmaFactorM',
        'WmmaFactorN',
        'WmmaFactorK',
        'UseSgprForGRO',
        'VectorStore',
        'VectorWidthA',
        'VectorWidthB',
        'LDSTrStoreShuffle',
        'WaveSeparateGlobalReadA',
        'WaveSeparateGlobalReadB',
        'WavefrontSize',
        'WorkGroup',
        'WorkGroupMappingXCC',
        'DtlPlusLdsBuf',
        'TDMPlusLdsBuf',
        'MinGRIncPerMfma',
        'UsePLRPack',
        'UseSubtileImpl',
        'StoreCachelineAlign',
        'ClusterDim',
        'ClusterAIDMapping',
    })
