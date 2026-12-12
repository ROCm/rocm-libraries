// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The fields of hipblaslt_ext::GemmInputs, for the library's own code. `dPeer` (the second D of
// a PartitionedGemm storePeerD slice) is set only by PartitionedGemm, through GemmInputsAccess,
// and has no public setter. GemmEpilogueAccess reads the fields of a GemmEpilogue.

#pragma once

#include "hipblaslt/hipblaslt-ext.hpp"

#include <rocblaslt.h>

namespace hipblaslt_ext
{
    class GemmInputs::GemmInputsImpl
    {
    public:
        const void* a     = nullptr;
        const void* b     = nullptr;
        const void* c     = nullptr;
        const void* d     = nullptr;
        const void* alpha = nullptr;
        const void* beta  = nullptr;
        // Epilogue inputs
        const void* bias          = nullptr;
        const void* scaleA        = nullptr;
        const void* scaleB        = nullptr;
        const void* scaleC        = nullptr;
        const void* scaleD        = nullptr;
        const void* scaleAux      = nullptr;
        const void* scaleAlphaVec = nullptr;
        const void* aux           = nullptr;
        const void* amaxD         = nullptr;
        void*       dPeer         = nullptr;
        // Keep this layout in sync with rocblaslt::RocGemmInputsV2.
        bool deviceScalarAlpha = false;
    };

    namespace detail
    {
        struct GemmInputsAccess
        {
            static void setPeerD(GemmInputs& inputs, void* dPeer)
            {
                inputs.pimpl->dPeer = dPeer;
            }
        };

        // The fields of a GemmEpilogue. GemmEpilogueImpl has the layout of RocGemmEpilogueV2,
        // which Gemm::setProblem relies on too; the public scaling getters throw on None.
        struct GemmEpilogueAccess
        {
            static const rocblaslt::RocGemmEpilogueV2& fields(const GemmEpilogue& epilogue)
            {
                return *reinterpret_cast<const rocblaslt::RocGemmEpilogueV2*>(epilogue.pimpl.get());
            }
        };
    } // namespace detail
} // namespace hipblaslt_ext
