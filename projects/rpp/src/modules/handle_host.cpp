/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef _WIN32
#include <unistd.h>
#endif

#include <thread>

#include "handle.hpp"
#include "logger.hpp"

namespace rpp {

#if !GPU_SUPPORT

struct HandleImpl {
    size_t nBatchSize = 1;
    Rpp32u numThreads = 0;
    RppBackend backend = RppBackend::RPP_HOST_BACKEND;
    InitHandle* initHandle = nullptr;

    void PreInitializeBufferCPU() {
        this->initHandle = new InitHandle();
        this->initHandle->nbatchSize = this->nBatchSize;
        this->initHandle->mem.mcpu.scratchBufferHost = (Rpp32f*)malloc(
            sizeof(Rpp32f) * RPP_HOST_SCRATCH_ELEMENTS_PER_SAMPLE * this->nBatchSize);
    }
};

Handle::Handle(size_t batchSize, Rpp32u numThreads) : impl(new HandleImpl()) {
    impl->nBatchSize = batchSize;
    impl->backend = RppBackend::RPP_HOST_BACKEND;
    numThreads = std::min(numThreads, std::thread::hardware_concurrency());
    if (numThreads == 0) numThreads = batchSize;
    impl->numThreads = numThreads;
    impl->PreInitializeBufferCPU();
}

Handle::~Handle() {}

void Handle::rpp_destroy_object_host() {
    free(this->GetInitHandle()->mem.mcpu.scratchBufferHost);
    delete this->GetInitHandle();
    this->impl = nullptr;
}

size_t Handle::GetBatchSize() const {
    return this->impl->nBatchSize;
}

Rpp32u Handle::GetNumThreads() const {
    return this->impl->numThreads;
}

RppBackend Handle::GetBackend() const {
    return this->impl->backend;
}

void Handle::SetBatchSize(size_t bSize) const {
    this->impl->nBatchSize = bSize;
}

InitHandle* Handle::GetInitHandle() const {
    return impl->initHandle;
}

#endif  // GPU_SUPPORT

}  // namespace rpp
