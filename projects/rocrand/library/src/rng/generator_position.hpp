// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

/// \file
/// \brief Generator position kept in memory of the system.
///
/// Generators that would otherwise keep their position (a counter or an offset) on the host
/// and pass it to the generation kernel by value keep it in a `generator_position` instead.
/// Every block of the generation kernel reads the position at its start, and the last block
/// to finish advances it (host generators advance it in a separate single-thread kernel).
/// When the generate call is captured into a HIP graph, every launch of the graph therefore
/// continues from where the previous launch (or eager call) stopped, like generators whose
/// engines live in device memory.

#ifndef ROCRAND_RNG_GENERATOR_POSITION_H_
#define ROCRAND_RNG_GENERATOR_POSITION_H_

#include "config_types.hpp"
#include "system.hpp"

#include <rocrand/rocrand.h>

#include <hip/hip_runtime.h>

#include <utility>

namespace rocrand_impl::host
{

template<class Position>
struct generator_position_storage
{
    Position position;
    // Number of blocks of the running generation kernel that have finished reading the position.
    unsigned int finished_blocks;
};

/// \brief Kernel argument through which a generation kernel reads the position and advances it
/// by \p step.
template<class Position, class Step>
struct generator_position_ref
{
    generator_position_storage<Position>* storage;
    Step                                  step;

    __host__ __device__ __forceinline__
    Position                              load() const
    {
        return storage->position;
    }

    /// \brief Must be called by every thread of the generation kernel after it has finished
    /// using the position. The last block to call it advances the position by \p step.
    ///
    /// Host generators run blocks in parallel on the host, they advance the position in a
    /// separate kernel instead (see `generator_position::advance_after_launch`).
    __host__ __device__ __forceinline__
    void advance([[maybe_unused]] dim3 thread_idx, [[maybe_unused]] dim3 grid_dim) const
    {
#ifdef __HIP_DEVICE_COMPILE__
        // Every thread of the block has used its copy of the position.
        __syncthreads();
        if(thread_idx.x == 0 && thread_idx.y == 0 && thread_idx.z == 0)
        {
            const unsigned int blocks = grid_dim.x * grid_dim.y * grid_dim.z;
            __threadfence();
            if(atomicAdd(&storage->finished_blocks, 1u) == blocks - 1)
            {
                // Every block has read the position, the next kernel will read the advanced one.
                __threadfence();
                step(storage->position);
                storage->finished_blocks = 0;
            }
        }
#endif
    }
};

template<class Position>
struct store_generator_position
{
    template<host::target_arch Arch = host::target_arch::unknown>
    __host__ __device__ __forceinline__
    static void generate(dim3 /*block_idx*/,
                         dim3 /*thread_idx*/,
                         dim3 /*grid_dim*/,
                         dim3 /*block_dim*/,
                         generator_position_storage<Position>* storage,
                         Position                              value)
    {
        storage->position        = value;
        storage->finished_blocks = 0;
    }
};

template<class Position, class Step>
struct advance_generator_position
{
    template<host::target_arch Arch = host::target_arch::unknown>
    __host__ __device__ __forceinline__
    static void generate(dim3 /*block_idx*/,
                         dim3 /*thread_idx*/,
                         dim3 /*grid_dim*/,
                         dim3 /*block_dim*/,
                         generator_position_storage<Position>* storage,
                         Step                                  step)
    {
        step(storage->position);
    }
};

/// \brief Step that discards \p count values of an engine.
struct discard_engine
{
    unsigned long long count;

    template<class Engine>
    __host__ __device__ __forceinline__
    void operator()(Engine& engine) const
    {
        engine.discard(count);
    }
};

/// \brief Step that advances an offset by \p count.
struct advance_offset
{
    unsigned long long count;

    __host__ __device__ __forceinline__
    void               operator()(unsigned long long& offset) const
    {
        offset += count;
    }
};

/// \brief Owns one \p Position in memory of \p System (device memory for device generators).
template<class System, class Position>
class generator_position
{
public:
    generator_position() = default;

    generator_position(const generator_position&) = delete;

    generator_position(generator_position&& other) noexcept
        : m_storage(std::exchange(other.m_storage, nullptr))
    {}

    generator_position& operator=(const generator_position&) = delete;

    generator_position& operator=(generator_position&& other) noexcept
    {
        if(this != &other)
        {
            free();
            m_storage = std::exchange(other.m_storage, nullptr);
        }
        return *this;
    }

    ~generator_position()
    {
        free();
    }

    /// \brief Sets the position to \p value, allocating it on first use.
    ///
    /// The memory is allocated once and reused, so a graph that captured an earlier generate
    /// call keeps a valid pointer and continues from the new position. Outside stream capture,
    /// waits for work that may still read the old position, and for the new position to be
    /// stored, so the generator may be used on another stream afterwards.
    rocrand_status store(hipStream_t stream, const Position& value)
    {
        if(m_storage == nullptr)
        {
            const rocrand_status status = System::alloc(&m_storage, 1);
            if(status != ROCRAND_STATUS_SUCCESS)
            {
                m_storage = nullptr;
                return status;
            }
        }

        host::target_arch target_arch;
        if(host::get_device_arch(stream, target_arch) != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }

        bool           capturing;
        rocrand_status status = System::is_stream_capturing(stream, capturing);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        if(!capturing && hipDeviceSynchronize() != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }

        status = System::template launch<store_generator_position<Position>>(target_arch,
                                                                             dim3(1),
                                                                             dim3(1),
                                                                             0,
                                                                             stream,
                                                                             m_storage,
                                                                             value);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        if(!capturing && hipStreamSynchronize(stream) != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }
        return ROCRAND_STATUS_SUCCESS;
    }

    /// \brief Returns the kernel argument through which the generation kernel reads the position
    /// and advances it by \p step.
    template<class Step>
    generator_position_ref<Position, Step> ref(Step step) const
    {
        return generator_position_ref<Position, Step>{m_storage, step};
    }

    /// \brief Advances the position by \p step after the generation kernel, for host generators.
    /// Device generation kernels advance it themselves (see `generator_position_ref::advance`).
    template<class Step>
    rocrand_status
        advance_after_launch(host::target_arch target_arch, hipStream_t stream, Step step)
    {
        if constexpr(System::is_device())
        {
            (void)target_arch;
            (void)stream;
            (void)step;
            return ROCRAND_STATUS_SUCCESS;
        }
        else
        {
            return System::template launch<advance_generator_position<Position, Step>>(target_arch,
                                                                                       dim3(1),
                                                                                       dim3(1),
                                                                                       0,
                                                                                       stream,
                                                                                       m_storage,
                                                                                       step);
        }
    }

private:
    void free()
    {
        if(m_storage != nullptr)
        {
            System::free(m_storage);
            m_storage = nullptr;
        }
    }

    generator_position_storage<Position>* m_storage = nullptr;
};

} // namespace rocrand_impl::host

#endif // ROCRAND_RNG_GENERATOR_POSITION_H_
