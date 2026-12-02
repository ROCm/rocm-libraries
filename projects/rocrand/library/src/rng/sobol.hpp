// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef ROCRAND_RNG_SOBOL_H_
#define ROCRAND_RNG_SOBOL_H_

#include "common.hpp"
#include "config_types.hpp"
#include "distributions.hpp"
#include "generator_position.hpp"
#include "generator_type.hpp"
#include "system.hpp"
#include "utils/cpp_utils.hpp"

#include <rocrand/rocrand_scrambled_sobol32.h>
#include <rocrand/rocrand_scrambled_sobol64.h>
#include <rocrand/rocrand_sobol32.h>
#include <rocrand/rocrand_sobol64.h>

#include <rocrand/rocrand_scrambled_sobol32_constants.h>
#include <rocrand/rocrand_scrambled_sobol32_precomputed.h>
#include <rocrand/rocrand_scrambled_sobol64_constants.h>
#include <rocrand/rocrand_scrambled_sobol64_precomputed.h>
#include <rocrand/rocrand_sobol32_precomputed.h>
#include <rocrand/rocrand_sobol64_precomputed.h>

#include <rocrand/rocrand.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>

namespace rocrand_impl::host
{

template<bool Scrambled, class Engine, class Constant>
__forceinline__ __host__ __device__
Engine create_engine(const Constant*           vectors,
                     [[maybe_unused]] Constant scramble_constant,
                     const unsigned long long  offset)
{
    if constexpr(Scrambled)
    {
        return Engine(vectors, scramble_constant, offset);
    }
    else
    {
        return Engine(vectors, offset);
    }
};

// Use compiler-defined macro to only define the kernel once, for host and device compilation.
#ifdef __HIP_DEVICE_COMPILE__
template<unsigned int OutputPerThread,
         bool         Scrambled,
         class Engine,
         class Constant,
         class T,
         class Distribution>
struct generate_sobol_host
{
    template<host::target_arch Arch = host::target_arch::unknown>
    static void generate(dim3,
                         dim3,
                         dim3,
                         dim3,
                         T*,
                         const size_t,
                         const Constant*,
                         const Constant*,
                         generator_position_ref<unsigned long long, advance_offset>,
                         Distribution)
    {}
};

template<unsigned int OutputPerThread,
         bool         Scrambled,
         class Engine,
         class Constant,
         class T,
         class Distribution,
         int block_size>
ROCRAND_INTERNAL_KERNEL __launch_bounds__(block_size)
void generate_sobol_kernel(T*              data,
                           const size_t    n,
                           const Constant* direction_vectors,
                           const Constant* scramble_constants,
                           generator_position_ref<unsigned long long, advance_offset> offset_state,
                           Distribution                                               distribution)
#else
template<unsigned int OutputPerThread,
         bool         Scrambled,
         class Engine,
         class Constant,
         class T,
         class Distribution,
         int block_size>
ROCRAND_INTERNAL_KERNEL __launch_bounds__(block_size)
void generate_sobol_kernel(T*,
                           const size_t,
                           const Constant*,
                           const Constant*,
                           generator_position_ref<unsigned long long, advance_offset>,
                           Distribution)
{}

template<unsigned int OutputPerThread,
         bool         Scrambled,
         class Engine,
         class Constant,
         class T,
         class Distribution>
struct generate_sobol_host
{
    template<host::target_arch Arch = host::target_arch::unknown>
    static void generate(dim3 block_idx,
                         dim3 thread_idx,
                         dim3 grid_dim,
                         dim3 block_dim,
                         T* __restrict__ data,
                         const size_t    n,
                         const Constant* direction_vectors,
                         const Constant* scramble_constants,
                         generator_position_ref<unsigned long long, advance_offset> offset_state,
                         Distribution                                               distribution)
#endif
{
#ifdef __HIP_DEVICE_COMPILE__
    dim3 block_idx  = blockIdx;
    dim3 thread_idx = threadIdx;
    dim3 grid_dim   = gridDim;
    dim3 block_dim  = blockDim;
#endif
    constexpr unsigned int   output_per_thread  = OutputPerThread;
    constexpr bool           use_shared_vectors = Engine::uses_shared_vectors();
    const unsigned long long offset             = offset_state.load();
    using vec_type                              = aligned_vec_type<T, output_per_thread>;

    const unsigned int dimension = block_idx.y;
    const unsigned int engine_id = block_idx.x * block_dim.x + thread_idx.x;
    const unsigned int stride    = grid_dim.x * block_dim.x;
    size_t             index     = engine_id;

    // Each thread of the current block uses the same direction vectors
    // (the dimension is determined by blockIdx.y)
    constexpr unsigned int vector_size = sizeof(Constant) == 4 ? 32 : 64;
    const Constant*        vectors_ptr = [=]
    {
        if constexpr(use_shared_vectors)
        {
#ifdef __HIP_PLATFORM_AMD__
            // On AMD GPUs we must use a constexpr size shared array for performance.
            // But this code won't compile with NVCC, because we are in a __host__ __device__
            // function.
        __shared__
            Constant shared_vectors[vector_size];
#else
                // NVCC won't accept extern __shared__ Constant shared_bytes[];
                // Thereby we must resort to aliasing.
                extern __shared__
                unsigned char shared_bytes[];
                auto*         shared_vectors = reinterpret_cast<Constant*>(&shared_bytes[0]);
#endif
            if(thread_idx.x < vector_size)
            {
                shared_vectors[thread_idx.x]
                    = direction_vectors[dimension * vector_size + thread_idx.x];
            }
            system::syncthreads<true>{}();
            return shared_vectors;
        }
        else
        {
            return direction_vectors + dimension * vector_size;
        }
    }();

    const Constant scramble_constant = Scrambled ? scramble_constants[dimension] : 0;

    data += dimension * n;

    // All distributions generate one output from one input
    // Generation of, for example, 2 shorts from 1 uint or
    // 2 floats from 2 uints using Box-Muller transformation
    // is impossible because the resulting sequence is not
    // quasi-random anymore.

    if constexpr(output_per_thread == 1)
    {
        const unsigned int engine_offset = engine_id * output_per_thread;
        Engine             engine        = create_engine<Scrambled, Engine>(vectors_ptr,
                                                         scramble_constant,
                                                         offset + engine_offset);

        while(index < n)
        {
            data[index] = distribution(engine.current());
            engine.discard_stride(stride);
            index += stride;
        }
    }
    else
    {
        const uintptr_t uintptr   = reinterpret_cast<uintptr_t>(data);
        const size_t misalignment = (output_per_thread - uintptr / sizeof(T)) % output_per_thread;
        const unsigned int head_size = cpp_utils::min(n, misalignment);
        const unsigned int tail_size = (n - head_size) % output_per_thread;
        const size_t       vec_n     = (n - head_size) / output_per_thread;

        const unsigned int engine_offset
            = engine_id * output_per_thread
              + (engine_id == 0 ? 0 : head_size); // The first engine writes head_size values
        Engine engine = create_engine<Scrambled, Engine>(vectors_ptr,
                                                         scramble_constant,
                                                         offset + engine_offset);

        if(engine_id == 0)
        {
            // If data is not aligned by sizeof(vec_type)
            for(unsigned int o = 0; o < head_size; o++)
            {
                data[o] = distribution(engine.current());
                engine.discard();
            }
        }

        vec_type* vec_data = reinterpret_cast<vec_type*>(data + misalignment);
        while(index < vec_n)
        {
            Engine engine_copy = engine;

            T output[output_per_thread];
            for(unsigned int i = 0; i < output_per_thread; i++)
            {
                output[i] = distribution(engine.current());
                engine.discard();
            }

            vec_data[index] = *reinterpret_cast<vec_type*>(output);

            // Restore from a copy and use fast discard_stride with power of 2 stride
            engine = engine_copy;
            engine.discard_stride(stride * output_per_thread);
            index += stride;
        }

        if(index == vec_n)
        {
            // Fill tail values (up to output_per_thread-1)
            for(unsigned int o = 0; o < tail_size; o++)
            {
                data[n - tail_size + o] = distribution(engine.current());
                engine.discard();
            }
        }
    }

    offset_state.advance(thread_idx, grid_dim);
}
#ifndef __HIP_DEVICE_COMPILE__
};
#endif

template<bool Is64, bool Scrambled, bool UseSharedVectors>
struct sobol_device_engine;

template<bool UseSharedVectors>
struct sobol_device_engine<false, false, UseSharedVectors>
{
    using type = ::rocrand_device::sobol32_engine<UseSharedVectors>;
};

template<bool UseSharedVectors>
struct sobol_device_engine<false, true, UseSharedVectors>
{
    using type = ::rocrand_device::scrambled_sobol32_engine<UseSharedVectors>;
};

template<bool UseSharedVectors>
struct sobol_device_engine<true, false, UseSharedVectors>
{
    using type = ::rocrand_device::sobol64_engine<UseSharedVectors>;
};

template<bool UseSharedVectors>
struct sobol_device_engine<true, true, UseSharedVectors>
{
    using type = ::rocrand_device::scrambled_sobol64_engine<UseSharedVectors>;
};

/// \brief Selects the appropriate device engine type for the template parameters.
template<bool Is64, bool Scrambled, bool UseSharedVectors>
using sobol_device_engine_t = typename sobol_device_engine<Is64, Scrambled, UseSharedVectors>::type;

/// \brief Loads the appropriate direction vectors and scramble constants (if applicable) for the
/// Sobol generator specified by the template arguments.
/// \tparam System The system type, e.g. device or host system. See system.hpp for details.
/// \tparam Is64 Whether the generator output is 64 bits.
/// \tparam Scrambled Whether the generator is scrambled Sobol.
template<class System, bool Is64, bool Scrambled>
class sobol_constant_accessor
{
public:
    using constant_type = std::conditional_t<Is64, unsigned long long int, unsigned int>;
    using system_type   = System;

    sobol_constant_accessor()
    {
        m_status = allocate_direction_vectors(&m_direction_vectors);
        if(m_status != ROCRAND_STATUS_SUCCESS)
        {
            return;
        }
        m_status = allocate_scramble_constants(&m_scramble_constants);
    }

    sobol_constant_accessor(sobol_constant_accessor&& other)
        : m_status(std::exchange(other.m_status, ROCRAND_STATUS_SUCCESS))
        , m_direction_vectors(std::exchange(other.m_direction_vectors, nullptr))
        , m_scramble_constants(std::exchange(other.m_scramble_constants, nullptr))
    {}

    sobol_constant_accessor(const sobol_constant_accessor&) = delete;

    sobol_constant_accessor& operator=(sobol_constant_accessor&& other)
    {
        m_status             = std::exchange(other.m_status, ROCRAND_STATUS_SUCCESS);
        m_direction_vectors  = std::exchange(other.m_direction_vectors, nullptr);
        m_scramble_constants = std::exchange(other.m_scramble_constants, nullptr);
        return *this;
    }

    sobol_constant_accessor& operator=(const sobol_constant_accessor&) = delete;

    ~sobol_constant_accessor()
    {
        deallocate();
    }

    /// \brief The result of allocating the constants in the constructor.
    rocrand_status status() const
    {
        return m_status;
    }

    rocrand_status get_direction_vectors(const constant_type** direction_vectors) const
    {
        *direction_vectors = m_direction_vectors;
        return m_status;
    }

    rocrand_status get_scramble_constants(const constant_type** scramble_constants) const
    {
        *scramble_constants = m_scramble_constants;
        return m_status;
    }

private:
    rocrand_status m_status             = ROCRAND_STATUS_SUCCESS;
    constant_type* m_direction_vectors  = nullptr;
    constant_type* m_scramble_constants = nullptr;

    static const constant_type* get_direction_vectors_ptr()
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if constexpr(Is64)
        {
            if constexpr(Scrambled)
            {
                return rocrand_device::detail::rocrand_h_scrambled_sobol64_direction_vectors;
            }
            else
            {
                return rocrand_device::detail::rocrand_h_sobol64_direction_vectors;
            }
        }
        else
        {
            if constexpr(Scrambled)
            {
                return rocrand_device::detail::rocrand_h_scrambled_sobol32_direction_vectors;
            }
            else
            {
                return rocrand_device::detail::rocrand_h_sobol32_direction_vectors;
            }
        }
#pragma clang diagnostic pop
    }

    // Device
    template<bool IsDevice = system_type::is_device()>
    static std::enable_if_t<IsDevice, rocrand_status>
        allocate_direction_vectors(constant_type** direction_vectors)
    {
        constexpr size_t direction_vectors_count = Is64 ? SOBOL64_N : SOBOL32_N;
        constexpr size_t direction_vectors_bytes = sizeof(constant_type) * direction_vectors_count;
        const rocrand_status status
            = system_type::alloc(direction_vectors, direction_vectors_count);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }
        const constant_type* h_direction_vectors = get_direction_vectors_ptr();
        const hipError_t     error               = hipMemcpy(*direction_vectors,
                                           h_direction_vectors,
                                           direction_vectors_bytes,
                                           hipMemcpyHostToDevice);
        if(error != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }
        return ROCRAND_STATUS_SUCCESS;
    }

    // Not device
    template<bool IsDevice = system_type::is_device()>
    static std::enable_if_t<!IsDevice, rocrand_status>
        allocate_direction_vectors(constant_type** direction_vectors)
    {
        *direction_vectors = const_cast<constant_type*>(get_direction_vectors_ptr());
        return ROCRAND_STATUS_SUCCESS;
    }

    static const constant_type* get_scramble_constants_ptr()
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if constexpr(Is64)
        {
            return rocrand_device::detail::h_scrambled_sobol64_constants;
        }
        else
        {
            return rocrand_device::detail::h_scrambled_sobol32_constants;
        }
#pragma clang diagnostic pop
    }

    // Not scrambled
    template<bool IsScrambled = Scrambled>
    static std::enable_if_t<!IsScrambled, rocrand_status>
        allocate_scramble_constants(constant_type** scramble_constants)
    {
        *scramble_constants = nullptr;
        return ROCRAND_STATUS_SUCCESS;
    }

    // Scrambled, on device
    template<bool IsScrambled = Scrambled, bool IsDevice = system_type::is_device()>
    static std::enable_if_t<IsScrambled && IsDevice, rocrand_status>
        allocate_scramble_constants(constant_type** scramble_constants)
    {
        const rocrand_status status = system_type::alloc(scramble_constants, SCRAMBLED_SOBOL_DIM);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        const hipError_t error = hipMemcpy(*scramble_constants,
                                           get_scramble_constants_ptr(),
                                           sizeof(constant_type) * SCRAMBLED_SOBOL_DIM,
                                           hipMemcpyHostToDevice);
        if(error != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }
        return ROCRAND_STATUS_SUCCESS;
    }

    // Scrambled, not on device
    template<bool IsScrambled = Scrambled, bool IsDevice = system_type::is_device()>
    static std::enable_if_t<IsScrambled && !IsDevice, rocrand_status>
        allocate_scramble_constants(constant_type** scramble_constants)
    {
        *scramble_constants = const_cast<constant_type*>(get_scramble_constants_ptr());
        return ROCRAND_STATUS_SUCCESS;
    }

    // Not device
    template<bool IsDevice = system_type::is_device()>
    std::enable_if_t<!IsDevice> deallocate()
    {}

    // Device, not scrambled
    template<bool IsDevice = system_type::is_device(), bool IsScrambled = Scrambled>
    std::enable_if_t<IsDevice && !IsScrambled> deallocate()
    {
        hipError_t error = hipFree(m_direction_vectors);
        // hipErrorInvalidValue is returned when hipFree tries to call an already
        // deallocated section of memory. This may occur when 'hipDeviceReset()' is
        // used before the current class' destructor is called.
        if(error != hipErrorInvalidValue)
        {
            ROCRAND_HIP_FATAL_ASSERT(error);
        }
    }

    // Device, scrambled
    template<bool IsDevice = system_type::is_device(), bool IsScrambled = Scrambled>
    std::enable_if_t<IsDevice && IsScrambled> deallocate()
    {
        hipError_t dir_error   = hipFree(m_direction_vectors);
        hipError_t scram_error = hipFree(m_scramble_constants);
        // hipErrorInvalidValue is returned when hipFree is given a pointer that was
        // already deallocated. This may occur when 'hipDeviceReset()' is used before
        // the current class' destructor is called.
        if(dir_error != hipErrorInvalidValue)
        {
            ROCRAND_HIP_FATAL_ASSERT(dir_error);
        }
        if(scram_error != hipErrorInvalidValue)
        {
            ROCRAND_HIP_FATAL_ASSERT(scram_error);
        }
    }
};

template<class System, bool Is64, bool Scrambled>
class sobol_generator_template : public generator_impl_base
{
public:
    static constexpr inline bool is_scrambled = Scrambled;
    using system_type                         = System;
    using base_type                           = generator_impl_base;
    using engine_type       = sobol_device_engine_t<Is64, Scrambled, system_type::is_device()>;
    using constant_type     = std::conditional_t<Is64, unsigned long long int, unsigned int>;
    using constant_accessor = sobol_constant_accessor<system_type, Is64, Scrambled>;
    using poisson_distribution_manager_t
        = poisson_distribution_manager<DISCRETE_METHOD_CDF, system_type>;
    using poisson_distribution_t = typename poisson_distribution_manager_t::distribution_t;
    using poisson_approx_distribution_t =
        typename poisson_distribution_manager_t::approx_distribution_t;

    sobol_generator_template(unsigned long long offset = 0,
                             rocrand_ordering   order  = ROCRAND_ORDERING_QUASI_DEFAULT,
                             hipStream_t        stream = 0)
        : base_type(order, offset, stream)
    {
        const rocrand_status status = prime_constants(stream);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            throw status;
        }
    }

    static constexpr rocrand_rng_type type()
    {
        if constexpr(Is64)
        {
            if constexpr(Scrambled)
            {
                return ROCRAND_RNG_QUASI_SCRAMBLED_SOBOL64;
            }
            else
            {
                return ROCRAND_RNG_QUASI_SOBOL64;
            }
        }
        else
        {
            if constexpr(Scrambled)
            {
                return ROCRAND_RNG_QUASI_SCRAMBLED_SOBOL32;
            }
            else
            {
                return ROCRAND_RNG_QUASI_SOBOL32;
            }
        }
    }

    void reset() override final
    {
        m_initialized = false;
    }

    void set_seed(unsigned long long seed)
    {
        (void)seed;
    }

    unsigned long long get_seed() const
    {
        return 0;
    }

    rocrand_status set_order(rocrand_ordering order)
    {
        if(!is_ordering_quasi(order))
        {
            return ROCRAND_STATUS_OUT_OF_RANGE;
        }
        m_order = order;
        reset();
        return ROCRAND_STATUS_SUCCESS;
    }

    rocrand_status set_dimensions(unsigned int dimensions) override final
    {
        constexpr unsigned int max_dimensions = Scrambled ? SCRAMBLED_SOBOL_DIM : SOBOL_DIM;
        if(dimensions < 1 || dimensions > max_dimensions)
        {
            return ROCRAND_STATUS_OUT_OF_RANGE;
        }

        m_dimensions  = dimensions;
        m_initialized = false;

        return ROCRAND_STATUS_SUCCESS;
    }

    rocrand_status set_stream(hipStream_t stream)
    {
        rocrand_status status = prime_constants(stream);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }
        status = m_poisson.set_stream(stream);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }
        base_type::set_stream(stream);
        return ROCRAND_STATUS_SUCCESS;
    }

    rocrand_status init()
    {
        if(m_initialized)
        {
            return ROCRAND_STATUS_SUCCESS;
        }

        rocrand_status status = m_poisson.init();
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        status = m_current_offset.store(m_stream, m_offset);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }
        m_initialized = true;

        return ROCRAND_STATUS_SUCCESS;
    }

    template<class T, class Distribution = sobol_uniform_distribution<T>>
    rocrand_status generate(T* data, size_t data_size, Distribution distribution = Distribution())
    {
        if constexpr(!Is64 && std::is_same_v<T, unsigned long long int>)
        {
            return ROCRAND_STATUS_TYPE_ERROR;
        }

        constexpr unsigned int output_per_thread
            = sizeof(T) >= sizeof(int) ? 1 : sizeof(int) / sizeof(T);

        if(data_size % m_dimensions != 0)
        {
            return ROCRAND_STATUS_LENGTH_NOT_MULTIPLE;
        }

        rocrand_status status = init();
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        if(data == nullptr)
        {
            return ROCRAND_STATUS_SUCCESS;
        }

        constexpr uint32_t threads    = 256;
        constexpr uint32_t max_blocks = 4096;
        constexpr uint32_t shared_mem_bytes
#ifdef __HIP_PLATFORM_AMD__
            // On AMD GPUs we must resort to static shared memory for performance.
            = 0;
#else
                = system_type::is_device() ? ((Is64 ? 64 : 32) * sizeof(constant_type)) : 0;
#endif

        const size_t       size             = data_size / m_dimensions;
        constexpr uint32_t output_per_block = threads * output_per_thread;
        const uint32_t     blocks
            = std::min(max_blocks,
                       static_cast<uint32_t>((size + output_per_block - 1) / output_per_block));

        // blocks_x must be power of 2 because strided discard (leap frog)
        // supports only power of 2 jumps
        const uint32_t blocks_x = next_power2((blocks + m_dimensions - 1) / m_dimensions);
        const uint32_t blocks_y = m_dimensions;

        host::target_arch target_arch;
        hipError_t        result = host::get_device_arch(m_stream, target_arch);
        if(result != hipSuccess)
        {
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }

        // Resolved here rather than cached in the constructor, because the constants are
        // per device and set_stream() may have moved this generator to another one.
        const constant_type* direction_vectors  = nullptr;
        const constant_type* scramble_constants = nullptr;
        status = get_constants(m_stream, &direction_vectors, &scramble_constants);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }

        const auto offset_state = m_current_offset.ref(advance_offset{size});

        // Bypass the generalized launching mechanism for host and device, as it would introduce a level of
        //   indirection for the device (the __global__ function calls a __device__ function). This causes
        //   a difference in the generated assembly, in turn causing a regression for the scrambled generators
        //   on specific data types (e.g. uchar) and architectures (e.g. gfx908).
        if constexpr(system_type::is_device())
        {
            generate_sobol_kernel<output_per_thread,
                                  Scrambled,
                                  engine_type,
                                  constant_type,
                                  T,
                                  Distribution,
                                  threads>
                <<<dim3(blocks_x, blocks_y), dim3(threads), shared_mem_bytes, m_stream>>>(
                    data,
                    size,
                    direction_vectors,
                    scramble_constants,
                    offset_state,
                    distribution);
            if(hipGetLastError() != hipSuccess)
            {
                return ROCRAND_STATUS_LAUNCH_FAILURE;
            }
        }
        else
        {
            using block_size_provider = static_block_size_config_provider<threads>;

            status = system_type::template launch<generate_sobol_host<output_per_thread,
                                                                      Scrambled,
                                                                      engine_type,
                                                                      constant_type,
                                                                      T,
                                                                      Distribution>,
                                                  block_size_provider>(target_arch,
                                                                       dim3(blocks_x, blocks_y),
                                                                       dim3(threads),
                                                                       shared_mem_bytes,
                                                                       m_stream,
                                                                       data,
                                                                       size,
                                                                       direction_vectors,
                                                                       scramble_constants,
                                                                       offset_state,
                                                                       distribution);
            if(status != ROCRAND_STATUS_SUCCESS)
            {
                return status;
            }
        }

        return m_current_offset.advance_after_launch(target_arch, m_stream, advance_offset{size});
    }

    template<class T>
    rocrand_status generate_uniform(T* data, size_t data_size)
    {
        sobol_uniform_distribution<T> distribution;
        return generate(data, data_size, distribution);
    }

    template<class T>
    rocrand_status generate_normal(T* data, size_t data_size, T mean, T stddev)
    {
        sobol_normal_distribution<T> distribution(mean, stddev);
        return generate(data, data_size, distribution);
    }

    template<class T>
    rocrand_status generate_log_normal(T* data, size_t data_size, T mean, T stddev)
    {
        sobol_log_normal_distribution<T> distribution(mean, stddev);
        return generate(data, data_size, distribution);
    }

    template<class T>
    rocrand_status generate_poisson(T* data, size_t data_size, double lambda)
    {
        static_assert(Is64 || std::is_same_v<T, uint32_t>,
                      "The 32 bit sobol generator can only generate 32bit poisson");
        auto result = m_poisson.get_distribution(lambda);
        if(auto* dis = std::get_if<poisson_distribution_t>(&result))
        {
            return generate(data, data_size, *dis);
        }
        if(auto* dis = std::get_if<poisson_approx_distribution_t>(&result))
        {
            return generate(data, data_size, *dis);
        }
        return std::get<rocrand_status>(result);
    }

private:
    /// \brief Returns the constants allocated on \p device_id, allocating them on first
    /// use for that device.
    ///
    /// Every instance of each Sobol variant that runs on the same device shares the
    /// constants, but they cannot be shared across devices: a kernel may only dereference
    /// memory belonging to the device it is launched on, unless peer access has been
    /// enabled, which rocRAND does not do. Keyed by device like the architecture cache in
    /// config_types.hpp.
    static rocrand_status get_device_constants(const int                 device_id,
                                               const constant_accessor** accessor)
    {
        // Matches device_arch_cache_size in config_types.hpp.
        constexpr int device_constant_cache_size = 512;

        if(device_id < 0 || device_id >= device_constant_cache_size)
        {
            // Device constant cache is too small.
            return ROCRAND_STATUS_INTERNAL_ERROR;
        }

        static std::array<std::optional<constant_accessor>, device_constant_cache_size> accessors;
        static std::array<std::once_flag, device_constant_cache_size>                   flags;

        // std::call_once rather than the relaxed atomics of the architecture cache:
        // losing that race only recomputes an enum, losing this one would leak the
        // tables, which are megabytes each. Throwing re-arms the flag, so a failed
        // allocation is retried on the next call instead of being cached forever.
        try
        {
            std::call_once(flags[device_id],
                           [device_id]()
                           {
                               // hipMalloc places the allocation on the current device,
                               // not on the device of any particular stream.
                               const scoped_device guard(device_id);
                               if(guard.status() != hipSuccess)
                               {
                                   throw ROCRAND_STATUS_INTERNAL_ERROR;
                               }

                               constant_accessor candidate;
                               if(candidate.status() != ROCRAND_STATUS_SUCCESS)
                               {
                                   throw candidate.status();
                               }
                               accessors[device_id].emplace(std::move(candidate));
                           });
        }
        catch(const rocrand_status status)
        {
            return status;
        }

        *accessor = &accessors[device_id].value();
        return ROCRAND_STATUS_SUCCESS;
    }

    /// \brief Resolves the constants to use for work submitted to \p stream.
    static rocrand_status get_constants(const hipStream_t     stream,
                                        const constant_type** direction_vectors,
                                        const constant_type** scramble_constants)
    {
        const constant_accessor* accessor = nullptr;
        if constexpr(system_type::is_device())
        {
            int              device_id = 0;
            const hipError_t error     = get_device_from_stream(stream, device_id);
            if(error != hipSuccess)
            {
                return ROCRAND_STATUS_INTERNAL_ERROR;
            }

            const rocrand_status status = get_device_constants(device_id, &accessor);
            if(status != ROCRAND_STATUS_SUCCESS)
            {
                return status;
            }
        }
        else
        {
            // The host constants are static host arrays, so one accessor serves every
            // generator regardless of device.
            static constant_accessor host_accessor;
            accessor = &host_accessor;
        }

        const rocrand_status status = accessor->get_direction_vectors(direction_vectors);
        if(status != ROCRAND_STATUS_SUCCESS)
        {
            return status;
        }
        return accessor->get_scramble_constants(scramble_constants);
    }

    /// \brief Allocates the constants for a stream's device ahead of time.
    ///
    /// Called when the generator is created and whenever its stream changes, so that the
    /// allocation never has to happen during the first generate(), which may be inside a
    /// stream capture region.
    static rocrand_status prime_constants(const hipStream_t stream)
    {
        const constant_type* direction_vectors  = nullptr;
        const constant_type* scramble_constants = nullptr;
        return get_constants(stream, &direction_vectors, &scramble_constants);
    }

    bool         m_initialized = false;
    unsigned int m_dimensions  = 1;
    // The offset is kept in memory of the system so a generate call captured in a HIP graph
    // continues from it on every launch.
    generator_position<system_type, unsigned long long> m_current_offset;

    // For caching of Poisson for consecutive generations with the same lambda
    poisson_distribution_manager_t m_poisson;

    // m_offset from base_type

    static size_t next_power2(size_t x)
    {
        size_t power = 1;
        while(power < x)
        {
            power *= 2;
        }
        return power;
    }
};

using sobol32_generator           = sobol_generator_template<system::device_system, false, false>;
using sobol64_generator           = sobol_generator_template<system::device_system, true, false>;
using scrambled_sobol32_generator = sobol_generator_template<system::device_system, false, true>;
using scrambled_sobol64_generator = sobol_generator_template<system::device_system, true, true>;
template<bool UseHostFunc>
using sobol32_generator_host
    = sobol_generator_template<system::host_system<UseHostFunc>, false, false>;
template<bool UseHostFunc>
using sobol64_generator_host
    = sobol_generator_template<system::host_system<UseHostFunc>, true, false>;
template<bool UseHostFunc>
using scrambled_sobol32_generator_host
    = sobol_generator_template<system::host_system<UseHostFunc>, false, true>;
template<bool UseHostFunc>
using scrambled_sobol64_generator_host
    = sobol_generator_template<system::host_system<UseHostFunc>, true, true>;

} // namespace rocrand_impl::host

#endif // ROCRAND_RNG_SOBOL_H_
