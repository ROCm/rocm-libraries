/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include "Reference.hpp"
#include "DataInitialization.hpp"
#include "Tensile/TensorDescriptor_fwd.hpp"
#include "Tensile/Utils.hpp"
#include "TimingInstrumentation.hpp"
#include "TypedId.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <omp.h>
#include <optional>
#include <type_traits>

#if defined(_MSC_VER)
#define TENSILELITE_CPU_REF_FORCE_INLINE __forceinline
#else
#define TENSILELITE_CPU_REF_FORCE_INLINE __attribute__((always_inline)) inline
#endif

namespace TensileLite
{

    namespace
    {

        // Narrow floating-point wrappers convert through float because they do not
        // provide every accumulator conversion. Built-in arithmetic types convert directly.
        template <typename AccumT, typename SrcType>
        std::vector<AccumT> loadTo(void const* src, size_t N)
        {
            std::vector<AccumT> buffer(N);
            const SrcType*      sPtr = static_cast<const SrcType*>(src);
            for(size_t i = 0; i < N; ++i)
            {
                if constexpr(std::is_arithmetic_v<SrcType>)
                    buffer[i] = static_cast<AccumT>(sPtr[i]);
                else
                    buffer[i] = static_cast<AccumT>(static_cast<float>(sPtr[i]));
            }
            return buffer;
        }

#ifndef _WIN32
        inline size_t float4x2WordCount(size_t elementCount)
        {
            constexpr size_t packing = TypeInfo<Float4x2>::Packing;
            return (elementCount + packing - 1) / packing;
        }

        template <typename AccumT>
        std::vector<AccumT> loadPackedFloat4To(void const* src, size_t elementCount)
        {
            constexpr size_t packing = TypeInfo<Float4x2>::Packing;
            static_assert(packing == 2, "FP4 fast reference expects Float4x2 storage.");

            std::vector<AccumT> buffer(elementCount);
            auto const*         words     = static_cast<Float4x2 const*>(src);
            const size_t        wordCount = float4x2WordCount(elementCount);

            for(size_t word = 0; word < wordCount; ++word)
            {
                const size_t elem = word * packing;
                auto         v    = __amd_cvt_fp4x2_to_floatx2_scale(
                    words[word].data, __AMD_OCP_E2M1, 0);

                buffer[elem] = static_cast<AccumT>(v.x);
                if(elem + 1 < elementCount)
                    buffer[elem + 1] = static_cast<AccumT>(v.y);
            }
            return buffer;
        }
#endif

        /** One MX scale tensor element as float (E8 / E5M3 / Float8 E4M3).
         *
         * Returns the magnitude of the scale (std::fabs). MX scales are interpreted
         * as positive multipliers per the OCP MX spec; for the canonical UE8M0
         * (E8) type this is a no-op, but for E5M3 / Float8 (E4M3) used as scale
         * elements it preserves the prior reference behaviour that explicitly
         * applied abs() before folding the scale into the accumulator.
         */
        inline float mxScaleElementAsFloat(rocisa::DataType mxType, void const* base, size_t index)
        {
            float v;
            switch(mxType)
            {
            case rocisa::DataType::E8:
                v = static_cast<float>(static_cast<E8 const*>(base)[index]);
                break;
            case rocisa::DataType::E5M3:
                v = static_cast<float>(static_cast<E5M3 const*>(base)[index]);
                break;
            case rocisa::DataType::Float8:
                v = static_cast<float>(static_cast<Float8 const*>(base)[index]);
                break;
            default:
                throw std::runtime_error(concatenate(
                    "Reference MX scale: unsupported element type ", static_cast<int>(mxType)));
            }
            return std::fabs(v);
        }

        // Round each element through the narrower compute-input type. This
        // matches what the slow-path validator does in getElement<>() at the
        // MAC site when storage type is wider than the MAC input type (e.g.
        // Half storage, F8 MFMA input). Without this, the fast path keeps
        // full storage precision and disagrees with both the slow path and
        // the GPU kernel.
        template <typename AccumT>
        inline void quantizeThroughComputeInputType(std::vector<AccumT>& buf,
                                                    rocisa::DataType     computeInputType)
        {
            auto roundThrough = [&](auto narrowTag) {
                using NarrowT = decltype(narrowTag);
                for(auto& v : buf)
                    v = static_cast<AccumT>(static_cast<NarrowT>(v));
            };
            switch(computeInputType)
            {
            case rocisa::DataType::Float:
                return;
            case rocisa::DataType::Half:
                roundThrough(TensileLite::Half{});
                return;
            case rocisa::DataType::BFloat16:
                roundThrough(TensileLite::BFloat16{});
                return;
            case rocisa::DataType::Float8:
                roundThrough(TensileLite::Float8{});
                return;
            case rocisa::DataType::BFloat8:
                roundThrough(TensileLite::BFloat8{});
                return;
            case rocisa::DataType::Float8_fnuz:
                roundThrough(TensileLite::Float8_fnuz{});
                return;
            case rocisa::DataType::BFloat8_fnuz:
                roundThrough(TensileLite::BFloat8_fnuz{});
                return;
            default:
                throw std::runtime_error(
                    "Unsupported compute-input type for fast-path quantization.");
            }
        }

        // Helper class that wraps a shadow copy of input buffers in AccumT format.
        // It quietly manages the indirection between directly using the input pointer
        // (when the source type matches AccumT) and a shadow copy (for other types).
        //
        // When `computeInputType` is set and is narrower than `type`, each element
        // is additionally rounded through `computeInputType` to mirror what the
        // GPU MFMA / slow-path validator do (see quantizeThroughComputeInputType).
        //
        // When `conjugate` is set (TensorOp::ComplexConjugate on the operand) and
        // AccumT is complex, the shadow holds the conjugate of each element, as the
        // slow path's Transform<T>::Input reads it. Real types have no conjugate.
        template <typename AccumT = float>
        class ShadowBuffer
        {
            std::vector<AccumT> m_storage;
            const AccumT*       m_ptr = nullptr;

        public:
            ShadowBuffer() = default;
            ShadowBuffer(void const*      ptr,
                         rocisa::DataType type,
                         size_t           N,
                         rocisa::DataType computeInputType = rocisa::DataType::None,
                         bool             conjugate        = false)
            {
                if(ptr == nullptr)
                {
                    assert(N == 0 && "Null pointer with non-zero size");
                }
                else if(type == rocisa::DataType::Float)
                {
                    if constexpr(std::is_same_v<AccumT, float>)
                        m_ptr = static_cast<const float*>(ptr);
                    else
                    {
                        m_storage = loadTo<AccumT, float>(ptr, N);
                        m_ptr     = m_storage.data();
                    }
                }
                else if(type == rocisa::DataType::Double)
                {
                    if constexpr(std::is_same_v<AccumT, double>)
                        m_ptr = static_cast<const double*>(ptr);
                    else
                    {
                        m_storage = loadTo<AccumT, double>(ptr, N);
                        m_ptr     = m_storage.data();
                    }
                }
                else if(type == rocisa::DataType::ComplexFloat
                        || type == rocisa::DataType::ComplexDouble)
                {
                    // Complex tensors are only read with their own type as AccumT
                    // (the complex fast path: C_C_C, Z_Z_Z).
                    if(type != TypeInfo<AccumT>::Enum)
                        throw std::runtime_error("Unsupported complex type for ShadowBuffer");
                    m_ptr = static_cast<const AccumT*>(ptr);
                }
                else if(type == rocisa::DataType::Half)
                {
                    m_storage = loadTo<AccumT, TensileLite::Half>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::BFloat16)
                {
                    m_storage = loadTo<AccumT, TensileLite::BFloat16>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::Float8)
                {
                    m_storage = loadTo<AccumT, TensileLite::Float8>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::BFloat8)
                {
                    m_storage = loadTo<AccumT, TensileLite::BFloat8>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::Float8_fnuz)
                {
                    m_storage = loadTo<AccumT, TensileLite::Float8_fnuz>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::BFloat8_fnuz)
                {
                    m_storage = loadTo<AccumT, TensileLite::BFloat8_fnuz>(ptr, N);
                    m_ptr     = m_storage.data();
                }
                else if(type == rocisa::DataType::Int32)
                {
                    if constexpr(std::is_same_v<AccumT, int32_t>)
                        m_ptr = static_cast<const int32_t*>(ptr);
                    else
                    {
                        m_storage = loadTo<AccumT, int32_t>(ptr, N);
                        m_ptr     = m_storage.data();
                    }
                }
                else if(type == rocisa::DataType::Int8)
                {
                    m_storage = loadTo<AccumT, int8_t>(ptr, N);
                    m_ptr     = m_storage.data();
                }
#ifndef _WIN32
                else if(type == rocisa::DataType::Float4)
                {
                    m_storage = loadPackedFloat4To<AccumT>(ptr, N);
                    m_ptr     = m_storage.data();
                }
#endif
                else
                {
                    throw std::runtime_error("Unsupported type for ShadowBuffer");
                }

                // Apply MAC-input quantization if the compute-input type is
                // narrower than storage. This is only meaningful for the path
                // where we hold a writable shadow copy (not for the
                // direct-pointer Float case, which is already at full
                // precision and never narrower than itself).
                if constexpr(!TypeInfo<AccumT>::IsComplex)
                {
                    if(computeInputType != rocisa::DataType::None && computeInputType != type
                       && !m_storage.empty())
                    {
                        quantizeThroughComputeInputType(m_storage, computeInputType);
                        m_ptr = m_storage.data();
                    }
                }
                else if(conjugate && m_ptr != nullptr)
                {
                    // Complex types have no narrower compute-input type; conjugate
                    // a copy if requested.
                    if(m_storage.empty())
                        m_storage.assign(m_ptr, m_ptr + N);
                    for(auto& v : m_storage)
                        v = std::conj(v);
                    m_ptr = m_storage.data();
                }
            }

            const AccumT* data() const
            {
                return m_ptr;
            }

            explicit operator bool() const
            {
                return m_ptr != nullptr;
            }

            // Array access convenience
            AccumT operator[](size_t idx) const
            {
                return m_ptr[idx];
            }
        };

    }

    namespace Client
    {
        template <typename T>
        T abs(T val)
        {
            return (val > T(0))? val : -val;
        }

        template <typename T>
        struct Transform
        {
            inline static T Input(T const& val, bool conj)
            {
                return val;
            }
        };

        template <typename T>
        struct Transform<std::complex<T>>
        {
            inline static std::complex<T> Input(std::complex<T> const& val, bool conj)
            {
                if(conj)
                    return std::conj(val);

                return val;
            }
        };

        template <typename T>
        struct Transform<ComplexLowPrecision<T>>
        {
            inline static ComplexLowPrecision<T> Input(ComplexLowPrecision<T> val, bool conj)
            {
                if(!conj)
                    return val;
                // Conjugation is done in complex f32 after unpacking both components.
                return ComplexLowPrecision<T>(
                    std::conj(static_cast<std::complex<float>>(val)));
            }
        };

        template <typename Accumulator,
                  typename MathOpAccum = Accumulator,
                  typename TypeL,
                  typename TypeR>
        inline Accumulator multiply(TypeL l, TypeR r)
        {
            /* Transform the data type from TypeL/TypeR to Accumulator if TypeL!=ACC or TypeR!=ACC, but filter out cases, I8/I32/I32 and I8x4/I32/I32
             *
             * There are three cases of doing multiplication and their conditions to do transform or not are as below.
             * 1. AxB : (A!=ACC or B!=ACC) and A!=I8 and A!=I8x4
             * 2. Alpha x rC :  (Alpha!=ACC or rC!=ACC)
             * 3. Beta x C : (Beta!=ACC or C!=ACC)
            */
            constexpr bool needAccumCast
                = !(std::is_same<TypeL, Accumulator>() && std::is_same<TypeR, Accumulator>())
                  && !std::is_same<TypeL,
                                   Int8>() //case I8/I32/I32, I8 implicitly cast to int.
                  && !std::is_same<TypeL,
                                   Int8x4>(); //case I8x4/I32/I32, I8x4 overloading the op*.

            using LMultT = std::conditional_t<needAccumCast, Accumulator, TypeL>;
            using RMultT = std::conditional_t<needAccumCast, Accumulator, TypeR>;

            constexpr bool needMathOpAccumCast = !std::is_same<Accumulator, MathOpAccum>();
            using LMathOpMultT = std::conditional_t<needMathOpAccumCast, MathOpAccum, LMultT>;
            using RMathOpMultT = std::conditional_t<needMathOpAccumCast, MathOpAccum, RMultT>;
            return static_cast<Accumulator>(static_cast<LMultT>(static_cast<LMathOpMultT>(l))
                                            * static_cast<RMultT>(static_cast<RMathOpMultT>(r)));
        }

        // Int32 epilogues wrap modulo 2^32 like the GPU kernels (v_mul_lo_u32,
        // v_add_u32); signed int32_t arithmetic would make overflow undefined.
        template <typename EpilogueT, typename TypeL, typename TypeR>
        inline EpilogueT epilogueMultiply(TypeL l, TypeR r)
        {
            if constexpr(std::is_same_v<EpilogueT, int32_t>)
                return static_cast<int32_t>(static_cast<uint32_t>(static_cast<int32_t>(l))
                                            * static_cast<uint32_t>(static_cast<int32_t>(r)));
            else
                return multiply<EpilogueT>(l, r);
        }

        template <typename EpilogueT, typename T>
        inline void epilogueMulAssign(EpilogueT& l, T r)
        {
            if constexpr(std::is_same_v<EpilogueT, int32_t>)
                l = epilogueMultiply<int32_t>(l, r);
            else
                l *= r;
        }

        template <typename EpilogueT, typename T>
        inline void epilogueAddAssign(EpilogueT& l, T r)
        {
            if constexpr(std::is_same_v<EpilogueT, int32_t>)
                l = static_cast<int32_t>(static_cast<uint32_t>(l)
                                         + static_cast<uint32_t>(static_cast<int32_t>(r)));
            else
                l += r;
        }

        // Non-int32 types keep a single expression, so floating-point contraction
        // is unchanged.
        template <typename EpilogueT, typename TA, typename TB>
        inline void epilogueAddProduct(EpilogueT& l, TA a, TB b)
        {
            if constexpr(std::is_same_v<EpilogueT, int32_t>)
                epilogueAddAssign(l, epilogueMultiply<int32_t>(a, b));
            else
                l += a * b;
        }

        template <typename EpilogueT>
        inline EpilogueT epilogueMulAdd(EpilogueT a, EpilogueT b, EpilogueT c)
        {
            if constexpr(std::is_same_v<EpilogueT, int32_t>)
            {
                EpilogueT r = epilogueMultiply<int32_t>(a, b);
                epilogueAddAssign(r, c);
                return r;
            }
            else
                return a * b + c;
        }

        template <typename Accumulator,
                  typename MathOpAccum = Accumulator,
                  typename TypeL,
                  typename TypeR>
        inline Accumulator div(TypeL l, TypeR r)
        {
            /* Transform the data type from TypeL/TypeR to Accumulator if TypeL!=ACC or TypeR!=ACC, but filter out cases, I8/I32/I32 and I8x4/I32/I32
             *
             * There are three cases of doing multiplication and their conditions to do transform or not are as below.
             * 1. AxB : (A!=ACC or B!=ACC) and A!=I8 and A!=I8x4
             * 2. Alpha x rC :  (Alpha!=ACC or rC!=ACC)
             * 3. Beta x C : (Beta!=ACC or C!=ACC)
            */
            constexpr bool needAccumCast
                = !(std::is_same<TypeL, Accumulator>() && std::is_same<TypeR, Accumulator>())
                  && !std::is_same<TypeL,
                                   Int8>() //case I8/I32/I32, I8 be implicitly cast to int.
                  && !std::is_same<TypeL,
                                   Int8x4>(); //case I8x4/I32/I32, I8x4 overloading the op*.

            using LMultT = std::conditional_t<needAccumCast, Accumulator, TypeL>;
            using RMultT = std::conditional_t<needAccumCast, Accumulator, TypeR>;

            constexpr bool needMathOpAccumCast = !std::is_same<Accumulator, MathOpAccum>();
            using LMathOpMultT = std::conditional_t<needMathOpAccumCast, MathOpAccum, LMultT>;
            using RMathOpMultT = std::conditional_t<needMathOpAccumCast, MathOpAccum, RMultT>;

            return static_cast<Accumulator>(static_cast<LMultT>(static_cast<LMathOpMultT>(l))
                                            / static_cast<RMultT>(static_cast<RMathOpMultT>(r)));
        }

        template <typename Accumulator, typename Type>
        inline Accumulator cast(Type val)
        {
            /* Transform the data type from TypeL/TypeR to Accumulator if TypeL!=ACC or TypeR!=ACC, but filter out cases, I8/I32/I32 and I8x4/I32/I32
             *
             * There are three cases of doing multiplication and their conditions to do transform or not are as below.
             * 1. AxB : (A!=ACC or B!=ACC) and A!=I8 and A!=I8x4
             * 2. Alpha x rC :  (Alpha!=ACC or rC!=ACC)
             * 3. Beta x C : (Beta!=ACC or C!=ACC)
            */
            constexpr bool needAccumCast
                = !std::is_same<Type, Accumulator>()
                  && !std::is_same<Type,
                                   Int8>() //case I8/I32/I32, I8 be implicitly cast to int.
                  && !std::is_same<Type,
                                   Int8x4>(); //case I8x4/I32/I32, I8x4 overloading the op*.

            using MultT = std::conditional_t<needAccumCast, Accumulator, Type>;
            return static_cast<MultT>(val);
        }

        template <typename T, typename Accumulator>
        typename std::enable_if<std::is_same<int8_t, T>::value, T>::type
            SaturateCast(Accumulator val)
        {
            if constexpr(std::is_same<Accumulator, Half>::value
                         || std::is_same<Accumulator, BFloat16>::value)
            {
                float tmp = std::nearbyint((float)val); //round to even
                if(tmp > static_cast<float>(127))
                    tmp = static_cast<float>(127);
                else if(tmp < static_cast<float>(-128))
                    tmp = static_cast<float>(-128);
                return static_cast<T>(tmp);
            }
            else
            {
                if constexpr(std::is_same<Accumulator, float>::value
                             || std::is_same<Accumulator, double>::value)
                    val = std::nearbyint(val); //round to even
                if(val > static_cast<Accumulator>(127))
                    val = static_cast<Accumulator>(127);
                else if(val < static_cast<Accumulator>(-128))
                    val = static_cast<Accumulator>(-128);
                return static_cast<T>(val);
            }
        }

        template <typename T, typename Accumulator>
        typename std::enable_if<
            std::is_same<Float8, T>::value || std::is_same<Float8_fnuz, T>::value
                || std::is_same<BFloat8, T>::value || std::is_same<BFloat8_fnuz, T>::value,
            T>::type
            SaturateCast(Accumulator val)
        {
            if constexpr(std::is_same<Accumulator, BFloat16>::value)
                return static_cast<T>(static_cast<float>(val));
            else
                return static_cast<T>(val);
        }

        template <typename T, typename Accumulator>
        typename std::enable_if<!std::is_same<int8_t, T>::value && !std::is_same<Float8, T>::value
                                    && !std::is_same<Float8_fnuz, T>::value
                                    && !std::is_same<BFloat8, T>::value
                                    && !std::is_same<BFloat8_fnuz, T>::value,
                                T>::type
            SaturateCast(Accumulator val)
        {
            return static_cast<T>(val);
        }

        template <typename Accumulator>
        typename std::enable_if<std::is_same<Half, Accumulator>::value
                                    || std::is_same<float, Accumulator>::value
                                    || std::is_same<double, Accumulator>::value
                                    || std::is_same<BFloat16, Accumulator>::value
                                    || std::is_same<int32_t, Accumulator>::value
                                    || std::is_same<int64_t, Accumulator>::value
                                    || std::is_same<int8_t, Accumulator>::value,
                                Accumulator>::type
            GetValue(rocisa::DataType dataType, void const* voidPtr, int pos, bool aConjugate)
        {
            switch(dataType)
            {
            case rocisa::DataType::Float:
            {
                auto typedPtr = static_cast<float const*>(voidPtr);
                return cast<Accumulator>(Transform<float>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Double:
            {
                auto typedPtr = static_cast<double const*>(voidPtr);
                return cast<Accumulator>(Transform<double>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Half:
            {
                auto typedPtr = static_cast<Half const*>(voidPtr);
                return cast<Accumulator>(Transform<Half>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Int32:
            {
                auto typedPtr = static_cast<int32_t const*>(voidPtr);
                return cast<Accumulator>(Transform<int32_t>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Int64:
            {
                auto typedPtr = static_cast<int64_t const*>(voidPtr);
                return cast<Accumulator>(Transform<int64_t>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::BFloat16:
            {
                auto typedPtr = static_cast<BFloat16 const*>(voidPtr);
                return cast<Accumulator>(Transform<BFloat16>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Int8:
            {
                auto typedPtr = static_cast<int8_t const*>(voidPtr);
                return cast<Accumulator>(Transform<int8_t>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::Float8:
            {
                auto typedPtr = static_cast<Float8 const*>(voidPtr);
                return cast<Accumulator>(Transform<Float8>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::BFloat8:
            {
                auto typedPtr = static_cast<BFloat8 const*>(voidPtr);
                return cast<Accumulator>(Transform<BFloat8>::Input(typedPtr[pos], aConjugate));
            }
            case rocisa::DataType::Float8_fnuz:
            {
                auto typedPtr = static_cast<Float8_fnuz const*>(voidPtr);
                return cast<Accumulator>(Transform<Float8_fnuz>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::BFloat8_fnuz:
            {
                auto typedPtr = static_cast<BFloat8_fnuz const*>(voidPtr);
                return cast<Accumulator>(Transform<BFloat8_fnuz>::Input(typedPtr[pos], aConjugate));
            }
            break;
            case rocisa::DataType::E8:
            {
                auto typedPtr = static_cast<E8 const*>(voidPtr);
                return cast<Accumulator>(Transform<E8>::Input(typedPtr[pos], aConjugate));
            }
            case rocisa::DataType::E5M3:
            {
                auto typedPtr = static_cast<E5M3 const*>(voidPtr);
                return cast<Accumulator>(Transform<E5M3>::Input(typedPtr[pos], aConjugate));
            }
            break;
                break;
            case rocisa::DataType::Int4:
            case rocisa::DataType::XFloat32:
            case rocisa::DataType::ComplexFloat:
            case rocisa::DataType::ComplexDouble:
            case rocisa::DataType::ComplexHalf:
            case rocisa::DataType::ComplexBFloat16:
            case rocisa::DataType::Int8x4:
            case rocisa::DataType::Count:
            case rocisa::DataType::Float8BFloat8:
            case rocisa::DataType::BFloat8Float8:
            case rocisa::DataType::Float8BFloat8_fnuz:
            case rocisa::DataType::BFloat8Float8_fnuz:
            case rocisa::DataType::Float6:
            case rocisa::DataType::BFloat6:
            case rocisa::DataType::Float4:
            ;
            }
            return DataInitialization::getValue<Accumulator, InitMode::Zero>();
        }

        template <typename Accumulator>
        typename std::enable_if<!std::is_same<Half, Accumulator>::value
                                    && !std::is_same<float, Accumulator>::value
                                    && !std::is_same<double, Accumulator>::value
                                    && !std::is_same<BFloat16, Accumulator>::value
                                    && !std::is_same<int32_t, Accumulator>::value
                                    && !std::is_same<int64_t, Accumulator>::value
                                    && !std::is_same<int8_t, Accumulator>::value
                                    && !std::is_same<Float8, Accumulator>::value
                                    && !std::is_same<BFloat8, Accumulator>::value
                                    && !std::is_same<Float8_fnuz, Accumulator>::value
                                    && !std::is_same<BFloat8_fnuz, Accumulator>::value,
                                Accumulator>::type
            GetValue(rocisa::DataType biasType, void const* biasptr, int pos, bool aConjugate)
        {
            return DataInitialization::getValue<Accumulator, InitMode::Zero>();
        }

        template <typename Accumulator,
                  std::enable_if_t<std::is_same<Half, Accumulator>::value
                                       || std::is_same<float, Accumulator>::value
                                       || std::is_same<double, Accumulator>::value
                                       || std::is_same<BFloat16, Accumulator>::value
                                       || std::is_same<Float8, Accumulator>::value
                                       || std::is_same<BFloat8, Accumulator>::value
                                       || std::is_same<Float8_fnuz, Accumulator>::value
                                       || std::is_same<BFloat8_fnuz, Accumulator>::value
                                       || std::is_same<int32_t, Accumulator>::value
                                       || std::is_same<int64_t, Accumulator>::value
                                       || std::is_same<int8_t, Accumulator>::value,
                                   bool>
                  = true>
        void SetValue(rocisa::DataType dataType, Accumulator& src, void* dstPtr, size_t pos)
        {
            switch(dataType)
            {
            case rocisa::DataType::Float:
            {
                auto typedPtr = static_cast<float*>(dstPtr);
                typedPtr[pos] = SaturateCast<float>(src);
            }
            break;
            case rocisa::DataType::Double:
            {
                auto typedPtr = static_cast<double*>(dstPtr);
                typedPtr[pos] = SaturateCast<double>(src);
            }
            break;
            case rocisa::DataType::Half:
            {
                auto typedPtr = static_cast<Half*>(dstPtr);
                typedPtr[pos] = SaturateCast<Half>(src);
            }
            break;
            case rocisa::DataType::Int32:
            {
                auto typedPtr = static_cast<int32_t*>(dstPtr);
                typedPtr[pos] = SaturateCast<int32_t>(src);
            }
            break;
            case rocisa::DataType::BFloat16:
            {
                auto typedPtr = static_cast<BFloat16*>(dstPtr);
                typedPtr[pos] = SaturateCast<BFloat16>(src);
            }
            break;
            case rocisa::DataType::Int8:
            {
                auto typedPtr = static_cast<int8_t*>(dstPtr);
                typedPtr[pos] = SaturateCast<int8_t>(src);
            }
            break;
            case rocisa::DataType::Float8:
            {
                auto typedPtr = static_cast<Float8*>(dstPtr);
                typedPtr[pos] = SaturateCast<Float8>(src);
            }
            break;
            case rocisa::DataType::BFloat8:
            {
                auto typedPtr = static_cast<BFloat8*>(dstPtr);
                typedPtr[pos] = SaturateCast<BFloat8>(src);
            }
            break;
            case rocisa::DataType::Float8_fnuz:
            {
                auto typedPtr = static_cast<Float8_fnuz*>(dstPtr);
                typedPtr[pos] = SaturateCast<Float8_fnuz>(src);
            }
            break;
            case rocisa::DataType::BFloat8_fnuz:
            {
                auto typedPtr = static_cast<BFloat8_fnuz*>(dstPtr);
                typedPtr[pos] = SaturateCast<BFloat8_fnuz>(src);
            }
            break;
            case rocisa::DataType::Int4:
            case rocisa::DataType::XFloat32:
            case rocisa::DataType::ComplexFloat:
            case rocisa::DataType::ComplexDouble:
            case rocisa::DataType::ComplexHalf:
            case rocisa::DataType::ComplexBFloat16:
            case rocisa::DataType::Int8x4:
            case rocisa::DataType::Int64:
            case rocisa::DataType::Count:
            case rocisa::DataType::Float8BFloat8:
            case rocisa::DataType::BFloat8Float8:
            case rocisa::DataType::Float8BFloat8_fnuz:
            case rocisa::DataType::BFloat8Float8_fnuz:
            case rocisa::DataType::Float6:
            case rocisa::DataType::BFloat6:
            case rocisa::DataType::Float4:
            case rocisa::DataType::E8:
            case rocisa::DataType::E5M3:
                ;
            }
        }

        template <typename Accumulator,
                  std::enable_if_t<!std::is_same<Half, Accumulator>::value
                                       && !std::is_same<float, Accumulator>::value
                                       && !std::is_same<double, Accumulator>::value
                                       && !std::is_same<BFloat16, Accumulator>::value
                                       && !std::is_same<int32_t, Accumulator>::value
                                       && !std::is_same<int64_t, Accumulator>::value
                                       && !std::is_same<int8_t, Accumulator>::value
                                       && !std::is_same<Float8, Accumulator>::value
                                       && !std::is_same<BFloat8, Accumulator>::value
                                       && !std::is_same<Float8_fnuz, Accumulator>::value
                                       && !std::is_same<BFloat8_fnuz, Accumulator>::value,
                                   bool>
                  = true>
        void SetValue(rocisa::DataType dataType, Accumulator& src, void* dstPtr, size_t pos)
        {
            switch(dataType)
            {
            case rocisa::DataType::Float:
            case rocisa::DataType::Double:
            case rocisa::DataType::Half:
            case rocisa::DataType::Int32:
            case rocisa::DataType::Int64:
            case rocisa::DataType::BFloat16:
            case rocisa::DataType::Int8:
            case rocisa::DataType::Float8:
            case rocisa::DataType::BFloat8:
            case rocisa::DataType::Float8_fnuz:
            case rocisa::DataType::BFloat8_fnuz:
            case rocisa::DataType::XFloat32:
                break;
            case rocisa::DataType::ComplexFloat:
            case rocisa::DataType::ComplexDouble:
            case rocisa::DataType::ComplexHalf:
            case rocisa::DataType::ComplexBFloat16:
                break;
            case rocisa::DataType::Int8x4:
            {
                throw std::runtime_error("Not supported yet.");
            }
            break;
            case rocisa::DataType::Int4:
            case rocisa::DataType::Count:
            case rocisa::DataType::Float8BFloat8:
            case rocisa::DataType::BFloat8Float8:
            case rocisa::DataType::Float8BFloat8_fnuz:
            case rocisa::DataType::BFloat8Float8_fnuz:
            case rocisa::DataType::Float6:
            case rocisa::DataType::BFloat6:
            case rocisa::DataType::Float4:
            case rocisa::DataType::E8:
            case rocisa::DataType::E5M3:
                ;
            }
        }

        template <typename T>
        typename std::enable_if<std::is_same<float, T>::value || std::is_same<Half, T>::value
                                    || std::is_same<BFloat16, T>::value,
                                T>::type
            Activation(ActivationType activationType,
                       T              val,
                       ActivationType activationType2,
                       std::vector<T> args)
        {
            // Only cast to float in BFloat16
            constexpr bool needCast = std::is_same<BFloat16, T>();
            using castT             = std::conditional_t<needCast, float, T>;
            const auto isForAll     = activationType == ActivationType::All
                                  || activationType == ActivationType::Hipblaslt_all;
            auto new_type = isForAll ? activationType2 : activationType;
            if(new_type == ActivationType::Abs)
            {
                return static_cast<T>(std::max(static_cast<castT>(val), -static_cast<castT>(val)));
            }
            else if(new_type == ActivationType::Clippedrelu)
            {
                if(val > args[0])
                    return static_cast<T>(
                        std::min(static_cast<castT>(val), static_cast<castT>(args[1])));
                return static_cast<T>(
                    std::min(static_cast<castT>(0.0), static_cast<castT>(args[1])));
            }
            else if(new_type == ActivationType::Clamp)
            {
                return static_cast<T>(
                    std::max(static_cast<castT>(args[0]),
                             std::min(static_cast<castT>(val), static_cast<castT>(args[1]))));
            }
            else if(new_type == ActivationType::Exp)
            {
                return static_cast<T>(exp(static_cast<castT>(val)));
            }
            else if(new_type == ActivationType::Gelu || new_type == ActivationType::Geluscaling)
            {
                auto castedVal = static_cast<castT>(val);
                auto k0        = static_cast<castT>(0.7978845608028654);
                auto k1        = static_cast<castT>(0.044715);
                // float(0.5 * x * (1 + tanh(k0 * x * (1 + k1 * x * x))));
                auto tmp = (static_cast<castT>(1)
                            + multiply<castT>(k1, multiply<castT>(castedVal, castedVal)));
                tmp      = multiply<castT>(k0, multiply<castT>(castedVal, tmp));
                tmp      = static_cast<castT>(1) + static_cast<castT>(tanh(tmp));
                tmp = multiply<castT>(static_cast<castT>(0.5f), multiply<castT>(castedVal, tmp));
                if(new_type == ActivationType::Geluscaling)
                    tmp = multiply<castT>(tmp, static_cast<castT>(args[0]));
                return static_cast<T>(tmp);
            }
            else if(new_type == ActivationType::Leakyrelu)
            {
                assert((args.size() == getAdditionalArgNum(activationType)));
                auto tmp = static_cast<castT>(val);
                tmp      = tmp > static_cast<castT>(0.f) ? tmp : multiply<castT>(tmp, args[0]);
                return (T)(tmp);
            }
            else if(new_type == ActivationType::Relu)
            {
                return (T)(std::max(0.f, static_cast<float>(val)));
            }
            else if(new_type == ActivationType::Sigmoid)
            {
                return static_cast<T>(1.f
                                      / (1.f + static_cast<castT>(exp(-static_cast<castT>(val)))));
            }
            else if(new_type == ActivationType::Tanh)
            {
                return multiply<T>(
                    tanh(multiply<castT>(static_cast<castT>(val), static_cast<castT>(args[0]))),
                    static_cast<castT>(args[1]));
            }
            else if(new_type == ActivationType::DGelu)
            {
                auto castedVal = static_cast<float>(val);
                auto k0        = 0.0535161f;
                auto k1        = 0.398942f;
                auto k2        = 0.0356774f;
                auto k3        = 0.797885f;
                // Original: x1 * x2 = (0.0535161x3 + 0.398942x) x cosh-2(0.0356774x3 + 0.797885x)
                // 0.5 * tanh(0.0356774x3 + 0.797885x) + (0.0535161x3 + 0.398942x) * (4/pow(exp(-(0.0356774 * pow(x, 3)+ 0.797885 * x)) + exp((0.0356774 * pow(x, 3)+ 0.797885 * x)), 2)) + 0.5
                // x1 = (0.0535161 * pow(x, 3) + 0.398942 * x)
                // xx = 0.0356774 * pow(x, 3)+ 0.797885 * x
                // x2 = 4/pow(math.exp(-xx) + math.exp(xx),2)
                // 0.5 * math.tanh(xx) + x1 * x2 + 0.5
                float pow3 = castedVal * castedVal * castedVal;
                float x1   = k0 * pow3 + k1 * castedVal;
                float xx   = k2 * pow3 + k3 * castedVal;
                float x2   = 4 / pow(exp(-xx) + exp(xx), 2);
                float tmp  = 0.5 * tanh(xx) + x1 * x2 + 0.5;
                return static_cast<T>(tmp);
            }
            else if(new_type == ActivationType::Silu)
            {
                auto castedVal = static_cast<castT>(val);
                return static_cast<T>(castedVal / (1.f + static_cast<castT>(exp(-castedVal))));
            }
            else if(new_type == ActivationType::Swish)
            {
                auto castedVal = static_cast<castT>(val);
                return static_cast<T>(castedVal
                                      / (1.f
                                         + static_cast<castT>(exp(-multiply<castT>(
                                             castedVal, static_cast<castT>(args[0]))))));
            }
            return val;
        }

        template <typename T>
        typename std::enable_if<std::is_same<double, T>::value || std::is_same<int32_t, T>::value,
                                T>::type
            Activation(ActivationType activationType,
                       T              val,
                       ActivationType activationType2,
                       std::vector<T> args)
        {
            const auto isForAll = activationType == ActivationType::All
                                  || activationType == ActivationType::Hipblaslt_all;
            auto new_type = isForAll ? activationType2 : activationType;
            if(new_type == ActivationType::Abs)
            {
                return static_cast<T>(abs(val));
            }
            else if(new_type == ActivationType::Clippedrelu)
            {
                if(val > args[0])
                    return static_cast<T>(std::min(val, args[1]));
                return static_cast<T>(std::min(static_cast<T>(0.0), args[1]));
            }
            else if(new_type == ActivationType::Relu)
            {
                return static_cast<T>(std::max(static_cast<T>(0.0), val));
            }
            else if(new_type == ActivationType::Leakyrelu)
            {
                assert((args.size() == getAdditionalArgNum(activationType)));
                val = val > 0 ? val : val * args[0];
                return val;
            }
            else if(new_type == ActivationType::DGelu)
            {
                throw std::runtime_error("Unsupported type dgelu.");
            }
            else if(new_type == ActivationType::DRelu)
            {
                throw std::runtime_error("Unsupported type drelu.");
            }
            return val;
        }

        template <typename T>
        typename std::enable_if<!std::is_same<Half, T>::value && !std::is_same<float, T>::value
                                    && !std::is_same<double, T>::value
                                    && !std::is_same<BFloat16, T>::value
                                    && !std::is_same<int32_t, T>::value,
                                T>::type
            Activation(ActivationType activationType,
                       T              val,
                       ActivationType activationType2,
                       std::vector<T> args)
        {
            return val;
        }

        // ReductionCPU (the bias gradient) reduces a 2-D tensor, or a 3-D one with a
        // single batch; other shapes are not supported.
        bool isBiasReductionShapeSupported(TensorDescriptor const& tensor)
        {
            return (tensor.dimensions() == 3 && tensor.sizes()[2] == 1) || tensor.dimensions() == 2;
        }

        template <
            typename Input,
            typename Accumulator,
            std::enable_if_t<
                std::is_same<Half, Input>::value || std::is_same<float, Input>::value
                    || std::is_same<double, Input>::value || std::is_same<BFloat16, Input>::value
                    || std::is_same<int32_t, Input>::value || std::is_same<int8_t, Input>::value
                    || std::is_same<Float8, Input>::value || std::is_same<BFloat8, Input>::value
                    || std::is_same<Float8_fnuz, Input>::value
                    || std::is_same<BFloat8_fnuz, Input>::value,
                bool>
            = true>
        std::string ReductionCPU(TensorDescriptor const&  biasTensor,
                                 TensorDescriptor const&  tensor,
                                 void const*              src,
                                 ContractionInputs const& inputs,
                                 const size_t&            elementsToValidate,
                                 size_t                   reducIdx)
        {
            size_t validationStride = 1;
            if(elementsToValidate > 0 && elementsToValidate < biasTensor.totalLogicalElements())
                validationStride
                    = NextPrime(biasTensor.totalAllocatedElements() / elementsToValidate);

            if((tensor.dimensions() != 2 && tensor.dimensions() != 3) || reducIdx > 1)
                return "Unsupported bias reduction dimensions";
            const size_t batches = tensor.dimensions() == 3 ? tensor.sizes()[2] : 1;
            const size_t length = tensor.sizes()[1 - reducIdx];
            if(biasTensor.dimensions() != 3 || biasTensor.sizes()[0] != length
               || biasTensor.sizes()[1] != 1 || biasTensor.sizes()[2] != batches)
                return "Bias reduction output shape does not match its source";
            if(batches > 1 && biasTensor.strides()[2] < length)
                return "Batched bias gradients require non-overlapping output vectors";

            Input const* srcTyped = (Input const*)src;
            omp_set_num_threads(MAX_OMP_THREADS);
#pragma omp parallel for
            for(size_t bNum = 0; bNum < biasTensor.totalLogicalElements();
                bNum += validationStride)
            {
                std::vector<size_t> biasCoord(biasTensor.dimensions());
                CoordNumbered(bNum, biasCoord.begin(), biasCoord.end(),
                              biasTensor.sizes().begin(), biasTensor.sizes().end());
                std::vector<size_t> coord(tensor.dimensions());
                coord[1 - reducIdx] = biasCoord[0];
                if(tensor.dimensions() == 3)
                    coord[2] = biasCoord[2];
                Accumulator sum = static_cast<Accumulator>(0);
                for(size_t i = 0; i < tensor.sizes()[reducIdx]; i++)
                {
                    coord[reducIdx] = i;
                    sum += static_cast<Accumulator>(srcTyped[tensor.index(coord)]);
                }
                SetValue<Accumulator>(biasTensor.dataType(), sum, const_cast<void*>(inputs.bias),
                                      biasTensor.index(biasCoord));
            }
            return "";
        }

        template <
            typename Input,
            typename Accumulator,
            std::enable_if_t<
                !std::is_same<Half, Input>::value && !std::is_same<float, Input>::value
                    && !std::is_same<double, Input>::value && !std::is_same<BFloat16, Input>::value
                    && !std::is_same<int32_t, Input>::value && !std::is_same<int8_t, Input>::value
                    && !std::is_same<Float8, Input>::value && !std::is_same<BFloat8, Input>::value
                    && !std::is_same<Float8_fnuz, Input>::value
                    && !std::is_same<BFloat8_fnuz, Input>::value,
                bool>
            = true>
        std::string ReductionCPU(TensorDescriptor const&  biasTensor,
                                 TensorDescriptor const&  tensor,
                                 void const*              src,
                                 ContractionInputs const& inputs,
                                 const size_t&            elementsToValidate,
                                 size_t                   reducIdx)
        {
            throw std::runtime_error("Unsupported input type.");
        }

#ifdef _WIN32
        template <typename Accumulator,
                  typename MathOpAccum,
                  typename Type,
                  typename ComputeInputType>
        inline Accumulator getElement(ContractionProblemGemm const& problem,
                                      Type const*                   ptr,
                                      const size_t                  idx,
                                      void const*                   scalePtr,
                                      const bool                    conjugate)
#else // _WIN32
        template <typename Accumulator,
                  typename MathOpAccum,
                  typename Type,
                  typename ComputeInputType,
                  std::enable_if_t<!std::is_same<Float6x32, Type>::value
                                       && !std::is_same<BFloat6x32, Type>::value
                                       && !std::is_same<Float4x2, Type>::value,
                                   bool>
                  = true>
        inline Accumulator getElement(ContractionProblemGemm const& problem,
                                      Type const*                   ptr,
                                      const size_t                  idx,
                                      void const*                   scalePtr,
                                      const bool                    conjugate)
#endif // _WIN32
        {
            // case I8/I32/I32, I8 be implicitly cast to int.
            constexpr bool needAccumCast
                = !std::is_same<Type, Accumulator>() && !std::is_same<Type, Int8>();
            using MultT = std::conditional_t<needAccumCast, Accumulator, Type>;

            constexpr bool needMathOpAccumCast = !std::is_same<Accumulator, MathOpAccum>();
            using MathOpMultT = std::conditional_t<needMathOpAccumCast, MathOpAccum, MultT>;

            Type val = Transform<Type>::Input(ptr[idx], conjugate);

            if constexpr(sizeof(Type) > sizeof(ComputeInputType))
            {
                ComputeInputType valCast;
                if(problem.useScaleAB() == "Scalar")
                {
                    Accumulator scale
                        = GetValue<Accumulator>(problem.alphaType(), scalePtr, 0, conjugate);
                    auto tmp = multiply<Accumulator>(val, scale);
                    valCast  = static_cast<ComputeInputType>(tmp);
                }
                else
                {
                    valCast = static_cast<ComputeInputType>(val);
                }
                return static_cast<Accumulator>(
                    static_cast<MultT>(static_cast<MathOpMultT>(valCast)));
            }

            return static_cast<Accumulator>(static_cast<MultT>(static_cast<MathOpMultT>(val)));
        }

#ifndef _WIN32
        template <typename Accumulator,
                  typename MathOpAccum,
                  typename Type,
                  typename ComputeInputType,
                  std::enable_if_t<std::is_same<Float6x32, Type>::value
                                       || std::is_same<BFloat6x32, Type>::value
                                       || std::is_same<Float4x2, Type>::value,
                                   bool>
                  = true>
        inline Accumulator getElement(ContractionProblemGemm const& problem,
                                      Type const*                   ptr,
                                      const size_t                  idx,
                                      void const*                   scalePtr,
                                      const bool                    conjugate)
        {
            size_t packIdx = idx / TypeInfo<Type>::Packing;
            size_t elemIdx = idx % TypeInfo<Type>::Packing;

            return static_cast<Accumulator>(ptr[packIdx].getElement(elemIdx));
        }
#endif // !_WIN32

        template <typename Inputs,
                  typename Accumulator,
                  typename MathOpAccum,
                  typename AType,
                  typename BType,
                  typename ComputeInputTypeA,
                  typename ComputeInputTypeB,
                  std::enable_if_t<(!std::is_same<Int8x4, AType>::value
                                    && !std::is_same<Int8x4, BType>::value),
                                   bool>
                  = true>
        Accumulator multiply(ContractionProblemGemm const& problem,
                             ContractionInputs const&      inputs,
                             AType const*                  aPtr,
                             BType const*                  bPtr,
                             const size_t                  aIdx,
                             const size_t                  bIdx,
                             const bool                    aConjugate,
                             const bool                    bConjugate)
        {

            auto aVal = getElement<Accumulator, MathOpAccum, AType, ComputeInputTypeA>(
                problem, aPtr, aIdx, inputs.scaleA, aConjugate);
            auto bVal = getElement<Accumulator, MathOpAccum, BType, ComputeInputTypeB>(
                problem, bPtr, bIdx, inputs.scaleB, bConjugate);

            return multiply<Accumulator>(aVal, bVal);
        }

        template <typename Inputs,
                  typename Accumulator,
                  typename MathOpAccum,
                  typename AType,
                  typename BType,
                  typename ComputeInputTypeA,
                  typename ComputeInputTypeB,
                  std::enable_if_t<std::is_same<Int8x4, AType>::value
                                       && std::is_same<Int8x4, BType>::value,
                                   bool>
                  = true>
        Accumulator multiply(ContractionProblemGemm const& problem,
                             ContractionInputs const&      inputs,
                             AType const*                  aPtr,
                             BType const*                  bPtr,
                             const size_t                  aIdx,
                             const size_t                  bIdx,
                             const bool                    aConjugate,
                             const bool                    bConjugate)
        {
            AType aVal = Transform<AType>::Input(aPtr[aIdx], aConjugate);
            BType bVal = Transform<BType>::Input(bPtr[bIdx], bConjugate);
            return multiply<Accumulator, MathOpAccum>(aVal, bVal);
        }


        std::pair<rocisa::DataType, rocisa::DataType>
            getAlphaBetaTypes(ContractionProblemGemm const& problem);

        uint64_t getInputContractionInputsTypeId(ContractionProblemGemm const& problem);

        // Fast-path epilogue type for Int8 A/B: the slow path's Accumulator for the
        // problem's TypedGemm_I8_* id (int32_t for int32 alpha/beta, float for float
        // alpha/beta; see SolveCPUTemplates). The K loop is int32_t for all of them.
        // None: not one of those type ids, so no fast-path instantiation.
        enum class Int8FastPathEpilogue
        {
            None,
            Int32,
            Float
        };

        Int8FastPathEpilogue getInt8FastPathEpilogue(ContractionProblemGemm const& problem)
        {
            switch(getInputContractionInputsTypeId(problem))
            {
            case TypedGemm_I8_I8_I32::TypeId():
            case TypedGemm_I8_I32_I32::TypeId():
                return Int8FastPathEpilogue::Int32;
            case TypedGemm_I8_I32_S::TypeId():
            case TypedGemm_I8_I8_S::TypeId():
            case TypedGemm_I8_H_S::TypeId():
            case TypedGemm_I8_B_S::TypeId():
                return Int8FastPathEpilogue::Float;
            default:
                return Int8FastPathEpilogue::None;
            }
        }

        // Float8/BFloat8 (OCP or fnuz) C/D: the fast path accepts exactly the slow path's
        // type ids with such an output: Float8/BFloat8 A and B (any mix, MAC on the stored
        // types) with a C/D of the same family, and Float8 x Half in either order (MAC on
        // Half or on Float8) with a Float8 C/D. All of them have float alpha/beta and a
        // float accumulator (SolveCPUTemplates), as solveCPUFast<float> does.
        bool isFloat8OutputFastPathTypeId(ContractionProblemGemm const& problem)
        {
            switch(getInputContractionInputsTypeId(problem))
            {
            case TypedGemm_F8_F8_S::TypeId():
            case TypedGemm_F8_B8_S::TypeId():
            case TypedGemm_B8_F8_S::TypeId():
            case TypedGemm_B8_B8_S::TypeId():
            case TypedGemm_F8B8_F8_S::TypeId():
            case TypedGemm_F8B8_B8_S::TypeId():
            case TypedGemm_B8F8_F8_S::TypeId():
            case TypedGemm_B8F8_B8_S::TypeId():
            case TypedGemm_HF8_H_FP8_S::TypeId():
            case TypedGemm_F8H_H_FP8_S::TypeId():
            case TypedGemm_HF8_FP8_FP8_S::TypeId():
            case TypedGemm_F8H_FP8_FP8_S::TypeId():
            case TypedGemm_F8N_F8N_S::TypeId():
            case TypedGemm_F8N_B8N_S::TypeId():
            case TypedGemm_B8N_F8N_S::TypeId():
            case TypedGemm_B8N_B8N_S::TypeId():
            case TypedGemm_F8B8N_F8N_S::TypeId():
            case TypedGemm_F8B8N_B8N_S::TypeId():
            case TypedGemm_B8F8N_F8N_S::TypeId():
            case TypedGemm_B8F8N_B8N_S::TypeId():
            case TypedGemm_HF8N_H_FP8_S::TypeId():
            case TypedGemm_F8NH_H_FP8_S::TypeId():
            case TypedGemm_HF8N_FP8_FP8_S::TypeId():
            case TypedGemm_F8NH_FP8_FP8_S::TypeId():
                return true;
            default:
                return false;
            }
        }

        // ComplexFloat/ComplexDouble A, B, C or D: the fast path accepts exactly the
        // slow path's complex type ids, C_C_C and Z_Z_Z (every tensor, alpha/beta and
        // the MAC in that type; solveCPUFast<std::complex<...>>).
        bool isComplexFastPathTypeId(ContractionProblemGemm const& problem)
        {
            switch(getInputContractionInputsTypeId(problem))
            {
            case TypedGemm_C_C_C::TypeId():
            case TypedGemm_Z_Z_Z::TypeId():
                return true;
            default:
                return false;
            }
        }

        bool isFastPathEligible(ContractionProblemGemm const& problem, std::string* rejectionReason)
        {
            if(rejectionReason)
                rejectionReason->clear();
            auto rejectFast = [rejectionReason](const char* reason) {
                if(rejectionReason)
                    *rejectionReason = reason;
                return false;
            };

            // Check before type-id classification, which throws for mismatched
            // alpha/beta types with useE. Preserve the slow path's error behavior.
            if(problem.useE())
            {
                auto [alphaType, betaType] = getAlphaBetaTypes(problem);
                if(alphaType != betaType)
                    return rejectFast("E output requires matching alpha and beta types");
            }

            const bool isInt8Input = problem.a().dataType() == rocisa::DataType::Int8
                                     || problem.b().dataType() == rocisa::DataType::Int8;

            auto isSupportedFloatingType = [](rocisa::DataType t) {
                return t == rocisa::DataType::Float || t == rocisa::DataType::Double
                       || t == rocisa::DataType::Half || t == rocisa::DataType::BFloat16;
            };

            auto isFloat8Type = [](rocisa::DataType t) {
                return t == rocisa::DataType::Float8 || t == rocisa::DataType::BFloat8
                       || t == rocisa::DataType::Float8_fnuz
                       || t == rocisa::DataType::BFloat8_fnuz;
            };

            auto isComplexType = [](rocisa::DataType t) {
                return t == rocisa::DataType::ComplexFloat || t == rocisa::DataType::ComplexDouble;
            };

            auto isSupportedOutputType = [&](rocisa::DataType t) {
                return isSupportedFloatingType(t) || isFloat8Type(t) || isComplexType(t)
                       || (isInt8Input
                           && (t == rocisa::DataType::Int8 || t == rocisa::DataType::Int32));
            };

            auto isSupportedInputType = [&](rocisa::DataType t) {
                if(isSupportedFloatingType(t) || isComplexType(t) || t == rocisa::DataType::Int8)
                    return true;
                if(isFloat8Type(t))
                    return true;
#ifndef _WIN32
                if(t == rocisa::DataType::Float4)
                    return true;
#endif
                return false;
            };

            // Scalar scaling precedes Half-to-Float8 narrowing in the GPU and
            // slow reference. The fast shadow buffer narrows first, so use the
            // slow path for every output type. Vector scales remain eligible.
            if(problem.useScaleAB() == "Scalar"
               && ((problem.a().dataType() == rocisa::DataType::Half
                    && isFloat8Type(problem.computeInputTypeA()))
                   || (problem.b().dataType() == rocisa::DataType::Half
                       && isFloat8Type(problem.computeInputTypeB()))))
            {
                return rejectFast(
                    "Scalar scaling before Half-to-Float8 input narrowing requires the slow path");
            }

            // Float8 outputs must also form a type id supported by the slow reference.
            const bool isFloat8Output = isFloat8Type(problem.c().dataType())
                                       || isFloat8Type(problem.d().dataType());

            // Complex tensors must also form a type id supported by the slow reference.
            const bool isComplex
                = isComplexType(problem.a().dataType()) || isComplexType(problem.b().dataType())
                  || isComplexType(problem.c().dataType()) || isComplexType(problem.d().dataType());

            if(isComplex && problem.outputAmaxD())
                return rejectFast("AMAX-D output is not supported for complex inputs");

            if(!isSupportedInputType(problem.a().dataType())
               || !isSupportedInputType(problem.b().dataType())
               || !isSupportedOutputType(problem.c().dataType())
               || !isSupportedOutputType(problem.d().dataType()))
            {
                std::string detail = "unsupported tensor types"
                                     " A="
                                     + TensileLite::ToString(problem.a().dataType())
                                     + " B=" + TensileLite::ToString(problem.b().dataType())
                                     + " C=" + TensileLite::ToString(problem.c().dataType())
                                     + " D=" + TensileLite::ToString(problem.d().dataType());
                return rejectFast(detail.c_str());
            }

            // Individual types must also form one of the slow reference's six Int8 ids.
            if(isInt8Input && getInt8FastPathEpilogue(problem) == Int8FastPathEpilogue::None)
                return rejectFast("the Int8 storage, compute and epilogue type combination is not supported");

            constexpr size_t FAST_BLOCK_K = 8;
            size_t mxBlockA    = problem.mxBlockA();
            size_t mxBlockB    = problem.mxBlockB();

#ifndef _WIN32
            if(isMXFP4Problem(problem) && problem.a().dataType() != problem.b().dataType())
                return rejectFast("MXFP4 requires matching A and B storage types");
#endif

            if(mxBlockA > 0 || mxBlockB > 0)
            {
                // MX block scaling needs a real floating-point MAC type (solveCPUFast).
                if(isInt8Input)
                    return rejectFast("MX scaling is not supported for Int8 inputs");
                if(isComplex)
                    return rejectFast("MX scaling is not supported for complex inputs");

                // One-sided MX (only A or only B scaled) is not supported. The
                // slow path's columnMajorGemm reference also rejects this case,
                // so the two paths agree on what "MX" means.
                if((mxBlockA > 0) != (mxBlockB > 0))
                    return rejectFast("MX scaling must be enabled for both A and B");

                if(mxBlockA > 0 && mxBlockA % FAST_BLOCK_K != 0)
                    return rejectFast("mxBlockA must be a multiple of the 8-element K tile");
                if(mxBlockB > 0 && mxBlockB % FAST_BLOCK_K != 0)
                    return rejectFast("mxBlockB must be a multiple of the 8-element K tile");

                // The fast path reinterprets the scale tensors as E8 (UE8M0)
                // unconditionally (see solveGemmMXFastPath). Non-E8 scale
                // formats (E5M3 / Float8-E4M3) would be misdecoded as e8m0
                // exponents (e.g. byte 0xFF -> NaN), so defer to the slow path,
                // which decodes each scale via mxScaleElementAsFloat().
                if(mxBlockA > 0 && problem.mxsa().dataType() != rocisa::DataType::E8)
                    return rejectFast("MX scales for A must use E8 storage");
                if(mxBlockB > 0 && problem.mxsb().dataType() != rocisa::DataType::E8)
                    return rejectFast("MX scales for B must use E8 storage");
            }

            if(problem.boundIndices().size() >= 1)
            {
                if(problem.boundIndices()[0].aMirror || problem.boundIndices()[0].bMirror)
                    return rejectFast("mirrored bound indices are not supported");
            }

            // The tiled solver iterates only batchIndices()[0].
            if(problem.batchIndices().size() != 1)
            {
                return rejectFast("exactly one batch index is required");
            }

            // The bias gradient is reduced by ReductionCPU on both paths. For a source
            // shape it does not support, the slow path reports the reduction error.
            if(problem.useGradient() && problem.useBias())
            {
                auto src = problem.biasSrc();
                if((src == ContractionProblemGemm::A || src == ContractionProblemGemm::B
                    || src == ContractionProblemGemm::D)
                   && !isBiasReductionShapeSupported(problem.tensor(src)))
                    return rejectFast(
                        "bias-gradient reduction requires a 2-D tensor or a single batch");
            }

            if(!problem.highPrecisionAccumulate()
               && (problem.outputAmaxD() || (problem.useGradient() && problem.useBias())))
            {
                const auto typeId = getInputContractionInputsTypeId(problem);
                if(typeId == TypedGemm_H_H_H::TypeId() || typeId == TypedGemm_B_B_S::TypeId())
                {
                    // The slow epilogue rounds to Half or BFloat16; the fast epilogue uses float.
                    if(problem.outputAmaxD())
                        return rejectFast("Half/BFloat16 AMAX-D without high-precision "
                                          "accumulation requires the slow path");
                    return rejectFast("Half/BFloat16 bias-gradient reductions without "
                                      "high-precision accumulation require the slow path");
                }
            }

            if(isFloat8Output && !isFloat8OutputFastPathTypeId(problem))
            {
                return rejectFast(
                    "the Float8 output and compute-input type combination is not supported");
            }

            if(isComplex && !isComplexFastPathTypeId(problem))
            {
                return rejectFast(
                    "the complex storage and compute type combination is not supported");
            }

            // The slow path reads complex bias, ScaleAB, scaleAlphaVec and gate
            // residual values as zero (GetValue has no complex case) and leaves complex
            // values unchanged by activation. The complex fast path does not take these
            // inputs, so such problems stay on the slow path.
            if(isComplex
               && (problem.useBias() || problem.useScaleAB() == "Scalar"
                   || problem.useScaleAB() == "Vector" || problem.useScaleAlphaVec()
                   || problem.activationType() != ActivationType::None
                   || problem.useGateResidual()))
            {
                return rejectFast("complex bias, scaling, activation and gate-residual epilogues "
                                  "are not supported");
            }

            if(problem.useScaleCD())
            {
                return rejectFast("ScaleCD is not supported by the fast path");
            }

            if(problem.boundIndices().size() != 1 || problem.freeIndicesA().size() != 1
               || problem.freeIndicesB().size() != 1)
            {
                return rejectFast(
                    "exactly one bound index and one free index per input are required");
            }

            // Layout validation — index accesses are safe because the
            // index-structure check above verified exactly 1 element in each.
            size_t indexMA = problem.freeIndicesA()[0].i;
            size_t indexKA = problem.boundIndices()[0].a;
            size_t indexNB = problem.freeIndicesB()[0].i;
            size_t indexKB = problem.boundIndices()[0].b;
            size_t indexMD = problem.freeIndicesA()[0].d;
            size_t indexND = problem.freeIndicesB()[0].d;

            // The tiled epilogue constructs D coordinates in M, N, batch order.
            if(indexMD != 0 || indexND != 1)
            {
                return rejectFast("output_index_order");
            }

            size_t strideMA = problem.a().strides()[indexMA];
            size_t strideKA = problem.a().strides()[indexKA];
            size_t strideNB = problem.b().strides()[indexNB];
            size_t strideKB = problem.b().strides()[indexKB];

            bool isPackedA = (strideMA == 1 || strideKA == 1);
            bool isPackedB = (strideNB == 1 || strideKB == 1);
            bool isPackedD = (problem.d().strides()[indexMD] == 1);
            if(!isPackedA || !isPackedB || !isPackedD)
            {
                return rejectFast(
                    "A, B and D need unit stride along their fast-path packed dimensions");
            }

            return true;
        }

        template <size_t BLOCK_M, size_t BLOCK_K, typename MacT>
        TENSILELITE_CPU_REF_FORCE_INLINE void loadFastPathATile(const MacT* curBatchA,
                                                                MacT*       aReg,
                                                                size_t      m0,
                                                                size_t      k0,
                                                                size_t      sizeM,
                                                                size_t      sizeK,
                                                                size_t      strideMA,
                                                                size_t      strideKA)
        {
            for(size_t km = 0; km < BLOCK_K; ++km)
            {
                for(size_t mm = 0; mm < BLOCK_M; ++mm)
                {
                    size_t global_k = k0 + km;
                    size_t global_m = m0 + mm;
                    if(global_k < sizeK && global_m < sizeM)
                    {
                        auto offset = global_m * strideMA + global_k * strideKA;
                        aReg[km * BLOCK_M + mm] = curBatchA[offset];
                    }
                    else
                    {
                        aReg[km * BLOCK_M + mm] = MacT(0);
                    }
                }
            }
        }

        template <size_t BLOCK_K, size_t BLOCK_N, typename MacT>
        TENSILELITE_CPU_REF_FORCE_INLINE void loadFastPathBTile(const MacT* curBatchB,
                                                                MacT*       bReg,
                                                                size_t      n0,
                                                                size_t      k0,
                                                                size_t      sizeN,
                                                                size_t      sizeK,
                                                                size_t      strideNB,
                                                                size_t      strideKB)
        {
            for(size_t kn = 0; kn < BLOCK_K; ++kn)
            {
                for(size_t nn = 0; nn < BLOCK_N; ++nn)
                {
                    size_t global_k = k0 + kn;
                    size_t global_n = n0 + nn;
                    if(global_k < sizeK && global_n < sizeN)
                    {
                        bReg[kn * BLOCK_N + nn]
                            = curBatchB[global_n * strideNB + global_k * strideKB];
                    }
                    else
                    {
                        bReg[kn * BLOCK_N + nn] = MacT(0);
                    }
                }
            }
        }

        template <size_t BLOCK_M,
                  size_t BLOCK_N,
                  size_t BLOCK_K,
                  typename OperandMathOpT,
                  typename MacT>
        TENSILELITE_CPU_REF_FORCE_INLINE void innerFastPathReduction(const MacT* A,
                                                                     const MacT* B,
                                                                     MacT*       C)
        {
            for(size_t k_i = 0; k_i < BLOCK_K; ++k_i)
            {
                for(size_t m_i = 0; m_i < BLOCK_M; ++m_i)
                {
                    for(size_t n_i = 0; n_i < BLOCK_N; ++n_i)
                    {
                        auto b_index = k_i * BLOCK_N + n_i;
                        auto a_index = k_i * BLOCK_M + m_i;
                        auto c_index = m_i * BLOCK_N + n_i;
                        MacT valB    = B[b_index];
                        MacT valA    = A[a_index];
                        const MacT a = static_cast<MacT>(static_cast<OperandMathOpT>(valA));
                        const MacT b = static_cast<MacT>(static_cast<OperandMathOpT>(valB));
                        if constexpr(std::is_same_v<MacT, int32_t>)
                        {
                            // Int8 dot products wrap in the GPU's 32-bit accumulator.
                            // Unsigned arithmetic avoids signed overflow; memcpy preserves
                            // the signed interpretation without an out-of-range cast.
                            const uint32_t sum = static_cast<uint32_t>(C[c_index])
                                                 + static_cast<uint32_t>(a)
                                                       * static_cast<uint32_t>(b);
                            std::memcpy(&C[c_index], &sum, sizeof(sum));
                        }
                        else
                            C[c_index] += a * b;
                    }
                }
            }
        }

        template <size_t BLOCK_M, size_t BLOCK_N, typename MacT>
        TENSILELITE_CPU_REF_FORCE_INLINE void accumulateMXScaledTile(
            MacT*       cReg,
            const MacT* tilePartial,
            size_t       m0,
            size_t       n0,
            size_t       sizeM,
            size_t       sizeN,
            const E8*    mxsaBatch,
            const E8*    mxsbBatch,
            size_t       mxsaI,
            size_t       mxsbI,
            size_t       mxBlockA,
            size_t       mxBlockB,
            size_t       mxBlockFreeA,
            size_t       mxBlockFreeB,
            size_t       strideMxsaM,
            size_t       strideMxsaBlk,
            size_t       strideMxsbN,
            size_t       strideMxsbBlk)
        {
            for(size_t mm = 0; mm < BLOCK_M; ++mm)
            {
                size_t global_m = m0 + mm;
                if(global_m >= sizeM)
                    continue;

                // mxBlockFreeA consecutive rows share a scale; 1 (the 1xmxBlockA
                // layout) makes this divide the identity.
                MacT sa = (mxBlockA > 0 && mxsaBatch)
                    ? static_cast<MacT>(static_cast<float>(
                          mxsaBatch[(global_m / mxBlockFreeA) * strideMxsaM
                                    + mxsaI * strideMxsaBlk]))
                    : MacT(1);

                for(size_t nn = 0; nn < BLOCK_N; ++nn)
                {
                    size_t global_n = n0 + nn;
                    if(global_n >= sizeN)
                        continue;

                    MacT sb = (mxBlockB > 0 && mxsbBatch)
                        ? static_cast<MacT>(static_cast<float>(
                              mxsbBatch[(global_n / mxBlockFreeB) * strideMxsbN
                                        + mxsbI * strideMxsbBlk]))
                        : MacT(1);

                    cReg[mm * BLOCK_N + nn]
                        += tilePartial[mm * BLOCK_N + nn] * sa * sb;
                }
            }
        }

        // Fast-path write-back with the slow path's output cast, SaturateCast<DstType>
        // (Int8 output: round half to even from float, then clamp to [-128, 127];
        // Float8/BFloat8 output: the type's conversion, round to nearest even and
        // saturate to the largest finite value).
        template <typename AccumT, typename DstType>
        void storeSaturateCast(void*                      dst,
                               const std::vector<AccumT>& buffer,
                               TensorDescriptor const&    d)
        {
            DstType* dPtr = static_cast<DstType*>(dst);
            // Fast eligibility requires D dimensions in M, N, batch order.
            // Convert logical elements only, leaving stride padding untouched.
            for(size_t b = 0; b < d.sizes()[2]; ++b)
            {
                for(size_t n = 0; n < d.sizes()[1]; ++n)
                {
                    size_t column = b * d.strides()[2] + n * d.strides()[1];
                    for(size_t m = 0; m < d.sizes()[0]; ++m)
                    {
                        size_t i = column + m * d.strides()[0];
                        dPtr[i]  = SaturateCast<DstType>(buffer[i]);
                    }
                }
            }
        }

        // Shared bias gradient (useGradient with useBias) on both paths:
        // ReductionCPU, in the epilogue type AccumT, of D (the workspace ws: the
        // epilogue values before gate residual, at D's offsets) or of A or B as stored.
        // Non-HPA H_H_H and B_B_S bias gradients stay on the slow path to preserve
        // their Half and BFloat16 accumulation rounding.
        template <typename AccumT>
        void reduceBiasGradient(ContractionProblemGemm const& problem,
                                ContractionInputs const&      inputs,
                                AccumT const*                 ws,
                                size_t                        elementsToValidate)
        {
            auto const& biasTensor = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);

            auto reduceInput
                = [&](TensorDescriptor const& tensor, void const* src, size_t reducIdx) {
                      switch(tensor.dataType())
                      {
                      case rocisa::DataType::Float:
                          return ReductionCPU<float, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Double:
                          return ReductionCPU<double, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Half:
                          return ReductionCPU<Half, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::BFloat16:
                          return ReductionCPU<BFloat16, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Int32:
                          return ReductionCPU<int32_t, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Int8:
                          return ReductionCPU<int8_t, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Float8:
                          return ReductionCPU<Float8, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::BFloat8:
                          return ReductionCPU<BFloat8, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::Float8_fnuz:
                          return ReductionCPU<Float8_fnuz, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      case rocisa::DataType::BFloat8_fnuz:
                          return ReductionCPU<BFloat8_fnuz, AccumT>(
                              biasTensor, tensor, src, inputs, elementsToValidate, reducIdx);
                      default:
                          // As the slow path's ReductionCPU for other input types.
                          throw std::runtime_error("Unsupported input type.");
                      }
                  };

            std::string msg;
            switch(problem.biasSrc())
            {
            case ContractionProblemGemm::D:
                msg = ReductionCPU<AccumT, AccumT>(
                    biasTensor, problem.d(), ws, inputs, elementsToValidate, 1);
                break;
            case ContractionProblemGemm::A:
                msg = reduceInput(problem.a(), inputs.a, problem.transA() ? 0 : 1);
                break;
            case ContractionProblemGemm::B:
                msg = reduceInput(problem.b(), inputs.b, problem.transB() ? 1 : 0);
                break;
            default:
                throw std::runtime_error("Unsupported bias reduction source "
                                         + std::to_string(problem.biasSrc()) + ".");
            }
            if(!msg.empty())
                throw std::runtime_error(msg);
        }

        // Solve GEMM problems using efficient tiled CPU code.
        // This function assumes the problem is eligible for the fast path — callers
        // must check isFastPathEligible() first.
        // AccumT: epilogue type (float, double, int32_t for Int8 inputs with int32
        // alpha, or std::complex<float/double> for the complex C_C_C/Z_Z_Z types).
        // Alpha, beta, the ScaleAB and scaleAlphaVec scales, C, bias, activation and
        // gate residual are applied in it, and D is written back from it.
        // With useE, E receives the value before activation (after bias), converted
        // to E's type by SetValue as in the slow path.
        // Gradient (useGradient), as in the slow path: no bias is added and E is not
        // written; with activation, the value is multiplied by the activation of E
        // (read in AccumT; zero without useE). With bias, the bias gradient is reduced
        // afterwards (reduceBiasGradient; elementsToValidate as in the slow path).
        // OperandMathOpT: per-operand math type used immediately before multiply.
        // XFloat32, for example, truncates float operands to a 10-bit mantissa.
        // Default matches AccumT; when it also matches MacT the operand cast is a no-op.
        // MacT: K-loop multiply-accumulate type. The A/B shadow copies, the tile
        // registers and the K-loop sums (including the MX block scaling) are in it;
        // each finished sum is converted to AccumT once, before the epilogue.
        // Default matches AccumT, making that conversion a no-op. An integer MacT
        // (int32_t, Int8 inputs) sums modulo 2^32 with a signed result. The epilogue
        // then follows the slow path's operation order (see slowPathEpilogueOrder below).
        template <typename AccumT = float, typename OperandMathOpT = AccumT, typename MacT = AccumT>
        void solveCPUFast(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          size_t                        elementsToValidate)
        {
            if(!isFastPathEligible(problem))
            {
                throw std::runtime_error(
                    "solveCPUFast called on an ineligible problem. "
                    "Callers must check isFastPathEligible() first.");
            }

            // Int8 inputs (integer MacT): the epilogue applies alpha, the ScaleAB
            // scales, scaleAlphaVec, beta * C, bias, activation and the output cast in
            // the slow path's order and types (ReferenceSolution<...>::SolveCPU), so D
            // preserves its rounding after the K sum, including round-half-to-even ties
            // of the Int8 output cast. The fast reduction and corrected slow
            // float-alpha reduction use modulo 2^32 with a signed Int32 result,
            // converted once to the epilogue type. Other types keep the folded order.
            constexpr bool slowPathEpilogueOrder = std::is_integral_v<MacT>;

            // MX block scaling is real floating-point only; isFastPathEligible rejects
            // MX with Int8 or complex inputs, and the MX branch below is not compiled
            // for them.
            constexpr bool macSupportsMX = std::is_floating_point_v<MacT>;
            if(!macSupportsMX && (problem.mxBlockA() > 0 || problem.mxBlockB() > 0))
            {
                throw std::runtime_error("solveCPUFast: MX block scaling needs a "
                                         "floating-point MAC type.");
            }

            bool                doActivation = false;
            std::vector<AccumT> actArgs;
            if(problem.activationType() != ActivationType::None)
            {
                doActivation = true;
                for(int i = 0; i < inputs.activationArgs.size(); i++)
                {
                    actArgs.push_back(constVariantCast<AccumT>(inputs.activationArgs[i]));
                }
            }

            size_t indexMA = problem.freeIndicesA()[0].i;
            size_t indexKA = problem.boundIndices()[0].a;
            size_t indexNB = problem.freeIndicesB()[0].i;
            size_t indexKB = problem.boundIndices()[0].b;

            size_t strideMA = problem.a().strides()[indexMA];
            size_t strideKA = problem.a().strides()[indexKA];
            size_t strideNB = problem.b().strides()[indexNB];
            size_t strideKB = problem.b().strides()[indexKB];

            size_t indexND  = problem.freeIndicesB()[0].d;
            size_t strideND = problem.d().strides()[indexND];
            size_t strideMC = problem.c().strides()[problem.freeIndicesA()[0].c];
            size_t strideNC = problem.c().strides()[problem.freeIndicesB()[0].c];

            size_t strideBatchA = problem.a().strides()[problem.batchIndices()[0].a];
            size_t strideBatchB = problem.b().strides()[problem.batchIndices()[0].b];
            size_t strideBatchC = problem.c().strides()[problem.batchIndices()[0].c];
            size_t strideBatchD = problem.d().strides()[problem.batchIndices()[0].d];

            size_t sizeBatch = problem.batchSize(0);
            size_t sizeK     = problem.boundSize(0);
            size_t sizeM     = problem.freeSizeA(0);
            size_t sizeN     = problem.freeSizeB(0);

            bool useScaleAlphaVec  = problem.useScaleAlphaVec();
            bool deviceScalarAlpha = problem.getParams().deviceScalarAlpha();
            int  factorDim         = problem.getParams().factorDim(); // 0 = Row(M), 1 = Col(N)

            const AccumT effectiveAlpha
                = deviceScalarAlpha
                      ? GetValue<AccumT>(problem.alphaType(), inputs.scaleAlphaVec, 0, false)
                      : constVariantCast<AccumT>(inputs.alpha);
            const bool doContraction = effectiveAlpha != AccumT(0);
            const AccumT beta          = constVariantCast<AccumT>(inputs.beta);
            const bool   useC          = beta != AccumT(0);

            ShadowBuffer<AccumT> shadowAlphaVec;
            if(useScaleAlphaVec && !deviceScalarAlpha)
            {
                size_t vecLen = (factorDim == 0) ? problem.freeSizeA(0) : problem.freeSizeB(0);
                shadowAlphaVec
                    = ShadowBuffer<AccumT>(inputs.scaleAlphaVec, problem.alphaType(), vecLen);
            }

            // 4. Shadow copies: A and B in MacT, everything else in AccumT.
            //
            // For A and B, also pass the compute-input type so the shadow is
            // pre-quantized to mirror the GPU MFMA / slow-path semantics when
            // storage is wider than the MAC input (e.g. Half storage with F8
            // compute-input). C/D never have a separate MAC-input type.
            // Complex A and B are conjugated in the shadow when the problem has a
            // TensorOp::ComplexConjugate on them, as the slow path reads them.
            auto hasConjugateOp = [](TensorOps const& ops) {
                return std::any_of(ops.begin(), ops.end(), [](TensorOp const& op) {
                    return op.type == TensorOp::Type::ComplexConjugate;
                });
            };
            std::optional<ShadowBuffer<MacT>> shadowA;
            std::optional<ShadowBuffer<MacT>> shadowB;
            if(doContraction)
            {
                shadowA.emplace(inputs.a,
                                problem.a().dataType(),
                                problem.a().totalAllocatedElements(),
                                problem.computeInputTypeA(),
                                hasConjugateOp(problem.aOps()));
                shadowB.emplace(inputs.b,
                                problem.b().dataType(),
                                problem.b().totalAllocatedElements(),
                                problem.computeInputTypeB(),
                                hasConjugateOp(problem.bOps()));
            }
            ShadowBuffer<AccumT> shadowC;
            if(useC)
            {
                shadowC = ShadowBuffer<AccumT>(
                    inputs.c, problem.c().dataType(), problem.c().totalAllocatedElements());
            }

            std::vector<AccumT> shadowD;
            AccumT*             ptrD = nullptr;
            if(problem.d().dataType() == rocisa::DataType::Float
               && std::is_same_v<AccumT, float>)
            {
                ptrD = static_cast<AccumT*>(inputs.d);
            }
            else if(problem.d().dataType() == rocisa::DataType::Double
                    && std::is_same_v<AccumT, double>)
            {
                ptrD = static_cast<AccumT*>(inputs.d);
            }
            else if(problem.d().dataType() == rocisa::DataType::Int32
                    && std::is_same_v<AccumT, int32_t>)
            {
                ptrD = static_cast<AccumT*>(inputs.d);
            }
            else if(TypeInfo<AccumT>::IsComplex && problem.d().dataType() == TypeInfo<AccumT>::Enum)
            {
                ptrD = static_cast<AccumT*>(inputs.d);
            }
            else
            {
                shadowD.resize(problem.d().totalAllocatedElements());
                ptrD = shadowD.data();
            }

            // Bias gradient from D: the epilogue values before gate residual, at D's
            // offsets (the slow path's workspace), reduced after the GEMM.
            const bool biasGradientFromD = problem.useGradient() && problem.useBias()
                                           && problem.biasSrc() == ContractionProblemGemm::D;
            std::vector<AccumT> biasGradientWs;
            if(biasGradientFromD)
                biasGradientWs.resize(problem.d().totalAllocatedElements());

            enum class ScaleABMode { None, Scalar, Vector };
            ScaleABMode          scaleABMode = ScaleABMode::None;
            ShadowBuffer<AccumT> shadowScaleA, shadowScaleB;
            AccumT               scaleABScalar = AccumT(1); // pre-multiplied scalar for Scalar mode
            AccumT               scaleAScalar  = AccumT(1); // Scalar mode, slowPathEpilogueOrder
            AccumT               scaleBScalar  = AccumT(1);
            {
                std::string useScaleAB = problem.useScaleAB();
                if(useScaleAB == "Vector")
                {
                    scaleABMode  = ScaleABMode::Vector;
                    shadowScaleA = ShadowBuffer<AccumT>(inputs.scaleA, problem.alphaType(), sizeM);
                    shadowScaleB = ShadowBuffer<AccumT>(inputs.scaleB, problem.alphaType(), sizeN);
                }
                else if(useScaleAB == "Scalar")
                {
                    scaleABMode = ScaleABMode::Scalar;
                    ShadowBuffer<AccumT> tmpA(inputs.scaleA, problem.alphaType(), 1);
                    ShadowBuffer<AccumT> tmpB(inputs.scaleB, problem.alphaType(), 1);
                    scaleAScalar = tmpA[0];
                    scaleBScalar = tmpB[0];
                    if constexpr(!slowPathEpilogueOrder)
                        scaleABScalar = scaleAScalar * scaleBScalar;
                }
            }

            // MX block-scaling metadata (FP4 with MX)
            size_t         mxBlockA    = problem.mxBlockA();
            size_t         mxBlockB    = problem.mxBlockB();
            // Free-dimension extent of one scaling tile. Never 0 (setMXScaleA/B
            // clamp), but guard anyway since these are divisors.
            size_t         mxBlockFreeA = std::max<size_t>(1, problem.mxBlockFreeA());
            size_t         mxBlockFreeB = std::max<size_t>(1, problem.mxBlockFreeB());
            bool           hasMX       = (mxBlockA > 0) || (mxBlockB > 0);
            const E8* mxsaPtr
                = (mxBlockA > 0) ? static_cast<const E8*>(inputs.mxsa) : nullptr;
            const E8* mxsbPtr
                = (mxBlockB > 0) ? static_cast<const E8*>(inputs.mxsb) : nullptr;
            size_t strideMxsaM = 0, strideMxsaBlk = 0;
            size_t strideMxsbN = 0, strideMxsbBlk = 0;
            size_t strideBatchMxsa = 0, strideBatchMxsb = 0;
            if(hasMX)
            {
                if(mxBlockA > 0)
                {
                    strideMxsaM   = problem.mxsa().strides()[indexMA];
                    strideMxsaBlk = problem.mxsa().strides()[indexKA];
                    strideBatchMxsa
                        = problem.mxsa().strides()[problem.batchIndices()[0].a];
                }
                if(mxBlockB > 0)
                {
                    strideMxsbN   = problem.mxsb().strides()[indexNB];
                    strideMxsbBlk = problem.mxsb().strides()[indexKB];
                    strideBatchMxsb
                        = problem.mxsb().strides()[problem.batchIndices()[0].b];
                }
            }

            constexpr size_t BLOCK_M = 32;
            constexpr size_t BLOCK_N = 32;
            constexpr size_t BLOCK_K = 8;

            auto nTiles = (sizeN / BLOCK_N + (sizeN % BLOCK_N != 0));
            auto mTiles = (sizeM / BLOCK_M + (sizeM % BLOCK_M != 0));
            auto kTiles = (sizeK / BLOCK_K + (sizeK % BLOCK_K != 0));

            // Each worker owns one maximum; merge after the parallel region.
            std::vector<AccumT> threadAmaxD;
            if(problem.outputAmaxD())
                threadAmaxD.resize(omp_get_max_threads(), AccumT(0));

// Perform the contraction.
// Parallelize over the 3 non-reduction dimensions: batch, M, and N.
// Each thread computes a BLOCK_M x BLOCK_N tile.
#pragma omp parallel for collapse(3)
            for(size_t b = 0; b < sizeBatch; ++b)
            {
                const MacT*   curBatchA
                    = doContraction ? shadowA->data() + (b * strideBatchA) : nullptr;
                const MacT*   curBatchB
                    = doContraction ? shadowB->data() + (b * strideBatchB) : nullptr;
                const AccumT* curBatchC = useC ? shadowC.data() + (b * strideBatchC) : nullptr;
                AccumT*       curBatchD = ptrD + (b * strideBatchD);
                AccumT*       curBatchWs
                    = biasGradientFromD ? biasGradientWs.data() + (b * strideBatchD) : nullptr;

                const E8* mxsaBatch
                    = mxsaPtr ? mxsaPtr + b * strideBatchMxsa : nullptr;
                const E8* mxsbBatch
                    = mxsbPtr ? mxsbPtr + b * strideBatchMxsb : nullptr;

                for(size_t m = 0; m < mTiles; ++m)
                {
                    auto m0 = m * BLOCK_M;
                    for(size_t n = 0; n < nTiles; ++n)
                    {
                        auto n0 = n * BLOCK_N;

                        std::array<MacT, BLOCK_M * BLOCK_K> aReg = {0};
                        std::array<MacT, BLOCK_K * BLOCK_N> bReg = {0};
                        std::array<MacT, BLOCK_M * BLOCK_N> cReg = {0};
                        AccumT                              tileAmaxD(0);

                        if(doContraction && hasMX)
                        {
                            if constexpr(macSupportsMX)
                            {
                                // Each K tile lies in one MX block per side (the MX
                                // blocks are multiples of BLOCK_K, isFastPathEligible).
                                // K need not be a multiple of BLOCK_K or of the MX
                                // blocks: the tile loads zero the elements past K, so a
                                // partial last MX block sums only its elements below K,
                                // scaled by that block's scales.
                                for(size_t k = 0; k < kTiles; ++k)
                                {
                                    auto k0 = k * BLOCK_K;
                                    loadFastPathATile<BLOCK_M, BLOCK_K>(curBatchA,
                                                                        aReg.data(),
                                                                        m0,
                                                                        k0,
                                                                        sizeM,
                                                                        sizeK,
                                                                        strideMA,
                                                                        strideKA);
                                    loadFastPathBTile<BLOCK_K, BLOCK_N>(curBatchB,
                                                                        bReg.data(),
                                                                        n0,
                                                                        k0,
                                                                        sizeN,
                                                                        sizeK,
                                                                        strideNB,
                                                                        strideKB);

                                    std::array<MacT, BLOCK_M * BLOCK_N> tilePartial = {0};
                                    innerFastPathReduction<BLOCK_M,
                                                           BLOCK_N,
                                                           BLOCK_K,
                                                           OperandMathOpT>(
                                        aReg.data(), bReg.data(), tilePartial.data());

                                    size_t mxsaI
                                        = (mxBlockA > 0) ? k0 / mxBlockA : 0;
                                    size_t mxsbI
                                        = (mxBlockB > 0) ? k0 / mxBlockB : 0;

                                    accumulateMXScaledTile<BLOCK_M, BLOCK_N>(cReg.data(),
                                                                             tilePartial.data(),
                                                                             m0,
                                                                             n0,
                                                                             sizeM,
                                                                             sizeN,
                                                                             mxsaBatch,
                                                                             mxsbBatch,
                                                                             mxsaI,
                                                                             mxsbI,
                                                                             mxBlockA,
                                                                             mxBlockB,
                                                                              mxBlockFreeA,
                                                                              mxBlockFreeB,
                                                                              strideMxsaM,
                                                                             strideMxsaBlk,
                                                                             strideMxsbN,
                                                                             strideMxsbBlk);
                                }
                            }
                        }
                        else if(doContraction)
                        {
                            for(size_t k = 0; k < kTiles; ++k)
                            {
                                auto k0 = k * BLOCK_K;
                                loadFastPathATile<BLOCK_M, BLOCK_K>(curBatchA,
                                                                    aReg.data(),
                                                                    m0,
                                                                    k0,
                                                                    sizeM,
                                                                    sizeK,
                                                                    strideMA,
                                                                    strideKA);
                                loadFastPathBTile<BLOCK_K, BLOCK_N>(curBatchB,
                                                                    bReg.data(),
                                                                    n0,
                                                                    k0,
                                                                    sizeN,
                                                                    sizeK,
                                                                    strideNB,
                                                                    strideKB);
                                innerFastPathReduction<BLOCK_M, BLOCK_N, BLOCK_K, OperandMathOpT>(
                                    aReg.data(), bReg.data(), cReg.data());
                            }
                        }

                        // Perform all the post-reduction stuff.
                        for(size_t nn = 0; nn < BLOCK_N; ++nn)
                        {
                            for(size_t mm = 0; mm < BLOCK_M; ++mm)
                            {
                                size_t global_n = n0 + nn;
                                size_t global_m = m0 + mm;
                                if(global_n < sizeN && global_m < sizeM)
                                {
                                    size_t idxD      = global_m + (global_n * strideND);
                                    size_t idxC      = global_m * strideMC + global_n * strideNC;
                                    auto   startingC = useC ? curBatchC[idxC] : AccumT(0);
                                    auto   current   = static_cast<AccumT>(cReg[mm * BLOCK_N + nn]);
                                    // DeviceScalarAlpha replaces inline alpha. Apply the
                                    // independent A/B scales to the selected alpha value.
                                    AccumT alpha = effectiveAlpha;
                                    if(scaleABMode == ScaleABMode::Vector)
                                    {
                                        epilogueMulAssign(alpha, shadowScaleA[global_m]);
                                        epilogueMulAssign(alpha, shadowScaleB[global_n]);
                                    }
                                    else if(scaleABMode == ScaleABMode::Scalar)
                                    {
                                        if constexpr(slowPathEpilogueOrder)
                                        {
                                            epilogueMulAssign(alpha, scaleAScalar);
                                            epilogueMulAssign(alpha, scaleBScalar);
                                        }
                                        else
                                        {
                                            alpha *= scaleABScalar;
                                        }
                                    }
                                    if constexpr(slowPathEpilogueOrder)
                                    {
                                        // Slow path: (alpha * sum) * scaleAlphaVec + beta * C,
                                        // each step rounded on its own.
                                        current = epilogueMultiply<AccumT>(alpha, current);
                                        if(useScaleAlphaVec && !deviceScalarAlpha)
                                        {
                                            epilogueMulAssign(
                                                current,
                                                shadowAlphaVec[factorDim == 1 ? global_n
                                                                              : global_m]);
                                        }
                                        if(beta != AccumT(0))
                                        {
                                            epilogueAddProduct(current, beta, startingC);
                                        }
                                    }
                                    else
                                    {
                                        if(useScaleAlphaVec && !deviceScalarAlpha)
                                        {
                                            if(factorDim == 1)
                                            {
                                                alpha *= shadowAlphaVec[global_n];
                                            }
                                            else
                                            {
                                                alpha *= shadowAlphaVec[global_m];
                                            }
                                        }
                                        if(beta != AccumT(0))
                                        {
                                            current = (alpha * current) + (beta * startingC);
                                        }
                                        else
                                        {
                                            current = (alpha * current);
                                        }
                                    }

                                    bool                 aConjugate = false;
                                    size_t               dNum
                                        = global_m + (global_n * sizeM) + (b * sizeM * sizeN);
                                    auto const&          d = problem.d();
                                    std::vector<int64_t> dCoord(d.dimensions());
                                    CoordNumbered(dNum,
                                                  dCoord.begin(),
                                                  dCoord.end(),
                                                  d.sizes().begin(),
                                                  d.sizes().end());

                                    // Gradient: the bias is an output (the bias
                                    // gradient), not added here.
                                    if(problem.useBias() && inputs.bias && !problem.useGradient())
                                    {
                                        auto const&          bias = problem.bias();
                                        std::vector<int64_t> biasCoord(bias.dimensions());
                                        for(size_t i = 0; i < problem.batchIndices().size(); i++)
                                        {
                                            auto const& idx   = problem.batchIndices()[i];
                                            size_t      coord = dCoord[idx.d];
                                            if(biasCoord.size() > 2)
                                            {
                                                biasCoord[2] = coord;
                                            }
                                        }
                                        auto biasIndex = problem.bias().index(biasCoord);

                                        int pos = 0;
                                        if(problem.getParams().factorDim())
                                            pos = int(int(dNum / problem.d().sizes()[0])
                                                      % problem.d().sizes()[1])
                                                  + biasIndex;
                                        else
                                            pos = int(dNum % problem.d().sizes()[0]) + biasIndex;

                                        AccumT biasVal
                                            = GetValue<AccumT>(problem.bias().dataType(),
                                                               inputs.bias,
                                                               pos,
                                                               aConjugate);

                                        epilogueAddAssign(current, biasVal);
                                    }

                                    // E: the pre-activation value, stored as the slow
                                    // path stores it (SetValue to E's type). Gradient
                                    // reads E instead (below).
                                    if(problem.useE() && !problem.useGradient())
                                    {
                                        auto const& e = problem.e();
                                        SetValue<AccumT>(
                                            e.dataType(), current, inputs.e, e.index(dCoord));
                                    }

                                    // Gradient: the value times the activation of E
                                    // (zero without useE), as the slow path computes it.
                                    if(problem.useGradient() && doActivation
                                       && problem.getParams().activationEnum()
                                              != ActivationType::None)
                                    {
                                        AccumT dataE = AccumT(0);
                                        if(problem.useE())
                                        {
                                            auto const& e = problem.e();
                                            dataE         = GetValue<AccumT>(e.dataType(),
                                                                     inputs.e,
                                                                     e.index(dCoord),
                                                                     aConjugate);
                                        }
                                        dataE = Activation(problem.activationType(),
                                                           dataE,
                                                           problem.getParams().activationEnum(),
                                                           actArgs);
                                        epilogueMulAssign(current, dataE);
                                    }
                                    else if(doActivation)
                                    {
                                        current = Activation(problem.activationType(),
                                                             current,
                                                             problem.getParams().activationEnum(),
                                                             actArgs);
                                    }

                                    // Match the slow path: post-activation/gradient,
                                    // before ScaleD, gate residual and the D cast.
                                    if constexpr(!TypeInfo<AccumT>::IsComplex)
                                    {
                                        if(problem.outputAmaxD())
                                        {
                                            AccumT magnitude
                                                = current > AccumT(0) ? current : -current;
                                            if(magnitude > tileAmaxD)
                                                tileAmaxD = magnitude;
                                        }
                                    }

                                    if(biasGradientFromD)
                                        curBatchWs[idxD] = current;

                                    if(problem.useGateResidual() && inputs.gateResidual)
                                    {
                                        auto        gateIndex = problem.gateResidual().index(dCoord);
                                        AccumT gateVal
                                            = GetValue<AccumT>(
                                                problem.gateResidual().dataType(),
                                                inputs.gateResidual,
                                                gateIndex,
                                                aConjugate);
                                        current = epilogueMulAdd(gateVal, current, gateVal);
                                    }
                                    curBatchD[idxD] = current;
                                }
                            }
                        }
                        if constexpr(!TypeInfo<AccumT>::IsComplex)
                        {
                            if(problem.outputAmaxD())
                            {
                                auto& workerMax = threadAmaxD[omp_get_thread_num()];
                                if(tileAmaxD > workerMax)
                                    workerMax = tileAmaxD;
                            }
                        }
                    }
                }
            }

            if constexpr(!TypeInfo<AccumT>::IsComplex)
            {
                if(problem.outputAmaxD())
                {
                    AccumT amaxD(0);
                    for(auto const& workerMax : threadAmaxD)
                        if(workerMax > amaxD)
                            amaxD = workerMax;
                    SetValue<AccumT>(
                        problem.tensors()[ContractionProblemGemm::TENSOR::AMAXD].dataType(),
                        amaxD,
                        inputs.amaxD,
                        0);
                }
            }

            // 6. Write Back
            if constexpr(TypeInfo<AccumT>::IsComplex)
            {
                // Complex D has the epilogue type and was written in place (ptrD).
            }
            else if(problem.d().dataType() == rocisa::DataType::Half)
            {
                storeSaturateCast<AccumT, TensileLite::Half>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::BFloat16)
            {
                storeSaturateCast<AccumT, TensileLite::BFloat16>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::Int8)
            {
                storeSaturateCast<AccumT, int8_t>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::Int32
                    && !std::is_same_v<AccumT, int32_t>)
            {
                // float epilogue (I8_I32_S); an int32_t epilogue wrote D directly.
                storeSaturateCast<AccumT, int32_t>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::Float8)
            {
                storeSaturateCast<AccumT, TensileLite::Float8>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::BFloat8)
            {
                storeSaturateCast<AccumT, TensileLite::BFloat8>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::Float8_fnuz)
            {
                storeSaturateCast<AccumT, TensileLite::Float8_fnuz>(inputs.d, shadowD, problem.d());
            }
            else if(problem.d().dataType() == rocisa::DataType::BFloat8_fnuz)
            {
                storeSaturateCast<AccumT, TensileLite::BFloat8_fnuz>(inputs.d, shadowD, problem.d());
            }

            // Complex problems with bias stay on the slow path (isFastPathEligible).
            if constexpr(!TypeInfo<AccumT>::IsComplex)
            {
                if(problem.useGradient() && problem.useBias())
                    reduceBiasGradient<AccumT>(
                        problem, inputs, biasGradientWs.data(), elementsToValidate);
            }
        }

        template <typename Inputs, typename EpilogueT, typename InputMathT>
        void ReferenceSolution<Inputs, EpilogueT, InputMathT>::SolveCPU(
            ContractionProblemGemm const& problem,
            ContractionInputs const&      inputs,
            size_t                        elementsToValidate)
        {
            // Int8 MACs use a 32-bit integer reduction even with a float epilogue.
            // Unsigned storage gives defined wraparound; interpret the completed
            // sum as signed Int32 before converting to the epilogue type.
            constexpr bool isInt8Mac = std::is_same_v<typename Inputs::AType, int8_t>
                                       && std::is_same_v<typename Inputs::BType, int8_t>;
            using ReductionT       = std::conditional_t<isInt8Mac, uint32_t, EpilogueT>;
            using ReductionMathT = std::conditional_t<isInt8Mac, uint32_t, InputMathT>;
            using SignedReductionT = std::conditional_t<isInt8Mac, int32_t, ReductionT>;
            if constexpr(isInt8Mac)
            {
                // The integer MAC would truncate a fractional MX scale to zero.
                if(problem.mxBlockA() || problem.mxBlockB())
                    throw std::runtime_error("Int8 CPU reference does not support MX scales");
            }

            std::vector<EpilogueT> ws;
            size_t                   validationStrideGemm = 1;
            if(problem.useGradient() && problem.useBias()
               && (problem.biasSrc() == ContractionProblemGemm::D))
            {
                validationStrideGemm = 1;
                ws.resize(problem.d().totalAllocatedElements());
            }
            else
            {
                if(elementsToValidate > 0
                   && elementsToValidate < problem.d().totalLogicalElements())
                    validationStrideGemm
                        = NextPrime(problem.d().totalAllocatedElements() / elementsToValidate);
            }

            // Convert void* to pointers
            typename Inputs::AType const* aPtr    = (typename Inputs::AType const*)inputs.a;
            typename Inputs::BType const* bPtr    = (typename Inputs::BType const*)inputs.b;
            typename Inputs::CType const* cPtr    = (typename Inputs::CType const*)inputs.c;
            typename Inputs::DType*       dPtr    = (typename Inputs::DType*)inputs.d;
            void const*                   mxsaBase = inputs.mxsa;
            void const*                   mxsbBase = inputs.mxsb;

            auto const& freeIndicesA = problem.freeIndicesA();
            auto const& freeIndicesB = problem.freeIndicesB();
            auto const& batchIndices = problem.batchIndices();
            auto const& boundIndices = problem.boundIndices();

            auto const& a    = problem.a();
            auto const& b    = problem.b();
            auto const& c    = problem.c();
            auto const& d    = problem.d();
            auto const& bias = problem.bias();
            auto const& mxsa = problem.mxsa();
            auto const& mxsb = problem.mxsb();

            bool aConjugate = false;
            bool bConjugate = false;

            for(auto const& op : problem.aOps())
                if(op.type == TensorOp::Type::ComplexConjugate)
                    aConjugate = true;

            for(auto const& op : problem.bOps())
                if(op.type == TensorOp::Type::ComplexConjugate)
                    bConjugate = true;

            std::vector<size_t> freeASize(freeIndicesA.size());
            std::vector<size_t> freeBSize(freeIndicesB.size());
            std::vector<size_t> batchSize(batchIndices.size());
            std::vector<size_t> boundSize(boundIndices.size());

            for(int i = 0; i < freeASize.size(); i++)
                freeASize[i] = problem.freeSizeA(i);
            for(int i = 0; i < freeBSize.size(); i++)
                freeBSize[i] = problem.freeSizeB(i);
            for(int i = 0; i < batchSize.size(); i++)
                batchSize[i] = problem.batchSize(i);
            for(int i = 0; i < boundSize.size(); i++)
                boundSize[i] = problem.boundSize(i);

            auto boundCount = CoordCount(boundSize.begin() + 1, boundSize.end());
            const EpilogueT effectiveAlpha
                = problem.getParams().deviceScalarAlpha()
                      ? GetValue<EpilogueT>(
                            problem.alphaType(), inputs.scaleAlphaVec, 0, aConjugate)
                      : constVariantCast<EpilogueT>(inputs.alpha);
            // Empty summation dimensions have no valid input coordinates.
            const bool computeProduct = std::all_of(boundSize.begin(), boundSize.end(),
                                                   [](size_t size) { return size != 0; })
                && effectiveAlpha != static_cast<EpilogueT>(0);

            if(computeProduct)
            {
                if(inputs.a == nullptr || inputs.b == nullptr)
                {
                    std::ostringstream msg;
                    msg << "Unsupported nullptr for";
                    if(!inputs.a)
                        msg << " A";
                    if(!inputs.b)
                        msg << " B";
                    msg << " when Alpha !=0";

                    throw std::runtime_error(msg.str());
                }
            }

            EpilogueT    amaxD(0);
            EpilogueT    negOne(-1);
            constexpr bool notCmplxAmaxD = !std::is_same<EpilogueT, std::complex<double>>()
                                           && !std::is_same<EpilogueT, std::complex<float>>();

            // gemm
#pragma omp parallel
            {
                // Per-thread AMAX-D, combined into amaxD once per thread after the loop.
                EpilogueT threadAmaxD(0);

                // Allocate coordinate buffers per-thread.
                std::vector<int64_t> aCoord(a.dimensions());
                std::vector<int64_t> bCoord(b.dimensions());
                std::vector<int64_t> cCoord(c.dimensions());
                std::vector<int64_t> dCoord(d.dimensions());
                std::vector<int64_t> biasCoord(bias.dimensions());
                std::vector<int64_t> mxsaCoord(mxsa.dimensions());
                std::vector<int64_t> mxsbCoord(mxsb.dimensions());
                std::vector<int64_t> bound(problem.boundIndices().size());
#pragma omp for
            for(size_t dNum = 0; dNum < d.totalLogicalElements(); dNum += validationStrideGemm)
            {
                CoordNumbered(
                    dNum, dCoord.begin(), dCoord.end(), d.sizes().begin(), d.sizes().end());

                for(size_t i = 0; i < problem.batchIndices().size(); i++)
                {
                    auto const& idx   = problem.batchIndices()[i];
                    size_t      coord = dCoord[idx.d];

                    aCoord[idx.a] = coord;
                    bCoord[idx.b] = coord;
                    cCoord[idx.c] = coord;
                    if(biasCoord.size() > 2)
                        biasCoord[2] = coord;
                    if(mxsaCoord.size())
                        mxsaCoord[idx.a] = coord;
                    if(mxsbCoord.size())
                        mxsbCoord[idx.b] = coord;
                }

                for(size_t i = 0; i < problem.freeIndices().size(); i++)
                {
                    auto const& idx   = problem.freeIndices()[i];
                    size_t      coord = dCoord[idx.d];

                    cCoord[idx.c] = coord;

                    // setMXScaleA/B divide the scale tensor's free dimension by the
                    // tile extent, so divide the free coordinate to match (identity
                    // at 1). The bound coordinate is divided further down; batch
                    // coordinates are copied verbatim.
                    if(idx.isA)
                    {
                        aCoord[idx.i] = coord;
                        if(mxsaCoord.size())
                            mxsaCoord[idx.i]
                                = coord / std::max<size_t>(1, problem.mxBlockFreeA());
                    }
                    else
                    {
                        bCoord[idx.i] = coord;
                        if(mxsbCoord.size())
                            mxsbCoord[idx.i]
                                = coord / std::max<size_t>(1, problem.mxBlockFreeB());
                    }
                }

                ReductionT sum(0);

                // Empty summation dimensions have no valid input coordinates, and a
                // zero alpha (inline or device scalar) skips the product.
                if(computeProduct)
                {
                    for(size_t boundNum = 0; boundNum < boundCount; boundNum++)
                    {
                        CoordNumbered(boundNum,
                                      bound.begin() + 1,
                                      bound.end(),
                                      boundSize.begin() + 1,
                                      boundSize.end());

                        for(int i = 1; i < bound.size(); i++)
                        {
                            aCoord[boundIndices[i].a] = bound[i];
                            bCoord[boundIndices[i].b] = bound[i];

                            if(boundIndices[i].aMirror)
                                aCoord[boundIndices[i].a]
                                    = boundSize[i] - aCoord[boundIndices[i].a] - 1;
                            if(boundIndices[i].bMirror)
                                bCoord[boundIndices[i].b]
                                    = boundSize[i] - bCoord[boundIndices[i].b] - 1;

                            if(problem.mxBlockA())
                                mxsaCoord[boundIndices[i].a]
                                    = aCoord[boundIndices[i].a] / problem.mxBlockA();

                            if(problem.mxBlockB())
                                mxsbCoord[boundIndices[i].b]
                                    = bCoord[boundIndices[i].b] / problem.mxBlockB();
                        }

                        size_t aIndex    = a.index(aCoord);
                        size_t bIndex    = b.index(bCoord);
                        size_t mxsaIndex = problem.mxBlockA() ? mxsa.index(mxsaCoord) : 0;
                        size_t mxsbIndex = problem.mxBlockB() ? mxsb.index(mxsbCoord) : 0;

                        auto aStride = a.strides()[boundIndices[0].a];
                        auto bStride = b.strides()[boundIndices[0].b];
                        auto mxsaStride
                            = problem.mxBlockA() ? mxsa.strides()[boundIndices[0].a] : 0;
                        auto mxsbStride
                            = problem.mxBlockB() ? mxsb.strides()[boundIndices[0].b] : 0;

                        // innermost bound calculation:
                        size_t innerMXLoop = std::max<size_t>(
                            std::max<size_t>(problem.mxBlockA(), problem.mxBlockB()), 1);
                        for(size_t i = 0; i < boundSize[0]; i += innerMXLoop)
                        {
                            // The last MX segment is short whenever K is not a multiple of
                            // the block size (e.g. K=200 with mxBlock=128); clamp so the
                            // summation never walks past K.
                            //
                            // NO-OP FOR BLOCK-ALIGNED K. The clamp can only bind when
                            // boundSize[0] - i < innerMXLoop, i.e. when K is not a multiple
                            // of the block size. Every kernel-dispatched problem has
                            // K block-aligned (AssertSummationElementMultiple is raised to
                            // max(MXBlockA, MXBlockB) during solution derivation), so for
                            // all of them this is exactly the original `segment =
                            // innerMXLoop` and results are bit-identical. Only direct
                            // callers of the reference with arbitrary K are affected, where
                            // the previous behaviour read past the end of A/B.
                            // See ReferenceMXBlock128Demo.BlockAlignedKMakesTheSegmentClampANoOp.
                            size_t      segment = std::min(innerMXLoop, boundSize[0] - i);
                            ReductionT val(0);
                            for(size_t j = 0; j < segment; j++)
                            {
                                size_t idx = i + j;
                                size_t aI
                                    = boundIndices[0].aMirror ? (boundSize[0] - idx - 1) : idx;
                                size_t bI
                                    = boundIndices[0].bMirror ? (boundSize[0] - idx - 1) : idx;

                                size_t aIdx = aIndex + (aI * aStride);
                                size_t bIdx = bIndex + (bI * bStride);
                                val += multiply<Inputs,
                                                ReductionT,
                                                ReductionMathT,
                                                typename Inputs::AType,
                                                typename Inputs::BType,
                                                typename Inputs::ComputeInputTypeA,
                                                typename Inputs::ComputeInputTypeB>(problem,
                                                                                    inputs,
                                                                                    aPtr,
                                                                                    bPtr,
                                                                                    aIdx,
                                                                                    bIdx,
                                                                                    aConjugate,
                                                                                    bConjugate);
                            }

                            float mxScale = 1.0f;
                            if(problem.mxBlockA())
                            {
                                size_t mxsaI
                                    = (boundIndices[0].aMirror ? (boundSize[0] - i - 1) : i)
                                      / problem.mxBlockA();
                                size_t mxsaIdx = mxsaIndex + (mxsaI * mxsaStride);
                                mxScale        = multiply<float>(
                                    mxScale,
                                    mxScaleElementAsFloat(problem.mxTypeA(), mxsaBase, mxsaIdx));
                            }

                            if(problem.mxBlockB())
                            {
                                size_t mxsbI
                                    = (boundIndices[0].bMirror ? (boundSize[0] - i - 1) : i)
                                      / problem.mxBlockB();
                                size_t mxsbIdx = mxsbIndex + (mxsbI * mxsbStride);
                                mxScale        = multiply<float>(
                                    mxScale,
                                    mxScaleElementAsFloat(problem.mxTypeB(), mxsbBase, mxsbIdx));
                            }
                            sum += multiply<ReductionT>(val, mxScale);
                        }
                    }
                }

                EpilogueT value = static_cast<EpilogueT>(static_cast<SignedReductionT>(sum));

                auto cIndex = c.index(cCoord);
                auto dIndex = d.index(dCoord);

                // Ensure zero*nan returns zero
                // DeviceScalarAlpha replaces inline alpha. ScaleA/ScaleB remain
                // independent multipliers and are applied below.
                EpilogueT alpha = effectiveAlpha;
                EpilogueT beta  = constVariantCast<EpilogueT>(inputs.beta);
                auto        zero  = static_cast<EpilogueT>(0);

                if(problem.useScaleAB() == "Scalar")
                {
                    EpilogueT scaleA
                        = GetValue<EpilogueT>(problem.alphaType(), inputs.scaleA, 0, aConjugate);
                    EpilogueT scaleB
                        = GetValue<EpilogueT>(problem.alphaType(), inputs.scaleB, 0, aConjugate);
                    if constexpr(sizeof(typename Inputs::AType)
                                 <= sizeof(typename Inputs::ComputeInputTypeA))
                        epilogueMulAssign(alpha, scaleA);

                    if constexpr(sizeof(typename Inputs::BType)
                                 <= sizeof(typename Inputs::ComputeInputTypeB))
                        epilogueMulAssign(alpha, scaleB);
                }
                else if(problem.useScaleAB() == "Vector")
                {
                    auto posB = int(int(dNum / problem.d().sizes()[0]) % problem.d().sizes()[1]);
                    auto posA = int(dNum % problem.d().sizes()[0]);
                    EpilogueT scaleA = GetValue<EpilogueT>(
                        problem.alphaType(), inputs.scaleA, posA, aConjugate);
                    EpilogueT scaleB = GetValue<EpilogueT>(
                        problem.alphaType(), inputs.scaleB, posB, aConjugate);
                    // Vector scales are applied after the dot product, including
                    // when an input was narrowed before multiplication.
                    epilogueMulAssign(alpha, scaleA);
                    epilogueMulAssign(alpha, scaleB);
                }

                auto resultD = epilogueMultiply<EpilogueT>(alpha, value);

                if(problem.useScaleAlphaVec() && !problem.getParams().deviceScalarAlpha())
                {
                    int pos = 0;
                    if(problem.getParams().factorDim())
                        pos = int(int(dNum / problem.d().sizes()[0])
                                  % problem.d().sizes()[1]);
                    else
                        pos = int(dNum % problem.d().sizes()[0]);
                    EpilogueT scaleAlphaVec = GetValue<EpilogueT>(
                        problem.alphaType(), inputs.scaleAlphaVec, pos, aConjugate);
                    epilogueMulAssign(resultD, scaleAlphaVec);
                }

                if(beta != zero)
                {
                    EpilogueT cValue = epilogueMultiply<EpilogueT>(beta, cPtr[cIndex]);
                    if(problem.useScaleCD())
                    {
                        EpilogueT scaleC = GetValue<EpilogueT>(
                            problem.betaType(), inputs.scaleC, 0, aConjugate);
                        epilogueMulAssign(cValue, scaleC);
                    }

                    epilogueAddAssign(resultD, cValue);
                }

                // bias
                if(problem.useBias() && inputs.bias && !problem.useGradient())
                {
                    auto biasIndex = problem.bias().index(biasCoord);
                    int  pos       = 0;
                    if(problem.getParams().factorDim())
                        pos = int(int(dNum / problem.d().sizes()[0]) % problem.d().sizes()[1])
                              + biasIndex;
                    else
                        pos = int(dNum % problem.d().sizes()[0]) + biasIndex;

                    EpilogueT bias = GetValue<EpilogueT>(
                        problem.bias().dataType(), inputs.bias, pos, aConjugate);

                    epilogueAddAssign(resultD, bias);
                }
                // E
                if(problem.useE() && !problem.useGradient())
                {
                    auto eIndex
                        = problem.tensors()[ContractionProblemGemm::TENSOR::E].index(dCoord);
                    SetValue<EpilogueT>(
                        problem.tensors()[ContractionProblemGemm::TENSOR::E].dataType(),
                        resultD,
                        inputs.e,
                        eIndex);
                }
                // Activation adds here
                std::vector<EpilogueT> actArgs;
                for(int i = 0; i < inputs.activationArgs.size(); i++)
                    actArgs.push_back(constVariantCast<EpilogueT>(inputs.activationArgs[i]));
                if(problem.useGradient() && problem.activationType() != ActivationType::None
                   && problem.getParams().activationEnum() != ActivationType::None)
                {
                    EpilogueT dataE = static_cast<EpilogueT>(0);
                    if(problem.useE())
                    {
                        auto eIndex
                            = problem.tensors()[ContractionProblemGemm::TENSOR::E].index(
                                dCoord);
                        dataE = GetValue<EpilogueT>(
                            problem.tensors()[ContractionProblemGemm::TENSOR::E].dataType(),
                            inputs.e,
                            eIndex,
                            aConjugate);
                    }
                    dataE = Activation(problem.activationType(),
                                       dataE,
                                       problem.getParams().activationEnum(),
                                       actArgs);
                    epilogueMulAssign(resultD, dataE);
                }
                else
                {
                    resultD = Activation(problem.activationType(),
                                         resultD,
                                         problem.getParams().activationEnum(),
                                         actArgs);
                }

                if constexpr(notCmplxAmaxD)
                {
                    if(problem.outputAmaxD())
                    {
                        EpilogueT absResultD = (resultD > zero) ? resultD : resultD * negOne;
                        if(absResultD > threadAmaxD)
                            threadAmaxD = absResultD;
                    }
                }

                if(problem.useScaleCD())
                {
                    EpilogueT scaleD = GetValue<EpilogueT>(
                        problem.betaType(), inputs.scaleD, 0, aConjugate);
                    epilogueMulAssign(resultD, scaleD);
                }
                if(problem.useBias() && problem.useGradient()
                   && (problem.biasSrc() == ContractionProblemGemm::D))
                {
                    ws[dIndex] = resultD;
                }

                // gate residual: D[i,j] = gate[i,j] * resultD[i,j] + gate[i,j]
                if(problem.useGateResidual() && inputs.gateResidual)
                {
                    auto gateIndex = problem.gateResidual().index(dCoord);
                    EpilogueT gateVal
                        = GetValue<EpilogueT>(problem.gateResidual().dataType(),
                                               inputs.gateResidual,
                                               gateIndex,
                                               aConjugate);
                    resultD = epilogueMulAdd(gateVal, resultD, gateVal);
                }

                dPtr[dIndex] = SaturateCast<typename Inputs::DType>(resultD);
            }

            if constexpr(notCmplxAmaxD)
            {
                if(problem.outputAmaxD())
                {
#pragma omp critical
                    {
                        if(threadAmaxD > amaxD)
                            amaxD = threadAmaxD;
                    }
                }
            }
            } // end #pragma omp parallel

            if(problem.outputAmaxD())
            {
                SetValue<EpilogueT>(
                    problem.tensors()[ContractionProblemGemm::TENSOR::AMAXD].dataType(),
                    amaxD,
                    inputs.amaxD,
                    0);
            }

            if(problem.useGradient() && problem.useBias())
            {
                if constexpr(TypeInfo<EpilogueT>::IsComplex)
                    throw std::runtime_error(
                        "Bias-gradient reduction does not support complex inputs.");
                else
                {
                    auto& biasTensor = problem.tensor(ContractionProblemGemm::TENSOR::BIAS);
                    if(problem.biasSrc() == ContractionProblemGemm::D)
                    {
                        auto msg = ReductionCPU<Accumulator, Accumulator>(
                            biasTensor, d, ws, inputs, elementsToValidate, 1);
                        if(!msg.empty())
                        {
                            free(ws);
                            throw std::runtime_error(msg.c_str());
                        }
                    }
                    else if(problem.biasSrc() == ContractionProblemGemm::A)
                    {
                        auto reducIdx = problem.transA() ? 0 : 1;
                        auto msg      = ReductionCPU<typename Inputs::AType, Accumulator>(
                            biasTensor, a, inputs.a, inputs, elementsToValidate, reducIdx);
                        if(!msg.empty())
                        {
                            throw std::runtime_error(msg.c_str());
                        }
                    }
                    else if(problem.biasSrc() == ContractionProblemGemm::B)
                    {
                        auto reducIdx = problem.transB() ? 1 : 0;
                        auto msg      = ReductionCPU<typename Inputs::BType, Accumulator>(
                            biasTensor, b, inputs.b, inputs, elementsToValidate, reducIdx);
                        if(!msg.empty())
                        {
                            throw std::runtime_error(msg.c_str());
                        }
                    }
                    else
                        reduceBiasGradient<EpilogueT>(problem, inputs, ws.data(), elementsToValidate);
                }
            }
        }

        template <typename Inputs, typename EpilogueT, typename InputMathT>
        void ReferenceSolution<Inputs, EpilogueT, InputMathT>::SolveCPU(
            ContractionProblemGroupedGemm const& problem,
            ContractionGroupedInputs const&      inputs,
            size_t                               elementsToValidate)
        {
            for(int idx = 0; idx < problem.gemms.size(); idx++)
            {
                ReferenceSolution<Inputs, EpilogueT, InputMathT>::SolveCPU(
                    problem.gemms[idx], inputs.grouped[idx], elementsToValidate);
            }
        }

        // The alpha and beta types of the problem's type id: the ones set via
        // setAlpha/BetaType(), or the defaults when they were not set.
        std::pair<rocisa::DataType, rocisa::DataType>
            getAlphaBetaTypes(ContractionProblemGemm const& problem)
        {
            // retreive alpha/beta type set via setAlpha/BetaType()
            auto alphaType = problem.alphaType();
            auto betaType  = problem.betaType();

            // Backward-compatible: when setAlpha/BetaType() wasn't called, use the old way
            // Could remove after rocBLAS is updated
            if(alphaType == rocisa::DataType::None)
            {
                alphaType = problem.a().dataType() == rocisa::DataType::BFloat16
                                ? rocisa::DataType::Float
                                : problem.d().dataType();
            }
            if(betaType == rocisa::DataType::None)
            {
                betaType = alphaType;
            }

            return {alphaType, betaType};
        }

        uint64_t getInputContractionInputsTypeId(ContractionProblemGemm const& problem)
        {
            auto [alphaType, betaType] = getAlphaBetaTypes(problem);

            if(problem.useE())
            {
                if(alphaType != betaType)
                {
                    throw std::runtime_error("Alpha type and beta type must be the same.");
                }
            }

            return TensileLite::GemmTypeId(problem.a().dataType(),
                                           problem.b().dataType(),
                                           problem.c().dataType(),
                                           problem.d().dataType(),
                                           alphaType,
                                           betaType,
                                           problem.computeInputTypeA(),
                                           problem.computeInputTypeB());
        }

        template <typename Problem, typename Inputs>
        void SolveCPUTemplates(uint64_t const& contractionInputsTypeId,
                               Problem const&  problem,
                               Inputs const&   inputs,
                               size_t          elementsToValidate)
        {
            bool isHPA = false;
            if constexpr(std::is_same<ContractionProblemGemm, Problem>::value)
            {
                isHPA = problem.highPrecisionAccumulate();
            }
            else if constexpr(std::is_same<ContractionProblemGroupedGemm, Problem>::value)
            {
                isHPA = problem.gemms[0].highPrecisionAccumulate();
            }

            switch(contractionInputsTypeId)
            {
            case TypedGemm_S_S_S::TypeId():
            {
                if(problem.f32XdlMathOp() == rocisa::DataType::XFloat32)
                    return ReferenceSolution<TypedGemm_S_S_S, float, XFloat32>::SolveCPU(
                        problem, inputs, elementsToValidate);
                else
                    return ReferenceSolution<TypedGemm_S_S_S>::SolveCPU(
                        problem, inputs, elementsToValidate);
            }
            case TypedGemm_D_D_D::TypeId():
            {
                return ReferenceSolution<TypedGemm_D_D_D>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_C_C_C::TypeId():
            {
                return ReferenceSolution<TypedGemm_C_C_C>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_Z_Z_Z::TypeId():
            {
                return ReferenceSolution<TypedGemm_Z_Z_Z>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_CH_CH_C::TypeId():
                return ReferenceSolution<TypedGemm_CH_CH_C, std::complex<float>>::SolveCPU(
                    problem, inputs, elementsToValidate);
            case TypedGemm_CH_C_C::TypeId():
                return ReferenceSolution<TypedGemm_CH_C_C, std::complex<float>>::SolveCPU(
                    problem, inputs, elementsToValidate);
            case TypedGemm_CBF_CBF_C::TypeId():
                return ReferenceSolution<TypedGemm_CBF_CBF_C, std::complex<float>>::SolveCPU(
                    problem, inputs, elementsToValidate);
            case TypedGemm_CBF_C_C::TypeId():
                return ReferenceSolution<TypedGemm_CBF_C_C, std::complex<float>>::SolveCPU(
                    problem, inputs, elementsToValidate);
            case TypedGemm_H_H_H::TypeId():
            {
                if(isHPA)
                {
                    return ReferenceSolution<TypedGemm_H_H_H, float>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
                else
                {
                    return ReferenceSolution<TypedGemm_H_H_H>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
            }
            case TypedGemm_H_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_SH_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_SH_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HS_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HS_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8x4_I32_I32::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8x4_I32_I32>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I32_I32_I32::TypeId():
            {
                return ReferenceSolution<TypedGemm_I32_I32_I32>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8_I8_I32::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_I8_I32, int32_t>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8_I32_I32::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_I32_I32>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8_I32_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_I32_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8_I8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_I8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_I8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B_B_S::TypeId():
            {
                if(isHPA)
                {
                    return ReferenceSolution<TypedGemm_B_B_S, float>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
                else
                {
                    return ReferenceSolution<TypedGemm_B_B_S>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
            }
            case TypedGemm_S_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_S_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B_H_S::TypeId():
            {
                if(isHPA)
                {
                    return ReferenceSolution<TypedGemm_H_B_H_S, float>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
                else
                {
                    return ReferenceSolution<TypedGemm_H_B_H_S>::SolveCPU(
                        problem, inputs, elementsToValidate);
                }
            }
            case TypedGemm_I8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_I8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // hybrid
            case TypedGemm_F8B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

            // F8 NANOO
            case TypedGemm_F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8N_F8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8N_F8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8N_B8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8N_B8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8N_F8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8N_F8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8N_B8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8N_B8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // hybrid - NANOO
            case TypedGemm_F8B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8N_F8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8N_F8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B8N_B8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B8N_B8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8N_F8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8N_F8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F8N_B8N_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F8N_B8N_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_H_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_H_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_H_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_H_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_H_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_H_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_H_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_H_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_FP8_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_FP8_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_FP8_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_FP8_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

            // F8 NANOO
            case TypedGemm_H_F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_H_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_H_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_H_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_H_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_H_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_H_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // TODO:; why FP8, not F8... need to change it to FP8N???
            case TypedGemm_HF8N_H_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_H_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_H_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_H_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_FP8_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_FP8_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_FP8_FP8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_FP8_FP8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

            // Narrowed Half operands use a float reduction and epilogue for all
            // supported wide outputs, in either mixed-storage direction.
            case TypedGemm_H_F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_FP8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_FP8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_FP8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_FP8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_FP8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_FP8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

            case TypedGemm_H_F8B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_F8B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_F8B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_F8B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_F8B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_F8B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_F8B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_F8B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_F8B8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8_F8B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8_F8B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8H_F8B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8H_F8B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_B8F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_B8F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_B8F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_B8F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_B8F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_B8F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_B8F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_B8F8_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8_B8F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8_B8F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8H_B8F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8H_B8F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_F8B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_F8B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_F8B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_F8B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_F8B8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_F8B8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_F8B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_F8B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_F8B8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_F8B8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HB8N_F8B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HB8N_F8B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8NH_F8B8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8NH_F8B8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_H_B8F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_H_B8F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_B8F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_B8F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_B8F8N_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_B8F8N_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_B8F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_B8F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_B8F8N_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_B8F8N_S_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_HF8N_B8F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_HF8N_B8F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8NH_B8F8N_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8NH_B8F8N_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

#ifndef _WIN32
            case TypedGemm_F6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_BF6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_BF6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }

            case TypedGemm_F4_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F4_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F4_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F4_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F4_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F4_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F4_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F4_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F4_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
#endif // !_WIN32
            // F4 data (both A and B), F8 dest
            case TypedGemm_F4_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // DestDataType: S
            case TypedGemm_F8F4_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F4_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F4_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F4_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // DestDataType: F8
            case TypedGemm_F8F4_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F4_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F4_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F4_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B8_F8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B8_F8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // DestDataType: B8
            case TypedGemm_F8F4_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F4_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F4_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F4_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B8_B8_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B8_B8_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // DestDataType: H
            case TypedGemm_F8F4_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F4_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F4_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F4_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            // DestDataType: B
            case TypedGemm_F8F4_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F4_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F4_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F4_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8F6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8B6_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8B6_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6B8_S_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6B8_S_S>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
#ifndef _WIN32
            // Half/BFloat16 dest for 6-bit and 6-bit/other mixed gemms
            case TypedGemm_F6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_BF6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_BF6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_BF6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_BF6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F4_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F4_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4F6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4F6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8F6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8F6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8F6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F6B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F6B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8F6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8F6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F4_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F4_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F4B6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F4B6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6F8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6F8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_F8B6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_F8B6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6B8_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6B8_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B6B8_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B6B8_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8B6_H_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8B6_H_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
            case TypedGemm_B8B6_B_S::TypeId():
            {
                return ReferenceSolution<TypedGemm_B8B6_B_S, float>::SolveCPU(
                    problem, inputs, elementsToValidate);
            }
#endif // !_WIN32
            default:;
            }

            throw std::runtime_error("Data type not implemented.");
        }

        void SolveGemmCPU(ContractionProblemGemm const& problem,
                          ContractionInputs const&      inputs,
                          size_t                        elementsToValidate,
                          bool                          tryFastPath)
        {

            // The fast solver computes all elements. If the number of elements to validate
            // is in [0, sparsityThreshold * totalElements), skip this solver, falling through to another
            // solver that handles the partial validation sparsity efficiently.
            double sparsityThreshold        = 0.2;
            bool   isDenseEnoughForFastPath = true;
            if(elementsToValidate >= 0
               && elementsToValidate < sparsityThreshold * problem.d().totalLogicalElements())
            {
                isDenseEnoughForFastPath = false;
            }

            if(tryFastPath && isDenseEnoughForFastPath && isFastPathEligible(problem))
            {
                ScopedTimer timer(solveCpuFastCategory());
                bool isDouble = (problem.d().dataType() == rocisa::DataType::Double);
                bool isInt8   = (problem.a().dataType() == rocisa::DataType::Int8);
                if(isInt8)
                {
                    // Wrapping int32_t K loop; epilogue in the slow path's accumulator type.
                    switch(getInt8FastPathEpilogue(problem))
                    {
                    case Int8FastPathEpilogue::Int32:
                        solveCPUFast<int32_t, int32_t, int32_t>(problem, inputs, elementsToValidate);
                        break;
                    case Int8FastPathEpilogue::Float:
                        solveCPUFast<float, int32_t, int32_t>(problem, inputs, elementsToValidate);
                        break;
                    case Int8FastPathEpilogue::None:
                        throw std::logic_error(
                            "Int8 fast-path eligibility accepted an unsupported type combination.");
                    }
                }
                // Complex (C_C_C, Z_Z_Z): every tensor, alpha/beta and the MAC in the
                // slow path's accumulator type.
                else if(problem.d().dataType() == rocisa::DataType::ComplexFloat)
                    solveCPUFast<std::complex<float>>(problem, inputs, elementsToValidate);
                else if(problem.d().dataType() == rocisa::DataType::ComplexDouble)
                    solveCPUFast<std::complex<double>>(problem, inputs, elementsToValidate);
                else if(isDouble)
                    solveCPUFast<double>(problem, inputs, elementsToValidate);
                else if(problem.f32XdlMathOp() == rocisa::DataType::XFloat32)
                    solveCPUFast<float, XFloat32>(problem, inputs, elementsToValidate);
                else
                    solveCPUFast<float>(problem, inputs, elementsToValidate);
                return;
            }

            {
                ScopedTimer timer(solveCpuSlowCategory());
                auto contractionInputsTypeId = getInputContractionInputsTypeId(problem);
                SolveCPUTemplates(contractionInputsTypeId, problem, inputs, elementsToValidate);
            }
        }

        void SolveCPU(ContractionProblem const* problem,
                      ProblemInputs const*      inputs,
                      size_t                    elementsToValidate)
        {

            if(auto groupedProblem = dynamic_cast<ContractionProblemGroupedGemm const*>(problem))
            {
                auto refInput = dynamic_cast<ContractionGroupedInputs const*>(inputs);
                if(!refInput)
                {
                    throw std::runtime_error("Unable to cast input to ContractionGroupedInputs.");
                }
                if(groupedProblem->gemms.size() != refInput->grouped.size())
                {
                    throw std::runtime_error("Mismatched number of grouped problems and inputs.");
                }
                for(uint64_t i = 0; i < groupedProblem->gemms.size(); ++i)
                {
                    ContractionProblemGemm problem = groupedProblem->gemms[i];
                    ContractionInputs      input   = refInput->grouped[i];
                    SolveGemmCPU(problem, input, elementsToValidate);
                }
                return;
            }

            else if(auto gemmProblem = dynamic_cast<ContractionProblemGemm const*>(problem))
            {
                auto refInput = dynamic_cast<ContractionInputs const*>(inputs);
                if(!refInput)
                {
                    throw std::runtime_error("Unable to cast input to ContractionInputs.");
                }
                SolveGemmCPU(*gemmProblem, *refInput, elementsToValidate);
            }

            else
            {
                throw std::runtime_error(
                    "[Reference] Failed to cast to any ContractionProblem");
            }
        }
    } // namespace Client
} // namespace TensileLite
