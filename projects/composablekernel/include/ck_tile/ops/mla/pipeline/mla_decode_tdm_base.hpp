// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/block/mla_decode_lds.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_problem.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_pipeline_tdm_policy.hpp"

namespace ck_tile {

// The operand layouts and the LDS layout of the gfx1250 bf16 MLA decode pipelines, and how the KV
// gets to LDS and from there to the WMMAs.
//
// A KV row is copied to LDS once and read twice: along the row as the K operand of QK, and
// transposed as the V operand of PV.
//
// Operand layouts (WMMA 16x16x32, wave32). An operand lane r + 16 * h holds elements
// 8 * h .. 8 * h + 7 and 16 + 8 * h .. 16 + 8 * h + 7 of the 32 of row r. A result C(m, n) lane
// n + 16 * h holds m = 8 * h .. 8 * h + 7. QK is computed as K * Q^T and PV as V * P^T, so a lane
// always holds one row of Q, and two QK results are a P operand as they are.
template <typename Problem_, typename Policy_>
struct MlaDecodeTdmBase
{
    using Problem     = remove_cvref_t<Problem_>;
    using Policy      = remove_cvref_t<Policy_>;
    using QDataType   = typename Problem::QDataType;
    using KVDataType  = typename Problem::KVDataType;
    using PDataType   = typename Problem::PDataType;
    using ODataType   = typename Problem::ODataType;
    using LSEDataType = typename Problem::LSEDataType;
    using Shape       = typename Problem::Shape;

    static constexpr index_t kBlockSize = Shape::kBlockSize;
    static constexpr index_t kM0        = Shape::kM0;
    static constexpr index_t kN0        = Shape::kN0;
    static constexpr index_t kHdimV     = Shape::kHdimV;
    static constexpr index_t kHdimQK    = Shape::kHdimQK;

    static constexpr index_t kWaveSize = 32;
    static constexpr index_t kNumWaves = kBlockSize / kWaveSize;

    static_assert(std::is_same_v<QDataType, bf16_t> && std::is_same_v<KVDataType, bf16_t> &&
                      std::is_same_v<PDataType, bf16_t> && std::is_same_v<ODataType, bf16_t>,
                  "mla decode: bf16 only");
    static_assert(kHdimV % 32 == 0 && kHdimQK % 32 == 0 && kHdimV <= kHdimQK);

    static constexpr index_t kKSteps = kHdimQK / 32; // WMMAs of QK per 16 tokens
    static constexpr index_t kVSteps = kHdimV / 16;  // WMMAs of PV per 32 tokens

    // KV rows are kRowPitch apart in LDS. The TDM box is kPadElements longer than a row and the
    // tensor ends with the row, so the transfer fills the pad with zeros. The pitch is an odd
    // multiple of 16 bytes: the 16 rows a wave reads at once start on different banks.
    static constexpr index_t kPadElements = Policy::template GetRowPadding<Problem>();
    static constexpr index_t kBoxCols     = kHdimQK + kPadElements;
    static constexpr index_t kRowPitch    = kBoxCols * sizeof(KVDataType);
    static_assert(kRowPitch % 32 == 16);

    // LDS that no transfer writes, for lds_flush: it writes back what it has read, which would undo
    // what another wave's transfer puts there meanwhile.
    static constexpr index_t kFlushBytes = 16;

    // A wave copies its tokens to LDS in blocks of this many, each by kTransfersPerBlock transfers.
    static constexpr index_t kBlockTokens       = 16;
    static constexpr bool kGathersTokens        = Problem::kGathersTokens;
    static constexpr index_t kGatherRows        = 8; // of a transfer, with 32-bit row indices
    static constexpr index_t kTransfersPerBlock = kGathersTokens ? kBlockTokens / kGatherRows : 1;

    // The tokens [begin, end) of a sequence; begin is a multiple of kN0. Without kGathersTokens a
    // page holds a multiple of kBlockTokens.
    struct TokenRange
    {
        const KVDataType* kv;
        const int32_t* page_ids; // of the sequence's logical pages
        index_t page_size;
        index_t begin;
        index_t end;
        index_t seq_end; // of the sequence
    };

    // Rows [row_begin, row_begin + kM0) of a sequence's Q, those from num_rows on being padding. A
    // row is a head of a query token, the heads of a token being next to each other.
    struct QRows
    {
        const QDataType* q; // row 0
        index_t row_begin;
        index_t num_rows;
        // With causality a query token sees one token more than the one before it, and the last one
        // all: rows of a token. Else num_rows.
        index_t rows_per_step;

        // How many tokens at the end of the sequence a row does not see.
        CK_TILE_DEVICE index_t NumHidden(index_t row) const
        {
            return num_rows > rows_per_step ? max(num_rows - 1 - row, 0) / rows_per_step : 0;
        }
    };

#if defined(__gfx125__)
    using Wmma    = typename Policy::template Wmma<Problem>;
    using Operand = typename Wmma::AVecType; // bf16 x 16
    using Result  = typename Wmma::CVecType; // float x 8

    using HalfOperand = ext_vector_t<int32_t, 4>;
    template <typename T>
    using LdsPtr   = MlaLdsPtr<T>;
    using LdsBytes = MlaLdsBytes;

    CK_TILE_DEVICE static LdsBytes ToLds(const void* smem) { return mla_to_lds(smem); }

    template <typename T>
    CK_TILE_DEVICE static T LoadLds(LdsBytes at)
    {
        return mla_load_lds<T>(at);
    }
    template <typename T>
    CK_TILE_DEVICE static void StoreLds(LdsBytes at, const T& v)
    {
        mla_store_lds(at, v);
    }

    CK_TILE_DEVICE static HalfOperand LoadLdsTransposed(LdsBytes at)
    {
        return bit_cast<HalfOperand>(__builtin_amdgcn_ds_load_tr16_b128_v8bf16(
            reinterpret_cast<LdsPtr<ext_vector_t<__bf16, 8>>>(at)));
    }

    CK_TILE_DEVICE static Operand Join(HalfOperand lo, HalfOperand hi)
    {
        struct
        {
            HalfOperand part[2];
        } v{{lo, hi}};
        return bit_cast<Operand>(v);
    }

    CK_TILE_DEVICE static float SwapHalves(float x)
    {
        return bit_cast<float>(__builtin_amdgcn_permlanex16(
            0, bit_cast<int32_t>(x), 0x76543210, 0xfedcba98, false, true));
    }

    // What a lane reads of a block of 16 tokens in LDS, for step i of K * Q^T and of V * P^T.
    CK_TILE_DEVICE static LdsBytes KBase(LdsBytes block, index_t lane)
    {
        return block + ((lane & 15) * kRowPitch + (lane >> 4) * 16);
    }
    CK_TILE_DEVICE static Operand LoadK(LdsBytes k_base, index_t i)
    {
        return Join(LoadLds<HalfOperand>(k_base + i * 64),
                    LoadLds<HalfOperand>(k_base + (i * 64 + 32)));
    }
    CK_TILE_DEVICE static LdsBytes VBase(LdsBytes block, index_t lane)
    {
        const index_t row = lane & 15;
        return block + (((lane >> 4) * 8 + (row & 7)) * kRowPitch + (row >> 3) * 16);
    }
    // of the two blocks of a P operand
    CK_TILE_DEVICE static Operand LoadV(LdsBytes v_base0, LdsBytes v_base1, index_t i)
    {
        return Join(LoadLdsTransposed(v_base0 + i * 32), LoadLdsTransposed(v_base1 + i * 32));
    }

    // Waiting until this many vector ALU instructions are unfinished does not hold up a run of
    // WMMAs.
    static constexpr index_t kFreeWait = 4;

    // The operands in flight of a run of kSteps steps, a step being the kUses WMMAs that take the
    // same operand, read by load(i). Read issues one of the first kReadAhead reads, which can be
    // done while another run ends; Run calls use(i, g, operand) for WMMA g of step i and keeps the
    // reads ahead. The barriers hold the compiler to that order: it would put every read next to
    // its WMMA.
    //
    // The reads of a step, and those of another run in between(i), are issued ahead of its last
    // WMMA. The registers they can get were last used by the step before, which wait_valu makes
    // sure is done with them; by then it is, or nearly. Other registers use must read for the last
    // time in the last WMMA, or in the last step of kPhase, where the wait is for all WMMAs.
    template <index_t kReadAhead>
    struct ReadAhead
    {
        Operand v[kReadAhead];

        template <index_t I, typename Load>
        CK_TILE_DEVICE void Read(number<I> i, Load load)
        {
            static_assert(I < kReadAhead);
            v[I] = load(i);
        }
        template <typename Load>
        CK_TILE_DEVICE void Begin(Load load)
        {
            wait_valu();
            static_for<0, kReadAhead, 1>{}([&](auto i) { v[i] = load(i); });
            __builtin_amdgcn_sched_barrier(0);
        }
        template <index_t kSteps,
                  index_t kPhase,
                  index_t kUses,
                  typename Load,
                  typename Use,
                  typename Between>
        CK_TILE_DEVICE void Run(Load load, Use use, Between between)
        {
            static_assert(kSteps >= kReadAhead && kSteps % kPhase == 0);
            constexpr index_t kFirst = kUses - 1;
            Operand last             = v[0];
            static_for<0, kSteps, 1>{}([&](auto i) {
                const Operand operand = v[i % kReadAhead];
                static_for<0, kFirst, 1>{}([&](auto g) { use(i, g, operand); });
                // A step of few WMMAs is too short: the operand before is kept from the reads.
                constexpr bool kKeepsLast = kUses <= 2 && i > 0;
                constexpr index_t kBehind = kKeepsLast ? kUses + kFirst : kFirst;
                wait_valu<(i + 1) % kPhase == 0 ? 0 : min(kBehind, kFreeWait)>();
                if constexpr(i + kReadAhead < kSteps)
                    v[i % kReadAhead] = load(number<i + kReadAhead>{});
                between(i);
                __builtin_amdgcn_sched_barrier(0);
                if constexpr(kKeepsLast)
                    asm volatile("" ::"v"(last));
                last = operand;
                static_for<kFirst, kUses, 1>{}([&](auto g) { use(i, g, operand); });
            });
        }
        // The same kBatch steps at a time. The WMMAs of all steps of a batch run half before its
        // reads and half behind, so that its own operands are not free yet, and those of the batch
        // before have been for kBatch * kUses / 2 WMMAs, see kFreeWait. A step
        // must not use an accumulator that the WMMA before has written.
        template <index_t kSteps,
                  index_t kPhase,
                  index_t kUses,
                  index_t kBatch,
                  typename Load,
                  typename Use,
                  typename Between>
        CK_TILE_DEVICE void RunBatches(Load load, Use use, Between between)
        {
            static_assert(kSteps >= kReadAhead && kSteps % kPhase == 0 && kSteps % kBatch == 0 &&
                          kPhase % kBatch == 0 && kReadAhead % kBatch == 0 && kUses % 2 == 0);
            constexpr index_t kHalf = kUses / 2;
            static_for<0, kSteps, kBatch>{}([&](auto i) {
                Operand operand[kBatch];
                static_for<0, kBatch, 1>{}([&](auto b) { operand[b] = v[(i + b) % kReadAhead]; });
                const auto run_half = [&](auto h) {
                    static_for<0, kBatch, 1>{}([&](auto b) {
                        static_for<h * kHalf, (h + 1) * kHalf, 1>{}(
                            [&](auto g) { use(number<i + b>{}, g, operand[b]); });
                    });
                };
                run_half(number<0>{});
                // With one long step the register allocator puts copies between the WMMAs of its
                // half, which read registers that the reads may get.
                constexpr index_t kBehind = kBatch == 1 ? 1 : min(kBatch * kHalf, kFreeWait);
                wait_valu<(i + kBatch) % kPhase == 0 ? 0 : kBehind>();
                if constexpr(i + kReadAhead < kSteps)
                    static_for<0, kBatch, 1>{}([&](auto b) {
                        v[(i + b) % kReadAhead] = load(number<i + b + kReadAhead>{});
                    });
                static_for<0, kBatch, 1>{}([&](auto b) { between(number<i + b>{}); });
                __builtin_amdgcn_sched_barrier(0);
                run_half(number<1>{});
            });
        }
    };

    // The row max ahead of the first visible token: finite, since a tile without one has the row
    // max -inf and P is taken from the difference.
    static constexpr float kNoMax = -1e30f;

    // The row max moves only when a tile exceeds it by more than this, in the log2 domain:
    // rescaling O takes a multiply per output, and P up to 2^kMaxLead does no harm in bf16.
    static constexpr float kMaxLead = 8.f;

    // Fetches kBytes of the code that follows, from kBegin bytes on, while the wave has something
    // else to wait for. A launch runs all but the main loop once: it would wait for memory every
    // few instructions.
    template <index_t kBegin, index_t kBytes>
    CK_TILE_DEVICE static void PrefetchCode()
    {
        constexpr index_t kChunk = 4096; // of an instruction: 32 cache lines
        static_for<0, kBytes / kChunk, 1>{}([](auto i) {
            asm volatile("s_prefetch_inst_pc_rel %0, null, 31" ::"n"(kBegin + i * kChunk));
        });
    }

    // Until at most kInFlight transfers are not in LDS yet. The compiler does not know that reads
    // of LDS depend on that, and moves them ahead of the wait unless something holds it.
    template <index_t kInFlight>
    CK_TILE_DEVICE static void WaitTransfers()
    {
        s_wait_tensorcnt<kInFlight>();
        compiler_memory_fence();
        __builtin_amdgcn_sched_barrier(0);
    }

    // scalar load: the page table is uniform and read-only
    CK_TILE_DEVICE static int32_t LoadPageId(const TokenRange& range, index_t i_page)
    {
        return *reinterpret_cast<const int32_t __attribute__((address_space(4)))*>(
            reinterpret_cast<uintptr_t>(range.page_ids + i_page));
    }

    // The next block of tokens to copy. Its page id is read when the walk gets there, a transfer
    // ahead of its use: the read has a memory latency.
    struct PageWalk
    {
        const TokenRange& range;
        index_t token;
        index_t i_page;
        index_t in_page; // rows of the page before the token
        int32_t page;

        CK_TILE_DEVICE PageWalk(const TokenRange& range_, index_t token_)
            : range(range_),
              token(token_),
              i_page(token_ / range_.page_size),
              in_page(token_ % range_.page_size),
              // an empty sequence has no page 0 either
              page(token_ < range_.end ? LoadPageId(range_, i_page) : 0)
        {
        }
        CK_TILE_DEVICE void Advance(index_t num_tokens)
        {
            token += num_tokens;
            in_page += num_tokens;
            while(in_page >= range.page_size)
            {
                in_page -= range.page_size;
                i_page += 1;
            }
            // tokens past the range have no page, and page 0 of the table stands in
            page = LoadPageId(range, token < range.end ? i_page : 0);
        }
    };

    // The same by the rows of the tokens in the KV cache, for pages of any size.
    struct RowWalk
    {
        // A transfer's rows. Whole registers from the load to the transfer: a copy of one of them
        // would wait for the load in the round that issues it.
        using Rows = ext_vector_t<int32_t, kGatherRows>;

        const TokenRange& range;
        index_t token;
        Rows rows[kTransfersPerBlock];

        // past the end of any cache: the transfer fills such a row with zeros
        static constexpr int32_t kNoRow      = -1;
        static constexpr uint32_t kCacheRows = 0x7fffffff;

        CK_TILE_DEVICE RowWalk(const TokenRange& range_, index_t token_)
            : range(range_), token(token_)
        {
            Load();
        }
        CK_TILE_DEVICE void Advance(index_t num_tokens)
        {
            token += num_tokens;
            Load();
        }

        private:
        CK_TILE_DEVICE void Load()
        {
            if(range.page_size == 1 && token + kBlockTokens <= range.end)
            {
                using Table = const Rows __attribute__((address_space(4), aligned(4)))*;
                const auto table =
                    reinterpret_cast<Table>(reinterpret_cast<uintptr_t>(range.page_ids + token));
                static_for<0, kTransfersPerBlock, 1>{}(
                    [&](auto i) { rows[i] = table[index_t{i}]; });
                return;
            }
            index_t i_page  = token / range.page_size;
            index_t in_page = token % range.page_size;
            static_for<0, kBlockTokens, 1>{}([&](auto i) {
                int32_t row = kNoRow;
                if(token + i < range.end)
                    row = LoadPageId(range, i_page) * range.page_size + in_page;
                rows[i / kGatherRows][index_t{i % kGatherRows}] = row;
                in_page += 1;
                if(in_page == range.page_size)
                {
                    in_page = 0;
                    i_page += 1;
                }
            });
        }
    };

    using TokenWalk = std::conditional_t<kGathersTokens, RowWalk, PageWalk>;

    // Copies kRows rows of kHdimQK elements to LDS, kRowPitch apart, those from num_rows on as
    // zeros.
    template <index_t kRows>
    CK_TILE_DEVICE static void IssueRows(const KVDataType* rows, index_t num_rows, LdsBytes lds)
    {
        mla_tdm_load<kBoxCols, kRows>(rows, kHdimQK, num_rows, kHdimQK, lds);
    }

    // Copies the block of the walk to LDS, tokens past the range as zeros: their V must not reach
    // PV even though their P is 0, since the cache may hold NaN there.
    CK_TILE_DEVICE static void IssueTokens(const PageWalk& at, LdsBytes lds)
    {
        const TokenRange& range = at.range;
        const long_index_t row  = static_cast<long_index_t>(at.page) * range.page_size + at.in_page;
        IssueRows<kBlockTokens>(range.kv + row * kHdimQK, range.end - at.token, lds);
    }
    CK_TILE_DEVICE static void IssueTokens(const RowWalk& at, LdsBytes lds)
    {
        const uint32_t dims[2]    = {kHdimQK, RowWalk::kCacheRows};
        const uint64_t strides[2] = {kHdimQK, 0};
        const uint16_t box[2]     = {kBoxCols, kGatherRows};
        static_for<0, kTransfersPerBlock, 1>{}([&](auto i) {
            const LdsBytes to = lds + i * kGatherRows * kRowPitch;
            amd_tdm_load(TDMDescriptor<KVDataType, 2, true>(
                at.range.kv,
                reinterpret_cast<void*>(static_cast<uintptr_t>(reinterpret_cast<uint32_t>(to))),
                dims,
                strides,
                box,
                TDMConfig{},
                &at.rows[i],
                TDMGatherIndexSize::Row32bit_Index));
        });
    }

    // The scores a lane holds of 16 tokens, -inf from token valid on.
    CK_TILE_DEVICE static void MaskScores(Result& s, index_t valid, index_t lane)
    {
        const index_t first = (lane >> 4) * 8;
        static_for<0, 8, 1>{}([&](auto j) {
            if(first + j >= valid)
                s[index_t{j}] = -numeric<float>::infinity();
        });
    }
#endif
};

} // namespace ck_tile
