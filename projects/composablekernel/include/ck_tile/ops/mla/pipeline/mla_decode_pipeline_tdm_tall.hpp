// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "ck_tile/core.hpp"
#include "ck_tile/ops/mla/pipeline/mla_decode_tdm_base.hpp"

namespace ck_tile {

// MLA decode of 128 rows of Q against a range of one sequence's KV, for launches that fill the
// device with more rows than MlaDecodePipelineTdm takes: the KV is read from memory once for all.
//
// The registers do not hold Q for 128 rows, so QK is split by rows: wave w has rows 32 * w .. + 31
// and takes all 64 tokens of a tile. A wave then has the row max of its rows without asking the
// others. PV is split by output dims, as in MlaDecodePipelineTdm, and P goes through LDS.
//
// PV runs one tile behind QK. In round i a wave
//   1. runs QK of its rows on tile i and waits for its part of tile i + 1,
//   2. meets the others: P of tile i - 1 and all of tile i + 1 are there, and the buffer of tile
//      i - 2 is free for the next transfer,
//   3. runs PV of tile i - 1, computing P of tile i between the WMMAs in bf16 and ahead of them in
//      fp8, whose WMMAs are too short for it,
//   4. stores P of tile i once all have read that of tile i - 1. The LDS has room for one P only. A
//      split barrier, signalled halfway through PV, makes that wait short.
template <typename Problem_, typename Policy_ = MlaDecodePipelineTdmTallPolicy>
struct MlaDecodePipelineTdmTall : MlaDecodeTdmBase<Problem_, Policy_>
{
    using Base = MlaDecodeTdmBase<Problem_, Policy_>;
    using Base::kBlockTokens;
    using Base::kM0;
    using Base::kN0;
    using Base::kNumWaves;
    using Base::kVSteps;
    using typename Base::PDataType;
    using typename Base::QRows;
    using typename Base::TokenRange;

    static_assert(kM0 == 128 && kN0 == kBlockTokens * kNumWaves && kNumWaves == 4);

    static constexpr index_t kGroups     = kM0 / 16; // of 16 rows
    static constexpr index_t kOwnGroups  = kGroups / kNumWaves;
    static constexpr index_t kBlocks     = kN0 / kBlockTokens;
    static constexpr index_t kStages     = Base::kStages;
    static constexpr index_t kBlockBytes = Base::kBlockBytes;
    static constexpr index_t kTileBytes  = kBlocks * kBlockBytes;

    // Behind the KV tiles: P by [token block][group], then per row by how much O shrinks ahead of
    // that P, and at the end the row max and the row sum.
    static constexpr index_t kPGroupBytes  = Base::kPGroupBytes;
    static constexpr index_t kPBlockBytes  = kGroups * kPGroupBytes;
    static constexpr index_t kRowBytes     = kM0 * sizeof(float);
    static constexpr index_t kPOffset      = kStages * kTileBytes;
    static constexpr index_t kShrinkOffset = kPOffset + kBlocks * kPBlockBytes;
    static constexpr index_t kSmemBytes    = kShrinkOffset + 2 * kRowBytes;

    // See MlaDecodePipelineTdm::kMaxHidden.
    static constexpr index_t kMaxHidden = kN0;

    static constexpr index_t kKReadAhead =
        Base::Policy::template GetKReadAhead<typename Base::Problem>();
    static constexpr index_t kVReadAhead =
        Base::Policy::template GetVReadAhead<typename Base::Problem>();

    // The code to fetch ahead: of the main loop, and of what follows it.
    static constexpr index_t kCodeStart = 16384;
    static constexpr index_t kCodeEnd   = 32768;

    // behind the rest, see MlaDecodeTdmBase::kFlushBytes
    static constexpr index_t kFlushOffset = kSmemBytes;
    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kFlushOffset + Base::kFlushBytes;
    }

#if defined(__gfx125__)
    using typename Base::HalfOperand;
    using typename Base::LdsBytes;
    using typename Base::Operand;
    using typename Base::Result;

    // See MlaDecodePipelineTdm::BlockResult.
    struct BlockResult
    {
        static constexpr index_t kGroups = MlaDecodePipelineTdmTall::kGroups;
        static constexpr index_t kSteps  = kVSteps / kNumWaves;
        struct
        {
            Result o[kSteps]; // not divided by weight_sum
            float row_max;    // log2 domain
            float row_sum;
            float weight_sum;
        } group[kGroups];

        CK_TILE_DEVICE static index_t FirstRow(index_t i_group) { return i_group * 16; }
        CK_TILE_DEVICE static index_t FirstStep() { return get_warp_id() * kSteps; }
        CK_TILE_DEVICE static bool StoresLse() { return get_warp_id() == 0; }
    };

    // scale_log2: the softmax scale times log2(e). lane: the lane id.
    CK_TILE_DEVICE BlockResult operator()(const QRows& q_rows,
                                          const TokenRange& range,
                                          float scale_log2,
                                          index_t lane,
                                          void* smem) const
    {
        constexpr index_t kSteps   = BlockResult::kSteps;
        constexpr index_t kKSteps  = Base::kKSteps;
        const LdsBytes lds         = Base::ToLds(smem);
        const void* const flush_at = static_cast<const char*>(smem) + kFlushOffset;
        const index_t i_wave       = get_warp_id();
        const index_t num_tiles    = integer_divide_ceil(range.end - range.begin, kN0);
        const index_t own_group    = i_wave * kOwnGroups;

        const auto tile_at = [&](index_t i_tile) { return lds + i_tile % kStages * kTileBytes; };
        typename Base::TokenWalk next(range, range.begin + i_wave * kBlockTokens);
        const auto issue_tile = [&](index_t i_tile) {
            Base::IssueTokens(next, tile_at(i_tile) + i_wave * kBlockBytes);
            next.Advance(kN0);
        };
        const auto wait_blocks = [](index_t in_flight) {
            static_for<0, kStages, 1>{}([&](auto i) {
                if(in_flight == i)
                    Base::template WaitTransfers<i * Base::kTransfersPerBlock>();
            });
        };
        // Until the wave's part of tile i_tile is in LDS; tiles up to i_tile - 2 + kAheadTiles, and
        // the first num_first, have been issued.
        const auto wait_tile = [&](index_t i_tile, index_t num_first) {
            Base::template PrefetchCode<0, kCodeStart>();
            wait_blocks(min(num_tiles, max(i_tile - 1 + Base::kAheadTiles, num_first)) - 1 -
                        i_tile);
        };

        // The wave's rows of Q come through the buffers of the last two stages, at the place of the
        // wave's own tokens: it can copy those there as soon as it has read Q.
        constexpr index_t kFirstTiles = kStages - kOwnGroups;
        // the tokens a row of the wave sees end here
        const auto seen_end = [&](index_t i_own, index_t l) {
            const index_t row = q_rows.row_begin + (own_group + i_own) * 16 + (l & 15);
            return min(range.end, range.seq_end - q_rows.NumHidden(row));
        };
        const auto q_at = [&](index_t i_own) {
            return lds + ((kFirstTiles + i_own) * kTileBytes + i_wave * kBlockBytes);
        };

        // the LDS can arrive with writes of its last owner still queued
        lds_flush(flush_at);
        static_for<0, kOwnGroups, 1>{}([&](auto g) {
            const index_t row = q_rows.row_begin + (own_group + g) * 16;
            Base::template IssueRows<16>(q_rows.q + static_cast<long_index_t>(row) * Base::kHdimQK,
                                         q_rows.num_rows - row,
                                         q_at(g));
        });
        static_for<0, kFirstTiles, 1>{}([&](auto i) {
            if(i < num_tiles)
                issue_tile(i);
        });
        wait_blocks(min(num_tiles, kFirstTiles));

        wait_valu();
        Operand q[kOwnGroups][kKSteps];
        float row_max[kOwnGroups];
        float row_sum[kOwnGroups];
        float weight_sum[kGroups]; // of fp8, see MlaDecodeTdmBase::AddWeights
        static_for<0, kGroups, 1>{}([&](auto g) { weight_sum[g] = 0.f; });
        static_for<0, kOwnGroups, 1>{}([&](auto g) {
            const LdsBytes q_base = Base::KBase(q_at(g), lane);
            static_for<0, kKSteps, 1>{}([&](auto i) { q[g][i] = Base::LoadK(q_base, i); });
            row_max[g] = Base::kNoMax;
            row_sum[g] = 0.f;
        });
        // relative to 2^row_max of the round before
        Result o[kGroups][kSteps];
        static_for<0, kGroups, 1>{}(
            [&](auto g) { static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] = Result{0.f}; }); });

        // Addresses of the lane, plus a constant for the block and the group, see LdsBytes. They
        // are made anew every round: kept, they would not all fit in registers next to Q and O.
        const auto shrink_base = [&](index_t l) {
            return lds + (kShrinkOffset + (l & 15) * static_cast<index_t>(sizeof(float)));
        };
        constexpr index_t kGroupFloats = 16 * sizeof(float);
        const index_t own_p            = own_group * kPGroupBytes;
        const index_t own_floats       = own_group * kGroupFloats;

        typename Base::template ReadAhead<kKReadAhead> k;
        typename Base::template ReadAhead<kVReadAhead> v;
        // fp8: a tile has one P operand per row
        constexpr bool kReadsAllV = Base::kIsFp8 && kVReadAhead == Base::kPOperands * kSteps;
        const auto k_loader       = [&](index_t i_tile, index_t l) {
            const LdsBytes base = Base::KBase(tile_at(i_tile), l);
            // the token blocks take turns, see ReadAhead::RunBatches
            return [base](auto i) {
                return Base::LoadK(base + i % kBlocks * kBlockBytes, i / kBlocks);
            };
        };
        const auto v_loader = [&](index_t i_tile, index_t l) {
            const LdsBytes base = Base::VBase(tile_at(i_tile), l) + i_wave * kSteps * Base::kVBytes;
            return [base](auto i) { return Base::template LoadV<kSteps>(base, i); };
        };

        // A steady round issues a transfer, so two tiles follow its own: every row sees all of its
        // tokens, see kMaxHidden.
        const auto run_round = [&](index_t i_tile, auto has_qk, auto has_pv, auto steady) {
            constexpr bool kSteady = decltype(steady)::value;
            constexpr bool kHasQK  = decltype(has_qk)::value;
            constexpr bool kHasPV  = decltype(has_pv)::value;
            // opaque: not to be computed ahead of the loop, nor merged with the constants that
            // follow
            index_t l = lane;
            asm volatile("" : "+v"(l));
            LdsBytes p_lane      = Base::PStoreAt(lds + kPOffset, l);
            LdsBytes shrink_lane = shrink_base(l);
            asm volatile("" : "+v"(p_lane), "+v"(shrink_lane));
            LdsBytes p_there = p_lane;
            if constexpr(Base::kIsFp8)
                p_there = Base::PLoadAt(lds + kPOffset, l, kPBlockBytes);
            const auto load_v = v_loader(i_tile + kStages - 1, l);

            // The softmax of tile i: in fp8 at once, after the barrier, in bf16 next to the WMMAs
            // of PV, which are longer.
            constexpr bool kSoftmaxAtOnce = Base::kIsFp8;
            // The flush ahead of the next transfer, see MlaDecodePipelineTdm: behind the barrier
            // the softmax hides it, else it starts at the end of the round before.
            constexpr bool kFlushesInSoftmax = kSoftmaxAtOnce;

            Result s[kOwnGroups][kBlocks];
            float m[kOwnGroups];
            if constexpr(kHasQK)
            {
                constexpr index_t kNumK = kBlocks * kKSteps;
                static_for<0, kOwnGroups, 1>{}([&](auto g) {
                    m[g] = -numeric<float>::infinity();
                    static_for<0, kBlocks, 1>{}([&](auto t) { s[g][t] = Result{0.f}; });
                });
                k.template RunBatches<kNumK, kNumK, kOwnGroups, kBlocks>(
                    k_loader(i_tile, l),
                    [&](auto i, auto g, const Operand& operand) {
                        constexpr index_t t = i % kBlocks;
                        s[g][t]             = Base::Multiply(operand, q[g][i / kBlocks], s[g][t]);
                    },
                    [&](auto i) {
                        if constexpr(kHasPV && i == kNumK - 1)
                            static_for<0, kVReadAhead, 1>{}([&](auto j) { v.Read(j, load_v); });
                    });

                if constexpr(!kSteady)
                    static_for<0, kOwnGroups * kBlocks, 1>{}([&](auto c) {
                        constexpr index_t g = c / kBlocks;
                        constexpr index_t t = c % kBlocks;
                        const index_t seen =
                            seen_end(g, l) - (range.begin + i_tile * kN0 + t * kBlockTokens);
                        if(seen < kBlockTokens)
                            Base::MaskScores(s[g][t], seen, l);
                    });
                // a chain of dependent instructions per block, not per row
                float block_max[kOwnGroups][kBlocks];
                static_for<0, 8, 1>{}([&](auto j) {
                    static_for<0, kOwnGroups * kBlocks, 1>{}([&](auto c) {
                        float& most   = block_max[c / kBlocks][c % kBlocks];
                        const float x = s[c / kBlocks][c % kBlocks][index_t{j}];
                        most          = j == 0 ? x : max(most, x);
                    });
                });
                static_for<0, kOwnGroups, 1>{}([&](auto g) {
                    static_for<0, kBlocks, 1>{}([&](auto t) { m[g] = max(m[g], block_max[g][t]); });
                    m[g] = max(m[g], Base::SwapHalves(m[g])) * scale_log2;
                });
                if constexpr(kSteady)
                    Base::template WaitTransfers<(Base::kAheadTiles - 2) *
                                                 Base::kTransfersPerBlock>();
                else
                    wait_tile(i_tile + 1, kFirstTiles + 1);
            }
            if constexpr(kSteady && !kFlushesInSoftmax)
                lds_flush_end();
            // The barrier is for the P stores of the round before. LDS instructions complete in
            // order, and the reads of V behind those stores need not have.
            if constexpr(kReadsAllV && kHasQK && kHasPV)
            {
                s_wait_dscnt_pinned<kVReadAhead * Base::kReadsPerV>();
                SignalRead();
                WaitRead();
            }
            else
                block_sync_lds();

            HalfOperand p_old[kGroups][2];
            const auto load_p = [&](auto t) {
                static_for<0, kGroups, 1>{}([&](auto g) {
                    static_for<0, 2, 1>{}([&](auto b) {
                        p_old[g][b] = Base::template LoadLds<HalfOperand>(
                            p_there + (g * kPGroupBytes + Base::PBlock(t, b) * kPBlockBytes));
                    });
                });
            };
            float shrink[kGroups];
            wait_valu();
            if constexpr(kHasPV)
            {
                load_p(number<0>{});
                static_for<0, kGroups, 1>{}([&](auto g) {
                    shrink[g] = Base::template LoadLds<float>(shrink_lane + g * kGroupFloats);
                });
            }

            if constexpr(kSteady && kFlushesInSoftmax)
                lds_flush_begin(flush_at);

            __builtin_amdgcn_sched_barrier(0);

            if constexpr(kSteady && !kFlushesInSoftmax)
                issue_tile(i_tile + Base::kAheadTiles);

            float own[kOwnGroups]; // by how much O shrinks
            float sum[kOwnGroups];
            typename Base::PRows p_new[kOwnGroups][kBlocks];
            if constexpr(kHasQK)
                static_for<0, kOwnGroups, 1>{}([&](auto g) {
                    const float gap  = m[g] - row_max[g];
                    const bool moves = gap > Base::kMaxLead;
                    own[g]           = moves ? exp2(-gap) : 1.f;
                    row_max[g]       = moves ? m[g] : row_max[g];
                    row_sum[g] *= own[g];
                    sum[g] = 0.f;
                });
            float weight[kGroups]; // of the P that PV takes now; no other WMMA has work here
            const auto add_weights = [&](auto g) {
                if constexpr(kHasPV && Base::kIsFp8)
                    weight[g] = Base::AddWeights(Base::Join(p_old[g][0], p_old[g][1]));
            };
            if constexpr(!(kHasQK && kSoftmaxAtOnce))
                static_for<0, kGroups, 1>{}(add_weights);
            if constexpr(kHasQK && kSoftmaxAtOnce)
            {
                static_for<0, kOwnGroups, 1>{}([&](auto g) {
                    float sums[kBlocks];
                    static_for<0, kBlocks, 1>{}([&](auto t) {
                        // beside the last blocks: P has to come from LDS first
                        constexpr index_t kLast = kBlocks / 2;
                        if constexpr(g == kOwnGroups - 1 && t >= kBlocks - kLast)
                        {
                            constexpr index_t j = t - (kBlocks - kLast);
                            static_for<j * kGroups / kLast, (j + 1) * kGroups / kLast, 1>{}(
                                add_weights);
                        }
                        sums[t] =
                            p_new[g][t].Softmax(s[g][t], scale_log2, Base::kPLog2 - row_max[g]);
                    });
                    static_for<0, kBlocks, 1>{}([&](auto t) { sum[g] += sums[t]; });
                    // also holds the softmax here: the compiler moves this behind no branch
                    row_sum[g] += sum[g] + Base::SwapHalves(sum[g]);
                });
                // and P, whose scores' registers the reads of K can get
                static_for<0, kOwnGroups * kBlocks, 1>{}([&](auto c) {
                    auto& p = p_new[c / kBlocks][c % kBlocks].p;
                    asm volatile("" : "+v"(p));
                });
                __builtin_amdgcn_sched_barrier(0);
            }
            // a score of every row at a time
            const auto softmax = [&](auto i) {
                if constexpr(!kSoftmaxAtOnce)
                {
                    constexpr index_t g = i % kOwnGroups;
                    constexpr index_t t = i / kOwnGroups / 8;
                    constexpr index_t j = i / kOwnGroups % 8;
                    const float x = exp2(s[g][t][j] * scale_log2 - (row_max[g] - Base::kPLog2));
                    sum[g] += x;
                    p_new[g][t].Set(number<j>{}, x);
                }
            };
            constexpr index_t kScores = kOwnGroups * kN0 / 2; // that a lane has

            if constexpr(kHasPV)
            {
                // few groups have a row whose max has moved; the branches are for the whole wave
                uint32_t shrinks[kGroups];
                static_for<0, kGroups, 1>{}(
                    [&](auto g) { shrinks[g] = __builtin_amdgcn_ballot_w32(shrink[g] < 1.f); });
                static_for<0, kGroups, 1>{}([&](auto g) {
                    if(__builtin_expect(shrinks[g] != 0, false))
                    {
                        static_for<0, kSteps, 1>{}([&](auto d) { o[g][d] *= shrink[g]; });
                        weight_sum[g] *= shrink[g];
                    }
                });
            }

            if constexpr(kHasPV && Base::kIsFp8)
                static_for<0, kGroups, 1>{}([&](auto g) { weight_sum[g] += weight[g]; });

            if constexpr(kSteady && kFlushesInSoftmax)
            {
                // the walk moves on while the flush takes its time
                const auto at = next;
                next.Advance(kN0);
                __builtin_amdgcn_sched_barrier(0);
                lds_flush_end();
                Base::IssueTokens(at, tile_at(i_tile + Base::kAheadTiles) + i_wave * kBlockBytes);
            }

            if constexpr(kHasPV)
            {
                constexpr index_t kNumV = Base::kPOperands * kSteps;
                const auto load_k       = k_loader(i_tile + 1, l);
                const auto use          = [&](auto i, auto g, const Operand& operand) {
                    constexpr index_t d = i % kSteps;
                    const Operand p     = Base::Join(p_old[g][0], p_old[g][1]);
                    o[g][d]             = Base::Multiply(operand, p, o[g][d]);
                    if constexpr(g == kGroups - 1)
                    {
                        // at the last WMMA of a step, see ReadAhead
                        if constexpr(kHasQK && !kSoftmaxAtOnce)
                            static_for<i * kScores / kNumV, (i + 1) * kScores / kNumV, 1>{}(
                                softmax);
                        if constexpr(i == kSteps - 1 && i < kNumV - 1)
                        {
                            wait_valu();
                            load_p(number<1>{});
                        }
                        // the WMMAs above have waited for the last P
                        if constexpr(i == kNumV - kSteps)
                            SignalRead();
                    }
                    // The first reads of K, one beside every other WMMA. They can get the registers
                    // of a V operand, which is kept until kBehind WMMAs have followed its last.
                    if constexpr(kReadsAllV && kHasQK && g % 2 == 1)
                    {
                        constexpr index_t kBehind = 6;
                        constexpr index_t j       = (i * kGroups + g) / 2;
                        if constexpr(j < kKReadAhead)
                        {
                            wait_valu<kBehind>();
                            k.Read(number<j>{}, load_k);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        if constexpr(i > 0 && g == kBehind - 1)
                        {
                            const Operand last = v.v[i - 1];
                            asm volatile("" ::"v"(last));
                        }
                    }
                };
                if constexpr(kReadsAllV)
                    wait_valu();
                if constexpr(kReadsAllV)
                    v.template RunAll<kNumV, kGroups>(use);
                else
                    v.template RunBatches<kNumV, kSteps, kGroups, 1>(load_v, use, [&](auto i) {
                        if constexpr(kHasQK && i == kNumV - 1)
                            static_for<0, kKReadAhead, 1>{}([&](auto j) { k.Read(j, load_k); });
                    });
                WaitRead();
            }
            else
            {
                if constexpr(!kSoftmaxAtOnce)
                    static_for<0, kScores, 1>{}(softmax);
                k.Begin(k_loader(i_tile + 1, l));
            }

            if constexpr(kHasQK && !kFlushesInSoftmax)
                lds_flush_begin(flush_at);

            // No branch in here: the compiler would move the softmax behind it, out of the WMMAs.
            // Both halves of the wave store the same shrink.
            if constexpr(kHasQK)
                static_for<0, kOwnGroups, 1>{}([&](auto g) {
                    if constexpr(!kSoftmaxAtOnce)
                        row_sum[g] += sum[g] + Base::SwapHalves(sum[g]);
                    static_for<0, kBlocks, 1>{}([&](auto t) {
                        Base::StoreLds(p_lane + (own_p + g * kPGroupBytes + t * kPBlockBytes),
                                       p_new[g][t].Get());
                    });
                    Base::StoreLds(shrink_lane + (own_floats + g * kGroupFloats), own[g]);
                });
            wait_vmem_sources();
        };

        if(num_tiles > kFirstTiles)
        {
            s_waitcnt_lgkm<0>();
            lds_flush(flush_at);
            issue_tile(kFirstTiles);
        }
        if(num_tiles > 0)
        {
            wait_tile(0, kFirstTiles + 1);
            block_sync_lds();
            k.Begin(k_loader(0, lane));
            constexpr bool_constant<true> yes{};
            constexpr bool_constant<false> no{};
            run_round(0, yes, no, no);
            index_t i_tile = 1;
            for(; i_tile + Base::kAheadTiles < num_tiles; ++i_tile)
                run_round(i_tile, yes, yes, yes);
            for(; i_tile < num_tiles; ++i_tile)
                run_round(i_tile, yes, yes, no);
            Base::template PrefetchCode<0, kCodeEnd>();
            v.Begin(v_loader(num_tiles - 1, lane));
            run_round(num_tiles, no, yes, no);
        }

        // Every wave has some dims of all rows, but the statistics of its own only.
        block_sync_lds();
        if(lane < 16)
            static_for<0, kOwnGroups, 1>{}([&](auto g) {
                Base::StoreLds(shrink_base(lane) + (own_floats + g * kGroupFloats),
                               row_max[g] - Base::kPLog2);
                Base::StoreLds(shrink_base(lane) + (own_floats + g * kGroupFloats + kRowBytes),
                               row_sum[g]);
            });
        block_sync_lds();

        BlockResult r;
        wait_valu();
        static_for<0, kGroups, 1>{}([&](auto g) {
            static_for<0, kSteps, 1>{}([&](auto d) { r.group[g].o[d] = o[g][d]; });
            r.group[g].row_max =
                Base::template LoadLds<float>(shrink_base(lane) + g * kGroupFloats);
            r.group[g].row_sum =
                Base::template LoadLds<float>(shrink_base(lane) + (g * kGroupFloats + kRowBytes));
            r.group[g].weight_sum = Base::kIsFp8 ? weight_sum[g] : r.group[g].row_sum;
        });
        wait_vmem_sources(); // for the flush that can follow, which writes registers
        return r;
    }

    private:
    // A barrier in two halves, without the wait of block_sync_lds: past WaitRead every wave has
    // come to SignalRead.
    CK_TILE_DEVICE static void SignalRead()
    {
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        asm volatile("" ::: "memory");
    }
    CK_TILE_DEVICE static void WaitRead()
    {
        asm volatile("" ::: "memory");
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    }
#endif
};

} // namespace ck_tile
