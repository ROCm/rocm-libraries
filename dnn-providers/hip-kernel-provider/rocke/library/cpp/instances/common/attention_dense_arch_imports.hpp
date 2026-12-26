// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The names every arch dense builder imports from rocke_dense_common. Included
// INSIDE an arch namespace (no include guard: each arch namespace includes it once),
// after that namespace declares
//     using Spec = <arch spec type>;
//     inline constexpr const char* arch_name = "<gfxNNN>";
// Declarations, not a using-directive, so an arch-local name never becomes
// ambiguous with a common one.
using rocke_dense_common::Builder;
using rocke_dense_common::Decoded;
using rocke_dense_common::DecodeRuntime;
using rocke_dense_common::emit_o_store;
using rocke_dense_common::emit_segment_store;
using rocke_dense_common::FastDivPair;
using rocke_dense_common::Fp8KvLoadArgs;
using rocke_dense_common::issue_fp8_kv_dequant_tile_load;
using rocke_dense_common::LdsDmaDwords;
using rocke_dense_common::log2e;
using rocke_dense_common::max_block_n;
using rocke_dense_common::max_head_size;
using rocke_dense_common::PageBounds;
using rocke_dense_common::paged_ceil_tiles;
using rocke_dense_common::paged_kv_rsrcs;
using rocke_dense_common::paged_kv_tail_tile;
using rocke_dense_common::paged_page_bytes;
using rocke_dense_common::paged_page_bytes_ir;
using rocke_dense_common::paged_seq_setup;
using rocke_dense_common::paged_wave_view;
using rocke_dense_common::PagedKvRsrcs;
using rocke_dense_common::PagedSeq;
using rocke_dense_common::PagedWaveView;
using rocke_dense_common::pointer_param;
using rocke_dense_common::segment_params;
using rocke_dense_common::segment_tile_range;
using rocke_dense_common::Type;
using rocke_dense_common::V;

inline const Spec& checked_native_tile(Builder* b, const Spec& spec)
{
    rocke_dense_common::check_native_tile(b, arch_name, spec.base);
    return spec;
}
