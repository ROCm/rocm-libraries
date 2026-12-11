// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <stddef.h>
#include <stdint.h>

/**
 * @file HipdnnBackendCacheReport.h
 * @brief What a unified cache maintenance call did.
 */

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief What a cache maintenance call (publish, merge, pre-warm, export, import, prune) did.
 *
 * Every entry is verified before it is copied. A write-once entry already in the destination is
 * kept; a record goes through its namespace's merge rule; an entry whose bytes the destination
 * already holds is not rewritten.
 *
 * Versioned by size: the caller sets @ref structSize to `sizeof(hipdnnCacheReport_ext_t)` before
 * the call. Fields are only ever appended, so a caller built against an older header passes a
 * smaller size and the backend writes only the fields that fit within it; a caller built against
 * a newer header passes a larger size and the fields this backend does not know stay as the
 * caller set them. A size smaller than this first version is refused with
 * HIPDNN_STATUS_BAD_PARAM. The backend never writes @ref structSize.
 *
 * @since 0.6.0
 */
typedef struct
{
    size_t structSize; ///< Set by the caller to `sizeof(hipdnnCacheReport_ext_t)`.
    uint64_t added; ///< Entries written to the destination (export: written to the package).
    uint64_t skipped; ///< Entries the destination already held, or whose record it kept.
    uint64_t conflicts; ///< Write-once entries the destination holds with other bytes; kept.
    uint64_t failed; ///< Entries that could not be read, verified or written.
    uint64_t removedEntries; ///< Entries prune removed.
    uint64_t removedBytes; ///< Bytes prune removed.
} hipdnnCacheReport_ext_t;

#ifdef __cplusplus
}
#endif
// NOLINTEND
