/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * gemm_universal_rules.h -- INTERNAL: the one C++ home of the universal GEMM
 * validity rules (Python gemm_universal.is_valid_spec).
 *
 *   Python (gemm_universal.py)        C++ (gemm_spec.cpp)
 *   is_valid_spec(spec, arch)    ->   rocke_gemm_universal_rules(spec, arch, ext, ...)
 *
 * Two callers share it:
 *   - the C++ engine's rocke_gemm_universal_is_valid_spec (ext NULL: the
 *     Python-engine-only levers hold their defaults, and the refusals of what
 *     the C++ engine cannot build apply);
 *   - the C++ dispatcher's is_valid_spec_x (gemm_dispatch_valid.cpp), which
 *     passes its full mirror of the Python spec (every TraitSpec field) so the
 *     rules of the Python-engine-only levers apply too, and the verdict is
 *     Python's.
 * The rules run in Python's order with Python's reason text, so both callers
 * report the reason Python reports.
 */
#ifndef ROCKE_INSTANCES_COMMON_GEMM_UNIVERSAL_RULES_H
#define ROCKE_INSTANCES_COMMON_GEMM_UNIVERSAL_RULES_H

#include <stddef.h>
#include <stdint.h>

#include <string>

#include "rocke/gemm_dispatch.h"
#include "rocke/instance_gemm_universal.h"

/* What the dispatcher adds to an engine spec. */
typedef struct rocke_gemm_rules_ext
{
    /* The full Python spec mirror the engine spec was converted from (its
     * Python-engine-only levers); NULL = those levers at their defaults. A
     * non-NULL `full` also drops the refusals of bodies only the C++ engine
     * lacks (it describes what Python builds). */
    const rocke::gemm_dispatch::UGemm* full;
    /* CUs of the stream-K co-residency bound (helpers.split_k.num_cus); 0 =
     * the arch table. */
    int64_t num_cus;
    /* The tensor GETT side channel is attached (spec._gett) and its
     * a_sub_perm (gemm_mn_operand); the engine spec's own _gett also counts. */
    bool gett;
    bool a_sub_perm;
} rocke_gemm_rules_ext_t;

/* is_valid_spec(spec, arch) with the dispatcher's additions (`ext` may be
 * NULL). Writes "ok" or Python's reason to `reason` (bounded by `reason_cap`,
 * truncated past it). */
bool rocke_gemm_universal_rules(const rocke_gemm_universal_spec_t* spec,
                                const char* arch,
                                const rocke_gemm_rules_ext_t* ext,
                                char* reason,
                                size_t reason_cap);

/* The engine spec of a dispatcher spec: every TraitSpec field the C struct
 * carries (the generated gemm_dispatch_fields.inc list, so a new mirrored
 * field is converted without an edit here). The strings are borrowed from
 * `u`, which must outlive the result. */
rocke_gemm_universal_spec_t rocke_gemm_dispatch_engine_spec(const rocke::gemm_dispatch::UGemm& u);

namespace rocke
{
namespace gemm_dispatch
{
namespace detail
{

/* The Python-only helpers the rules call when ext->full is set (their homes
 * are gemm_dispatch_valid.cpp): "" = no error, else Python's text. */
/* gemm_universal.sia_table (the ValueError text) */
std::string rules_sia_table_error(const UGemm& s);
/* gemm_asm_loop.check_table(table_events(tr)) (the ValueError / KeyError text) */
std::string rules_asm_table_error(const Trait& tr);
/* gemm_asm_loop.check_skew(tr) */
std::string rules_asm_skew_error(const Trait& tr);
/* gemm_mn_operand.mn_layout_error / mn_lds_extra_bytes over the full spec
 * (the VGPR-staged MN loader's vp_mn_* levers included) */
std::string rules_mn_layout_error(const UGemm& s, const std::string& arch, bool a_sub_perm);
int64_t rules_mn_lds_extra_bytes(const UGemm& s, bool a_sub_perm);

} // namespace detail
} // namespace gemm_dispatch
} // namespace rocke

#endif /* ROCKE_INSTANCES_COMMON_GEMM_UNIVERSAL_RULES_H */
