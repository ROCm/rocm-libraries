/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * rocke/lower_llvm_internal.h -- PRIVATE shared declarations for the C99 port of
 * rocke.core.lower_llvm. NOT a public API: only the lower_llvm translation
 * units include this. The public contract is rocke/lower_llvm.h.
 *
 * The Python lowerer is one stateful object, ``_Lowerer``, with ~140 per-op
 * methods, a block/CFG model, a flavor-keyed intrinsic-declaration table, an
 * smem-global pre-pass, a scf.for/if CFG builder, and an ISA backend. This
 * header is the cross-bucket surface: the ``rocke_lower_t`` state struct, the
 * ``_Block`` model, the ISA backend, the op-dispatch table, and every helper a
 * parallel body file calls.
 *
 * DEFINITIONS of everything declared here live in BUCKET 0
 * (lower_llvm_core.c). The other buckets only call them. The per-op handlers
 * are NOT declared here individually; they are reached through the dispatch
 * table that bucket 0 builds (rocke_ll_dispatch), and each bucket registers its
 * own handlers via a per-bucket rocke_ll_register_<bucket>() hook (see below).
 *
 * Naming: internal helpers are prefixed rocke_ll_ (ll = lower_llvm) to keep them
 * out of the public rocke_ / rocke_b_ namespace.
 *
 * These declarations live in the internal C++ namespace ckc (the engine's
 * private symbols). The public lowerer entry points (rocke_lower_kernel_to_llvm
 * in rocke/lower_llvm.h) stay at global scope under extern "C" -- they are the
 * stable ABI. Everything here is private to the lower_llvm_*.c translation
 * units, which open `namespace ckc` around their bodies.
 */
#ifndef ROCKE_LOWER_LLVM_INTERNAL_H
#define ROCKE_LOWER_LLVM_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rocke/arch_domain.h"
#include "rocke/arena.h"
#include "rocke/ir.h"
#include "rocke/llvm_profile_internal.h"
#include "rocke/lower_llvm.h"
#include "rocke/strbuf.h"
#include "rocke/vec.h"

namespace ckc
{

/* CDNA buffer-resource-descriptor DWORD3 (Python ISABackend.buffer_rsrc_word3
 * == 0x00027000). RDNA word3 differs (0x31014000) -- see backend struct. */
#define ROCKE_LL_BUFFER_RSRC_WORD3_CDNA 0x00027000
/* RDNA (gfx10/11/12) "raw" SRD DWORD3 (Python Gfx11RdnaBackend.buffer_rsrc_word3
 * == 0x31014000). gfx11/gfx12 share this value. */
#define ROCKE_LL_BUFFER_RSRC_WORD3_RDNA 0x31014000

/* ====================================================================== */
/* Intrinsic-declaration table                                            */
/* ====================================================================== */

/* One row of the _INTRINSIC_DECLS dict: a stable key (the _need(...) lookup
 * key, flavor-agnostic) and the LLVM `declare` text. Insertion order in the
 * table array drives finalize() emit order, exactly like the Python dict. */
typedef struct rocke_ll_decl
{
    const char* key;
    const char* decl; /* may be overridden per-flavor; see overrides table */
} rocke_ll_decl_t;

/* The base (LLVM20) declaration table and its length (Python _INTRINSIC_DECLS,
 * insertion-ordered). */
extern const rocke_ll_decl_t ROCKE_LL_INTRINSIC_DECLS[];
extern const int ROCKE_LL_INTRINSIC_DECLS_COUNT;

/* Per-generation overrides: each array holds only the entries whose text
 * changed AT that declaration ABI generation (same keys as the base table,
 * different decl text). A generation inherits every older generation's array
 * in rocke_ll_declaration_abi_t order. */
extern const rocke_ll_decl_t ROCKE_LL_INTRINSIC_DECLS_LLVM22_OVERRIDES[];
extern const int ROCKE_LL_INTRINSIC_DECLS_LLVM22_OVERRIDES_COUNT;

/* LLVM24's own overrides (Python _INTRINSIC_DECLS_LLVM24_OVERRIDES):
 * the named-barrier declarations with addrspace(15) pointers. */
extern const rocke_ll_decl_t ROCKE_LL_INTRINSIC_DECLS_LLVM24_OVERRIDES[];
extern const int ROCKE_LL_INTRINSIC_DECLS_LLVM24_OVERRIDES_COUNT;

/* One declaration ABI generation's own override array (NULL/0 for LLVM20,
 * which is the base, and for a generation with no text of its own). */
const rocke_ll_decl_t* rocke_ll_declaration_abi_own_overrides(rocke_ll_declaration_abi_t abi,
                                                              int* out_count);

/* The resolved declaration table of one flavor (Python _decls_for_flavor):
 * rocke_ll_decl_text gives one key's text -- the newest override at or below
 * the generation `flavor`'s emission profile selects, else the base text, else
 * a matrix call's derived declaration; NULL for an unknown key or a flavor
 * without a profile. rocke_ll_decl_at gives entry `index` in emit order, which
 * is the base table's order, index in [0, ROCKE_LL_INTRINSIC_DECLS_COUNT). */
const char* rocke_ll_decl_text(rocke_llvm_flavor_t flavor, const char* key);
rocke_ll_decl_t rocke_ll_decl_at(rocke_llvm_flavor_t flavor, int index);

/* The keys the matrix-call table adds after the base table, in emit order
 * (Python _decls_for_flavor's last rung): the first call per key, in table
 * order, skipping keys the base table holds. NULL past the end;
 * rocke_ll_decl_text resolves each key's text. */
const char* rocke_ll_matrix_decl_key_at(int index);

/* ---------------------------------------------------------- anyptr overloads */

/* One accepted address space of a pointer operand, with the LLVM pointer text
 * that names it. Mirrors one entry of the Python _S_PREFETCH_INST_PTR_TYPES /
 * _AV_B128_PTR_TYPES / _GLOBAL_LOAD_PTR_TYPES dicts; an entry of an
 * llvm_anyptr_ty intrinsic's table needs a matching "<key>.p<space>" row in
 * ROCKE_LL_INTRINSIC_DECLS. */
typedef struct rocke_ll_anyptr_space
{
    int space;
    const char* ptr_ty;
} rocke_ll_anyptr_space_t;

extern const rocke_ll_anyptr_space_t ROCKE_LL_S_PREFETCH_INST_PTR_TYPES[];
extern const int ROCKE_LL_S_PREFETCH_INST_PTR_TYPES_COUNT;
extern const rocke_ll_anyptr_space_t ROCKE_LL_S_PREFETCH_DATA_PTR_TYPES[];
extern const int ROCKE_LL_S_PREFETCH_DATA_PTR_TYPES_COUNT;
extern const rocke_ll_anyptr_space_t ROCKE_LL_AV_B128_PTR_TYPES[];
extern const int ROCKE_LL_AV_B128_PTR_TYPES_COUNT;
extern const rocke_ll_anyptr_space_t ROCKE_LL_GLOBAL_LOAD_PTR_TYPES[];
extern const int ROCKE_LL_GLOBAL_LOAD_PTR_TYPES_COUNT;

/* The resolver that consumes these tables is rocke_ll_anyptr_space, declared
 * with the other rocke_lower_t helpers below. */

/* ====================================================================== */
/* ISA backend (the gfx-keyed LLVM details)                               */
/* ====================================================================== */

/* The C analog of rocke.core.isa.backend.ISABackend. For the CDNA targets we
 * port (gfx942 / gfx950) every field is a shared constant or one of two
 * waitcnt encoders, so a plain struct with a function pointer for the waitcnt
 * encoder suffices -- no vtable explosion. RDNA WMMA emission is out of scope
 * (the FROZEN ir.h exposes no WMMA opcodes); emit_mma routes tile.mma to the
 * matching tile.<op_id> CDNA handler.
 *
 * encode_waitcnt: -1 for a counter means "no wait" (architectural max). */
/* WMMA-capability discriminator for the lowering path. CDNA/MFMA targets
 * reject WMMA; RDNA3/3.5 (gfx11), RDNA4 (gfx12) and gfx1250 emit it. Each
 * family's op_ids are distinct (``wmma_*`` / ``wmma_gfx12_*`` /
 * ``wmma_gfx1250_*``), so the kind only needs to separate "rejects WMMA" from
 * "emits WMMA" -- the op_id picks the atom.
 *
 * gfx1250 is a CDNA part but is programmed on the GFX12 model, and Python
 * models it the same way (Gfx1250Backend derives from Gfx12RdnaBackend). It is
 * ROCKE_LL_ISA_RDNA here for exactly that reason: this enum is about who emits
 * WMMA, not about the marketing family. */
typedef enum rocke_ll_isa_kind
{
    ROCKE_LL_ISA_CDNA = 0, /* gfx908/gfx90a/gfx942/gfx950 (MFMA)         */
    ROCKE_LL_ISA_RDNA /* gfx11 / gfx12 / gfx1250 (WMMA)             */
} rocke_ll_isa_kind_t;

/* Forward declaration: the backend struct below carries emit hooks that take
 * the lowerer, and the lowerer struct (defined further down) carries a pointer
 * to a backend, so one of the two has to be named before it is complete. */
typedef struct rocke_lower rocke_lower_t;

/* The (decl_key, intrinsic, return type) triple a ds_read_tr16_b128 lowering
 * needs. Python ISABackend.ds_tr16_b128_spec returns the same 3-tuple.
 * `ret_ty` is the intrinsic's LLVM return type: "<8 x i16>" on the
 * type-agnostic gfx950 opcode (the handler then bitcasts to the op's element
 * type) or "<8 x half>" / "<8 x bfloat>" on gfx1250, where the opcode is
 * overloaded on the element type and no reinterpret is needed. */
typedef struct rocke_ll_tr16_spec
{
    const char* decl_key;
    const char* intrinsic;
    const char* ret_ty;
} rocke_ll_tr16_spec_t;

typedef struct rocke_isa_backend
{
    const char* gfx; /* "gfx950", "gfx942", ...                     */
    const char* datalayout; /* ROCKE_LL_DATALAYOUT                           */
    const char* triple; /* ROCKE_LL_TRIPLE                               */
    int buffer_rsrc_word3;
    int (*encode_waitcnt)(int vmcnt, int expcnt, int lgkmcnt);
    rocke_ll_isa_kind_t kind; /* CDNA (reject WMMA) vs RDNA (emit WMMA)      */
    /* Python ISABackend.has_async_lds_counter: the gfx1250 dedicated async-DMA
     * counter (s_wait_asynccnt + global_load_async_to_lds). True only on
     * gfx1250; elsewhere s_wait_asynccnt lowers to nothing. Declared as a
     * backend fact rather than tested by gfx-string prefix so the capability
     * has one definition site per backend, as in Python. */
    bool has_async_lds_counter;
    /* Python Gfx1250Backend.blocks_ds_load_tr16: when true, vec==8
     * smem_load_vN emits `volatile` to block the WMMA-aware backend pass from
     * substituting ds_load_tr16_b128 (transposed LDS read) for the plain
     * sequential ds_read_b128. Row-major LDS tiles (stored for coalesced
     * writes) are mis-read by ds_load_tr16_b128, producing garbage WMMA
     * inputs. Volatile is opaque to the substitution. True only on gfx1250. */
    bool blocks_ds_load_tr16;
    /* Python ISABackend.emits_legacy_s_waitcnt. gfx1250 replaced the
     * monolithic s_waitcnt with split counters (s_wait_dscnt / s_wait_loadcnt
     * / ...) and llvm.amdgcn.s.waitcnt is NOT selectable there, so tile.s_waitcnt
     * must emit nothing rather than an instruction the backend cannot select. */
    bool emits_legacy_s_waitcnt;
    /* Python ISABackend.emit_lds_barrier_drain: the memory wait that has to
     * precede an LDS workgroup barrier. A function pointer because the two
     * families emit different *text*, not a different immediate --
     * gfx9/10/11 emit one monolithic s_waitcnt, gfx1250 emits split
     * s_wait_loadcnt / s_wait_dscnt calls. */
    void (*emit_lds_barrier_drain)(rocke_lower_t* L, bool drain_vmem);
    /* Python ISABackend.ds_tr16_b128_spec. Returns false when the element type
     * is one the opcode cannot carry (the caller then fails with the same
     * message Python raises). */
    bool (*ds_tr16_b128_spec)(const char* elem_type, rocke_ll_tr16_spec_t* out);
    /* Python ISABackend.has_fp8_scale_conversion: the fused scale-and-convert
     * fp8/bf8 instructions (v_cvt_scalef32_pk_f32_fp8 / _bf8). True only on
     * gfx950. Elsewhere LLVM may still select the intrinsic and write an
     * encoding the GPU does not have, so the lowerer refuses the ops. */
    bool has_fp8_scale_conversion;
    /* Python ISABackend.splits_global_address: a global access indexed by
     * wave-uniform terms plus one per-lane term is emitted as a GEP chain,
     * uniform terms first (rocke_ll_global_gep), so the AMDGPU backend can
     * address it with an SGPR base and a VGPR offset. Set per RDNA target
     * (Python _GLOBAL_ADDRESS_SPLIT_TARGETS); false elsewhere. */
    bool splits_global_address;
} rocke_isa_backend_t;

/* Resolve a gfx string to its backend (Python backend_for). Returns the
 * target's shared, read-only table row, whose datalayout and triple are unset
 * (a lowering fills them in its own copy, rocke_lower.backend_resolved); safe
 * to call from any thread. Returns NULL and sets *st to ROCKE_ERR_VALUE for a
 * NULL arch (there is no default) and to ROCKE_ERR_KEY for an unknown one. */
const rocke_isa_backend_t* rocke_ll_backend_for(const char* arch, rocke_status_t* st);

/* The two CDNA waitcnt encoders (Python _encode_waitcnt_gfx9_10 /
 * _encode_waitcnt_gfx11). gfx11 is registered for completeness; the CDNA
 * lowering path uses gfx9_10. */
int rocke_ll_encode_waitcnt_gfx9_10(int vmcnt, int expcnt, int lgkmcnt);
int rocke_ll_encode_waitcnt_gfx11(int vmcnt, int expcnt, int lgkmcnt);

/* The two LDS-barrier drains (Python ISABackend.emit_lds_barrier_drain and the
 * Gfx1250Backend override). Defined in the control bucket alongside the
 * barrier handlers that call them through the backend. */
void rocke_ll_emit_lds_barrier_drain_legacy(rocke_lower_t* L, bool drain_vmem);
void rocke_ll_emit_lds_barrier_drain_split(rocke_lower_t* L, bool drain_vmem);

/* The gfx1250 ds_read_tr16_b128 opcode selection (Python
 * Gfx1250Backend.ds_tr16_b128_spec). Defined in the crosslane bucket alongside
 * the handler. Other backends leave the pointer NULL. */
bool rocke_ll_tr16_spec_b128_gfx1250(const char* elem_type, rocke_ll_tr16_spec_t* out);

/* ====================================================================== */
/* Block / CFG model (Python _Block)                                      */
/* ====================================================================== */

/* A basic block: a label and a growable list of emitted IR lines, plus a
 * `terminated` flag. Lines are arena-owned strdup'd strings (Python list of
 * str). Mirrors _Block; `emit` is rocke_ll_block_emit. */
typedef struct rocke_ll_block
{
    const char* label;
    ROCKE_VEC(char*) lines; /* arena-backed; each line includes no trailing \n */
    bool terminated;
} rocke_ll_block_t;

/* ====================================================================== */
/* Debug metadata (Python _DebugInfo)                                     */
/* ====================================================================== */

/* LLVM drops every !dbg attachment in a module that does not carry this flag,
 * silently and with no diagnostic, so it is not optional. */
#define ROCKE_LL_DEBUG_INFO_VERSION 3

/* finalize hardcodes low metadata ids for the AMDGPU markers (fp-atomic, agent
 * scope). Debug nodes start above them and are numbered in a fixed allocation
 * order, which is what lets this engine reproduce the Python bytes exactly. */
#define ROCKE_LL_DEBUG_MD_BASE 10

/* IRBuilder caps a captured chain at 16 frames (ir._MAX_LOC_FRAMES). */
#define ROCKE_LL_DEBUG_MAX_FRAMES 16

/* One authoring call-stack entry parsed out of an Op.loc (Python _Frame). */
typedef struct rocke_ll_dbg_frame
{
    const char* path;
    int line;
    int col;
    const char* func;
} rocke_ll_dbg_frame_t;

/* path -> metadata id (the _file_ids / _block_ids dicts). */
typedef struct rocke_ll_dbg_str_id
{
    const char* key;
    int id;
} rocke_ll_dbg_str_id_t;

/* (path, func) -> DISubprogram id (the _inlined_subprograms dict). */
typedef struct rocke_ll_dbg_func_id
{
    const char* path;
    const char* func;
    int id;
} rocke_ll_dbg_func_id_t;

/* (frame, scope, parent) -> DILocation id (the _locations dict). Keying on the
 * parent as well is what keeps two call sites of the same helper distinct. */
typedef struct rocke_ll_dbg_loc
{
    const char* path;
    const char* func;
    int line;
    int col;
    int scope;
    int parent; /* -1 when this is the outermost frame */
    int id;
} rocke_ll_dbg_loc_t;

/* How many lines a block held before an op lowered into it, so only what that
 * op added gets its location (Python's marks dict, keyed on block identity). */
typedef struct rocke_ll_dbg_mark
{
    const rocke_ll_block_t* block;
    size_t len;
} rocke_ll_dbg_mark_t;

/* Line-table debug metadata assembled from the Op.loc of lowered ops. Line
 * tables only: enough for a profiler to map a program counter back to the
 * Python line that emitted it, without the variable and type DWARF a
 * source-level debugger would want. */
typedef struct rocke_ll_debug
{
    const char* kernel_name;
    int flag_id;
    int empty_id;
    int subroutine_id;
    int primary_file_id;
    int cu_id;
    int subprogram_id;
    int next_id;
    const char* primary_file; /* NULL until the first location is interned */
    int primary_line;
    ROCKE_VEC(rocke_ll_dbg_str_id_t) file_ids;
    ROCKE_VEC(rocke_ll_dbg_str_id_t) block_ids;
    ROCKE_VEC(rocke_ll_dbg_func_id_t) inlined;
    ROCKE_VEC(rocke_ll_dbg_loc_t) locations;
    ROCKE_VEC(char*) nodes; /* rendered in allocation order, which is id order */
} rocke_ll_debug_t;

/* ====================================================================== */
/* Lowerer state (Python _Lowerer)                                        */
/* ====================================================================== */

/* One entry of the smem-global pre-pass: the @global name and its smem type. */
typedef struct rocke_ll_smem_global
{
    const char* gname; /* "@<short>.<kernel>" */
    const rocke_type_t* stype; /* the SmemType (kind == ROCKE_TYPE_SMEM)         */
} rocke_ll_smem_global_t;

/* IR-value-name -> @global-name mapping for smem allocs (Python
 * _smem_storage_name dict). Linear lookup (few allocs per kernel). */
typedef struct rocke_ll_smem_name
{
    const char* value_name; /* the IR Value name (with leading '%')        */
    const char* gname;
} rocke_ll_smem_name_t;

/* One cached smem base pointer: the byte-level GEP SSA name computed for
 * `gname` inside basic block `block`. Reused for later accesses of the same
 * allocation in the same block (which the GEP dominates), so a non-zero-offset
 * allocation accessed many times emits just one base GEP. Python
 * _smem_base_cache keyed by (block label, gname); here we key on the block
 * pointer -- one distinct arena object per block -- which groups identically. */
typedef struct rocke_ll_smem_base_cache
{
    const rocke_ll_block_t* block;
    const char* gname;
    const char* base;
} rocke_ll_smem_base_cache_t;

/* Provenance of an i64 LDS address (smem_addr_of / smem_ptr_add result). */
typedef struct
{
    const rocke_value_t* value;
    const char* gname;
} rocke_ll_lds_prov_t;

/* Wave uniformity and i32 bounds of a kernel's values (Python _IndexFacts).
 * Defined in lower_llvm/index_facts.cpp; arena-owned. */
typedef struct rocke_ll_index_facts rocke_ll_index_facts_t;

/* A "needed intrinsic" record: the decl key plus the resolved decl text. The
 * decl text is captured at _need() time so dynamically-built decls (Python
 * self._decls[intrin] = ... for vector smax) are preserved in emit order. */
typedef struct rocke_ll_need
{
    const char* key;
    const char* decl; /* the flavor-resolved declaration line        */
} rocke_ll_need_t;

/* The full lowerer state. Allocated on the stack of the entry point; its arena
 * owns every transient string/array. The strbuf `out` (in finalize) is the one
 * heap buffer. */
struct rocke_lower
{
    rocke_arena_t arena; /* owns blocks, lines, fresh names    */
    const rocke_kernel_def_t* kernel;
    const rocke_isa_backend_t* backend; /* &backend_resolved once running  */
    rocke_isa_backend_t backend_resolved; /* the target's row + datalayout/triple */
    rocke_llvm_flavor_t flavor; /* resolved (never AUTO once running) */
    /* The arch-domain lane's mode, read once per lowering at entry. */
    rocke_arch_domain_mode_t arch_domain_mode;

    /* block model */
    ROCKE_VEC(rocke_ll_block_t*) blocks; /* blocks[len-1] is _current()       */
    int block_counter;
    int tmp_counter;

    /* needed intrinsics, in first-need order (drives a sorted-by-table emit in
     * finalize; the table order is canonical, this set records membership). */
    ROCKE_VEC(rocke_ll_need_t) needs;
    bool needs_fp_atomic_md; /* _needs_fp_atomic_md      */
    bool needs_av_scope_md; /* agent-scope metadata for av.load/store.b128 */
    bool needs_nontemporal_md; /* _needs_nontemporal_md: "!5 = !{i32 1}" */

    /* dynamically-registered decls (Python self._decls mutation, e.g. vector
     * smax registers "llvm.smax.vNiW"). Keyed; consulted by _need fallback. */
    ROCKE_VEC(rocke_ll_decl_t) dyn_decls;

    /* smem pre-pass */
    ROCKE_VEC(rocke_ll_smem_global_t) smem_globals;
    ROCKE_VEC(rocke_ll_smem_name_t) smem_names;

    /* smem pool: one unified addrspace(3) buffer; per-allocation byte offsets.
     * Populated by rocke_ll_compute_smem_layout() after _collect_smem. */
    ROCKE_VEC(int) smem_offsets; /* parallel to smem_globals: byte offset per alloc */
    /* LDS alias scopes (kernel attr lds_alias_scopes; Python _lds_aa*). */
    bool lds_aa; /* attr set */
    bool lds_aa_used; /* any access annotated -> render metadata */
    ROCKE_VEC(int) smem_sizes; /* parallel to smem_globals: pool bytes, -1 if unused */
    ROCKE_VEC(rocke_ll_lds_prov_t) lds_prov; /* i64 LDS address value -> gname */
    int smem_pool_size; /* total pool size in bytes (rounded to 16) */
    const char* smem_pool_name; /* "@smem_pool.<kernel>" */
    /* The GPU-check word's symbol once a tile.gpu_check_failed stores to it
     * (Python _gpu_check_word); NULL until then. */
    const char* gpu_check_word;
    ROCKE_VEC(rocke_ll_smem_base_cache_t) smem_base_cache; /* per-(block,alloc) base ptr */

    /* scf.for yield recording stack (Python _yield_stack: list of list[str]).
     * Each frame is a vector of operand strings. */
    ROCKE_VEC(ROCKE_VEC(const char*) *) yield_stack;

    /* Set by rocke_ll_collect_index_facts on targets that split global
     * addresses (Python _index_facts); NULL keeps every global address one
     * GEP. */
    rocke_ll_index_facts_t* index_facts;

    /* unroll trailing-sync elision marker (Python _unroll_elide_sync_op):
     * points at the specific tile.sync op to skip, or NULL. */
    const rocke_op_t* unroll_elide_sync_op;

    /* The names the headers of the rolled scf.for loops lowered so far define
     * (Python _loop_header_names; see ll_claim_loop_header_names). */
    ROCKE_VEC(const char*) loop_header_names;

    /* DWARF line-table metadata, or NULL when the kernel was built without
     * location capture (Python self._debug). */
    rocke_ll_debug_t* debug;

    /* Scratch: per-op block-length marks, reused across ops (Python's marks
     * dict). Nested lower_op calls append and restore len so they do not
     * clobber the parent. */
    ROCKE_VEC(rocke_ll_dbg_mark_t) dbg_marks;

    /* sticky error (the lowerer has no builder to carry it). */
    rocke_status_t status;
    char* err; /* arena-owned, ROCKE_ERR_MSG_CAP cap   */
}; /* rocke_lower_t typedef'd forward, above the backend struct */

/* ====================================================================== */
/* Error model                                                            */
/* ====================================================================== */

/* Raise the lowering failure as a ckc::Error (mirroring the Python `raise`),
 * printf style. [[noreturn]]: it never returns -- the throw unwinds to the
 * lowerer boundary (rocke_lower_kernel_to_llvm), which translates it back into the
 * legacy status code + caller `err` buffer, so the extern "C" ABI is unchanged.
 * Any statement following a rocke_ll_fail() call is therefore unreachable. */
[[noreturn]] void rocke_ll_fail(rocke_lower_t* L, rocke_status_t st, const char* fmt, ...);

/* True if the lowerer is usable (non-null). The lowerer no longer carries a
 * sticky error -- a failure raises instead -- so this is just a null guard. */
bool rocke_ll_live(const rocke_lower_t* L);

/* The recorded target fact that admits an LLVM-23-only operation (Python
 * _OpTargetFact). The memory.* flags name one hardware feature each;
 * target_family gfx12_cdna covers the instructions no flag records: the split
 * and named barriers, s_setreg (hardware-register field layouts differ between
 * families), global_load_tr16_b128 and global_store_async_from_lds. */
typedef enum rocke_ll_target_fact
{
    ROCKE_LL_FACT_TDM, /* memory.has_tdm */
    ROCKE_LL_FACT_CLUSTER_LAUNCH, /* memory.has_cluster_launch */
    ROCKE_LL_FACT_MULTICAST_LOAD, /* memory.has_multicast_load */
    ROCKE_LL_FACT_SCALAR_DATA_PREFETCH, /* memory.has_scalar_data_prefetch */
    ROCKE_LL_FACT_GLOBAL_PREFETCH, /* memory.has_global_prefetch */
    ROCKE_LL_FACT_GFX12_CDNA_FAMILY /* target_family gfx12_cdna */
} rocke_ll_target_fact_t;

/* Fail unless the target records `fact` and the flavor is llvm23 (Python
 * _Lowerer._require_llvm23_target_fact). The rule reads the target's facts,
 * never its name, so a target whose row records the fact lowers `op` with no
 * code change. */
void rocke_ll_require_llvm23_target_fact(rocke_lower_t* L,
                                         const char* op,
                                         rocke_ll_target_fact_t fact);

/* ====================================================================== */
/* Core plumbing (Python _Lowerer helpers) -- DEFINED IN BUCKET 0         */
/* ====================================================================== */

/* Current (top-of-stack) block (Python _current). Never NULL on a live L. */
rocke_ll_block_t* rocke_ll_current(rocke_lower_t* L);

/* Push a new block "<base>.<++block_counter>" (Python _new_block) and return
 * it; it becomes _current. */
rocke_ll_block_t* rocke_ll_new_block(rocke_lower_t* L, const char* base);

/* Block at index `idx` in L->blocks (helper for the half-block / for-CFG
 * back-patching that the Python code does via self._blocks[i]). */
rocke_ll_block_t* rocke_ll_block_at(rocke_lower_t* L, int idx);
int rocke_ll_block_count(const rocke_lower_t* L);

/* Append a line to block `blk` (Python _Block.emit): strdup's `line` into the
 * arena. Fails (sticky) if the block is already terminated. */
void rocke_ll_block_emit(rocke_lower_t* L, rocke_ll_block_t* blk, const char* line);
/* printf form of the above. */
void rocke_ll_block_emitf(rocke_lower_t* L, rocke_ll_block_t* blk, const char* fmt, ...);

/* Shorthand: emit into the CURRENT block (the dominant `self._current().emit`
 * idiom). printf form. */
void rocke_ll_emit(rocke_lower_t* L, const char* line);
void rocke_ll_emitf(rocke_lower_t* L, const char* fmt, ...);

/* Fresh temp SSA name "%<hint>.<++tmp_counter>" (Python _fresh). Arena-owned;
 * stable for the lowerer's lifetime. */
const char* rocke_ll_fresh(rocke_lower_t* L, const char* hint);

/* ====================================================================== */
/* Debug metadata (Python _DebugInfo) -- DEFINED IN debug.cpp             */
/* ====================================================================== */

/* Allocate the per-kernel debug state. Called only when the kernel carries the
 * debug_info attr, so a kernel built without location capture pays nothing. */
rocke_ll_debug_t* rocke_ll_debug_create(rocke_lower_t* L, const char* kernel_name);

/* Whether any location was interned; false means render nothing and leave the
 * define line bare (Python has_locations). */
bool rocke_ll_debug_has_locations(const rocke_ll_debug_t* D);

/* Intern an Op.loc and return the innermost !DILocation id, or -1 when the
 * location carries no usable frame (Python location_id). */
int rocke_ll_debug_location_id(rocke_lower_t* L, rocke_ll_debug_t* D, const char* loc);

/* Attach ", !dbg !<id>" to the lines `blk` grew from `start` on (Python
 * annotate). */
void rocke_ll_debug_annotate(rocke_lower_t* L, rocke_ll_block_t* blk, size_t start, int dbg);

/* Append the module-level debug metadata block (Python render). */
void rocke_ll_debug_render(rocke_lower_t* L, const rocke_ll_debug_t* D, rocke_strbuf_t* out);

/* Mark an intrinsic as needed by its canonical key (Python _need). Resolves
 * the decl text now (flavor overrides + dyn_decls) so emit order is the table
 * order and dynamic decls survive. No-op if already present. */
void rocke_ll_need(rocke_lower_t* L, const char* key);

/* Register a dynamically-built decl (Python self._decls[key] = decl) then mark
 * it needed. Used by vector.smax. */
void rocke_ll_need_dynamic(rocke_lower_t* L, const char* key, const char* decl);

/* ====================================================================== */
/* Operand / type rendering (Python _operand, _operand_with_type,         */
/* _llvm_type, _smem_storage_type, constant folding) -- BUCKET 0          */
/* ====================================================================== */

/* Textual LLVM operand for a Value: inlines arith.constant literals (i/f32/f16
 * hex), else returns the SSA name. Mirrors _operand. Returned string is
 * arena-owned (constants formatted on demand). */
const char* rocke_ll_operand(rocke_lower_t* L, const rocke_value_t* v);

/* "<type> <operand>" (Python _operand_with_type). */
const char* rocke_ll_operand_with_type(rocke_lower_t* L, const rocke_value_t* v);

/* Emit one `bitcast` of `v` to `register_type` and return the new name
 * (Python _Lowerer._reinterpret). Only renders: the caller has established
 * that the bit widths match (rocke_mma_operand_needs_reinterpret). */
const char* rocke_ll_reinterpret(rocke_lower_t* L,
                                 const rocke_value_t* v,
                                 const rocke_type_t* register_type);

/* Map an IR Type to its LLVM textual form (Python _llvm_type). Sets NOTIMPL on
 * an unmapped type and returns "" . */
const char* rocke_ll_llvm_type(rocke_lower_t* L, const rocke_type_t* t);

/* LLVM text for a kernel parameter, honouring the addr_space override (P17)
 * (Python _param_llvm_type). Used by the function header AND by call sites
 * passing the param, so the two can never name different types. */
const char* rocke_ll_param_llvm_type(rocke_lower_t* L, const rocke_param_t* p);

/* LLVM pointer text for an operand as the module sees it: the function
 * header's type for a kernel param, else the IR type (Python
 * _Lowerer._ptr_llvm_type). */
const char* rocke_ll_value_ptr_type(rocke_lower_t* L, const rocke_value_t* v);

/* The kernel parameter `v` names, or NULL for any other value (Python
 * _Lowerer._param_of). */
const rocke_param_t* rocke_ll_value_param(const rocke_lower_t* L, const rocke_value_t* v);

/* Fail (ROCKE_ERR_TYPE, does not return) unless the module types `ptr` as
 * `expected`, the LLVM pointer text of the `space` the op names (Python
 * _Lowerer._require_header_ptr, same text). An op that names its pointer in
 * one fixed space checks it here: a parameter's addr_space override (such as
 * "constant") moves its header type away from the IR type the IR rules check,
 * and the message blames the override only when it moved the header.
 * `op_name` is the op's builder; `operand` names the pointer operand ("ptr",
 * "src_ptr", ...). */
void rocke_ll_require_header_ptr(rocke_lower_t* L,
                                 const char* op_name,
                                 const rocke_value_t* ptr,
                                 const char* operand,
                                 const char* space,
                                 const char* expected);

/* rocke_ll_require_header_ptr for an op that names its pointer
 * ptr addrspace(1) (Python _Lowerer._require_global_header_ptr). */
void rocke_ll_require_global_header_ptr(rocke_lower_t* L,
                                        const char* op_name,
                                        const rocke_value_t* ptr,
                                        const char* operand);

/* Address space of a pointer operand, validated against `allowed` (Python
 * _Lowerer._anyptr_space). Also writes the matching pointer text to
 * *out_ptr_ty when non-NULL. Fails (ROCKE_ERR_TYPE, does not return) for a
 * space the op does not accept: the space is part of an llvm_anyptr_ty
 * intrinsic's overload and of a plain load, so the call site has to name the
 * pointer's real type. */
int rocke_ll_anyptr_space(rocke_lower_t* L,
                          const char* op,
                          const rocke_value_t* ptr,
                          const rocke_ll_anyptr_space_t* allowed,
                          int count,
                          const char** out_ptr_ty);

/* LLVM aggregate storage type for a SmemType: nested arrays of the element
 * (Python _smem_storage_type). Arena-owned. */
const char* rocke_ll_smem_storage_type(rocke_lower_t* L, const rocke_type_t* smem);

/* True if `v` is produced by arith.constant (Python _is_constant). */
bool rocke_ll_is_constant(const rocke_value_t* v);
/* Evaluate a constant Value to int64 (Python _eval_constant). Sets VALUE error
 * + returns 0 if not a constant. */
int64_t rocke_ll_eval_constant(rocke_lower_t* L, const rocke_value_t* v);

/* fp64 / fp32 / fp16 LLVM hex constant spellings (Python _fp64_hex / _fp32_hex /
 * _fp16_hex). Arena-owned. */
const char* rocke_ll_fp64_hex(rocke_lower_t* L, double x);
const char* rocke_ll_fp32_hex(rocke_lower_t* L, double x);
const char* rocke_ll_fp16_hex(rocke_lower_t* L, double x);

/* Escape a string for an LLVM asm/string literal (Python
 * _escape_llvm_asm_string): printable ASCII verbatim, else \XX hex. */
const char* rocke_ll_escape_asm_string(rocke_lower_t* L, const char* s);

/* ====================================================================== */
/* smem-global helpers (Python _collect_smem, _smem_global_name)          */
/* ====================================================================== */

/* Pre-pass: walk `region` recursively recording every tile.smem_alloc as a
 * module-level addrspace(3) global (Python _collect_smem). */
void rocke_ll_collect_smem(rocke_lower_t* L, const rocke_region_t* region);

/* Look up the @global name + SmemType for an smem Value (Python
 * _smem_global_name / _smem_storage_name[...]). Sets KEY error + returns NULL
 * gname if the value was never allocated. `out_stype` may be NULL. */
const char* rocke_ll_smem_global_name(rocke_lower_t* L,
                                      const rocke_value_t* smem,
                                      const rocke_type_t** out_stype);

/* Compute byte offsets for all smem allocations in a single pool, using
 * live-interval analysis to allow non-interfering allocations to share space
 * (Python _compute_smem_layout). Must be called after rocke_ll_collect_smem
 * and before rocke_ll_lower_region. Populates L->smem_offsets,
 * L->smem_pool_size, and L->smem_pool_name. */
void rocke_ll_compute_smem_layout(rocke_lower_t* L);

/* The `align N` (bytes) that `op` claims on its LDS access through a pool
 * segment, or 0 when the op makes no such claim (Python _lds_access_align,
 * which returns None there). The one home of every typed smem load / store
 * alignment: the emitters print it, and the pool layout aligns each segment
 * to the largest value its accesses claim. Never more than
 * ROCKE_SMEM_POOL_ALIGN: a wider vector access claims the pool alignment.
 * A store whose `align` attribute is not an integer or not a positive power
 * of two is refused by rocke_i_align_attr (ckc::TypeError / ckc::ValueError,
 * reported as ROCKE_ERR_TYPE / ROCKE_ERR_VALUE). */
int rocke_ll_lds_access_align(const rocke_op_t* op);

/* Emit a byte-level GEP to the start of the smem segment for `gname` inside
 * the unified pool. Returns the pool name directly when offset == 0;
 * otherwise emits one GEP and returns a fresh SSA name (Python
 * _emit_smem_base_ptr). */
const char*
    rocke_ll_emit_smem_base_ptr(rocke_lower_t* L, const char* gname, const rocke_type_t* stype);
/* ", !alias.scope !A, !noalias !N" for an LDS access to gname, or "" (Python
 * _lds_aa_suffix). */
const char* rocke_ll_lds_aa_suffix(rocke_lower_t* L, const char* gname);

/* ====================================================================== */
/* Global address split (Python _IndexFacts / _global_gep) -- index_facts  */
/* ====================================================================== */

/* Pre-pass: on a target whose backend splits_global_address, compute the
 * uniformity and bounds facts of every kernel value into L->index_facts
 * (Python _collect_index_facts), unless a loop keeps more vector state live
 * than the target's VGPRs. Must run before rocke_ll_lower_region: the
 * unrolled-loop lowering renames values while it runs. */
void rocke_ll_collect_index_facts(rocke_lower_t* L);

/* Emit `gep`, the address of element `idx` of the global `ptr` (Python
 * _global_gep): the split GEP chain when L->index_facts admits it, else
 * `getelementptr inbounds <elem_ty>, ptr addrspace(1) <ptr>, <idx_ty> <idx>`. */
void rocke_ll_global_gep(rocke_lower_t* L,
                         const char* gep,
                         const char* elem_ty,
                         const rocke_value_t* ptr,
                         const rocke_value_t* idx,
                         const char* idx_ty);
/* Provenance helpers for i64 LDS addresses. */
void rocke_ll_lds_prov_set(rocke_lower_t* L, const rocke_value_t* v, const char* gname);
const char* rocke_ll_lds_prov_get(rocke_lower_t* L, const rocke_value_t* v);

/* ====================================================================== */
/* yield-stack helpers (Python _yield_stack manipulation)                 */
/* ====================================================================== */

void rocke_ll_yield_push(rocke_lower_t* L); /* append [] frame      */
/* Pop the top frame; returns its operand-string vector via out params. */
void rocke_ll_yield_pop(rocke_lower_t* L, const char* const** out_items, int* out_count);
/* Record yielded operand strings into the top frame (scf.yield). */
void rocke_ll_yield_record(rocke_lower_t* L, const char* operand_str);
int rocke_ll_yield_depth(const rocke_lower_t* L);

/* ====================================================================== */
/* Op dispatch                                                            */
/* ====================================================================== */

/* A per-op handler. Mirrors a Python `_op_<name>(self, op)` method. */
typedef void (*rocke_ll_op_fn)(rocke_lower_t* L, const rocke_op_t* op);

/* Dispatch one op to its handler (Python lower_op): looks up by opcode in the
 * dispatch table built at init. Sets NOTIMPL for an op with no handler. */
void rocke_ll_lower_op(rocke_lower_t* L, const rocke_op_t* op);

/* Lower every op in a region (Python lower_region). */
void rocke_ll_lower_region(rocke_lower_t* L, const rocke_region_t* region);

/* The opcode-indexed handler table. Bucket 0 owns the storage; every bucket's
 * register hook installs its handlers into it. Indexed by rocke_opcode_t. */
extern rocke_ll_op_fn rocke_ll_dispatch[ROCKE_OP__COUNT];

/* Install a handler for an opcode (used by the per-bucket register hooks). */
void rocke_ll_set_handler(rocke_opcode_t opcode, rocke_ll_op_fn fn);

/* Per-bucket registration hooks. Bucket 0's init calls each of these once so
 * every bucket's handlers are present in rocke_ll_dispatch before lowering. Each
 * is DEFINED in its own bucket .c file. */
void rocke_ll_register_arith(void); /* bucket 1 */
void rocke_ll_register_convert(void); /* bucket 2 */
void rocke_ll_register_mem(void); /* bucket 3 */
void rocke_ll_register_mma(void); /* bucket 4 */
void rocke_ll_register_crosslane(void); /* bucket 5 */
void rocke_ll_register_vector(void); /* bucket 6 (also barriers/sched + flow)   */

/* ====================================================================== */
/* Shared multi-bucket op helpers (the Python private _lower_* helpers     */
/* that more than one handler family uses) -- DEFINED IN BUCKET 0          */
/* ====================================================================== */

/* Same-type binary op `%r = <llvm_op> <ty> a, b` (Python _binop). */
void rocke_ll_binop(rocke_lower_t* L, const rocke_op_t* op, const char* llvm_op);

/* Vector same-type binary op (Python _vector_binop). */
void rocke_ll_vector_binop(rocke_lower_t* L, const rocke_op_t* op, const char* llvm_op);

/* The icmp predicate for an arith.cmp / vector.cmp predicate ("lt", ...) on
 * operands of type `t`: ordered compares of unsigned integers are unsigned
 * (Python _icmp_predicate). An unknown predicate fails "<op_name>: unknown pred
 * <pred>". */
const char* rocke_ll_icmp_predicate(rocke_lower_t* L,
                                    const char* op_name,
                                    const char* pred,
                                    const rocke_type_t* t);

/* Shared FP8/BF8 MFMA lowering body (Python _lower_mfma_fp8_bf8): bitcasts the
 * <8 x i8> A/B to the flavor-correct packed type (i64 on LLVM22, <2 x i32> on
 * LLVM20) and emits the call. */
void rocke_ll_lower_mfma_fp8_bf8(
    rocke_lower_t* L, const rocke_op_t* op, const char* dtype, int out_vec, const char* intrinsic);

/* Shared horizontal vector reduce (Python _lower_vector_reduce): extract every
 * lane and fold with `llvm_op` starting from `init`. */
void rocke_ll_lower_vector_reduce(rocke_lower_t* L,
                                  const rocke_op_t* op,
                                  const char* llvm_op,
                                  const char* init);

/* Shared ballot emit (Python _emit_wave_ballot): `%r = ballot(pred != 0)`. */
void rocke_ll_emit_wave_ballot(rocke_lower_t* L,
                               const rocke_value_t* pred,
                               const char* result_name);

/* scf.for sub-lowerings (Python _lower_normal_for / _lower_unrolled_for). The
 * dispatcher (_op_scf_for) picks between them; both live in the flow bucket but
 * are declared here because the unrolled path mutates Value names which the
 * shared operand renderer must see -- keep them visible for the flow handlers.
 * Both read the loop's iter_args metadata unchecked: call them only on a loop
 * the loop rule (rocke_i_scf_for_error) accepts, as _op_scf_for does.
 */
void rocke_ll_lower_normal_for(rocke_lower_t* L, const rocke_op_t* op);
void rocke_ll_lower_unrolled_for(rocke_lower_t* L, const rocke_op_t* op);

/* ====================================================================== */
/* finalize (Python finalize + _param_attrs + _format_agpr_alloc)         */
/* ====================================================================== */

/* Assemble the full module text into `out` (Python finalize). Terminates the
 * current block with `ret void`, then emits datalayout/triple, smem globals,
 * needed declares, the kernel define with its blocks, and the attributes /
 * metadata trailer. */
void rocke_ll_finalize(rocke_lower_t* L, rocke_strbuf_t* out);

/* Render a param's LLVM attribute suffix (Python _param_attrs). Arena-owned;
 * returns "" for non-pointer params. */
const char* rocke_ll_param_attrs(rocke_lower_t* L, const rocke_param_t* p);

/* Format a kernel agpr_alloc attr value "min,max" (Python _format_agpr_alloc).
 * Sets VALUE error on a bad pair; returns "" then. */
const char* rocke_ll_format_agpr_alloc(rocke_lower_t* L, const rocke_attr_value_t* v);

} /* namespace ckc */

#endif /* ROCKE_LOWER_LLVM_INTERNAL_H */
