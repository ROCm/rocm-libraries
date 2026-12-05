# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""IR verifier — an LLVM-``verify``-style well-formedness pass.

:func:`verify` walks a :class:`KernelDef` and returns a list of
:class:`Diagnostic`. An empty list means the IR is well-formed. The checks are
grounded in the actual IR model (``rocke/core/ir.py``) and the builder's own
invariants — they are deliberately *conservative* (only assert what the IR
guarantees) so a valid kernel never produces a false error.

Checks performed:

* **SSA dominance** — every operand is defined (as a result, param, loop
  induction var, or loop iter-arg) before its use, within a scope where it is
  visible. No dangling / foreign value refs; no redefinition of an id.
* **Type consistency** — for the op classes whose contract the IR fixes
  (elementwise arith with matching operand/result types, vector ops over
  vector types, ``vector.extract`` element typing, ``scf.for`` iter-arg /
  result typing).
* **Arity / result counts** — per-opcode operand and result counts where the
  builder guarantees them (binary arith, ``cf.return``, ``scf.yield``, etc.).
* **Region well-formedness** — ``scf.for`` / ``scf.if`` each hold exactly one
  region (``_scf_for_region_error`` / ``_scf_if_region_error``), and an
  ``scf.if`` has exactly one condition (``_scf_if_condition_error``);
  loop-carried values are typed; the kernel body ends in a terminator; every
  ``scf.yield`` is directly in an ``scf.for`` body or a branch of an
  ``scf.if_else`` with results; a loop's carried-value counts agree, its
  ``iter_args`` metadata describes them and its results share their types, and
  its body yields them once, at its end, with their types (``_scf_for_error``).
* **Attr maps** — required keys present per opcode; enum-valued attrs legal.
* **Vector / smem / addrspace sanity** — vector widths > 0, smem shapes
  positive, pointer address spaces from the known set.
* **Block size** -- a kernel sets at most one of ``workgroup_size`` (exact) and
  ``max_workgroup_size`` (an upper bound).

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from .ir import (
    _FENCE_ORDERINGS,
    _FENCE_SCOPES,
    _FLAG_STORE_ORDERINGS,
    _SAME_TYPE_BINARY_OPS,
    _ORPHAN_YIELD_ERROR,
    _assume_range_errors,
    _COMPARE_OPS,
    param_fact_errors,
    _buffer_op_bytes,
    _if_else_error,
    _global_ptr_offset_op_error,
    _FLAG_WAIT_PREDS,
    _comm_put_op_error,
    _comm_peer_ptr_op_error,
    _comm_local_ptr_op_error,
    _comm_quiet_op_error,
    _comm_wait_signal_op_error,
    _global_store_ordering_error,
    _global_ptr_to_i64_op_error,
    _fcmp_error,
    _int_add_wrap_error,
    _int_cmp_error,
    _integer_element_op_error,
    _operand_arity_op_error,
    _is_flag_ptr,
    _missing_attr_message,
    _operand_types_op_error,
    _first_reused_loop_name,
    _orphan_yield,
    _reused_loop_name_message,
    _scf_for_error,
    _scf_for_region_error,
    _scf_for_value_names,
    _scf_if_condition_error,
    _scf_if_region_error,
    _smem_store_vN_op_error,
    _smem_store_vN_f32_op_error,
    _vector_cmp_error,
    KernelDef,
    Op,
    Region,
    Type,
    Value,
    VectorType,
    PtrType,
    SmemType,
    _gpu_check_failed_op_error,
    GPU_CHECK_FAILED_OP,
    _ldexp_op_error,
    _trap_op_error,
)
from .value_sources import ASSUME_RANGE_OP

ERROR = "error"
WARNING = "warning"


@dataclass
class Diagnostic:
    severity: str
    message: str
    op: Optional[str] = None  # op name (ref)
    loc: Optional[str] = None  # op.loc if present

    def __str__(self) -> str:
        where = ""
        if self.op:
            where = f" [{self.op}]"
        if self.loc:
            where += f" @{self.loc}"
        return f"{self.severity}: {self.message}{where}"


# --------------------------------------------------------------------------
# Per-opcode contracts
# --------------------------------------------------------------------------

# Unary same-type ops.
_UNARY_SAME_TYPE = {
    "arith.fneg",
    "arith.fabs",
    "arith.not",
    "math.exp2",
    "math.log2",
    "math.rcp",
    "math.rcp_fast",
    "math.sqrt",
    "math.rsqrt",
    "math.tanh",
}

# Comparison ops: 2 operands, 1 i1 result; their compare rule requires a 'pred'
# attr (_int_cmp_error, _fcmp_error).
_CMP_OPS = _COMPARE_OPS - {"vector.cmp"}

# The two block-size kernel attrs state one fact two ways; a kernel sets one.
_BOTH_WORKGROUP_SIZES = (
    "kernel sets both workgroup_size and max_workgroup_size -- set one: "
    "workgroup_size is the exact launch block size, max_workgroup_size an upper "
    "bound on it"
)

# Legal pointer address spaces.
_ADDR_SPACES = {"global", "constant", "shared", "lds", "private"}

# Required attr keys per opcode (a subset where the lowerer/builder relies on
# them; missing keys are real bugs).
_REQUIRED_ATTRS: Dict[str, List[str]] = {
    "arith.constant": ["value", "ity"],
    ASSUME_RANGE_OP: ["multiple_of", "residue"],
    "tile.mma": ["op_id"],
    "scf.yield": ["num"],
    "tile.inline_asm": ["template", "constraints"],
    "memref.fence": ["scope", "ordering"],
    "memref.global_flag_store": ["scope", "ordering"],
    "memref.global_flag_wait_eq": ["scope"],
    "memref.global_flag_wait_u64": ["scope"],
}


# --------------------------------------------------------------------------
# Verifier
# --------------------------------------------------------------------------


class _Verifier:
    def __init__(self, kernel: KernelDef) -> None:
        self.kernel = kernel
        self.diags: List[Diagnostic] = []
        # The induction-variable and carried-value names of the scf.for loops
        # whose body is being checked, outermost first.
        self._enclosing_loop_names: tuple[str, ...] = ()

    def err(self, msg: str, op: Optional[Op] = None) -> None:
        self.diags.append(
            Diagnostic(
                ERROR,
                msg,
                op=op.name if op else None,
                loc=op.loc if op else None,
            )
        )

    def warn(self, msg: str, op: Optional[Op] = None) -> None:
        self.diags.append(
            Diagnostic(
                WARNING,
                msg,
                op=op.name if op else None,
                loc=op.loc if op else None,
            )
        )

    # ---- entry ----

    def run(self) -> List[Diagnostic]:
        attrs = self.kernel.attrs
        if "workgroup_size" in attrs and "max_workgroup_size" in attrs:
            self.err(_BOTH_WORKGROUP_SIZES)

        # Top-level scope: kernel params.
        scope: Dict[str, Value] = {}
        param_names: Set[str] = set()
        for index, p in enumerate(self.kernel.params):
            self._check_type(p.type, f"param {p.name!r}", None)
            for message in param_fact_errors(self.kernel.params, index):
                self.err(message)
            vname = f"%{p.name}"
            if vname in scope:
                self.err(f"duplicate kernel parameter id {vname!r}")
            scope[vname] = Value(name=vname, type=p.type)
            param_names.add(vname)

        self._check_region(self.kernel.body, scope, is_kernel_body=True)
        # The kernel body takes no yields; an scf.for or scf.if_else checks the
        # yields its own regions hold.
        orphan = _orphan_yield(self.kernel.body.ops)
        if orphan is not None:
            self.err(_ORPHAN_YIELD_ERROR, orphan)
        return self.diags

    # ---- type sanity ----

    def _check_type(self, t: Type, where: str, op: Optional[Op]) -> None:
        if isinstance(t, VectorType):
            if t.count <= 0:
                self.err(f"{where}: vector width must be > 0, got {t.count}", op)
            self._check_type(t.elem, where, op)
        elif isinstance(t, PtrType):
            if t.space not in _ADDR_SPACES:
                self.err(
                    f"{where}: unknown pointer address space {t.space!r} "
                    f"(known: {sorted(_ADDR_SPACES)})",
                    op,
                )
            self._check_type(t.pointee, where, op)
        elif isinstance(t, SmemType):
            if not t.shape:
                self.err(f"{where}: smem type must have a non-empty shape", op)
            for d in t.shape:
                if d <= 0:
                    self.err(f"{where}: smem shape dims must be > 0, got {t.shape}", op)
                    break
            self._check_type(t.elem, where, op)

    # ---- region / dominance ----

    def _check_region(
        self,
        region: Region,
        scope: Dict[str, Value],
        *,
        is_kernel_body: bool = False,
    ) -> None:
        # ``scope`` maps visible SSA id -> defining Value. Inner regions extend
        # a *copy* so block-defined values do not leak to siblings (mirrors the
        # builder's region stack).
        for op in region.ops:
            self._check_op(op, scope)

        if is_kernel_body and not region.ops:
            # An empty body lowers to a bare ``ret void`` — degenerate but not
            # an error. A non-empty body need NOT end in an explicit
            # ``cf.return``: the LLVM lowerer auto-appends ``ret void`` when the
            # exit block is unterminated, so real kernels omit it by design.
            self.warn("kernel body region is empty")

    def _check_op(self, op: Op, scope: Dict[str, Value]) -> None:
        # 1) operands must dominate (be defined + visible) the use.
        for o in op.operands:
            if o.name not in scope:
                self.err(
                    f"operand {o.name!r} used before definition / out of scope",
                    op,
                )
            else:
                defined = scope[o.name]
                if defined.type != o.type:
                    self.err(
                        f"operand {o.name!r} type {o.type.name!r} does not match "
                        f"its definition type {defined.type.name!r}",
                        op,
                    )

        # 2) required attrs present.
        for key in _REQUIRED_ATTRS.get(op.name, ()):
            if key not in op.attrs:
                self.err(_missing_attr_message(op.name, key), op)

        # 3) per-opcode arity / type contracts.
        self._check_contract(op, scope)

        # 4) result types sane; results define new (unique) ids. Snapshot the
        # set of names that are in scope BEFORE this op's own results so that
        # nested regions (step 5) are checked without the carrier op's own
        # results visible -- an scf.for/scf.if result must not be usable inside
        # its own body. The results are still registered into `scope` here so
        # that *sibling* ops following this one see them.
        names_before_results = set(scope)
        for r in op.results:
            self._check_type(r.type, f"result {r.name!r}", op)
            if r.name in scope:
                self.err(f"SSA id {r.name!r} redefined", op)
            else:
                scope[r.name] = r

        # 5) nested regions, with block-defined values registered first. Use a
        # scope that excludes this op's own (not-yet-computed) results. An
        # scf.for or scf.if is checked even with no region, so one without its
        # region is refused.
        if op.regions or op.name in ("scf.for", "scf.if"):
            region_scope = {
                name: val for name, val in scope.items() if name in names_before_results
            }
            self._check_op_regions(op, region_scope)

    def _check_op_regions(self, op: Op, scope: Dict[str, Value]) -> None:
        if op.name == "scf.for":
            self._check_scf_for(op, scope)
        elif op.name == "scf.if":
            self._check_scf_if(op, scope)
        else:
            # generic region-carrier: just recurse with an extended copy.
            for region in op.regions:
                self._check_region(region, dict(scope))

    # ---- contracts ----

    def _check_contract(self, op: Op, scope: Dict[str, Value]) -> None:
        from .tf32 import tf32_op_error

        from .arch.mfma_scale import scaled_mfma_error

        mx_error = (
            scaled_mfma_error(op.attrs.get("op_id", ""), op.operands, op.results)
            if op.name == "tile.mma"
            else None
        )
        error = mx_error or tf32_op_error(op)
        if error:
            self.err(error, op)
        name = op.name
        arity_error = _operand_arity_op_error(op)
        if arity_error:
            self.err(arity_error, op)
            return
        operand_types_error = _operand_types_op_error(op)
        if operand_types_error:
            self.err(operand_types_error, op)
        if name in _SAME_TYPE_BINARY_OPS:
            a = op.operands[0]
            r = op.results[0]
            if r.type != a.type:
                self.err(
                    f"{name}: result type {r.type.name} != operand type {a.type.name}",
                    op,
                )
            if name == "arith.add":
                wrap_error = _int_add_wrap_error(op.attrs, a.type.name)
                if wrap_error:
                    self.err(wrap_error, op)
            integer_error = _integer_element_op_error(op)
            if integer_error:
                self.err(integer_error, op)
        elif name in _UNARY_SAME_TYPE:
            if len(op.operands) != 1 or len(op.results) != 1:
                self.err(
                    f"{name}: expected 1 operand / 1 result, got "
                    f"{len(op.operands)} / {len(op.results)}",
                    op,
                )
                return
            if op.operands[0].type != op.results[0].type:
                self.err(
                    f"{name}: result type {op.results[0].type.name} != "
                    f"operand type {op.operands[0].type.name}",
                    op,
                )
            integer_error = _integer_element_op_error(op)
            if integer_error:
                self.err(integer_error, op)
            if name == "math.tanh" and op.operands[0].type.name != "f32":
                self.err(
                    f"math.tanh requires f32 operand, got "
                    f"{op.operands[0].type.name}",
                    op,
                )
        elif name in _CMP_OPS:
            a, b = op.operands
            if op.results[0].type.name != "i1":
                self.err(
                    f"{name}: result must be i1, got {op.results[0].type.name}", op
                )
            cmp_refusal = (
                _int_cmp_error(op.attrs, a.type, b.type)
                if name == "arith.cmp"
                else _fcmp_error(op.attrs, a.type, b.type)
            )
            if cmp_refusal:
                self.err(str(cmp_refusal), op)
        elif name == ASSUME_RANGE_OP:
            if len(op.operands) not in (1, 2, 3) or len(op.results) != 1:
                self.err(
                    f"{name}: expected 1 to 3 operands / 1 result, got "
                    f"{len(op.operands)} / {len(op.results)}",
                    op,
                )
                return
            v = op.operands[0]
            if op.results[0].type != v.type:
                self.err(
                    f"{name}: result type {op.results[0].type.name} != "
                    f"operand type {v.type.name}",
                    op,
                )
            for message in _assume_range_errors(op.attrs, op.operands):
                self.err(message, op)
        elif name == "arith.select":
            if len(op.operands) != 3 or len(op.results) != 1:
                self.err(f"{name}: expected 3 operands / 1 result", op)
                return
            cond, lhs, rhs = op.operands
            if cond.type.name != "i1":
                self.err(f"{name}: condition must be i1, got {cond.type.name}", op)
            if lhs.type != rhs.type:
                self.err(
                    f"{name}: branch types differ ({lhs.type.name} vs {rhs.type.name})",
                    op,
                )
        elif name == "vector.cmp":
            a, b = op.operands
            cmp_refusal = _vector_cmp_error(op.attrs, a.type, b.type)
            if cmp_refusal:
                self.err(str(cmp_refusal), op)
        elif name == "vector.extract":
            if len(op.operands) != 1 or len(op.results) != 1:
                self.err(f"{name}: expected 1 operand / 1 result", op)
                return
            v = op.operands[0]
            if not isinstance(v.type, VectorType):
                self.err(f"{name}: operand must be a vector, got {v.type.name}", op)
            else:
                if op.results[0].type != v.type.elem:
                    self.err(
                        f"{name}: result type {op.results[0].type.name} != "
                        f"vector element {v.type.elem.name}",
                        op,
                    )
                idx = op.attrs.get("index")
                if isinstance(idx, int) and not (0 <= idx < v.type.count):
                    self.err(
                        f"{name}: extract index {idx} out of range [0,{v.type.count})",
                        op,
                    )
        elif name == "tile.mma":
            if len(op.results) != 1:
                self.err(f"{name}: expected exactly 1 result", op)
            if len(op.operands) < 3:
                self.err(
                    f"{name}: expected at least 3 operands (a, b, c), got "
                    f"{len(op.operands)}",
                    op,
                )
        elif name == "scf.if_else":
            refusal = _if_else_error(op)
            if refusal is not None:
                self.err(str(refusal), op)
        elif name in ("tile.buffer_load_vN", "tile.buffer_store_vN"):
            try:
                _buffer_op_bytes(op)
            except (TypeError, ValueError) as error:
                self.err(str(error), op)
        elif name == "cf.return":
            if op.operands or op.results:
                self.err(f"{name}: must have no operands and no results", op)
        elif name == "memref.fence":
            if op.operands or op.results:
                self.err(f"{name}: must have no operands and no results", op)
            self._check_sync_attrs(op, _FENCE_ORDERINGS)
        elif name in ("memref.global_flag_store", "memref.global_flag_wait_eq"):
            if len(op.operands) != 3 or op.results:
                self.err(
                    f"{name}: expected 3 operands / 0 results, got "
                    f"{len(op.operands)} / {len(op.results)}",
                    op,
                )
                return
            ptr, idx, val = op.operands
            if not _is_flag_ptr(ptr.type):
                self.err(
                    f"{name}: expected a global i32 pointer, got {ptr.type.name}", op
                )
            for what, v in (("index", idx), ("value", val)):
                if v.type.name != "i32":
                    self.err(f"{name}: {what} must be i32, got {v.type.name}", op)
            orderings = (
                _FLAG_STORE_ORDERINGS if name == "memref.global_flag_store" else None
            )
            self._check_sync_attrs(op, orderings)
            if name == "memref.global_flag_wait_eq" and "pred" in op.attrs:
                if op.attrs["pred"] not in _FLAG_WAIT_PREDS:
                    self.err(f"unknown flag wait predicate {op.attrs['pred']!r}", op)
        elif name == "memref.global_flag_wait_u64":
            if len(op.operands) != 3 or op.results:
                self.err(
                    f"{name}: expected 3 operands / 0 results, got "
                    f"{len(op.operands)} / {len(op.results)}",
                    op,
                )
                return
            ptr, idx, val = op.operands
            if not (
                isinstance(ptr.type, PtrType)
                and ptr.type.space == "global"
                and ptr.type.pointee.name == "i64"
            ):
                self.err(
                    f"{name}: expected a global i64 pointer, got {ptr.type.name}", op
                )
            if idx.type.name != "i32":
                self.err(f"{name}: index must be i32, got {idx.type.name}", op)
            if val.type.name != "i64":
                self.err(f"{name}: value must be i64, got {val.type.name}", op)
            self._check_sync_attrs(op, None)
        elif name == "comm.put":
            error = _comm_put_op_error(op)
            if error:
                self.err(error, op)
        elif name == "comm.peer_ptr":
            error = _comm_peer_ptr_op_error(op)
            if error:
                self.err(error, op)
        elif name == "comm.local_ptr":
            error = _comm_local_ptr_op_error(op)
            if error:
                self.err(error, op)
        elif name == "comm.quiet":
            error = _comm_quiet_op_error(op)
            if error:
                self.err(error, op)
        elif name == "comm.wait_signal":
            error = _comm_wait_signal_op_error(op)
            if error:
                self.err(error, op)
        elif name == "memref.global_store_typed":
            if len(op.operands) >= 2 and op.operands[1].type.name != "i32":
                self.err(
                    f"{name}: index must be i32, got {op.operands[1].type.name}", op
                )
            if "ordering" in op.attrs:
                val_ty = op.operands[2].type if len(op.operands) >= 3 else None
                align_val = op.attrs.get("align", 1)
                error = (
                    _global_store_ordering_error(
                        val_ty, align_val, op.attrs["ordering"]
                    )
                    if val_ty is not None
                    else "memref.global_store_typed missing value operand"
                )
                if error:
                    self.err(error, op)
        elif name == "tile.smem_store_vN":
            error = _smem_store_vN_op_error(op)
            if error:
                self.err(error, op)
        elif name == "tile.smem_store_vN_f32":
            refusal = _smem_store_vN_f32_op_error(op)
            if refusal:
                self.err(str(refusal), op)
        elif name == "tile.global_ptr_offset":
            error = _global_ptr_offset_op_error(op)
            if error:
                self.err(error, op)
        elif name == "tile.global_ptr_to_i64":
            error = _global_ptr_to_i64_op_error(op)
            if error:
                self.err(error, op)
        elif name == "math.ldexp":
            error = _ldexp_op_error(op)
            if error:
                self.err(error, op)
        elif name == "tile.trap":
            error = _trap_op_error(op)
            if error:
                self.err(error, op)
        elif name == GPU_CHECK_FAILED_OP:
            error = _gpu_check_failed_op_error(op)
            if error:
                self.err(error, op)

    def _check_sync_attrs(self, op: Op, orderings) -> None:
        """Scope / ordering values of a fence or flag op (presence is checked
        by the required-attrs pass, so a missing key is not reported twice)."""
        scope = op.attrs.get("scope")
        if isinstance(scope, str) and scope not in _FENCE_SCOPES:
            self.err(f"{op.name}: unknown scope '{scope}'", op)
        ordering = op.attrs.get("ordering")
        if orderings is not None and isinstance(ordering, str):
            if ordering not in orderings:
                self.err(f"{op.name}: unknown ordering '{ordering}'", op)

    # ---- scf.for ----

    def _check_scf_for(self, op: Op, scope: Dict[str, Value]) -> None:
        region_error = _scf_for_region_error(op)
        if region_error is not None:
            self.err(region_error, op)
            return
        if "iv" not in op.attrs or "iv_type" not in op.attrs:
            self.err("scf.for missing 'iv' / 'iv_type' attrs", op)

        # operands: lower, upper, step, *iter_inits
        if len(op.operands) < 3:
            self.err("scf.for needs at least lower/upper/step operands", op)
            return
        lower, upper, step = op.operands[:3]
        iter_inits = op.operands[3:]
        for v in (lower, upper, step):
            if v.type != lower.type:
                self.err("scf.for lower/upper/step types must match", op)
                break

        iter_meta = op.attrs.get("iter_args", []) or []
        # The carried values (their counts, metadata and result types) and the
        # body's yields: one rule for the verifier and every lowering.
        loop_refusal = _scf_for_error(op)
        if loop_refusal is not None:
            self.err(str(loop_refusal), op)

        # body scope: copy + iv + iter-arg block values
        body_scope = dict(scope)
        iv_name = op.attrs.get("iv")
        iv_type = op.attrs.get("iv_type")
        body_block_values: List[Value] = []
        if isinstance(iv_name, str) and isinstance(iv_type, str):
            iv_val = Value(
                name=iv_name,
                type=Type(iv_type) if "<" not in iv_type else _reparse(iv_type),
            )
            body_scope[iv_name] = iv_val
        if isinstance(iter_meta, list):
            for entry, init in zip(iter_meta, iter_inits):
                if isinstance(entry, dict) and "name" in entry:
                    bv = Value(name=entry["name"], type=init.type)
                    body_scope[entry["name"]] = bv
                    body_block_values.append(bv)
        # Hand-built IR can reuse a loop name the builder and parsers refuse.
        loop_names = _scf_for_value_names(op)
        reused = _first_reused_loop_name(self._enclosing_loop_names, loop_names)
        if reused is not None:
            self.err(_reused_loop_name_message(reused), op)

        body = op.regions[0]
        enclosing = self._enclosing_loop_names
        self._enclosing_loop_names = enclosing + tuple(loop_names)
        self._check_region(body, body_scope)
        self._enclosing_loop_names = enclosing

    # ---- scf.if ----

    def _check_scf_if(self, op: Op, scope: Dict[str, Value]) -> None:
        condition_error = _scf_if_condition_error(op)
        if condition_error is not None:
            self.err(condition_error, op)
        elif op.operands[0].type.name != "i1":
            self.err(f"scf.if condition must be i1, got {op.operands[0].type.name}", op)
        region_error = _scf_if_region_error(op)
        if region_error is not None:
            self.err(region_error, op)
            return
        self._check_region(op.regions[0], dict(scope))


def _reparse(type_str: str) -> Type:
    # Late import to avoid a cycle; only used for compound iv types (rare).
    from .ir_serialize import _parse_type

    return _parse_type(type_str)


def verify(kernel: KernelDef) -> List[Diagnostic]:
    """Verify ``kernel``; return diagnostics (empty list == well-formed)."""
    return _Verifier(kernel).run()


def verify_or_raise(kernel: KernelDef) -> None:
    """Verify and raise :class:`ValueError` if any error-severity diagnostic
    is present (warnings are tolerated)."""
    diags = verify(kernel)
    errors = [d for d in diags if d.severity == ERROR]
    if errors:
        joined = "\n".join(str(d) for d in errors)
        raise ValueError(f"IR verification failed:\n{joined}")
