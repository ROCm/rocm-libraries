# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks of the compiled artifact a key-translation launch runs.

The relation's two-launch argument needs one fact about the arithmetic path that
the classifier and the operand trace do not establish: Q and K reach the output
only through the logits. These checks read the LLVM IR a kernel is compiled from
and report every way they leave the logit cone. They are host-only text
analysis: the CPU contracts apply them to the lowered quick specs, and the GPU
lane applies them, before any launch, to the artifact of the kernel under test.

The classifier, the MFMA operand trace, the modeled counts and the
kernel-descriptor mode check are those of ``_permutation_path``. This module
adds the logit cone, the FP-environment name-list check, and the gate that
requires all of them.
"""

from __future__ import annotations

import re
from collections import Counter

from ._permutation_path import (
    _BPERMUTE,
    _BUFFER,
    _DECLARE,
    _EXP2,
    _INSTRUCTION,
    _LDS_ARRAY,
    _LDS_BASE,
    _LDS_FILL,
    _LDS_OFFSET,
    _MAXNUM,
    _MFMA_ATOM,
    _VALUE,
    _Instruction,
    _parse,
    expected_chain_counts,
    expected_path_counts,
    fp_mode_violations,
    trace_mfma_operands,
    unmasked_path_violations,
)

REDERIVE = "re-derive the tolerance"

_VECTOR_INDEX = re.compile(r", i\d+ (%[-\w.]+)$")
_FP_ENVIRONMENT = re.compile(
    r"(?:^|\.)(?:set\.rounding|get\.rounding|flt\.rounds|set\.fpenv|get\.fpenv|"
    r"reset\.fpenv|set\.fpmode|get\.fpmode|reset\.fpmode|setreg|getreg)(?:\.|$)"
)


def trace_logit_cone(ir: str, dtype: str) -> tuple[list[str], Counter]:
    """Follow everything one lowered unmasked kernel computes from Q and K and
    report whatever leaves the logit cone the relation's two-launch argument
    allows.

    The relation runs the kernel on ``K`` and on ``K + 1 c^T`` with the same Q
    and V and takes the weights, the rescales and the normalizer of the two
    launches to be the same numbers whenever the rows' levels allow it. That
    holds when nothing computed from Q or K reaches V's region, the accumulator,
    the output product, the output cast, or the output store except through the
    logit path.

    Allowed: ``q_ptr`` loads and the K region of the LDS feed the score-chain
    MFMA calls; their 16 results are scaled by ``sigma``; the scaled scores
    enter ``maxnum`` chains, the partner-lane shuffle, the running-maximum phi,
    ``fsub`` and ``exp2``. At ``exp2`` the taint stops: the classifier already
    owns the path from the exponential onward. Anything else computed from Q or
    K is a violation: a compare, a branch condition, a select, an address, a
    second ``fmul``, a store, an LDS write, a normalizer term, a probability
    cast, an accumulator rescale or an output product."""
    violations: list[str] = []
    counts: Counter = Counter()
    instructions = _parse(ir)
    uses: dict[str, list[_Instruction]] = {}
    for instruction in instructions.values():
        for operand in instruction.operands:
            uses.setdefault(operand, []).append(instruction)

    def through(name: str) -> str:
        while name in instructions and instructions[name].opcode == "bitcast":
            name = instructions[name].operands[0]
        return name

    def users(name: str) -> list[_Instruction]:
        found: list[_Instruction] = []
        for user in uses.get(name, []):
            found.extend(users(user.name) if user.opcode == "bitcast" else [user])
        return found

    def lds_offset(base: str) -> int | None:
        if base.startswith("@"):
            return 0
        item = instructions.get(base)
        match = _LDS_OFFSET.match(item.text) if item else None
        return int(match.group(1)) if match else None

    def fill_offset(pointer: str) -> int | None:
        item = instructions.get(through(pointer))
        while item is not None:
            base = _LDS_BASE.match(item.text)
            if base:
                return lds_offset(base.group(1))
            item = instructions.get(item.operands[0]) if item.operands else None
        return None

    # Q enters through global loads from q_ptr; K enters through its LDS
    # region. Identify both entry points.
    q_resources = {
        item.name
        for item in instructions.values()
        if item.opcode.startswith(_BUFFER) and item.operands[:1] == ("%q_ptr",)
    }
    k_resources = {
        item.name
        for item in instructions.values()
        if item.opcode.startswith(_BUFFER) and item.operands[:1] == ("%k_ptr",)
    }

    # K region of the LDS: filled from k_ptr only.
    k_regions: set[int] = set()
    for match in _LDS_FILL.finditer(ir):
        if match.group(1) not in k_resources:
            continue
        counts["k_fills"] += 1
        offset = fill_offset(match.group(2))
        if offset is None:
            violations.append(f"K fill into an untraced LDS address {match.group(2)}")
        else:
            k_regions.add(offset)
    if not counts["k_fills"]:
        violations.append("no LDS fill from k_ptr")

    # Mark LDS loads from K regions as tainted.
    k_loads: set[str] = set()
    for item in instructions.values():
        if item.opcode != "load" or "ptr addrspace(3)" not in item.text:
            continue
        address = instructions.get(item.operands[0]) if item.operands else None
        array = _LDS_ARRAY.match(address.text) if address is not None else None
        offset = lds_offset(array.group(3)) if array else None
        if offset is None:
            continue
        if offset in k_regions:
            k_loads.add(item.name)

    # Mark Q global loads as tainted: any load from a q_ptr buffer resource.
    q_loads: set[str] = set()
    body = ir[ir.find("{") :] if "define " in ir else ir
    for item in instructions.values():
        if item.opcode != "load":
            continue
        address = instructions.get(item.operands[0]) if item.operands else None
        if address is not None and address.opcode == "getelementptr":
            if "ptr addrspace(1) %q_ptr," in address.text:
                q_loads.add(item.name)

    # Propagate taint from Q and K loads, stopping at exp2: from there, the
    # classifier owns the path. The exp2 call itself is tainted (Q/K reached
    # it) but its result does not propagate.
    tainted: set[str] = set(q_resources) | set(k_resources) | q_loads | k_loads
    boundary: set[str] = set()
    pending = sorted(q_loads | k_loads)
    while pending:
        current = pending.pop()
        for user in uses.get(current, []):
            if user.name in tainted:
                continue
            tainted.add(user.name)
            if user.opcode == _EXP2:
                boundary.add(user.name)
            else:
                pending.append(user.name)

    # Identify the structural elements: alphas (rescale exponentials) and the
    # reciprocal, so we can flag Q/K reaching them.
    alphas = {
        item.name
        for item in instructions.values()
        if item.opcode == _EXP2
        and {user.opcode for user in users(item.name)} == {"fmul"}
    }
    reciprocals = {item.name for item in instructions.values() if item.opcode == "fdiv"}
    atom = _MFMA_ATOM[dtype]

    # The scale constant: fmul(scale, LOG2E) or fmul(LOG2E, scale).
    _F32_LOG2E = "0x3FF7154760000000"
    scale_names = {
        item.name
        for item in instructions.values()
        if item.text
        in (
            f"fmul float %scale, {_F32_LOG2E}",
            f"fmul float {_F32_LOG2E}, %scale",
        )
    }

    # Classify each tainted instruction.
    for name in sorted(tainted - set(q_resources) - set(k_resources)):
        item = instructions[name]
        if item.opcode == "load":
            if name in q_loads:
                counts["q_loads"] += 1
            elif name in k_loads:
                counts["k_loads"] += 1
            continue
        if item.opcode == "bitcast":
            continue
        if item.opcode in ("insertelement", "extractelement"):
            index = _VECTOR_INDEX.search(item.text)
            if index and index.group(1) in tainted:
                violations.append(f"Q or K selects a vector element: {item.text}")
            elif item.opcode == "extractelement":
                producer = instructions.get(through(item.operands[0]))
                if producer is not None and producer.opcode == atom:
                    counts["score_extracts"] += 1
                else:
                    counts["other_extracts"] += 1
            continue
        if item.opcode == atom:
            counts["score_atoms"] += 1
            continue
        if item.opcode == "fmul":
            if len(item.operands) == 2 and item.operands[1] in scale_names:
                counts["score_scales"] += 1
            elif len(item.operands) == 2 and item.operands[0] in scale_names:
                counts["score_scales"] += 1
            elif len(item.operands) == 2 and through(item.operands[1]) in alphas:
                violations.append(f"Q or K reaches an accumulator rescale: {item.text}")
            elif len(item.operands) == 2 and through(item.operands[1]) in reciprocals:
                violations.append(f"Q or K reaches an output product: {item.text}")
            else:
                violations.append(
                    f"Q or K reaches an fmul that is not the score scale: "
                    f"{item.text}"
                )
            continue
        if item.opcode == _MAXNUM:
            counts["maxnum"] += 1
            continue
        if item.opcode == _BPERMUTE:
            counts["bpermute"] += 1
            continue
        if item.opcode == "phi":
            if item.text.startswith("phi float"):
                counts["running_max_phi"] += 1
            else:
                violations.append(
                    f"Q or K reaches a phi that is not the running maximum: "
                    f"{item.text}"
                )
            continue
        if item.opcode == "fsub":
            counts["fsub"] += 1
            continue
        if item.opcode == _EXP2:
            counts["exp2"] += 1
            continue
        if item.opcode == "fadd":
            violations.append(f"Q or K reaches fadd: {item.text}")
            continue
        if item.opcode == "fptrunc":
            violations.append(f"Q or K reaches a cast: {item.text}")
            continue
        violations.append(f"Q or K reaches {item.opcode}: {item.text}")

    # Statements without a result: stores, branches and void calls.
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or _INSTRUCTION.match(line) or stripped.endswith(":"):
            continue
        operands = [name for name in _VALUE.findall(stripped) if name in tainted]
        if not operands:
            continue
        if _LDS_FILL.match(stripped):
            fill = _LDS_FILL.match(stripped)
            if [name for name in operands if name != fill.group(1)]:
                violations.append(f"Q or K reaches an LDS fill address: {stripped}")
        elif stripped.startswith("store "):
            violations.append(f"Q or K reaches a store: {stripped}")
        else:
            violations.append(f"Q or K reaches {stripped.split()[0]}: {stripped}")
    return violations, counts


def fp_environment_violations(ir: str) -> list[str]:
    """Intrinsics in the IR that read or write the floating-point environment.

    The tolerance assumes the kernel runs with its descriptor's rounding mode
    throughout. An intrinsic that changes the mode at runtime invalidates that
    assumption."""
    violations: list[str] = []
    for line in ir.splitlines():
        declared = _DECLARE.match(line.strip())
        if declared and _FP_ENVIRONMENT.search(declared.group(2)):
            violations.append(
                f"floating-point environment intrinsic @{declared.group(2)}"
            )
    return violations


def verified_translation_path(
    ir: str,
    dtype: str,
    *,
    seqlen_k: int,
    block_n: int,
    head_size: int,
    code_object: bytes,
    kernel_name: str,
) -> int:
    """Return the key-tile count after verifying every path premise the
    key-translation tolerance is derived for.

    Runs the classifier (unmodeled instructions), the MFMA operand trace
    (misrouted operands), the logit cone (Q or K escaping the logit path), the
    FP-environment name-list check, and the kernel-descriptor mode check.
    Raises ``AssertionError`` with a ``REDERIVE`` prefix on any violation; the
    caller must not launch."""
    violations = unmasked_path_violations(
        ir, dtype, block_n=block_n, head_size=head_size
    )
    cone_violations, _cone_counts = trace_logit_cone(ir, dtype)
    violations.extend(cone_violations)
    violations.extend(fp_environment_violations(ir))
    violations.extend(fp_mode_violations(code_object, kernel_name))
    if seqlen_k <= 0 or seqlen_k % block_n:
        violations.append(f"{seqlen_k} keys are not whole tiles of {block_n}")
    if violations:
        raise AssertionError(f"{REDERIVE}: " + "; ".join(violations))
    return seqlen_k // block_n
