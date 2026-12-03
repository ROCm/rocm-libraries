# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks of the compiled artifact a value-shift launch runs.

The tolerance of the relation is derived for one arithmetic path, and its
two-launch argument needs one more fact about that path: nothing computed from V
reaches a score, a weight, the normalizer, a branch or an address. These checks
read the LLVM IR a kernel is compiled from and report every way it leaves the
path or that fact. They are host-only text analysis: the CPU contracts apply
them to the lowered quick specs, and the GPU lane applies them, before any
launch, to the artifact of the kernel under test.

The path is the one the key-permutation bound is derived for, so the path
check and the gate are those of ``_permutation_path``, and the IR is read
through its ``LoweredKernel``. This module adds the V cone and hands it to that
gate as this lane's check.
"""

from __future__ import annotations

import re
from collections import Counter

from ._permutation_path import LoweredKernel
from ._permutation_path import unmasked_path_violations as modeled_path_violations
from ._permutation_path import verified_key_tiles as modeled_key_tiles

REDERIVE = "re-derive the tolerance"

_STORE = re.compile(
    r"^\s*store .+ (%[-\w.]+|undef|poison|zeroinitializer), "
    r"ptr addrspace\((\d+)\) (%[-\w.]+|@[-\w.]+),"
)
_VECTOR_INDEX = re.compile(r", i\d+ (%[-\w.]+)$")
# Intrinsics that read or write the floating-point environment.
_FP_ENVIRONMENT = re.compile(
    r"(?:^|\.)(?:set\.rounding|get\.rounding|flt\.rounds|set\.fpenv|get\.fpenv|"
    r"reset\.fpenv|set\.fpmode|get\.fpmode|reset\.fpmode|setreg|getreg)(?:\.|$)"
)


def trace_value_cone(ir: str, dtype: str) -> tuple[list, Counter]:
    """Follow everything one lowered unmasked kernel computes from V and report
    whatever leaves the cone the relation's two-launch argument allows.

    The relation runs the kernel on ``V`` and on ``V + c`` with the same Q and K
    and takes the weights, the rescales and the normalizer of the two launches
    to be the same numbers. That holds when V cannot reach them. Allowed, and
    counted: ``v_ptr`` is read only by the fills of its LDS region; that region
    is read only as the first operand of the value-chain MFMA calls, whose
    second operand, the cast weights, is not computed from V; their results are
    the loop-carried accumulator, which is multiplied only by a rescale
    ``alpha`` or by the reciprocal of the normalizer; and the reciprocal
    products are cast and stored through ``o_ptr``. Everything else computed
    from V is a violation: a maximum, an exponential or its argument, a
    normalizer term, a probability cast, a comparison or branch condition, an
    address or an LDS offset.

    The analysis is on the SSA text and on LDS regions as a whole. Which row of
    its own region a fill writes is index arithmetic and is not traced."""
    violations: list[str] = []
    counts: Counter = Counter()
    kernel = LoweredKernel(ir, dtype)
    instructions, uses = kernel.instructions, kernel.uses
    through = kernel.through
    statements = kernel.statements()

    for callee in kernel.declared():
        if _FP_ENVIRONMENT.search(callee):
            violations.append(f"floating-point environment intrinsic @{callee}")

    # V enters through buffer resources of v_ptr, and only through them.
    resources = kernel.buffer_resources("%v_ptr")
    for result, text in statements:
        if "%v_ptr" in kernel.values(text) and result not in resources:
            violations.append(f"v_ptr is read outside an LDS fill: {text}")
    for name in resources:
        for user in uses.get(name, []):
            violations.append(f"the V buffer resource is not only filled: {user.text}")

    # LDS regions the fills from V write.
    value_regions: set[int] = set()
    for resource, pointer in kernel.lds_fills():
        if resource not in resources:
            continue
        counts["value_fills"] += 1
        offset = kernel.fill_region(pointer)
        if offset is None:
            violations.append(f"V fill into an untraced LDS address {pointer}")
        else:
            value_regions.add(offset)
    if not counts["value_fills"]:
        violations.append("no LDS fill from v_ptr")

    # Every LDS load reads one traced region; the loads of a V region carry V.
    tainted: set[str] = set(resources)
    loads: set[str] = set()
    for item in instructions.values():
        if item.opcode != "load" or "ptr addrspace(3)" not in item.text:
            continue
        array = kernel.lds_array(item)
        if array is None:
            violations.append(f"LDS load from an untraced region: {item.text}")
            continue
        offset, size = array
        if offset in value_regions:
            loads.add(item.name)
        elif any(offset < region < offset + size for region in value_regions):
            violations.append(
                f"an LDS array of {size} bytes at offset {offset} spans a V "
                f"region at {sorted(value_regions)}: {item.text}"
            )
    tainted |= loads
    pending = sorted(loads)
    while pending:
        for user in uses.get(pending.pop(), []):
            if user.name not in tainted:
                tainted.add(user.name)
                pending.append(user.name)

    alphas = kernel.alphas()
    reciprocals = {item.name for item in instructions.values() if item.opcode == "fdiv"}
    cast_type, atom = kernel.cast_type, kernel.atom
    for name in sorted(tainted - resources):
        item = instructions[name]
        positions = [
            index for index, operand in enumerate(item.operands) if operand in tainted
        ]
        if item.opcode == "load":
            counts["value_loads"] += 1
        elif item.opcode == "bitcast":
            continue
        elif item.opcode in ("insertelement", "extractelement"):
            index = _VECTOR_INDEX.search(item.text)
            if index and index.group(1) in tainted:
                violations.append(f"V selects a vector element: {item.text}")
        elif item.opcode == "phi":
            if item.text.startswith("phi <16 x float>"):
                counts["accumulator_phi"] += 1
            else:
                violations.append(
                    f"V reaches a phi that is not the accumulator: {item.text}"
                )
        elif item.opcode == atom:
            if positions in ([0], [0, 2]):
                counts["value_atoms"] += 1
            else:
                violations.append(
                    f"V reaches an MFMA call outside its value operand and "
                    f"accumulator: {item.text}"
                )
        elif item.opcode == "fmul":
            factor = through(item.operands[1]) if len(item.operands) == 2 else None
            if positions == [0] and factor in alphas:
                counts["accumulator_rescales"] += 1
            elif positions == [0] and factor in reciprocals:
                counts["output_products"] += 1
            else:
                violations.append(
                    f"V reaches an fmul that is neither the accumulator rescale "
                    f"nor the output product: {item.text}"
                )
        elif item.opcode == "fptrunc":
            product = instructions.get(through(item.operands[0]))
            if (
                product is not None
                and product.opcode == "fmul"
                and len(product.operands) == 2
                and through(product.operands[1]) in reciprocals
                and item.text.endswith(f" to {cast_type}")
            ):
                counts["output_casts"] += 1
            else:
                violations.append(
                    f"V reaches a cast that is not the output store: {item.text}"
                )
        else:
            violations.append(f"V reaches {item.opcode}: {item.text}")

    # Statements without a result: stores, branches and void calls.
    for result, stripped in statements:
        if result is not None:
            continue
        operands = [name for name in kernel.values(stripped) if name in tainted]
        fill = kernel.lds_fill(stripped)
        if stripped.startswith("store "):
            match = _STORE.match(stripped)
            pointer = instructions.get(match.group(3)) if match else None
            if (
                match is None
                or match.group(2) != "1"
                or pointer is None
                or pointer.opcode != "getelementptr"
                or "ptr addrspace(1) %o_ptr," not in pointer.text
            ):
                violations.append(f"store outside the output tensor: {stripped}")
            elif match.group(3) in tainted:
                violations.append(f"V reaches a store address: {stripped}")
            elif match.group(1) not in tainted:
                violations.append(f"stored value is not computed from V: {stripped}")
            else:
                counts["stores"] += 1
        elif fill is not None:
            if [name for name in operands if name != fill[0]]:
                violations.append(f"V reaches an LDS fill address: {stripped}")
        elif operands:
            violations.append(f"V reaches {stripped.split()[0]}: {stripped}")
    return violations, counts


def expected_cone_counts(block_n: int, head_size: int) -> dict[str, int]:
    """Instructions of the modeled V cone, per lane and key tile: one value
    chain per 32 output columns, ``block_n / 8`` MFMA calls long, each reading
    four V rows; 16 accumulator elements per chain, each rescaled once and
    normalized, cast and stored once, four to a store."""
    chains = head_size // 32
    atoms = chains * (block_n // 8)
    elements = 16 * chains
    return {
        "value_loads": 4 * atoms,
        "value_atoms": atoms,
        "accumulator_phi": chains,
        "accumulator_rescales": elements,
        "output_products": elements,
        "output_casts": elements,
        "stores": elements // 4,
    }


def value_cone_violations(
    ir: str, dtype: str, *, block_n: int, head_size: int
) -> list[str]:
    """Every way one lowered unmasked kernel leaves the V cone the two-launch
    argument needs: a value computed from V outside the cone, or a count that
    differs from the modeled cone."""
    violations, cone = trace_value_cone(ir, dtype)
    cone.pop("value_fills", None)
    expected = expected_cone_counts(block_n, head_size)
    if dict(cone) != expected:
        violations.append(f"V cone counts {dict(cone)} != {expected}")
    return violations


def unmasked_path_violations(
    ir: str, dtype: str, *, block_n: int, head_size: int
) -> list[str]:
    """Every way one lowered unmasked kernel leaves the path the tolerance
    models: what the key-permutation path check reports, an unmodeled
    instruction, a misrouted MFMA operand or a count that differs from the
    modeled structure, and what the V cone adds."""
    shape = {"block_n": block_n, "head_size": head_size}
    return [
        *modeled_path_violations(ir, dtype, **shape),
        *value_cone_violations(ir, dtype, **shape),
    ]


def verified_key_tiles(
    ir: str, dtype: str, *, seqlen_k: int, block_n: int, head_size: int
) -> int:
    """Return the number of key tiles one query row visits in the kernel this
    IR is compiled to, after checking that the IR is the modeled path and that
    V stays in its cone.

    This is the key-permutation gate with the V cone as this lane's check: the
    tolerance takes the count from the artifact, not from the requested shape.
    Raises ``AssertionError`` otherwise; the caller must not launch."""
    return modeled_key_tiles(
        ir,
        dtype,
        seqlen_k=seqlen_k,
        block_n=block_n,
        head_size=head_size,
        lane_checks=(value_cone_violations,),
        rederive=REDERIVE,
    )
