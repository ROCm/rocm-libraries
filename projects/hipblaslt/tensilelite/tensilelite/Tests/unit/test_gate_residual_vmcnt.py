# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Every GateRes Gate value must have arrived before an instruction reads it.

The epilogue hoists single-dtype Gate loads and, when Gate is the only global load of an interleaved
beta=0 batch, relies on the per-element vmcnt instead of a full vmcnt(0). Simulate vmcnt over the
emitted assembly and check each read of a Gate VGPR.
"""

from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from config_harness import emit_kernels_from_config
from rocisa.code import Module
from tensilelite.Components.GlobalWriteBatch import GlobalWriteBatchWriter

pytestmark = pytest.mark.unit

_SPARSE = Path(__file__).resolve().parents[1] / "common" / "sparse" / "gfx94x"
_VMEM = re.compile(r"^(buffer|global|flat)_")
_VMCNT = re.compile(r"\bvmcnt\((\d+)\)")


def _registers(operand):
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", operand)
    if m:
        return set(range(int(m[1]), int(m[2]) + 1))
    m = re.fullmatch(r"v(\d+)", operand)
    return {int(m[1])} if m else set()


def _operands(line):
    body = line.split("//", 1)[0].strip()
    parts = body.split(None, 1)
    if len(parts) < 2:
        return parts[0] if parts else "", []
    return parts[0], [o.strip().split()[0] for o in parts[1].split(",") if o.strip()]


def _unready_gate_reads(src):
    """Return (violations, gate reads checked) for one emitted kernel.

    Track VMEM operations in issue order; a vmcnt(N) wait retires all but the N youngest (gfx942
    counts stores in vmcnt too). A VALU read of a VGPR written by an outstanding Gate load is a
    violation. The walk is linear over the emitted text: it makes no claim about paths that a branch
    skips. This is a focused readiness check, not a general assembly interpreter.
    """
    pending = []  # outstanding VMEM ops in issue order: Gate VGPRs written, or an empty set
    violations = []
    reads = 0
    for line in src.splitlines():
        op, args = _operands(line)
        if op.startswith("s_waitcnt"):
            if re.match(r"s_waitcnt\s+0\b", line.strip()):
                pending = []
            m = _VMCNT.search(line)
            if m:
                keep = int(m[1])
                pending = pending[len(pending) - keep:] if keep else []
            continue
        if _VMEM.match(op):
            gate = "load Gate" in line
            pending.append(_registers(args[0]) if gate and args else set())
            continue
        if not op.startswith("v_") or not args:
            continue
        gate_regs = set().union(*pending) if pending else set()
        used = set().union(*(_registers(a) for a in args[1:])) if len(args) > 1 else set()
        if used & gate_regs:
            violations.append(line.strip())
        if used and "Gate" in line:
            reads += 1
    return violations, reads


def _kernels(config):
    return emit_kernels_from_config(str(_SPARSE / f"{config}.yaml"), limit=2, arch="gfx942")


@pytest.mark.parametrize("config", ["fp16_gate_r", "bf16_gate_r", "f8n_gate_r"])
def test_gate_values_ready_before_use(config):
    kernels = _kernels(config)
    assert kernels
    for name, src, err in kernels:
        assert err == 0, name
        violations, reads = _unready_gate_reads(src)
        assert reads > 0, name
        assert violations == [], name


def test_gate_only_batch_uses_per_element_wait():
    # Single-dtype Gate kernels keep a batch whose Gate loads are covered by the per-element
    # vmcnt alone, with no hoisted full wait in between.
    name, src, err = _kernels("fp16_gate_r")[0]
    blocks = src.split("label_GateLoadAll_End_")[1:]
    assert any("wait for hoisted single-dtype gate loads" not in b.split("store D", 1)[0] for b in blocks), name


def test_checker_flags_missing_wait():
    name, src, err = _kernels("fp16_gate_r")[0]
    stripped = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("s_waitcnt"))
    violations, _ = _unready_gate_reads(stripped)
    assert violations, name


def _writer(beta, loadE):
    writer = object.__new__(GlobalWriteBatchWriter)
    writer.kernel = {"GlobalSplitU": 1, "_GlobalAccumulation": None,
                     "ProblemType": {"GateResidualDataTypeList": []}}
    writer.ss = SimpleNamespace(emitGateResidual=True, optSingleColVgpr=True)
    writer.beta = beta
    writer.loadE = loadE
    return writer


@pytest.mark.parametrize("beta,loadE,interleave,expect_wait", [
    (False, False, True, False),   # Gate is the only global load: the per-element vmcnt is exact.
    (True, False, True, True),     # C loads are issued before the hoisted Gate loads.
    (False, True, True, True),     # E loads likewise.
    (True, True, True, True),
    (False, False, False, True),   # Edge / non-interleaved batches do not track per-element vmcnt.
])
def test_hoisted_gate_wait(beta, loadE, interleave, expect_wait):
    module = Module("test")
    _writer(beta, loadE)._emitGateCvtAllPhase(module, interleave)
    waits = [str(i) for i in module.flatitems() if "waitcnt" in str(i)]
    assert bool(waits) == expect_wait, waits
