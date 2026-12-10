# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check that every tensor op in kernel assembly is immediately followed by a 32-bit v_nop.

On gfx1250 (arch cap ``RequiresVNopAfterTensorOp``) a 32-bit ``v_nop`` must be the next
instruction after every ``tensor_load_to_lds`` and ``tensor_store_from_lds``. rocisa (``insertVNopAfterTensorOp``) and
StinkyTofu (``InsertTensorOpVNopPass``) place the v_nop; this module checks the final kernel text,
so nothing that runs later (a wait, delay, prefetch, ``s_nop`` or alignment padding) can come
between the two unnoticed.

"Next instruction" is read from the text: comments, blank lines and labels are skipped. Any
directive in between counts as a violation, since ``.align`` / ``.p2align`` emit padding. The
v_nop must be spelled ``v_nop`` -- ``v_nop_e64`` is not the 32-bit encoding.
"""

import re
from dataclasses import dataclass, field
from typing import List, Mapping

from .Common import printWarning
from .Common.GlobalParameters import globalParameters

TENSOR_OPS = ("tensor_load_to_lds", "tensor_store_from_lds")

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LEADING_LABEL = re.compile(r"^[A-Za-z_.$][\w.$]*:(?=\s|$)")


class TensorOpVNopError(RuntimeError):
    """A tensor op in the kernel is not immediately followed by a 32-bit v_nop."""


@dataclass
class TensorOpVNopReport:
    tensorOps: int = 0
    violations: List[str] = field(default_factory=list)


def _instructionLines(asm: str):
    """Yield (lineNumber, statement) for every line that holds an instruction or directive."""
    # Keep line numbers: a block comment is replaced by the newlines it spanned.
    text = _BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), asm)
    for lineNo, line in enumerate(text.split("\n"), start=1):
        for marker in ("//", ";"):
            cut = line.find(marker)
            if cut >= 0:
                line = line[:cut]
        statement = line.strip()
        while statement:
            m = _LEADING_LABEL.match(statement)
            if not m:
                break
            statement = statement[m.end():].strip()
        if statement:
            yield lineNo, statement


def checkVNopAfterTensorOps(asm: str) -> TensorOpVNopReport:
    """Return the tensor ops found and every one not immediately followed by ``v_nop``."""
    report = TensorOpVNopReport()
    pending = None  # (lineNumber, statement) of a tensor op still waiting for its v_nop
    for lineNo, statement in _instructionLines(asm):
        tokens = statement.replace(",", " ").split()
        if pending is not None:
            if tokens != ["v_nop"]:
                report.violations.append(
                    f"line {pending[0]}: '{pending[1]}' is followed by '{statement}' "
                    f"(line {lineNo}) instead of v_nop")
            pending = None
        if tokens[0] in TENSOR_OPS:
            report.tensorOps += 1
            pending = (lineNo, statement)
    if pending is not None:
        report.violations.append(
            f"line {pending[0]}: '{pending[1]}' is the last instruction, with no v_nop after it")
    return report


def verifyVNopAfterTensorOps(asm: str, kernelName: str = "") -> TensorOpVNopReport:
    """Like checkVNopAfterTensorOps, but raise TensorOpVNopError on any violation."""
    report = checkVNopAfterTensorOps(asm)
    if report.violations:
        shown = report.violations[:5]
        more = len(report.violations) - len(shown)
        where = f"Kernel {kernelName}: " if kernelName else ""
        raise TensorOpVNopError(
            f"{where}{len(report.violations)} of {report.tensorOps} tensor op(s) are not "
            "immediately followed by a 32-bit v_nop: " + "; ".join(shown)
            + (f"; ... and {more} more" if more > 0 else ""))
    return report


def vnopAfterTensorOpEnabled(archCaps: Mapping[str, int]) -> bool:
    """True when the arch requires the v_nop and DisableVNopAfterTensorOp does not turn it off."""
    return bool(archCaps.get("RequiresVNopAfterTensorOp", False)) \
        and not globalParameters.get("DisableVNopAfterTensorOp", False)


# DisableVNopAfterTensorOp warns once per process, not once per kernel.
_disabledWarned = False


def checkKernelVNopAfterTensorOps(archCaps: Mapping[str, int], kernelName: str, asm: str) -> None:
    """Check a generated kernel's text on archs with the RequiresVNopAfterTensorOp cap.

    Raises TensorOpVNopError (a RuntimeError) on a violation. With DisableVNopAfterTensorOp the
    check is skipped and a warning is printed once per process.
    """
    global _disabledWarned
    if not archCaps.get("RequiresVNopAfterTensorOp", False):
        return
    if globalParameters.get("DisableVNopAfterTensorOp", False):
        if not _disabledWarned:
            _disabledWarned = True
            printWarning("DisableVNopAfterTensorOp=True: tensor ops are not followed by a v_nop and "
                         "the check is skipped; use such kernels for performance comparison only.")
        return
    verifyVNopAfterTensorOps(asm, kernelName)
