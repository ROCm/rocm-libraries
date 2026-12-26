# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build one LoopModel candidate's θ and count its registers exactly.

`exact` runs the checks Solution and the writer would, in their order, on a COPY of the state,
then builds θ and counts its registers -- about a millisecond.  A refusal names the stage that
refused.  Tier 0 asks it for an MX kernel's scale rings (`search._ScaleRings`), which θ sizes.
"""

from dataclasses import dataclass
from typing import Optional

from ....LoopModel.quantities import QuantityTable
from ....SolutionStructs.Validators.LocalReadPrefetch import localReadPrefetchRejections
from ...LocalRead import LocalReadMFMA
from .. import Registers
from ..Theta import thetaFromState
from .resources import gprCount


#: Stages in the order `exact` runs them.
STAGES = ("order", "registers", "local-read-prefetch", "theta", "prefetch", "budget")


@dataclass
class Evaluation:
  order: object
  registers: object
  stage: Optional[str] = None       #: the stage that refused it, None when feasible
  reason: Optional[str] = None
  kernel: Optional[dict] = None     #: the candidate's resolved state
  theta: object = None
  S: object = None
  gpr: object = None

  @property
  def feasible(self) -> bool:
    return self.stage is None

  def params(self):
    out = dict(self.order.params())
    out.update(self.registers.params())
    return out


def buildTheta(kernel, asmCaps):
  """`(theta, S)` for a Solution state, with no writer and no cache.

  The state must already carry what Solution derives before the writer runs -- `LoopOrder` and
  every per-operand PLR/CLR/VG/VA.  The half-wave spans of the MX scales are the ones Solution
  itself hands `thetaFromState`: UseLoopModel requires matrix instructions, so the writer's
  LocalRead component is always `LocalReadMFMA` and its TileSpan gate is static.  Each call
  builds a fresh θ: the model mutates it.
  """
  pt = kernel["ProblemType"]
  spans = {tc: LocalReadMFMA.getMxsTileSpanInfo(kernel, tc, tile01, asmCaps)
           for tc, tile01 in (("MXSA", 0), ("MXSB", 1)) if pt.get("MXBlock" + tc[-1])}
  return thetaFromState(kernel, {"asmCaps": asmCaps}, mxsSpans=spans)


def assignRegisters(kernel):
  """Resolve `kernel`'s per-operand PLR, CLR, VG and VA in place, as Solution does: the dials
  `Registers.calculate` returns, written by Solution's own assignment."""
  from ....SolutionStructs.Solution import Solution
  Solution.assignLoopModelRegisters(kernel, Registers.calculate(kernel))


def applyOrder(state, order):
  """A shallow copy of `state` under `order`, or `(None, reason)`.

  Order and Registers only ever replace top-level keys, so a shallow copy isolates them.
  """
  kernel = dict(state)
  try:
    order.apply(kernel)
  except (ValueError, RuntimeError) as error:
    return None, str(error)
  return kernel, None


def exact(state, order, registers, costs, asmCaps, orderedKernel=None):
  """Evaluate `(order, registers)` on `state`.  `orderedKernel` reuses an `applyOrder` result."""
  ev = Evaluation(order, registers)
  if orderedKernel is None:
    orderedKernel, reason = applyOrder(state, order)
    if orderedKernel is None:
      ev.stage, ev.reason = "order", reason
      return ev
  kernel = dict(orderedKernel)
  # The winner is built with its values STATED, and a stated VgprGroup/VgprAlloc is what drops
  # the no-load loop and marks the allocation explicit -- so every candidate is judged stated.
  kernel.update(registers.params())
  kernel["SuppressNoLoadLoop"] = True
  try:
    assignRegisters(kernel)
  except (ValueError, RuntimeError) as error:
    ev.stage, ev.reason = "registers", str(error)
    return ev
  for reason, _stop in localReadPrefetchRejections(kernel, bool(asmCaps.get("HasWMMA_V3"))):
    ev.stage, ev.reason = "local-read-prefetch", reason
    return ev
  try:
    theta, S = buildTheta(kernel, asmCaps)
  except (ValueError, RuntimeError, KeyError, ZeroDivisionError) as error:
    ev.stage, ev.reason = "theta", "%s: %s" % (type(error).__name__, error)
    return ev
  refusals = QuantityTable(theta, S).refusals()
  if refusals:
    ev.stage, ev.reason = "prefetch", "; ".join(str(r) for r in refusals)
    return ev
  try:
    gpr = gprCount(kernel, theta, S, costs)
  except RuntimeError as error:
    ev.stage, ev.reason = "registers", str(error)
    return ev
  ev.kernel, ev.theta, ev.S, ev.gpr = kernel, theta, S, gpr
  if not gpr.fits:
    ev.stage, ev.reason = "budget", gpr.reason()
  return ev
