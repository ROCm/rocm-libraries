# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Counted lgkm waits for the MFMAs of a schedule that reads local data ahead.

At a local-read lookahead of two or more chunks, the reads feeding an MFMA were
issued well before it, so waiting for every read in flight (lgkmcnt(0)) throws
the lookahead away. LDS reads retire in issue order, so lgkmcnt(N) guarantees
that a read followed by at least N later LDS instructions has returned. The
count of a wait is therefore the number of LDS instructions issued after the
latest read that feeds the MFMAs the wait covers. lgkmcnt is 4 bits and
lgkmcnt(15) never waits, so a wait that must retire a read uses at most
_MAX_LGKM_WAIT (14).

Counting runs on emitted bodies (one loop iteration each) in program order:
the slots of a body run in order, and the wait of a slot sits ahead of the
slot's first MFMA, so every LDS instruction of an earlier slot is behind it.
Within a slot only the reads of the local-read chain are known to be ordered,
and the wait precedes them all, so they are not counted. A producer that
belongs to the previous iteration is found in the body that runs before this
one; a body with several predecessors takes the smallest count over them.

Counting too few instructions is always safe (the wait is only longer), too
many is a race, so only reads are counted, never the SMEM and VMEM traffic
that shares the counter. SMEM retires out of order, so a body that holds one
is refused.

The wait of a global read (before it overwrites LDS that local reads still
use) is counted the same way against the reads it collides with. Those are
matched by name (tensor, slot, tiles), which also finds the reads of the previous
iteration, and of the preloop that stands in for it, whichever registers the
copy of an unrolled loop that issued them fills. A read of the same slot
only counts when the wait is ordered behind it. Anything unknown (an operand
without a known producer, a read that cannot be matched) keeps lgkmcnt(0).
"""

from rocisa.instruction import SWaitCnt
from .InstructionPredicates import _MAX_LGKM_WAIT, _isSmem, vgprIndicesOrNone

# Order of the local-read chain within a slot (LogicalScheduler._LR_GR_ORDER).
_LR_CHAIN_ORDER = {'A': 0, 'B': 1, 'SA': 2, 'SB': 3}
# Operands of a matrix instruction that a local read can feed.
_MFMA_SOURCES = ("a", "b", "mxsa", "mxsb")


def _assertNoSmem(slots):
  for emList in slots:
    for em in emList:
      assert not any(_isSmem(inst) for inst in em.instructions), \
          "an smem instruction in a body with counted lgkm waits retires out of order"


def _flatSlots(emitted_3d):
  return [emList for partition in emitted_3d for emList in partition]


def _lrModules(emList):
  """The local-read modules of a slot in issue order (a slot with MFMAs issues its chain in tensor order)."""
  lrs = [em for em in emList if em.opType == 'lr']
  if any(em.opType == 'mfma' for em in emList):
    lrs.sort(key=lambda em: _LR_CHAIN_ORDER[em.source.tensor])
  return lrs


def _moduleReads(lrs):
  """Registers each read fills in issue order; None for a read whose destination is unknown."""
  reads = []
  for em in lrs:
    for inst in em.instructions:
      indices = vgprIndicesOrNone(inst.dst)
      reads.append(None if indices is None else frozenset(indices))
  return reads


def _moduleKeys(lrs):
  """What names the read of each instruction of the modules, in the order _moduleReads lists them."""
  return [_lrKey(em.source) for em in lrs for _ in em.instructions]


def _slotHistory(emList):
  """(name, registers) of the local reads of a slot in issue order."""
  lrs = _lrModules(emList)
  return list(zip(_moduleKeys(lrs), _moduleReads(lrs)))


def _slotOperands(emList):
  """VGPRs the MFMAs and the scale fix-ups of a slot read; None when one of them is not known."""
  containers = []
  for em in emList:
    if em.opType == 'mfma':
      for inst in em.instructions:
        containers += [getattr(inst, attr, None) for attr in _MFMA_SOURCES]
    elif em.opType == 'scale_fix':
      for inst in em.instructions:
        containers += inst.getParams()[1:]
  regs = set()
  for container in containers:
    indices = vgprIndicesOrNone(container)
    if indices is None:
      return None
    regs.update(indices)
  return regs


def _readsBehindProducers(operands, history):
  """Fewest reads issued after the latest read of any operand register; None when no read of them is in `history`.

  history lists the registers each read fills, None for a read of unknown destination, which may fill any of them.
  """
  pending = set(operands)
  fewest = None
  for behind, written in enumerate(reversed(history)):
    hit = pending if written is None else pending & written
    if not hit:
      continue
    pending -= hit
    fewest = behind if fewest is None else min(fewest, behind)
    if not pending:
      break
  return fewest


def _precedingModules(em, local):
  """The modules of its slot an emitted module is ordered behind, following its before links.

  Module ids are only unique within a slot, so local maps the ids of that one slot.
  """
  seen = []
  while em.before is not None and em.before in local and em.before not in seen:
    seen.append(em.before)
    em = local[em.before]
  return seen


def _lrKey(lr):
  """What names a local read across the copies of a schedule (the bodies are deep copies)."""
  tiles = lr.tiles
  return (lr.tensor, lr.partition, lr.subIterK_slot, lr.mtIteration,
          tiles.subIterK_start, tiles.subIterK_end, tiles.tileId_start, tiles.tileId_end)


def _collisionRegisters(wait, slots):
  """Registers the collision reads of a global read's wait fill, or None when one is not in this body."""
  regs = set()
  for source in wait.source.collisions:
    key = _lrKey(source)
    found = [em for emList in slots for em in emList if em.opType == 'lr' and _lrKey(em.source) == key]
    if not found:
      return None
    for em in found:
      for inst in em.instructions:
        # A read of unknown destination adds nothing; counting is by name, the registers only label the wait.
        regs.update(vgprIndicesOrNone(inst.dst) or ())
  return regs


def _formatRegisters(regs):
  """Register indices as runs, 'v44-51 v76-83', for the comment of a wait."""
  runs = []
  for reg in sorted(regs):
    if runs and runs[-1][1] == reg - 1:
      runs[-1][1] = reg
    else:
      runs.append([reg, reg])
  return " ".join("v%d" % lo if lo == hi else "v%d-%d" % (lo, hi) for lo, hi in runs)


def _readsBehindKeys(keys, history):
  """Fewest reads issued after the latest read named by any of keys; None when one of them is not in `history`.

  history is a list of (key, registers) in issue order.  A read is found by its name and not by the registers
  it fills, as the copies of an unrolled loop fill different registers for the same read.
  """
  fewest = None
  for key in keys:
    behind = next((n for n, (name, _) in enumerate(reversed(history)) if name == key), None)
    if behind is None:
      return None
    fewest = behind if fewest is None else min(fewest, behind)
  return fewest


def _countGrWait(wait, emList, slots, own, predHistories):
  """lgkmcnt of a global read's wait and the registers it covers, or None to keep the full drain."""
  collided = _collisionRegisters(wait, slots)
  if not collided or not predHistories:
    return None
  before = _precedingModules(wait, {em.moduleId: em for em in emList})
  slotLrs = [em for em in emList if em.opType == 'lr']
  ordered = [em for em in _lrModules(emList) if em.moduleId in before]
  # A read of the slot that the wait is not ordered behind may or may not be
  # issued yet, so which instance of its registers is the latest is unknown.
  unordered = {_lrKey(em.source) for em in slotLrs if em.moduleId not in before}
  if any(_lrKey(source) in unordered for source in wait.source.collisions):
    return None
  keys = [_lrKey(source) for source in wait.source.collisions]
  inSlot = list(zip(_moduleKeys(ordered), _moduleReads(ordered)))
  counts = []
  for past in predHistories:
    behind = _readsBehindKeys(keys, past + own + inSlot)
    if behind is None:
      return None
    counts.append(behind)
  # lgkmcnt(15) never waits, so a counted wait uses at most 14.
  return min(min(counts), _MAX_LGKM_WAIT), collided


def _countMfmaWait(operands, predHistories, own):
  """lgkmcnt of the wait of an MFMA slot, or None when the slot consumes no VGPR and the wait is dropped."""
  if operands is None:
    return 0
  if not operands:
    return None
  # A producer is at most one body back, as a tensor reads no further ahead than its K chunks (d_t <= nkg_t),
  # so an operand with none in range is produced by something unknown and keeps the full drain.
  counts = [_readsBehindProducers(operands, [regs for _, regs in past + own]) for past in predHistories or [[]]]
  # No producer on some path may mean one that is still in flight, so drain fully.
  if None in counts:
    return 0
  # Registers no read writes (loop-invariant ones such as the scale permute selector) are not waited for.
  return min(min(counts), _MAX_LGKM_WAIT)


def assignCountedLgkmWaits(emitted_3d, predecessors):
  """Give every counted wait_lr of a body the lgkmcnt that covers the reads it has to see retired.

  emitted_3d: [partition][subIterK][EmittedModule] with instructions populated.
  predecessors: the bodies that can run right before this one.

  The wait of an MFMA covers the registers its slot consumes; it is dropped
  only when the slot consumes no VGPR at all. An operand of unknown index, or
  one that no read of a predecessor path writes, keeps the full drain, except
  that registers no read writes are ignored while another operand has a
  producer. The wait of a global read covers its collision
  reads and keeps the full drain when they cannot be placed.
  No slot of the body or of a predecessor may hold an SMEM instruction: it retires out of order,
  so a lgkmcnt above zero would not cover it.
  """
  slots = _flatSlots(emitted_3d)
  _assertNoSmem(slots)
  for pred in predecessors:
    _assertNoSmem(_flatSlots(pred))
  predHistories = [[read for emList in _flatSlots(pred) for read in _slotHistory(emList)]
                   for pred in predecessors]
  own = []
  for emList in slots:
    waits = [em for em in emList if em.opType == 'wait_lr' and getattr(em.source, 'counted', False)]
    for em in (w for w in waits if w.source.collisions):
      counted = _countGrWait(em, emList, slots, own, predHistories)
      if counted is not None:
        count, collided = counted
        # The registers only label the wait for the static checker: counting is by read name, and the
        # colliding read in flight is often the previous copy's instance, which fills other registers.
        em.instructions = [SWaitCnt(dscnt=count, vlcnt=-1, vscnt=-1,
                                    comment="Wait for the LR this GR collides with: %s" % _formatRegisters(collided))]
    mfmaWaits = [w for w in waits if not w.source.collisions]
    if mfmaWaits:
      count = _countMfmaWait(_slotOperands(emList), predHistories, own)
      for em in mfmaWaits:
        em.instructions = [] if count is None else [
            SWaitCnt(dscnt=count, vlcnt=-1, vscnt=-1, comment="Wait for the LR this slot consumes")]
    own += _slotHistory(emList)
