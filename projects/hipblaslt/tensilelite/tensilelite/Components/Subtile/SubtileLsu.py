# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# LocalSplitU support for the subtile path.
#
# LocalSplitU cuts the loop's K extent across LSU wave groups: group g owns
# ``[g*DepthU/L, (g+1)*DepthU/L)``.  ``TileInfo`` already presents every tile
# grid as a *per-group* view, so the rest of the subtile emit reads exactly as
# it would for an LSU=1 kernel at DepthU/L.  What remains is to move each group
# off group 0's data, which is what this module emits: one displacement in the
# global address, one in the LDS write base, one in the LDS read base.
#
# The three displacements are derived from a single group index so they cannot
# drift apart -- a group reading at a different K origin than it wrote to is
# silent corruption, not a crash.
################################################################################

import contextlib

from rocisa.code import Module
from rocisa.container import DSModifiers, vgpr, sgpr
from rocisa.instruction import (
    DSLoadB32, DSLoadB64, DSLoadB128, DSStoreB32, DSStoreB64, DSStoreB128,
    SAddCU32, SAddU32, SCmpLeI32, SCSelectB32, SMovB32,
    SMulI32,
    SNop, SSubU32, SWaitCnt, VAddF32, VAddU32, VAndB32, VLShiftLeftB32,
    VLShiftRightB32, VMulLOU32, VReadfirstlaneB32, VXorB32,
)

# VGPRs the reduction may hold at once, for the loads it runs ahead of their
# adds and for the copy of this group's own partial it keeps rather than read
# twice.  The epilogue allocates out of registers the main loop has already
# given back, so up to this much costs the kernel nothing; past it the
# reduction uses a shorter window and re-reads the accumulators instead of
# growing the kernel's register footprint.
MAX_LSU_REDUCE_INFLIGHT_VGPRS = 64


def lsuGroupCount(kernel) -> int:
  """Number of LocalSplitU wave groups (1 when the kernel does not split K)."""
  return int(kernel.get("LocalSplitU", 1))


def lsuEnabled(kernel) -> bool:
  return lsuGroupCount(kernel) > 1


def wavesPerLsuGroup(kernel) -> int:
  """Waves in one LocalSplitU group, i.e. the M x N wave grid."""
  return int(kernel["MIWaveGroup"][0]) * int(kernel["MIWaveGroup"][1])


def emitLsuGroupId(writer, kernel, module, dstVgpr) -> bool:
  """Write this wave's LocalSplitU group index into dstVgpr.

  The group index is the *high* part of the wave id::

      waveId = Serial / WavefrontSize
      lsuId  = waveId / (MIWaveGroup[0] * MIWaveGroup[1])

  which is the same decomposition ``Components/LSU.py`` uses in the epilogue
  (``wave_id = (Serial/WavefrontSize) / numWaves``).  They have to agree: the
  reduction pairs each group's partial sums by that index, so a different
  split here would reduce across the wrong groups.

  Returns False without emitting anything when the kernel does not split K, so
  callers stay byte-identical at LocalSplitU=1.
  """
  if not lsuEnabled(kernel):
    return False
  waveSize = int(kernel["WavefrontSize"])
  perGroup = wavesPerLsuGroup(kernel)
  # A single shift extracts the high part, which needs both counts to be powers
  # of two.  The surrounding subtile emit already relies on that for the M/N
  # wave decomposition (_tluWaveAxisId masks with mWaves-1), so this adds no new
  # restriction -- but it is cheap to say so rather than emit a wrong shift.
  assert perGroup & (perGroup - 1) == 0, \
      "LocalSplitU group id needs a power-of-two MIWaveGroup product, got %d" % perGroup
  assert waveSize & (waveSize - 1) == 0, \
      "LocalSplitU group id needs a power-of-two WavefrontSize, got %d" % waveSize
  shift = (waveSize * perGroup).bit_length() - 1
  module.add(VLShiftRightB32(
      dst=vgpr(dstVgpr), shiftHex=hex(shift), src=vgpr("Serial"),
      comment="LSU: group id = Serial / (WavefrontSize * %d waves per group)" % perGroup))
  return True


@contextlib.contextmanager
def waveIdInLsuGroup(writer, kernel, module, waveIdVgpr, what):
  """Yield this wave's index *within* its LocalSplitU group.

  Everything that splits a tile between waves -- which rows a wave loads, which
  LDS rows it writes, which swizzle rotation it applies -- is expressed against
  a wave id, and under LocalSplitU that id has to be the group-local one.  The
  groups are not more waves over the same tile; each covers the whole tile over
  its own K slice, so each has to repeat group 0's wave partitioning rather than
  continue it.  The group's own position enters once, as a displacement, and
  counting it a second time here would land the group on another group's rows.

  The local id is the low part of the same decomposition ``emitLsuGroupId``
  takes the high part of, so the two cannot disagree about where a group
  starts.

  Yields ``waveIdVgpr`` itself, emitting nothing, when the kernel does not
  split K.
  """
  perGroup = wavesPerLsuGroup(kernel)
  if not lsuEnabled(kernel):
    yield waveIdVgpr
    return
  local = writer.vgprPool.checkOut(1, tag="lsuLocalWaveId_%s" % what)
  module.add(VAndB32(dst=vgpr(local), src0=hex(perGroup - 1), src1=vgpr(waveIdVgpr),
             comment="LSU: %s wave id within its group (of %d)" % (what, perGroup)))
  try:
    yield local
  finally:
    writer.vgprPool.checkIn(local)


def emitAddLsuSgprOffset(writer, kernel, module, dstSgpr, strideBytes, what) -> bool:
  """Add ``lsuGroupId * strideBytes`` to a wave-uniform SGPR.

  The group id is wave-uniform, so it survives readfirstlane; that is what lets
  a per-wave SGPR (an SRD base, an LDS write base) carry a per-group value.

  No-op, emitting nothing, when the kernel does not split K.
  """
  if not lsuEnabled(kernel) or not strideBytes:
    return False
  gid = writer.vgprPool.checkOut(1, tag="lsuGroupId_%s" % what)
  emitLsuGroupId(writer, kernel, module, gid)
  tmpS = writer.sgprPool.checkOut(1, tag="lsuGroupOff_%s" % what,
                                  preventOverflow=False)
  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  module.add(VReadfirstlaneB32(dst=sgpr(tmpS), src=vgpr(gid),
             comment="LSU: group id to a wave-uniform sgpr"))
  module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=int(strideBytes),
             comment="LSU: %s displacement = groupId * %d" % (what, int(strideBytes))))
  module.add(SAddU32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr(tmpS),
             comment="LSU: displace %s to this group's K slice" % what))
  writer.sgprPool.checkIn(tmpS)
  writer.vgprPool.checkIn(gid)
  return True


def emitAddLsuVgprOffset(writer, kernel, module, dstVgprs, strideBytes, what) -> bool:
  """Add ``lsuGroupId * strideBytes`` to each VGPR in dstVgprs.

  For addresses the hardware wants per-lane (the LDS read offsets), which are
  wave-uniform in this term but live in VGPRs.

  No-op, emitting nothing, when the kernel does not split K.
  """
  if not lsuEnabled(kernel) or not strideBytes or not dstVgprs:
    return False
  gid = writer.vgprPool.checkOut(1, tag="lsuGroupId_%s" % what)
  emitLsuGroupId(writer, kernel, module, gid)
  tmpS = writer.sgprPool.checkOut(1, tag="lsuGroupStride_%s" % what,
                                  preventOverflow=False)
  module.add(SMovB32(dst=sgpr(tmpS), src=hex(int(strideBytes)),
             comment="LSU: %s bytes per group" % what))
  module.add(VMulLOU32(dst=vgpr(gid), src0=sgpr(tmpS), src1=vgpr(gid),
             comment="LSU: %s displacement = groupId * %d" % (what, int(strideBytes))))
  writer.sgprPool.checkIn(tmpS)
  for dst in dstVgprs:
    module.add(VAddU32(dst=vgpr(dst), src0=vgpr(dst), src1=vgpr(gid),
               comment="LSU: displace %s to this group's K slice" % what))
  writer.vgprPool.checkIn(gid)
  return True


def ldsGroupStride(writer, tc) -> int:
  """Bytes between consecutive groups' slices of tensor tc's LDS region.

  Published by ``SubtileLdsLayout.applyLdsLayout``; equal to the whole region
  when LocalSplitU is 1.
  """
  return int(getattr(writer, "ldsGroupStride%s" % tc, 0))


def emitLsuGlobalKOffset(writer, kernel, module, tc, perGroupBytes, strideK=None):
  """Displace tensor tc's SRD by ``lsuGroupId * perGroupBytes``.

  ``strideK`` is the runtime K stride for a K-strided tensor and None when K is
  contiguous, matching how the per-iteration advance treats the same quantity.
  """
  module = module or Module()
  if not lsuEnabled(kernel) or not perGroupBytes:
    return module
  perGroupBytes = int(perGroupBytes)
  gid = writer.vgprPool.checkOut(1, tag="lsuGroupId_gr%s" % tc)
  emitLsuGroupId(writer, kernel, module, gid)
  tmpS = writer.sgprPool.checkOut(1, tag="lsuGlobalK_%s" % tc,
                                  preventOverflow=False)
  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  module.add(VReadfirstlaneB32(dst=sgpr(tmpS), src=vgpr(gid),
             comment="%s: LSU group id to a wave-uniform sgpr" % tc))
  module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=perGroupBytes,
             comment="%s: LSU K displacement = groupId * %d bytes" % (tc, perGroupBytes)))
  if strideK is not None:
    module.add(SMulI32(dst=sgpr(tmpS), src0=sgpr(tmpS), src1=strideK,
               comment="%s: scale by the runtime K stride (K is strided)" % tc))
  module.add(SAddU32(dst=sgpr("Srd%s" % tc), src0=sgpr("Srd%s" % tc), src1=sgpr(tmpS),
             comment="%s: advance SRD to this LSU group's K slice" % tc))
  module.add(SAddCU32(dst=sgpr("Srd%s+1" % tc), src0=sgpr("Srd%s+1" % tc), src1=0,
             comment="%s: carry" % tc))
  # Srd+2 counts bytes from the base, so moving the base carries the window's
  # end along with it and a late group would be allowed to read past where
  # group 0 had to stop.  Give those bytes back so every group's window ends
  # on the same address.  Out-of-range lanes then clamp to zero instead of
  # returning live memory, which matters here because one FP8 NaN encoding in
  # the data survives any scale.
  module.add(SSubU32(dst=sgpr("Srd%s+2" % tc), src0=sgpr("Srd%s+2" % tc), src1=sgpr(tmpS),
             comment="%s: keep the window's end fixed across the group advance" % tc))
  module.add(SCSelectB32(dst=sgpr("Srd%s+2" % tc), src0=0, src1=sgpr("Srd%s+2" % tc),
             comment="%s: clamp to 0 when this group's slice is past the data" % tc))
  writer.sgprPool.checkIn(tmpS)
  writer.vgprPool.checkIn(gid)
  return module


def emitLsuTailSrdClamp(writer, kernel, tcs):
  """Shut a group's tail-loop reads off once its K slice is spent.

  Every group runs the tail loop -- it carries barriers, so they cannot take
  different trip counts -- and ``computeTailLoopSrdLimit`` already narrows each
  group's window to the K it owns.  That arithmetic rounds up for the MX scale
  operands, so a group with nothing left can still be left holding a scale
  window; close it explicitly rather than rely on its data reading as zero.
  """
  module = Module("LSU tail SRD clamp")
  if not lsuEnabled(kernel):
    return module
  module.add(SCmpLeI32(src0=sgpr("LSUTailLoopOffset"), src1=0,
             comment="LSU: has this group any tail K left?"))
  for tc in tcs:
    module.add(SCSelectB32(dst=sgpr("Srd%s+2" % tc), src0=0,
               src1=sgpr("Srd%s+2" % tc),
               comment="%s: no tail K for this group -> read zeros" % tc))
  return module


def emitLsuTileReduction(writer, kernel):
  """Sum the LocalSplitU groups' partial D tiles into one whole tile.

  Each group leaves the main loop holding a partial sum over its own K slice,
  in the accumulators an LocalSplitU=1 kernel would hold the whole sum in.
  This stages those through LDS and adds them back into the same registers, so
  everything downstream -- the store, its D coordinates, its edge guards --
  is the LocalSplitU=1 code, unchanged and unaware that K was split.

  That is deliberately not what ``Components/LSU.py`` does.  The classic
  epilogue hands each group a different slice of the *output* to reduce and
  store, which pays for the reduction with a wider store.  It can only do that
  because the classic store takes its coordinates from the element list it is
  given.  The subtile store derives its own from the tile geometry and has no
  way to be told a group owns part of a tile, so splitting the output there
  leaves every group storing the whole tile from a quarter of the registers.
  Reducing to one whole tile instead costs a store that only one group makes,
  and keeps the subtile store out of this entirely.

  The staging area is the front of LDS: the main loop is over by the time this
  runs, and ``LdsNumBytes`` is already at least the A tile, which is larger.

  Emits nothing at LocalSplitU=1.
  """
  module = Module("Subtile LocalSplitU reduction")
  if not lsuEnabled(kernel):
    return module
  assert kernel["ProblemType"]["ComputeDataType"].isSingle(), \
      "subtile LocalSplitU reduction is f32-only; got %s" \
      % kernel["ProblemType"]["ComputeDataType"]

  groups = lsuGroupCount(kernel)
  wavesPerGroup = wavesPerLsuGroup(kernel)
  numAcc = int(writer.states.c.numVgprValu)
  waveSize = int(kernel["WavefrontSize"])
  accBytes = 4 * waveSize            # one accumulator, across a wave
  waveBytes = numAcc * accBytes      # one wave's share of its group's tile
  groupBytes = waveBytes * wavesPerGroup   # one group's whole tile
  needed = groupBytes * groups

  # Stage several accumulators per DS instruction, the way Components/LSU.py
  # sizes its access off the store's vector width.  That needs a lane's
  # accumulators adjacent in LDS, so the slab is interleaved: accumulators are
  # grouped into chunks of regsPerStep, and within a chunk a lane's registers
  # sit together.  The alternative -- one accumulator per 'accBytes' run -- puts
  # a lane's neighbours a whole wave apart and forces b32.
  regsPerStep = 4 if numAcc % 4 == 0 else (2 if numAcc % 2 == 0 else 1)
  DSStoreBX, DSLoadBX = {
      1: (DSStoreB32, DSLoadB32),
      2: (DSStoreB64, DSLoadB64),
      4: (DSStoreB128, DSLoadB128),
  }[regsPerStep]
  chunkBytes = regsPerStep * 4 * waveSize
  numChunks = numAcc // regsPerStep
  # The group a load reads from is carried in its address register, not in the
  # immediate, so the immediate only ever has to span one slab's chunks.
  maxOffset = (numChunks - 1) * chunkBytes
  assert maxOffset <= int(writer.states.regCaps["maxLDSConstOffset"]), \
      "LocalSplitU reduction offset %d exceeds the DS immediate (%d)" \
      % (maxOffset, writer.states.regCaps["maxLDSConstOffset"])
  assert needed <= int(writer.states.kernel["LdsNumBytes"]), \
      "LocalSplitU reduction needs %d LDS bytes, kernel has %d" \
      % (needed, writer.states.kernel["LdsNumBytes"])

  module.addComment1("LocalSplitU: stage each group's partial tile in LDS")
  # The staging area is space the main loop was still using: it overlaps the
  # groups' A tiles.  At PrefetchGlobalRead>=2 syncThreads emits a bare
  # s_barrier, which orders the waves against each other but not their
  # outstanding memory, so the last iteration's local reads and direct-to-LDS
  # loads can still be landing in bytes another group is about to overwrite.
  # That is a cross-wave hazard the main loop never has, because there every
  # wave owns the LDS it touches.  Drain this wave's traffic before the barrier.
  module.add(SWaitCnt(dscnt=0, vlcnt=0, kmcnt=0,
             comment="LSU reduction: drain the loop's memory before reusing its LDS"))
  module.add(writer._syncThreads(kernel, "pre-LSU-reduction"))

  lane = writer.vgprPool.checkOut(1, tag="lsuReduceLane")
  wrAddr = writer.vgprPool.checkOut(1, tag="lsuReduceWrAddr")

  module.add(VAndB32(dst=vgpr(lane), src0=hex(waveSize - 1), src1=vgpr("Serial"),
             comment="LSU reduction: lane"))
  module.add(VLShiftLeftB32(dst=vgpr(lane), shiftHex=hex((regsPerStep * 4).bit_length() - 1),
             src=vgpr(lane),
             comment="LSU reduction: lane's %d bytes within a wave's slot" % (regsPerStep * 4)))

  # A slab per wave, numbered by the absolute wave id.  The M x N wave grid
  # splits the tile between the waves of a group, so a wave holds only its own
  # quarter of the tile and reduces against the *same* wave of the other
  # groups -- never against its neighbours in the grid.  Since group g owns the
  # contiguous wave run [g*wavesPerGroup, (g+1)*wavesPerGroup), numbering the
  # slabs this way already places group g's at g*groupBytes, so the write
  # address needs no separate group term.
  waveShift = waveSize.bit_length() - 1
  module.add(VLShiftRightB32(dst=vgpr(wrAddr), shiftHex=hex(waveShift), src=vgpr("Serial"),
             comment="LSU reduction: wave id"))
  tmpS = writer.sgprPool.checkOut(1, tag="lsuReduceStride", preventOverflow=False)
  module.add(SMovB32(dst=sgpr(tmpS), src=hex(waveBytes),
             comment="LSU reduction: bytes per wave's slot"))
  module.add(VMulLOU32(dst=vgpr(wrAddr), src0=sgpr(tmpS), src1=vgpr(wrAddr),
             comment="LSU reduction: waveId * %d" % waveBytes))
  module.add(VAddU32(dst=vgpr(wrAddr), src0=vgpr(wrAddr), src1=vgpr(lane),
             comment="LSU reduction: write addr = this wave's slot + lane"))

  if wavesPerGroup > 1:
    # The read walks the groups at a fixed position inside each slab: this
    # wave's own index in the grid.  Masking is exact because emitLsuGroupId
    # already requires a power-of-two MIWaveGroup product.  Folding it into
    # 'lane' leaves the offset every read address starts from; wrAddr is
    # already built, so overwriting lane here is safe.
    localWave = writer.vgprPool.checkOut(1, tag="lsuReduceLocalWave")
    module.add(VLShiftRightB32(dst=vgpr(localWave), shiftHex=hex(waveShift), src=vgpr("Serial"),
               comment="LSU reduction: wave id"))
    module.add(VAndB32(dst=vgpr(localWave), src0=hex(wavesPerGroup - 1), src1=vgpr(localWave),
               comment="LSU reduction: this wave's index within its group (of %d)"
                       % wavesPerGroup))
    module.add(VMulLOU32(dst=vgpr(localWave), src0=sgpr(tmpS), src1=vgpr(localWave),
               comment="LSU reduction: * %d bytes per wave's slot" % waveBytes))
    module.add(VAddU32(dst=vgpr(lane), src0=vgpr(lane), src1=vgpr(localWave),
               comment="LSU reduction: read base = this wave's slot in a group + lane"))
    writer.vgprPool.checkIn(localWave)
  writer.sgprPool.checkIn(tmpS)

  # A wave already holds its own group's partial in its accumulators, so it
  # only ever reads the other L-1 groups.  Which slabs those are is a runtime
  # value, so the group term rides in the address register rather than in the
  # DS immediate: XOR enumerates the other groups exactly once each, because
  # the group count is a power of two and g ^ k != g for k != 0.
  others = groups - 1
  rdAddr = [writer.vgprPool.checkOut(1, tag="lsuReduceRdAddr%d" % k) for k in range(others)]
  gid = writer.vgprPool.checkOut(1, tag="lsuReduceGroupId")
  emitLsuGroupId(writer, kernel, module, gid)
  tmpG = writer.sgprPool.checkOut(1, tag="lsuReduceGroupStride", preventOverflow=False)
  module.add(SMovB32(dst=sgpr(tmpG), src=hex(groupBytes),
             comment="LSU reduction: bytes per group"))
  for k in range(others):
    module.add(VXorB32(dst=vgpr(rdAddr[k]), src0=hex(k + 1), src1=vgpr(gid),
               comment="LSU reduction: the group %d away from this one" % (k + 1)))
    module.add(VMulLOU32(dst=vgpr(rdAddr[k]), src0=sgpr(tmpG), src1=vgpr(rdAddr[k]),
               comment="LSU reduction: * %d bytes per group" % groupBytes))
    module.add(VAddU32(dst=vgpr(rdAddr[k]), src0=vgpr(rdAddr[k]), src1=vgpr(lane),
               comment="LSU reduction: + this wave's slot + lane"))
  writer.sgprPool.checkIn(tmpG)
  writer.vgprPool.checkIn(gid)
  writer.vgprPool.checkIn(lane)

  # accvgpr_read needs two wait states before the value is readable.  A chunk
  # is regsPerStep reads wide, so once that is 3 or more the next instruction
  # using the first register is already far enough behind it.
  needNop = regsPerStep < 3

  # Publish this group's partial.  Staging the whole tile at once lets the add
  # below reuse these registers instead of reading the accumulators a second
  # time, but a wide tile would cost more registers than the saving is worth,
  # so past the budget the stage falls back to a double buffer and the add
  # re-reads.  Either way the next chunk's accvgpr_reads issue while the
  # current chunk's ds_write still reads the other buffer, which both overlaps
  # the writes and covers accvgpr_read's wait states.
  keepStaged = numAcc <= MAX_LSU_REDUCE_INFLIGHT_VGPRS
  stage = writer.vgprPool.checkOutAligned(numAcc if keepStaged else 2 * regsPerStep, 4,
                                          tag="lsuReduceStage")

  def stageSlot(c):
    return stage + (c * regsPerStep if keepStaged else (c % 2) * regsPerStep)

  def stageChunk(c):
    for r in range(regsPerStep):
      i = c * regsPerStep + r
      readInst = writer.accVgprReadWriteFunction(kernel, i, True)
      module.add(readInst(dst=vgpr(stageSlot(c) + r), src=writer.accVgprReadWriteIndex(kernel, i),
                 comment="LSU reduction: stage acc[%u]" % i))

  stageChunk(0)
  for c in range(numChunks):
    if c + 1 < numChunks:
      stageChunk(c + 1)          # also supplies this chunk's wait states
    else:
      # Nothing follows the last chunk's reads but the previous ds_write, so
      # this is the one place the wait states have to be spelled out.
      module.add(SNop(waitState=1, comment="2 wait states before reading the vgpr"))
    module.add(DSStoreBX(dstAddr=vgpr(wrAddr), src=vgpr(stageSlot(c), regsPerStep),
               ds=DSModifiers(offset=c * chunkBytes),
               comment="acc[%u:%u]" % (c * regsPerStep, c * regsPerStep + regsPerStep - 1)))
  if not keepStaged:
    writer.vgprPool.checkIn(stage)
  module.add(SWaitCnt(dscnt=0, comment="LSU reduction: writes landed"))
  module.add(writer._syncThreads(kernel, "post-LSU-reduction-write"))

  module.addComment1("LocalSplitU: add the other groups' partial tiles")
  # Loads run ahead of the adds that consume them and retire against a staged
  # dscnt, the way Components/LSU.py pipelines its reduction.  Draining to
  # dscnt(0) once per chunk instead would pay the LDS latency numChunks times.
  perChunk = others * regsPerStep
  window = max(1, min(numChunks, MAX_LSU_REDUCE_INFLIGHT_VGPRS // perChunk))
  part = writer.vgprPool.checkOutAligned(window * perChunk, 4, tag="lsuReducePartials")
  own = (None if keepStaged
         else writer.vgprPool.checkOutAligned(regsPerStep, 4, tag="lsuReduceOwn"))

  for base in range(0, numChunks, window):
    n = min(window, numChunks - base)
    for j in range(n):
      c = base + j
      for k in range(others):
        module.add(DSLoadBX(dst=vgpr(part + (j * others + k) * regsPerStep, regsPerStep),
                   src=vgpr(rdAddr[k]), ds=DSModifiers(offset=c * chunkBytes),
                   comment="the group %d away: acc[%u:%u]"
                           % (k + 1, c * regsPerStep, c * regsPerStep + regsPerStep - 1)))
    for j in range(n):
      c = base + j
      module.add(SWaitCnt(dscnt=(n - 1 - j) * others,
                 comment="LSU reduction: acc[%u:%u] partials are in"
                         % (c * regsPerStep, c * regsPerStep + regsPerStep - 1)))
      if keepStaged:
        sum_ = stageSlot(c)
      else:
        sum_ = own
        for r in range(regsPerStep):
          i = c * regsPerStep + r
          readInst = writer.accVgprReadWriteFunction(kernel, i, True)
          module.add(readInst(dst=vgpr(sum_ + r), src=writer.accVgprReadWriteIndex(kernel, i),
                     comment="LSU reduction: this group's acc[%u]" % i))
        if needNop:
          module.add(SNop(waitState=1, comment="2 wait states before reading the vgpr"))
      for r in range(regsPerStep):
        i = c * regsPerStep + r
        for k in range(others):
          module.add(VAddF32(dst=vgpr(sum_ + r), src0=vgpr(sum_ + r),
                     src1=vgpr(part + (j * others + k) * regsPerStep + r),
                     comment="acc[%u] += the group %d away" % (i, k + 1)))
        writeInst = writer.accVgprReadWriteFunction(kernel, i, False)
        module.add(writeInst(dst=writer.accVgprReadWriteIndex(kernel, i), src=vgpr(sum_ + r),
                   comment="LSU reduction: acc[%u] is now the whole K" % i))

  if keepStaged:
    writer.vgprPool.checkIn(stage)
  else:
    writer.vgprPool.checkIn(own)
  writer.vgprPool.checkIn(part)
  writer.vgprPool.checkIn(wrAddr)
  for a in rdAddr:
    writer.vgprPool.checkIn(a)
  return module
