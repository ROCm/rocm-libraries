# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Initialize native accumulators with the first K tile's zero-C MFMAs."""
from rocisa.code import Module
from tensilelite.Components.Subtile import mxopt


def accumulator_zero_init_n2048_gate(kernel):
    return (mxopt.variant(kernel, 'accumulator-zero-init') == 'n2048'
            and mxopt.common.common_has_n2048_tile(kernel)
            and mxopt.variant(kernel, 'epilogue-trim') == 'n2048'
            and mxopt.variant(kernel, 'custom-store-epilogue') == 'n2048')


def accumulator_zero_init_n2048_clear(kernel, normal):
    if accumulator_zero_init_n2048_gate(kernel):
        return Module('N2048 first MFMA initializes C')
    return normal


def accumulator_zero_init_n2048_initializes_c(emitter, sub_iter_k):
    return (accumulator_zero_init_n2048_gate(emitter.kernel)
            and getattr(emitter.writer, '_mxoptMt128CurrentTile', None) == 0
            and sub_iter_k == 0)


def accumulator_zero_init_fixed_gate(kernel):
    return (mxopt.variant(kernel, 'accumulator-zero-init') == ''
            and mxopt.enabled(kernel, 'epilogue-trim')
            and mxopt.variant(kernel, 'epilogue-trim') == '')


def accumulator_zero_init_mt128_gate(kernel):
    return (mxopt.variant(kernel, 'accumulator-zero-init') == 'mt128'
            and mxopt.variant(kernel, 'epilogue-trim') == 'mt128')


def accumulator_zero_init_fixed_clear(emitter, normal):
    if accumulator_zero_init_fixed_gate(emitter.kernel):
        return mxopt.common.common_guarded_store(
            emitter.writer, normal, Module("Mxfp8 first fixed MFMA initializes C"))
    return normal


def accumulator_zero_init_mt128_clear(writer, kernel, normal):
    if (accumulator_zero_init_mt128_gate(kernel)
            and getattr(writer, '_mxoptMt128NativeOwner', False)):
        return Module('epilogue-trim: first native MFMA initializes C')
    return normal


def accumulator_zero_init_initializes_c(emitter, sub_iter_k):
    kernel = emitter.kernel
    if accumulator_zero_init_n2048_gate(kernel):
        return accumulator_zero_init_n2048_initializes_c(emitter, sub_iter_k)
    if accumulator_zero_init_mt128_gate(kernel):
        tile = (getattr(emitter.writer, '_mxoptMt128CurrentTile', None)
                if getattr(emitter.writer, '_mxoptMt128NativeOwner', False)
                else getattr(emitter, '_mxfp8FixedTile', None))
    elif accumulator_zero_init_fixed_gate(kernel):
        tile = getattr(emitter, '_mxfp8FixedTile', None)
    else:
        return False
    return tile == 0 and sub_iter_k == 0


def accumulator_zero_init_build_mfma(writer, kernel, vgprTileA, vgprTileB, vgprTileC, vgprTileD, scaleAVgpr=-1, scaleBVgpr=-1, scaleAsel=-1, scaleBsel=-1, comment = "", accZero=False):
  # Import cycle: kernel writer -> mxopt hooks -> kernel writer.
  from tensilelite.Components.Subtile.Kernel import (
    InstType,
    MFMAInstruction,
    MXMFMAInstruction,
    Module,
    VOP3PModifiers,
    _selectF8F6F4InstType,
    accvgpr,
    vgpr,
  )
  module = Module()

  vgprAStart = vgprTileA.regList.indices[0]
  vgprBStart = vgprTileB.regList.indices[0]
  vgprCStart = vgprTileC.regList.indices[0]
  vgprDStart = vgprTileD.regList.indices[0]

  opASize = len(vgprTileA.regList.indices)
  opBSize = len(vgprTileB.regList.indices)
  opCSize = len(vgprTileC.regList.indices)
  opDSize = len(vgprTileD.regList.indices)

  # For subtile kernels with agpr overflow, D/C tiles that spilled to the vgpr
  # pool must use vgpr() in the MFMA operands, not accvgpr().
  dIsVgpr = (vgprTileD.regList.pool == writer.vgprPool)
  cIsVgpr = (vgprTileC.regList.pool == writer.vgprPool)
  dAccAlias = vgpr if (dIsVgpr or kernel["MIArchVgpr"]) else accvgpr
  cAccAlias = vgpr if (cIsVgpr or kernel["MIArchVgpr"]) else accvgpr

  aOperand = vgpr(vgprBStart,opBSize) if kernel["SourceSwap"] else vgpr(vgprAStart,opASize)
  bOperand = vgpr(vgprAStart,opASize) if kernel["SourceSwap"] else vgpr(vgprBStart,opBSize)

  miK = kernel["MatrixInstK"]

  if miK == 128:
    # MX FP4: 16x16x128
    mxInstType = _selectF8F6F4InstType(kernel)
    if scaleAVgpr >= 0 and scaleBVgpr >= 0:
      # Use actual loaded scale VGPRs
      module.add(MXMFMAInstruction(instType=mxInstType, accType=InstType.INST_F32, variant=[16,16,miK,1], \
                                   acc=dAccAlias(vgprDStart,opDSize), \
                                   a=aOperand, \
                                   b=bOperand, \
                                   **({"acc2_imm":0} if accZero else {"acc2":cAccAlias(vgprCStart,opCSize)}),\
                                   mxsa=vgpr(scaleAVgpr), mxsb=vgpr(scaleBVgpr), \
                                   vop3=VOP3PModifiers(op_sel=[scaleAsel%2, scaleBsel%2], op_sel_hi=[(scaleAsel>>1)%2, (scaleBsel>>1)%2]), \
                                   comment=comment))
    else:
      # Fallback: use unit scale VGPR pre-initialized to 0x7f7f7f7f (scale=1.0 E8M0).
      # Initialized once in mainLoop() before emitMainAndExitLoops() — VMovB32 cannot live here
      # because InstructionScheduler drops non-MFMA instructions from the MFMA module.
      unitScaleVgpr = kernel.get("_subtileUnitScaleVgpr", -1)
      assert unitScaleVgpr >= 0, \
          "emitMfmaInstruction: plain FP8 fallback requires _subtileUnitScaleVgpr in kernel dict"
      module.add(MXMFMAInstruction(instType=mxInstType, accType=InstType.INST_F32, variant=[16,16,miK,1], \
                                   acc=dAccAlias(vgprDStart,opDSize), \
                                   a=aOperand, \
                                   b=bOperand, \
                                   **({"acc2_imm":0} if accZero else {"acc2":cAccAlias(vgprCStart,opCSize)}),\
                                   mxsa=vgpr(unitScaleVgpr), mxsb=vgpr(unitScaleVgpr), \
                                   comment=comment))
  else:
    # BF16: 16x16x32
    module.add(MFMAInstruction(instType=InstType.INST_BF16, accType=InstType.INST_F32, variant=[16,16,miK,1], mfma1k=False, \
                               acc=dAccAlias(vgprDStart,opDSize), \
                               a=aOperand, \
                               b=bOperand, \
                               **({"acc2_imm":0} if accZero else {"acc2":cAccAlias(vgprCStart,opCSize)}),\
                               comment=comment))

  return module
