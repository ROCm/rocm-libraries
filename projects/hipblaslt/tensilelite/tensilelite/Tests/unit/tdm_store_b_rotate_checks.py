# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Assembly checks shared by the direct and yaml-driven F8 B-rotate tests."""
import re
from collections import Counter

BLOCK = re.compile(r"^label_GW_B(\d)_FD0_VW(\d+)_GSU1_\w+:", re.M)
ELEMENT = re.compile(r"(stage D|load C) element \((\d+), (\d+)\)")
DS = re.compile(r"(ds_(store|load)\w*)\s+(\S+),\s*(\S+)")
VGPR = r"(v\[[^\]\n]+\]|v\d+)"
_LOAD = {1: "ds_load_u8", 2: "ds_load_u16", 4: "ds_load_b32", 8: "ds_load_b64"}

# In a wave32 workgroup the low bit of Serial >> 5 selects the rotating waves.
_SERIAL_PARITY = (r"v_readfirstlane_b32\s+(s\d+), v\[vgprSerial(?:-\d+)?\]\n"
                  r"s_lshr_b32\s+\1, \1, (?:0x)?5\ns_bitcmp1_b32\s+\1, 0")
# A printed ValuC offset is logical; the optional subtraction selects a VGPR bank.
_ACC = r"v\[vgprValuC\+(\d+)(?:-\d+)?\]"
_SWAP = re.compile(rf"^v_swap_b32\s+{_ACC}, {_ACC}$", re.M)

# Follow the odd-wave byte select into both arithmetic operations. The optional copy
# keeps the original base for the middle group. Register allocation can vary by block.
_SETUP = re.compile(
  "^" + _SERIAL_PARITY + r"\ns_cselect_b32\s+\1, (0x[0-9a-f]+|\d+), 0\n"
  rf"(?:v_mov_b32\s+{VGPR}, {VGPR}\n)?"
  rf"v_sub\w*_u32\s+{VGPR}, {VGPR}, \1\nv_add\w*_u32\s+{VGPR}, \1, {VGPR}$", re.M)


def _instructions(asm):
  """Keep the element coordinates, but identify the guard and the setup by instructions alone."""
  lines = []
  for line in asm.splitlines():
    code, _, comment = line.partition("//")
    code = code.strip()
    if not code or code.startswith(("s_wait", "s_nop", "s_delay_alu", "s_set_vgpr_msb")):
      continue
    tag = ELEMENT.search(comment)
    lines.append(code + (" // " + tag.group() if tag else ""))
  return "\n".join(lines)


class BRotateChecks:
  """Four wave32 waves, one-byte D, one DS instruction per vector. The outer two
  vIdx groups trade columns; the middle group, when present, stays in place."""
  def __init__(self, mt0, mt1, groups, pad, width):
    assert groups in (2, 3) and mt1 % groups == 0
    assert width in _LOAD
    self.width = width
    self.segments = (0, 1) if groups == 2 else (0, 2, 1)
    self.columns = mt1 // groups
    self.pitch = mt0 + pad
    self.delta = (mt1 - self.columns) * self.pitch
    self.elements = mt0 * mt1 // (4 * 32)
    self.swaps = self.elements // groups

  def segment(self, column):
    return self.segments[column // self.columns]

  def swapProblems(self, asm):
    ends = list(re.finditer(r"^(label_BRotate_Unswap_End\w*):", asm, re.M))
    if not ends:
      return ["no swap block"]
    problems = []
    for end in ends:
      start = asm.rfind("\nlabel_", 0, end.start())
      block = _instructions(asm[max(0, start):end.start()])
      problems.extend(self._swapBlock(block, re.escape(end.group(1))))
    return problems

  def _swapBlock(self, code, target):
    skip = re.search(r"^s_and_b32\s+(s\d+), s\[sgprGSU\], \S+\ns_cmp_eq_u32\s+\1, 1\n"
                     r"s_cbranch_scc1\s+" + target + "$", code, re.M)
    parity = re.search(r"^(?:s_bitcmp1_b32\s+s\[sgprWaveIdx\], 0|s_bitcmp1_b32\s+s\[sgprArgType\], 8|"
                       + _SERIAL_PARITY + r")\ns_cbranch_scc0\s+" + target + "$", code, re.M)
    swaps = list(re.finditer(r"^v_swap_b32\s", code, re.M))
    if not (skip and parity and skip.end() < parity.start()):
      return ["GSU == 1 and parity must branch to the end of the swaps"]
    if len(swaps) != self.swaps or swaps[0].start() < parity.end():
      return ["wrong swap count or swaps before the branches"]
    # One accumulator per output. Match the first group to the last, leaving
    # the entire middle group untouched, regardless of instruction order.
    distance = self.elements - self.swaps
    pairs = {(int(a), int(b)) for a, b in _SWAP.findall(code)}
    if pairs != {(i, i + distance) for i in range(self.swaps)}:
      return ["wrong accumulator swap operands"]
    return []

  def stagingProblems(self, asm):
    code = _instructions(asm)
    blocks = list(BLOCK.finditer(code))
    if {m.group(1) for m in blocks} != {"0", "1"}:
      return ["expected both GSU1 beta paths"]
    problems = []
    for i, m in enumerate(blocks):
      beta, vw = m.groups()
      if int(vw) != self.width:
        problems.append("B%s: store width differs from the solution" % beta)
      limit = blocks[i + 1].start() if i + 1 < len(blocks) else len(code)
      body, flush, _ = code[m.end():limit].partition("\ntensor_store_from_lds ")
      setup = _SETUP.search(body)
      if not flush or not setup or ELEMENT.search(body, 0, setup.start()):
        problems.append("B%s: missing store or incomplete setup before the first access" % beta)
        continue
      _, delta, mid, original, upper, src, lower, addend = setup.groups()
      bases = (lower, upper, mid) if mid else (lower, upper)
      if not (src == lower == addend) or (mid and original != lower) or len(set(bases)) != len(bases):
        problems.append("B%s: invalid staging bases" % beta)
      elif len(bases) != len(self.segments) or int(delta, 0) != self.delta:
        problems.append("B%s: wrong segment count or rotation bytes" % beta)
      else:
        problems.extend(self._accessProblems(body[setup.end():], beta, bases))
    if len(_SETUP.findall(code)) != len(blocks):
      problems.append("expected a rotation setup only in each GSU1 block")
    return problems

  def _accessProblems(self, body, beta, bases):
    staged, loaded, folds, overwritten = {}, {}, {}, set()
    for line in body.splitlines():
      # A padded tile may need the high part of an offset added into a temporary.
      write = re.match(rf"(?:v_\w+|ds_load\w*)\s+{VGPR},", line)
      if write:
        dst = write.group(1)
        folds.pop(dst, None)
        if dst in bases:
          overwritten.add(dst)
        fold = re.fullmatch(rf"v_add\w*_u32\s+{VGPR}, (0x10000|65536), {VGPR}", line)
        if fold:
          folds[dst] = (fold.group(3), int(fold.group(2), 0))
      element = ELEMENT.search(line)
      if not element:
        continue
      store = element.group(1) == "stage D"
      ds = DS.match(line)
      expected = "ds_store_b%u" % (8 * self.width) if store else _LOAD[self.width]
      if not ds or ds.group(1) != expected:
        return ["B%s: wrong instruction for %s" % (beta, element.group())]
      row, column = map(int, element.group(2, 3))
      addr = ds.group(3 if store else 4)
      reg, high = folds.get(addr, (addr, 0))
      offset = re.search(r"offset:(\d+)", line)
      where = (reg, high + (int(offset.group(1)) if offset else 0))
      accesses = staged if store else loaded
      if (row, column) in accesses:
        return ["B%s: duplicate %s" % (beta, element.group())]
      accesses[row, column] = where
      if reg in overwritten or column >= self.columns * len(bases):
        return ["B%s: invalid base or column for %s" % (beta, element.group())]
      if store and where != (bases[self.segment(column)], column * self.pitch + row):
        return ["B%s: wrong staging address for %s" % (beta, element.group())]
    # C comes before D. Compare only after collecting both, and count independently
    # so that deleting both accesses cannot hide a missing vector.
    counts = Counter(reg for reg, _ in staged.values())
    if counts != {base: self.elements // len(bases) // self.width for base in bases}:
      return ["B%s: wrong staged vector counts by segment" % beta]
    if loaded != (staged if beta == "1" else {}):
      return ["B%s: wrong C read-back elements or addresses" % beta]
    return []
