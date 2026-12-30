# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WmmaHiPrec FlipNegate and DoubleStep.

FlipNegate negates C on every WMMA and flips one operand on every other K step, so the accumulator
holds +S or -S along the K chain. Every step XORs the operand with the mask in sgprHiPrecParity and
then toggles it; one coin per wave seeds the mask. After the loop an accumulator is negated exactly
when the mask is 0. The first tests replay that bookkeeping with exact fractions for both coins and
every chain length; the others check the generated kernels and the rejected configurations.
"""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import random
import re

import pytest
import yaml

from config_harness import assert_assembles, assert_config_rejects, emit_kernels_from_config
from logic_corpus import needs_logic_corpus, require_logic_file
from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Common.ValidParameters import validParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameFull, getSolutionNameMin
from tensilelite.SolutionStructs.Solution import _wmmaHiPrecRejectReason

FLIP = 0x80808080


def test_values_registered():
  assert validParameters["WmmaHiPrec"] == [0, "FlipNegate", "DoubleStep"]


@needs_logic_corpus
def test_flipnegate_unscaled_fp8_wide_tiles():
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.Common.Capabilities import makeIsaInfoMap
  from tensilelite.LibraryIO import parseLibraryLogicFile
  from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
  from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

  path = require_logic_file("gfx1250/gfx1250/Origami/"
                            "gfx1250_Cijk_Alik_Bljk_F8BS_BH_Bias_SHB_HA_S_SAB_SAV_UserArgs_WHPFN.yaml")
  cxx = validateToolchain("amdclang++")
  assembler = makeAssemblyToolchain(cxx, validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER), "default").assembler
  info = makeIsaInfoMap([gfxToIsa("gfx1250")], cxx)
  logic = parseLibraryLogicFile(str(path), assembler, False, False, False, info, False)
  assert any(max(s["MIWaveTile"]) > 16 for s in logic.solutions)
  assert all(s["Valid"] and s["WmmaHiPrec"] == "FlipNegate" for s in logic.solutions)
  records = logic.library.state()["solutions"]
  assert len(records) == len(logic.solutions)
  assert all("_WHPFN" in getKernelNameMin(s, False) for s in logic.solutions)
  for row in records:
    pt = row["problemType"]
    assert pt["aType"] == pt["bType"] == "Float8"
    assert pt["mxBlockA"] == pt["mxBlockB"] == 0


@pytest.mark.parametrize("name", [getKernelNameMin, getSolutionNameMin, getSolutionNameFull])
def test_bf16_default_keeps_stock_name(name):
  state = dict(ProblemType=dict(DataType=7, DestDataType=7, ComputeDataType=0,
                                HighPrecisionAccumulate=True, GroupedGemm=False),
               GlobalSplitU=1, WorkGroupMappingXCC=1, UseCustomMainLoopSchedule=False,
               SpaceFillingAlgo=[])
  stock = name(state, False)
  assert "BBS" in stock
  assert name(dict(state, WmmaHiPrec=0), False) == stock


@pytest.mark.parametrize("value", [0, "FlipNegate", "DoubleStep"])
def test_a_kernel_uses_one_value(value):
  kw = KernelWriterAssembly.__new__(KernelWriterAssembly)
  assert kw._hiPrecFlipNegate({"WmmaHiPrec": value}) == (value == "FlipNegate")
  assert kw._hiPrecDoubleStep({"WmmaHiPrec": value}) == (value == "DoubleStep")


# ---- DoubleStep ---------------------------------------------------------------------------------

def _roundDown(x, bits):
  """x rounded toward -infinity to `bits` significant bits."""
  if x == 0:
    return x
  e = abs(x).numerator.bit_length() - abs(x).denominator.bit_length()
  ulp = Fraction(2) ** (e - bits)
  return (x // ulp) * ulp


def _doubleStep(products, rnd=lambda x: x):
  """Per K step: C = P - C, then (operand negated) C = -P - C; finally C * -1/2."""
  c = Fraction(0)
  for p in products:
    c = rnd(p - c)
    c = rnd(-p - c)
  return c * Fraction(-1, 2)


def test_doublestep_is_exact_without_rounding():
  rng = random.Random(10)
  for n in range(1, 12):
    products = [Fraction(rng.randint(-64, 64), 8) for _ in range(n)]
    assert _doubleStep(products) == sum(products)


def test_doublestep_cancels_one_sided_rounding():
  """With a model that always rounds toward -inf, the plain sum ends up too low; DoubleStep's
  two roundings cancel on average."""
  rng = random.Random(11)
  bits = 10
  errPlain, errDouble = Fraction(0), Fraction(0)
  for _ in range(200):
    products = [Fraction(rng.randint(-256, 768), 256) for _ in range(48)]
    exact = sum(products)
    c = Fraction(0)
    for p in products:
      c = _roundDown(c + p, bits)
    errPlain += c - exact
    errDouble += _doubleStep(products, lambda x: _roundDown(x, bits)) - exact
  assert errPlain < 0
  assert abs(errDouble) * 8 < abs(errPlain)


# ---- FlipNegate ---------------------------------------------------------------------------------

def _flipNegate(coin, products):
  """Run one wave's step bookkeeping; return (accumulator, final sgprHiPrecParity)."""
  mask = coin * FLIP
  acc = Fraction(0)
  for p in products:
    acc = (-p if mask else p) - acc  # neg_lo:[0,0,1]
    mask ^= FLIP
  return acc, mask


@pytest.mark.parametrize("coin", [0, 1])
@pytest.mark.parametrize("n", range(1, 10))
def test_flipnegate_restores_the_sum(coin, n):
  rng = random.Random(100 * n + coin)
  products = [Fraction(rng.randint(-99, 99), rng.randint(1, 9)) for _ in range(n)]
  acc, mask = _flipNegate(coin, products)
  assert (-acc if mask == 0 else acc) == sum(products)  # wmmaHiPrecUnsign
  assert acc == -_flipNegate(1 - coin, products)[0]


@pytest.mark.parametrize("coin", [0, 1])
def test_flipnegate_sign_alternates_along_k(coin):
  signs = [1 if _flipNegate(coin, [Fraction(1)] * n)[0] > 0 else -1 for n in range(1, 9)]
  assert signs[0] == (-1 if coin else 1)
  assert all(a == -b for a, b in zip(signs, signs[1:]))


# ---- Generated kernels --------------------------------------------------------------------------

_CONFIG = Path(__file__).resolve().parents[1] / "common/gemm/gfx1250/wmma_hiprec.yaml"
_LAYOUTS = [((2, 2), 256), ((8, 8), 256), ((8, 8), 128), ((1, 1), 256)]  # (MIWaveTile, DepthU)
_FLIP_LITERALS = {"0x80808080", "-2139062144"}


@pytest.fixture(scope="module", params=[0, 1], ids=["f8", "mxf8"])
def kernels(request):
  """{(WmmaHiPrec, MIWaveTile, DepthU): (name, assembly lines)} of one problem of the config."""
  results = emit_kernels_from_config(_CONFIG, limit=12, arch="gfx1250", canonical=False,
                                     problem_index=request.param, expected_fork_count=12)
  indexed = {}
  for name, source, error in results:
    assert error == 0, name
    value = re.search(r"_WHP(FN|DS)_", source)
    value = {"FN": "FlipNegate", "DS": "DoubleStep"}[value[1]] if value else 0
    tile = tuple(map(int, re.search(r"_MIWT(\d+)_(\d+)_", source).groups()))
    depthU = int(re.search(r"_MT\d+x\d+x(\d+)_", source)[1])
    assert (value, tile, depthU) not in indexed
    indexed[value, tile, depthU] = (name, source)
  assert set(indexed) == {(v, *layout) for v in (0, "FlipNegate", "DoubleStep") for layout in _LAYOUTS}
  return indexed


def _split(line):
  """(mnemonic, operands) of an instruction line without its comment and VGPR bank offsets."""
  op, _, rest = re.sub(r"-(256|512|768)(?=[]:+])", "", line.split("//", 1)[0]).strip().partition(" ")
  return op, [x.strip() for x in rest.split(",")]


def _loop(source, label="label_LoopBeginL"):
  """The lines of the loop that starts at `label`, up to its back-edge."""
  lines = source.splitlines()
  begin = next(i for i, l in enumerate(lines) if l.startswith(label + ":"))
  end = max(i for i, l in enumerate(lines)
            if _split(l)[0].startswith("s_cbranch") and _split(l)[1] == [label])
  assert begin < end
  return lines[begin:end]


def _wmmas(lines):
  return [l for l in lines if l.startswith("v_wmma")]


def _flips(lines):
  """(mask operand, flipped register) of every operand flip."""
  flips = [_split(l)[1] for l in lines if l.startswith("v_xor_b32") and "WmmaHiPrec: A fragment" in l]
  assert all(dst == src for dst, _, src in flips)
  return [(mask, dst) for dst, mask, _ in flips]


def _vgpr(name):
  """(symbol, index) of `symbol+i+j`."""
  symbol, *offsets = name.split("+")
  return symbol, sum(map(int, offsets))


def _flippedKSteps(loop):
  """For every flip in the loop: the LDS offset of the K step (`lro`) its register was loaded from."""
  loadedFrom, ksteps = {}, []
  for line in loop + loop:  # the second pass sees what the previous iteration loaded
    if line.startswith("ds_load_b128 v[vgprValuA_"):
      symbol, first = _vgpr(_split(line)[1][0][2:].split(":")[0])
      lro = int(re.search(r" lro=(\d+)", line)[1])
      loadedFrom.update({(symbol, first + i): lro for i in range(4)})
    for _, reg in _flips([line]):
      ksteps.append(loadedFrom.get(_vgpr(reg[2:-1])))
  return ksteps[len(ksteps) // 2:]


def _wmmaSigns(loop):
  """(accumulator, True if its A operand is flipped) of every WMMA of one loop iteration."""
  flipped, signs = {}, []
  for line in loop + loop:  # the second pass sees the registers as the previous iteration left them
    if line.startswith("ds_load_b128 v[vgprValuA_"):
      symbol, first = _vgpr(_split(line)[1][0][2:].split(":")[0])
      flipped.update({(symbol, first + i): False for i in range(4)})
    for _, reg in _flips([line]):
      flipped[_vgpr(reg[2:-1])] = not flipped.get(_vgpr(reg[2:-1]), False)
    if line.startswith("v_wmma"):
      operands = _split(line)[1]
      a = next(x for x in operands if x.startswith("v[vgprValuA_"))
      (symbol, first), (_, last) = map(_vgpr, a[2:a.index("]")].split(":"))
      states = {flipped.get((symbol, i), False) for i in range(first, last + 1)}
      assert len(states) == 1, "partly flipped operand: " + line
      signs.append((operands[0], states.pop()))
  return signs[len(signs) // 2:]


def _coinMask(source):
  """The SGPR that holds the flip mask of the next K step: coin * flip literal."""
  lines = source.splitlines()
  coin, = [i for i, l in enumerate(lines) if "WmmaHiPrec: the coin" in l]
  mask, = [i for i, l in enumerate(lines) if "WmmaHiPrec: step 0 mask" in l]
  op, (coinReg, one, _) = _split(lines[coin])
  assert (op, one) == ("s_and_b32", "1") and coin < mask
  op, (maskReg, *sources) = _split(lines[mask])
  assert op == "s_mul_i32" and coinReg in sources and _FLIP_LITERALS & set(sources)
  return maskReg


@pytest.mark.parametrize("tile,depthU", _LAYOUTS)
def test_kernels_assemble_and_negate_c(kernels, tile, depthU):
  for value in (0, "FlipNegate", "DoubleStep"):
    name, source = kernels[value, tile, depthU]
    assert_assembles(source, name)
    wmmas = _wmmas(source.splitlines())
    assert wmmas
    if value:
      assert all("neg_lo:[0,0,1]" in l for l in wmmas), name
    else:
      assert not any("neg_lo" in l for l in wmmas), name
      assert "WmmaHiPrec" not in source and "HiPrecParity" not in source


@pytest.mark.parametrize("tile", [(2, 2), (8, 8), (1, 1)])
def test_flipnegate_has_one_loop_per_coin(kernels, tile):
  """Two K steps per iteration: each coin's loop flips the operand of one of them, no toggle left."""
  _, source = kernels["FlipNegate", tile, 256]
  mask = _coinMask(source)
  copy, = set(re.findall(r"^(label_WmmaHiPrecPhase_\d+_label_LoopBeginL):", source, re.M))
  coin0, coin1 = _loop(source), _loop(source, copy)
  assert not any(_split(l)[0] == "s_xor_b32" and _split(l)[1][0] == mask for l in coin0 + coin1)
  flips0, flips1 = _flips(coin0), _flips(coin1)
  assert flips0 and {m for m, _ in flips0} <= _FLIP_LITERALS
  assert flips1 and {m for m, _ in flips1} == {mask}
  assert len(flips0) == len(flips1)
  ksteps0, ksteps1 = set(_flippedKSteps(coin0)), set(_flippedKSteps(coin1))
  assert len(ksteps0) == len(ksteps1) == 1 and None not in ksteps0 | ksteps1
  assert ksteps0 != ksteps1  # the other K step
  for loop in (coin0, coin1):
    signs = Counter(_wmmaSigns(loop))
    assert all(signs[c, True] == signs[c, False] for c, _ in signs)
  plain = _wmmas(_loop(kernels[0, tile, 256][1]))
  assert len(_wmmas(coin0)) == len(_wmmas(coin1)) == len(plain)


def test_flipnegate_toggles_the_mask(kernels):
  """One K step per iteration: the loop is not copied, flips with the mask and toggles it once."""
  _, source = kernels["FlipNegate", (8, 8), 128]
  mask = _coinMask(source)
  assert "WmmaHiPrecPhase" not in source
  loop = _loop(source)
  toggles = [_split(l)[1] for l in loop if _split(l)[0] == "s_xor_b32" and _split(l)[1][0] == mask]
  assert len(toggles) == 1
  assert toggles[0][1] == mask and toggles[0][2] in _FLIP_LITERALS
  flips = _flips(loop)
  assert flips and {m for m, _ in flips} == {mask}


@pytest.mark.parametrize("tile,depthU", _LAYOUTS)
def test_doublestep_runs_every_wmma_twice(kernels, tile, depthU):
  _, source = kernels["DoubleStep", tile, depthU]
  assert "HiPrecParity" not in source  # no coin and no mask
  loop = _loop(source)
  assert len(_wmmas(loop)) == 2 * len(_wmmas(_loop(kernels[0, tile, depthU][1])))
  signs = Counter(_wmmaSigns(loop))
  assert all(signs[c, True] == signs[c, False] for c, _ in signs)  # once with A, once with -A
  flips = _flips(loop)
  assert flips and {m for m, _ in flips} <= _FLIP_LITERALS


@pytest.mark.parametrize("tile,depthU", _LAYOUTS)
@pytest.mark.parametrize("value", [0, "FlipNegate", "DoubleStep"])
def test_accumulator_signs_are_restored(kernels, value, tile, depthU):
  """After the last WMMA, every accumulator gets the chain sign (FlipNegate) or -0.5 (DoubleStep)."""
  _, source = kernels[value, tile, depthU]
  lines = source.splitlines()
  tail = lines[max(i for i, l in enumerate(lines) if l.startswith("v_wmma")) + 1:]
  ops = [_split(l) for l in tail]
  restores = [(op, a) for op, a in ops
              if a[0].startswith("v[vgprValuC+") and a[0] == a[-1]
              and (op == "v_xor_b32" or (op == "v_mul_f32" and a[1] == "-0.5"))]
  if not value:
    assert not restores
    return
  assert {op for op, _ in restores} == {"v_xor_b32" if value == "FlipNegate" else "v_mul_f32"}
  accumulators = {"v[vgprValuC+%u]" % i for i in range(tile[0] * tile[1] * 8)}
  assert {a[0] for _, a in restores} == accumulators
  if value == "FlipNegate":
    mask = _coinMask(source)
    cmp = next(i for i, o in enumerate(ops) if o == ("s_cmp_eq_u32", [mask, "0"]))
    op, (sign, *sources) = ops[cmp + 1]
    assert (op, sources) == ("s_cselect_b32", ["0x80000000", "0"])  # negative when the mask is 0
    assert {a[1] for _, a in restores} == {sign}


# ---- Register reuse -----------------------------------------------------------------------------

def _emitVariant(tmp_path, problem, value, group, arch="gfx1250", types=None, **params):
  """The assembly of one kernel: problem `problem` of the config with other parameters and types."""
  config = yaml.safe_load(_CONFIG.read_text())
  config["BenchmarkProblems"][problem][0].update(types or {})
  forks = config["BenchmarkProblems"][problem][1]["ForkParameters"]
  params = {"WmmaHiPrec": value, "Groups": [group], **params}
  forks[:] = [f for f in forks if not set(f) & set(params)] + [{k: [v]} for k, v in params.items()]
  path = tmp_path / "variant.yaml"
  path.write_text(yaml.safe_dump(config))
  (name, source, error), = emit_kernels_from_config(path, limit=1, arch=arch, canonical=False,
                                                    problem_index=problem, expected_fork_count=1)
  assert error == 0, name  # also an SGPR or VGPR overflow
  assert_assembles(source, name)
  return source


def _registers(operand, kind, symbols):
  """The indices of the `kind` (v or s) registers of an operand such as `v[vgprValuC+8:vgprValuC+15]`."""
  m = re.match(kind + r"(?:(\d+)|\[([^]:]+)(?::([^]]+))?\])", operand)
  if not m:
    return range(0)
  first, last = m[1] or m[2], m[3] or m[1] or m[2]
  value = lambda x: sum(symbols[t] if t in symbols else int(t) for t in x.split("+"))
  return range(value(first), value(last) + 1)


def _accesses(lines, kind, symbols):
  """(line, registers read, registers written) of every instruction; follows `.set`."""
  for line in lines:
    if m := re.match(r"\.set (\w+), (\w+)", line):
      symbols[m[1]] = int(m[2]) if m[2].isdigit() else symbols.get(m[2], -1)
      continue
    op, operands = _split(line)
    if not re.match(r"[a-z]+_\w+$", op):
      continue
    regs = [_registers(x.split(" ")[0], kind, symbols) for x in operands]
    noDest = "store" in op or op.startswith(("s_cmp", "s_bitcmp", "s_setpc", "global_prefetch"))
    yield line, {r for x in regs[0 if noDest else 1:] for r in x}, set() if noDest else set(regs[0])


@pytest.mark.parametrize("value", ["FlipNegate", "DoubleStep"])
@pytest.mark.parametrize("waveTile", [(1, 1), (2, 1)], ids=str)
@pytest.mark.parametrize("arch,override,slots", [("gfx1250", None, 3), ("gfx1250", 0, 3), ("gfx1250", 12, 12),
                                                 ("gfx1250-strict", None, 8), ("gfx1250-strict", 3, 8)])
def test_sign_restore_keeps_its_distance_from_its_wmma(tmp_path, monkeypatch, value, waveTile, arch, override,
                                                       slots):
  """The first restore touches the D of the last WMMA at wave tile 1x1, and of the one before it at
  2x1. A tuning override of the slots in between can raise them, not lower them. gfx1250-strict runs
  FP8 WMMAs at half rate and keeps more of them."""
  monkeypatch.setitem(globalParameters, "StinkyTofuArchName", arch)
  tune = {} if override is None else {"StinkyTofuParameters": {"WmmaDToValuMinSlots": override}}
  source = _emitVariant(tmp_path, 0, value,
                        {"MatrixInstruction": [16, 16, 128, 1, 1, *waveTile, 2, 2], "DepthU": 256,
                         "HalfPLR": 0}, arch=arch, **tune)
  ops = [a for a in _accesses(source.splitlines(), "v", {}) if a[0].startswith("v_")]
  last = max(i for i, (line, _, _) in enumerate(ops) if line.startswith("v_wmma"))
  restore = next(i for i in range(last, len(ops))
                 if ops[i][0].startswith(("v_xor_b32", "v_mul_f32")) and "vgprValuC" in ops[i][0])
  wmma = max(i for i in range(restore)
             if ops[i][0].startswith("v_wmma") and ops[i][2] & ops[restore][2])
  assert last - wmma == waveTile[0] * waveTile[1] - 1
  assert restore - wmma - 1 == slots


@pytest.mark.parametrize("value", ["FlipNegate", "DoubleStep"])
@pytest.mark.parametrize("problem,literals", [(2, _FLIP_LITERALS), (3, {"0x88888888", "-2004318072"})],
                         ids=["bf8", "fp4_fp8"])
def test_bf8_and_fp4_kernels_flip_their_sign_bits(tmp_path, value, problem, literals):
  """C is negated on every WMMA, and the flips use the sign bits of the type of A."""
  source = _emitVariant(tmp_path, problem, value,
                        {"MatrixInstruction": [16, 16, 128, 1, 1, 8, 8, 2, 2], "DepthU": 256,
                         "HalfPLR": 1})
  wmmas = _wmmas(source.splitlines())
  assert wmmas and all("neg_lo:[0,0,1]" in l for l in wmmas)
  loop = _loop(source)
  flips = _flips(loop)
  assert flips and {m for m, _ in flips} <= literals
  signs = Counter(_wmmaSigns(loop))
  assert all(signs[c, True] == signs[c, False] for c, _ in signs)


@pytest.mark.parametrize("value", ["FlipNegate", "DoubleStep"])
def test_lsu_reuses_the_accumulators_after_their_last_read(tmp_path, value):
  """LocalSplitU returns the VGPRs of the accumulators once they are in LDS. From there on, in this
  tile and in the next one of the persistent loop, each of them is written before it is read."""
  source = _emitVariant(tmp_path, 0, value,
                        {"MatrixInstruction": [16, 16, 128, 1, 1, 8, 8, 1, 1], "DepthU": 512,
                         "HalfPLR": 0, "WorkGroup": [32, 1, 4]},
                        LDSSegmentInterleave=0, TileProcessingStrategy="StreamK")
  lines, symbols = source.splitlines(), {}
  start = lambda label: next(i for i, l in enumerate(lines) if l.startswith(label + ":"))
  tile, stored, close = map(start, ("label_PersistentLoopStart", "label_localSplitULocalRead_1",
                                    "label_PersistentLoopClose"))
  assert tile < stored < close
  list(_accesses(lines[:tile], "v", symbols))
  accumulators = set(range(symbols["vgprValuC"], symbols["vgprValuC"] + 8 * 8 * 8))
  atTile = dict(symbols)
  store = start("label_localSplitULocalWriteAndRead_1")
  assert tile < store < stored
  list(_accesses(lines[tile:store], "v", symbols))
  for line, _, writes in _accesses(lines[store:stored], "v", symbols):
    assert not writes & accumulators, "overwrites an accumulator before it is stored: " + line

  written = set()
  for line, reads, writes in _accesses(lines[stored:close], "v", symbols):
    assert not (reads & accumulators) - written, "reads a returned accumulator: " + line
    written |= writes
  assert written & accumulators  # reused
  written = set()
  for line, reads, writes in _accesses(lines[tile:stored], "v", atTile):
    assert not (reads & accumulators) - written, "reads the last tile's register: " + line
    written |= writes


@pytest.mark.parametrize("types", [{}, {"DataType": "B8"}], ids=["f8", "bf8"])
def test_streamk_mapping_borrows_the_gl2_prefetch_base(tmp_path, types):
  """Clustered StreamK with MX operands: FlipNegate's mask leaves too few SGPRs for the work-group
  mapping, so the mapping uses the GL2 prefetch base of MXSB, which is set behind it."""
  source = _emitVariant(tmp_path, 1, "FlipNegate",
                        {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2], "DepthU": 256,
                         "HalfPLR": 1},
                        types=types, TileProcessingStrategy="StreamK", GlobalSplitU=0, PrefetchGL2=2,
                        PrefetchGL2SAddr=True, PrefetchGL2Inc64Bit=True, ForceDisableShadowInit=True)
  lines, symbols = source.splitlines(), {}
  name = "sgprGL2PrefetchBaseMXSB"
  tile = next(i for i, l in enumerate(lines) if l.startswith("label_PersistentLoopStart:"))
  init = next(i for i, l in enumerate(lines) if l.startswith("s_mov_b64 s[%s:" % name))
  undef = next(i for i, l in enumerate(lines) if l == ".set %s, UNDEF" % name)
  assert tile < init < undef
  list(_accesses(lines[:tile], "s", symbols))
  base = {symbols[name], symbols[name] + 1}

  borrowed, written = False, set()
  for line, reads, writes in _accesses(lines[tile:init], "s", symbols):
    assert name not in line  # not live before it is set for this tile
    assert not (reads & base) - written, "reads the last tile's base: " + line
    borrowed |= bool(writes & base)
    written |= writes
  assert borrowed
  for line, _, writes in _accesses(lines[init:undef], "s", symbols):
    assert name in line or not writes & base, "overwrites the live base: " + line


@pytest.mark.parametrize("value,autoBuffers", [("FlipNegate", 2), ("DoubleStep", 3)])
def test_auto_third_lds_buffer(tmp_path, value, autoBuffers):
  """TDMPlusLdsBuf=-1 takes the third LDS buffer with DoubleStep and keeps two with FlipNegate."""
  emit = lambda extra: _emitVariant(tmp_path, 0, value,
                                    {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2], "DepthU": 256,
                                     "HalfPLR": 0}, LDSSegmentInterleave=0, TDMPlusLdsBuf=extra)
  auto, two = emit(-1), emit(0)
  assert (auto == two) == (autoBuffers == 2)
  if autoBuffers == 3:
    assert auto == emit(1)


# ---- Rejected configurations --------------------------------------------------------------------

def _state(**changes):
  """A state that WmmaHiPrec accepts, with `changes`; ProblemType keys are taken from it."""
  problem = dict(DataType=DataType("F8"), DataTypeA=DataType("F8"), DataTypeB=DataType("F8"),
                 ComputeDataType=DataType("S"), Sparse=0, MXBlockA=0, MXBlockB=0,
                 MXBlockFreeA=1, MXBlockFreeB=1)
  state = dict(ISA=(12, 5, 0), EnableMatrixInstruction=True, MatrixInstM=16, MatrixInstN=16,
               MatrixInstB=1, MIWaveTile=[8, 8])
  for key, value in changes.items():
    (problem if key in problem else state)[key] = value
  return dict(state, ProblemType=problem)


@pytest.mark.parametrize("changes", [
  {},
  dict(DataTypeA=DataType("B8"), DataTypeB=DataType("F4")),
  dict(DataTypeA=DataType("F4")),
  dict(MIWaveTile=[32, 8]),
  dict(MIWaveTile=[32, 8], MXBlockA=32, MXBlockB=32),
  dict(WmmaHiPrec="FlipNegate", TDMPlusLdsBuf=0),
  dict(WmmaHiPrec="DoubleStep", TDMPlusLdsBuf=1),
], ids=str)
def test_supported_configurations_pass(changes):
  assert _wmmaHiPrecRejectReason(_state(**changes)) is None


@pytest.mark.parametrize("changes,reason", [
  (dict(ISA=(9, 5, 0)), "gfx1250 WMMA only"),
  (dict(EnableMatrixInstruction=False), "gfx1250 WMMA only"),
  (dict(DataTypeA=DataType("H")), "FP8/BF8/FP4 A and B only (MX allowed)"),
  (dict(DataTypeB=DataType("B")), "FP8/BF8/FP4 A and B only (MX allowed)"),
  (dict(DataTypeA=DataType("F4"), DataTypeB=DataType("F4")), "A and B must not both be FP4"),
  (dict(DataTypeA=DataType("F4"), DataTypeB=DataType("F4"), MXBlockA=32, MXBlockB=32), "A and B must not both be FP4"),
  (dict(ComputeDataType=DataType("H")), "FP32 accumulator only"),
  (dict(Sparse=1), "no sparse or complex"),
  (dict(DataType=DataType("C")), "no sparse or complex"),
  (dict(MatrixInstM=8), "16x16 WMMA only"),
  (dict(MatrixInstM=32), "16x16 WMMA only"),
  (dict(MatrixInstN=32), "16x16 WMMA only"),
  (dict(MatrixInstB=2), "16x16 WMMA only"),
  (dict(DirectToVgprA=True), "no DirectToVgpr"),
  (dict(DirectToVgprB=True), "no DirectToVgpr"),
  (dict(UseSubtileImpl=True), "no UseSubtileImpl"),
  (dict(UseLoopModel=True), "no UseLoopModel"),
  (dict(numSubTiles=2), "each operand fragment must be loaded once per K step"),
  (dict(ForceUnrollSubIter=True), "each operand fragment must be loaded once per K step"),
  (dict(InnerUnroll=2), "each operand fragment must be loaded once per K step"),
  (dict(UseF32XEmulation=True), "no F32X emulation or ReuseAcrossPersistent"),
  (dict(ReuseAcrossPersistent=1), "no F32X emulation or ReuseAcrossPersistent"),
  (dict(WmmaHiPrec="FlipNegate", TDMPlusLdsBuf=1), "no third LDS buffer (TDMPlusLdsBuf=1) with FlipNegate"),
  (dict(MIWaveTile=[32, 8], DataTypeB=DataType("B8")), "MIWaveTile <= 16"),
  (dict(MIWaveTile=[8, 32], MXBlockA=32), "MIWaveTile <= 16"),
  (dict(MIWaveTile=[32, 8], MXBlockA=32, MXBlockB=32, MXBlockFreeA=32), "MIWaveTile <= 16"),
], ids=str)
def test_unsupported_configurations_name_their_reason(changes, reason):
  assert _wmmaHiPrecRejectReason(_state(**changes)) == reason


def test_a_rejected_configuration_builds_no_solution(tmp_path, monkeypatch, capsys):
  """The rule is wired into the solution: BF16 inputs lose every kernel but the default one."""
  config = yaml.safe_load(_CONFIG.read_text())
  del config["BenchmarkProblems"][1:]
  config["GlobalParameters"]["PrintSolutionRejectionReason"] = True
  problem, params = config["BenchmarkProblems"][0]
  problem.update(DataType="B", DestDataType="B")
  for option in params["ForkParameters"]:
    if "WmmaHiPrec" in option:
      option["WmmaHiPrec"] = ["FlipNegate", "DoubleStep"]
    if "Groups" in option:
      option["Groups"] = [[dict(option["Groups"][0][0], MatrixInstruction=[16, 16, 32, 1, 1, 2, 2, 2, 2])]]
  path = tmp_path / "wmma_hiprec_bf16.yaml"
  path.write_text(yaml.safe_dump(config))
  assert_config_rejects(path, "gfx1250", monkeypatch, capsys,
                        {"reject: WmmaHiPrec: FP8/BF8/FP4 A and B only (MX allowed)": 2})
