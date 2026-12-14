################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

from ..ExecutionPolicy import isPersistentDataParallel, hasStaticAssignment, isStreamKSpatialCluster
import functools
import math
import os
import sys
import time
import re

from inspect import currentframe, getframeinfo
from copy import deepcopy
from enum import Enum
from math import log
from pathlib import Path
from typing import Sequence, Tuple, Optional

from .. import __version__

from rocisa import rocIsa

import pickle

def fastdeepcopy(x):
    # Note: Some object can't be pickled
    return pickle.loads(pickle.dumps(x))

def isSubtileMultiDU(kernel) -> bool:
    """True when a subtile kernel runs in multi-DU mode.

    Multi-DU means a data tensor's per-uid DepthU (_DepthUA/_DepthUB) is
    smaller than the loop DepthU, i.e. the unroll is split into sub-iterations
    (currently the MXFP8 swizzle path). Single helper so the detection is not
    re-derived inline across the codegen (AsmStoreState, GlobalWriteBatch,
    KernelWriterAssembly).
    """
    du = kernel["DepthU"]
    return kernel.get("_DepthUA", du) < du or kernel.get("_DepthUB", du) < du


def lsuStoreFromVgpr(kernel) -> bool:
    """True when a subtile LocalSplitU reduction hands the store VGPRs.

    The reduction can either write its sum back into the accumulators and let
    the store read them out again, or keep the sum in VGPRs and point the
    store at those instead -- which is what Components/LSU.py does, and which
    saves the write and the read both.  Single helper so the reduction
    (Subtile/SubtileLsu) and the two places that decide where the store takes
    its data from (AsmStoreState, GlobalWriteBatch) cannot disagree: if they
    did, the store would read accumulators the reduction never wrote.

    Three cases keep the accumulators:
    - no split, or not the subtile path, where there is no reduction at all;
    - MIArchVgpr, where the accumulators already are arch VGPRs and ValuC
      aliases the D-tile, so the sum lands in place and nothing is copied;
    - MultipleBufferSingleKernel, which consumes the accumulators itself.

    Only the reduction may ask this, because only the reduction is handed the
    solution.  Everywhere else, ask lsuPublishedVgprs.
    """
    if not kernel.get("UseSubtileImpl") or int(kernel.get("LocalSplitU", 1)) <= 1:
        return False
    if kernel.get("MIArchVgpr"):
        return False
    return kernel.get("_GlobalAccumulation") != "MultipleBufferSingleKernel"


def lsuPublishedVgprs(writer) -> bool:
    """Whether this kernel's reduction did hand the store VGPRs.

    The reduction records its answer on the writer rather than letting the
    store re-derive it, because the store is built from several kernel
    objects and not all of them carry _GlobalAccumulation -- a store-side
    lsuStoreFromVgpr says yes on the arm whose kernel has it unset, and the
    store then reads registers the reduction never wrote.  The writer is the
    one thing both sides share, so the reduction decides and the store obeys.
    """
    return getattr(writer.states, "subtileLsuPublishesVgprs", False)


def plsinDataTypes(kernel) -> bool:
    """MXF4 in, bf16 out -- the operand types the PLSIN store work was built for.

    The store reshaping reasons about a specific accumulator and pack layout,
    and the register budget it spends exists only at this combination: a
    bf16-input kernel of the same tile fills the VGPR file with accumulators,
    so the same pack ring overflows it and the kernel cannot be assembled.
    Tile scope does not separate the two -- both reach MT256x256.

    Answerable at any point, including on a half-built solution dict.
    """
    pt = kernel["ProblemType"]
    return pt["DataTypeA"].isFloat4() and pt["DataTypeB"].isFloat4() \
        and pt["DestDataType"].isBFloat16()


def mxfp8Gfx950SubtileStore(kernel) -> bool:
    """Scope of the mxfp8 store work: gfx950, regular GEMM on the TN subtile path with a
    bf16 destination (isPlsinSubtilePath), both operands MX-scaled fp8.

    The whole-column store batches, the store cacheline align on an fp8 kernel, the
    permlane16 plain store with its interior peel and the two-wait-state store fence were
    built and verified on exactly these kernels. A kernel with one fp8 operand (fp4 x fp8),
    a bf16 or fp8 non-MX subtile kernel, another transpose layout or destination type, a
    grouped-GEMM kernel and every other target keep the code they had: several of those
    ship, with odd tile counts as well, and none was measured or verified with these changes.

    Grouped GEMM is a kernel of its own only with SupportUserArgs, which is how it ships.
    Without it the name masks GroupedGemm and a grouped solution shares the kernel of its
    regular twin (Naming.py), so there it has to answer as the twin does.

    Tolerant of partial state, like its neighbours: an unknown ISA or type is out of scope.
    """
    try:
        pt = kernel["ProblemType"]
        return (tuple(kernel.get("ISA", ())[:2]) == (9, 5)
                and isPlsinSubtilePath(kernel)
                and not (pt.get("GroupedGemm") and pt.get("SupportUserArgs"))
                and bool(pt["DataTypeA"].isFloat8() and pt["DataTypeB"].isFloat8())
                and bool(pt.get("MXBlockA")) and bool(pt.get("MXBlockB")))
    except (KeyError, TypeError, AttributeError):
        return False


def storeCachelineAlignEnabled(kernel) -> bool:
    """The StoreCachelineAlign solution parameter, on a kernel it can act on: two paired
    16-bit stores that are the two halves of the same 128B lines are blended so each
    store writes full lines.

    A paired store covers two MFMA tiles in M, half a line. A wave that is only two tiles
    tall (MIWaveTile[0] < 4) holds one pair per column and never has both halves of a
    line, so nothing can be aligned there. Those kernels are treated as off: same code
    and same name as without the parameter, instead of carrying its bookkeeping (the
    address temp, a per-store address add) for no aligned store.

    An fp8 operand takes it only inside mxfp8Gfx950SubtileStore -- gfx950, both operands
    MX-scaled fp8 -- where it was built and verified, and there it follows the store: on
    with a non-temporal D store (the nt bit of NonTemporalD), off with a cached one. A
    non-temporal paired store sends each half line to memory on its own, 2.5 to 3.2 write
    requests per line where a full-line store needs 2, and the align removes that. A cached
    store is merged by the L2 and has nothing to remove, so there the align is only its own
    cost (2 to 5% on large shallow shapes). Any other kernel with an fp8 operand is held
    off, as before. A non-temporal kernel whose waves are two tiles tall is non-temporal
    without the align: there is nothing to pair. The parameter is part of the kernel name
    wherever this returns True on gfx950 (Naming.py).

    MXF4 is not asked: its kernels take the align whatever their store, as they always
    have, so no fp4 kernel moves.
    """
    if not kernel.get("StoreCachelineAlign", False):
        return False
    if plsinFp8Operand(kernel) and not (
            mxfp8Gfx950SubtileStore(kernel) and int(kernel.get("NonTemporalD", 0) or 0) & 0x4):
        return False
    miWaveTile = kernel.get("MIWaveTile")
    return miWaveTile is None or miWaveTile[0] >= 4


def fusedStoreCachelineAlignEnabled(kernel) -> bool:
    """storeCachelineAlignEnabled, for the fused post-loop store (woven, staged, serial).

    The fused store has one body and pairs pair 0 with pair 1, 2 with 3, ... of a wave's
    column. A wave of MIWaveTile[0] tiles with MIWaveTile[0] % 4 == 2 is an odd number of
    half lines tall, so every other wave starts mid-line and its blends join halves of two
    different lines. On the mxfp8 kernels of mxfp8Gfx950SubtileStore that leaves the align
    slower than no align on the fused store (-0.75% on large shallow shapes, -0.5% on small
    ones, ten shipped 6- and 10-tile kernels, non-temporal stores), and making the pairing
    right per wave did not change that. So it is off there. The plain store of the same
    kernel keeps it: it has a body per line-start parity and gains from it.

    MXF4 is not asked: its fused stores keep the align at every tile count, as they ship.
    """
    if not storeCachelineAlignEnabled(kernel):
        return False
    miWaveTile = kernel.get("MIWaveTile")
    if mxfp8Gfx950SubtileStore(kernel) and miWaveTile is not None and miWaveTile[0] % 4 == 2:
        return False
    return True


def isMxf4SubtilePath(kernel) -> bool:
    """Scope gate for the MXF4 subtile optimizations: TN, subtile, MXF4->bf16.

    UseSubtileImpl alone is too wide -- it is on for gfx1250 as well as gfx950,
    and gfx950 MX only *requires* it rather than being its only source -- so
    gating on it would move codegen for non-MXF4 subtile kernels. TN is the one
    layout all of this was built on; NN/NT/TT reach the subtile path through a
    separate strided-K pointer update that the SRD hold, the staged store and
    the block schedule do not model, and they miscompare.

    Asked during derivation, so it must not depend on PostLoopStoreInNll:
    Solution.assignDerivedParameters calls it to pin MIInputPerThreadMXS*
    roughly a thousand lines before assignPostLoopStoreInNll resolves that key,
    and Naming asks it to decide whether the key belongs in the kernel name at
    all. Tolerant of partially-built state for the same reason, and treats
    anything it cannot classify as "not MXF4".
    """
    try:
        pt = kernel["ProblemType"]
        tn = bool(pt["TransposeA"]) and not bool(pt["TransposeB"])
        return bool(kernel.get("UseSubtileImpl")) and tn and plsinDataTypes(kernel)
    except (KeyError, TypeError, AttributeError):
        return False


def plsinStoreDataTypes(kernel) -> bool:
    """MX fp4 or MX fp8 in, bf16 out -- what the PLSIN fused store is built for.

    Wider than plsinDataTypes by exactly MX fp8. The register argument that keeps
    plsinDataTypes at fp4 is about a *bf16-input* kernel, and it does not reach
    fp8: on gfx950 v_mfma_*_f8f6f4 covers K=128 whatever the operand width, so
    an fp8 kernel runs the same MI shape at the same MIWaveTile as fp4 and
    carries an identical accumulator count. Only the operand fragment grows,
    8 VGPRs against 4, and the fused store still fits -- measured at MT256x256
    and MT128x128, no spills, SGPR high-water lower than without it.

    bf16 input stays out: there the accumulators do crowd the pack ring.

    Any operand of fp8 width brings a block-scale requirement with it, and fp4
    on its own does not. The asymmetry is about what each type can arrive as
    rather than about the store: fp4 reaches the subtile path block-scaled, so
    asking costs it nothing, while plain fp8 is a shipped type in its own right
    and is not what any of the above was measured on. Without the scales the
    store takes a different register peak -- MT128x384 (MIWaveTile [4,12])
    reaches 276 VGPRs, which judgeRegisterBudget refuses outright rather than
    emitting as a dropped shell. A state that does not say whether it is scaled
    is read as unscaled, which is the answer that withholds the store, and the
    fp4 arm is left alone so no fp4 kernel's answer moves.

    A mixed pair -- fp4 on one operand, fp8 on the other -- is in scope, and the
    block-scale requirement is read off the pair rather than off each operand:
    one fp8 side asks for scales on both. The register argument above bounds the
    mixed case by the fp8 one, which is the wider of the two fragments.

    Answerable at any point, including on a half-built solution dict, and
    "not in scope" is the conservative answer there -- same convention as
    isMxf4SubtilePath, which this is asked alongside.
    """
    def _mxIn(dt):
        return dt.isFloat4() or dt.isFloat8()

    try:
        pt = kernel["ProblemType"]
        dtA, dtB = pt["DataTypeA"], pt["DataTypeB"]
        if not (_mxIn(dtA) and _mxIn(dtB)
                and pt["DestDataType"].isBFloat16()):
            return False
        if dtA.isFloat8() or dtB.isFloat8():
            return bool(pt.get("MXBlockA")) and bool(pt.get("MXBlockB"))
        return True
    except (KeyError, TypeError, AttributeError):
        return False


def plsinFp8Operand(kernel) -> bool:
    """Whether either operand is fp8 -- the test the fp8-only PLSIN holds use.

    A positive test rather than "not plsinDataTypes". The holds want to know
    that an fp8 fragment is in play, and reading that off the fp4 predicate
    would make them depend on it staying fp4-only -- one widening edit there
    would both carry the MXF4 subtile bundle into fp8 and silently delete the
    holds, which are what keeps a 264-VGPR kernel out of the library build.

    Tolerant of partial state like its neighbours, so a gate that asks it
    answers rather than raises on a ProblemType that still holds raw values.
    Unknown types read as not-fp8, which is what leaves the fp4 scope alone.

    The positive form is deliberate, and it moves the obligation: a third
    operand type admitted to plsinStoreDataTypes escapes both holds rather
    than inheriting them, so it owes its own hold decision at the depths and
    thread counts fp8 is held at. That obligation is enforced by
    test_store_types_are_plsin_types_widened_by_exactly_fp8, which fails the
    moment anything but fp8 widens the type predicate.
    """
    try:
        pt = kernel["ProblemType"]
        return bool(pt["DataTypeA"].isFloat8() or pt["DataTypeB"].isFloat8())
    except (KeyError, TypeError, AttributeError):
        return False


def isPlsinSubtilePath(kernel) -> bool:
    """Scope gate for the PLSIN fused store on its own.

    Deliberately distinct from isMxf4SubtilePath, which stays fp4-only. That
    gate carries a whole bundle of MXF4 subtile work -- swizzled global read,
    deferred LRA, the StreamK paths, the staged store, and via
    plsinBlockSchedTile the block schedule -- across some thirty call sites.
    Widening it to reach fp8 would move all of them at once. This gate moves
    only the fused store, so MXFP8 gets PLSIN and nothing else.

    Block scheduling in particular stays fp4: plsinBlockSchedTile is built on
    isMxf4SubtilePath, so it answers False for fp8 without needing a type test
    of its own. That is load-bearing -- the block-scheduled tail does not model
    dual-period scale reuse, and an MXFP8 MT256x256 DepthU-128 kernel fails to
    schedule with it on (a scale global read at n+2 finds no local read to
    collide with, because the scale is loaded once per two unroll iterations).

    TN is parity with fp4. This gate reaches only the permlane16 paired store
    and its helpers, which isMxf4SubtilePath keeps TN-only for fp4 and which
    has been measured on no other layout, so non-TN fp4 keeps develop's
    ds_bpermute path for those and still takes the fused store itself --
    PostLoopStoreInNll carries no transpose term for fp4.

    For fp8 the gate turns out not to be the operative restriction: every
    MX-scaled fp8 solution in the shipped logic is TN, so assignPostLoopStoreInNll
    holds the other three layouts off the fused store outright rather than
    hand them a store path nothing has run.

    Same tolerance of partial state as isMxf4SubtilePath, and for the same
    reason: it is asked during derivation.
    """
    try:
        pt = kernel["ProblemType"]
        tn = bool(pt["TransposeA"]) and not bool(pt["TransposeB"])
        return bool(kernel.get("UseSubtileImpl")) and tn \
            and plsinStoreDataTypes(kernel)
    except (KeyError, TypeError, AttributeError):
        return False


def isSubtileSwizzledTensor(kernel) -> bool:
    """Scope gate for the subtile global read of a host-swizzled A or B.

    Named off SwizzleTensorA/B, the parameters this reads downstream: the scale
    blocks have their own swizzle (HasMXScaleSwizzle, graTileAssignmentScaleSwizzled)
    on a separate layout and a separate read, and nothing here applies to it.

    Distinct from isMxf4SubtilePath even though it currently answers the same
    question. Nothing about reading a pre-swizzled operand is tied to MXF4 or to
    a bf16 output -- the layout and the K step are functions of the element size
    and the matrix instruction, so MXFP8 and BF16 would work the same way. They
    are simply untuned and untested here, and out of scope for this change, so
    the narrower gate stands in. Widening is then one edit in one place rather
    than three, and it will not disturb the store and schedule work, which is
    genuinely MXF4-and-bf16 specific and stays on isMxf4SubtilePath.
    """
    return isMxf4SubtilePath(kernel)


def plsinStoreScope(kernel) -> bool:
    """Where the permlane16 paired-store emitters may act.

    MXF4: always, PLSIN on or off. Several of these emitters are shared with the
    plain subtile store and fp4 has always taken them.

    mxfp8Gfx950SubtileStore (gfx950 regular GEMM, both operands MX-scaled fp8): always,
    with or without the fused store. The plain post-loop store of the DepthU 256
    kernels is non-temporal, each paired store sends half a line to memory on its own
    (about 2.9 write requests per line), and the plain store cacheline align that
    removes it needs the permlane16 layout.

    Any other fp8 kernel on the TN subtile path (another target, one fp4 and one fp8
    operand, grouped GEMM): only where PLSIN is built. The scope also decides an SGPR
    borrow and the hoisted lane math of the ds_bpermute store, and nothing was
    verified on those kernels with a wider scope.

    Reads PostLoopStoreInNll in that last case, so there it is only answerable after
    assignPostLoopStoreInNll has run. Emit-time only.
    """
    if isMxf4SubtilePath(kernel):
        return True
    if not isPlsinSubtilePath(kernel):
        return False
    return mxfp8Gfx950SubtileStore(kernel) or bool(kernel.get("PostLoopStoreInNll"))


def plsinBlockSchedTile(kernel) -> bool:
    """Whether block scheduling may be built for this kernel.

    Block scheduling is the partitioned K reduction, the staged fused store and
    the NGLL/NLL merge taken together: the tile is cut into blocks, and each
    block stores while the next block's MFMAs are already issuing.

    MT256x256 is an equality, not a bound -- it is the only geometry this has
    been measured on, and every other tile keeps its shipped schedule so this
    can ride alongside tiles being tuned separately. Tiles above it could not
    take an early store anyway: they lend their K=0 operand registers to it
    (284 VGPRs against a 256 cap otherwise), so a store moved earlier would run
    while those registers are still being read.

    Only answerable once assignPostLoopStoreInNll has run.
    """
    return (isMxf4SubtilePath(kernel)
            and bool(kernel.get("PostLoopStoreInNll"))
            and kernel["MacroTile0"] == 256 and kernel["MacroTile1"] == 256)


# Global
_global_ti = rocIsa.getInstance()

_verbosity = 1

def setVerbosity(v: int):
    global _verbosity
    _verbosity = v

def getVerbosity():
    return _verbosity

################################################################################
# Printing
# 0 - user wants no printing
# 1 - user wants limited prints
# 2 - user wants full prints
################################################################################
def print1(message):
    if getVerbosity() >= 1:
        print(message)
        sys.stdout.flush()


def print2(message):
    if getVerbosity() >= 2:
        print(message)
        sys.stdout.flush()


def printWarning(message):
    print("Tensile::WARNING: %s" % message)
    sys.stdout.flush()


def printExit(message):
    print("Tensile::FATAL: %s" % message)
    sys.stdout.flush()
    sys.exit(-1)

# get param values from structures.
def hasParam(name, structure):
    if isinstance(structure, list):
        for l in structure:
            if hasParam(name, l):
                return True
        return False
    elif isinstance(structure, dict):
        return name in structure
    else:
        return name == structure


def isExe(filePath):
    return os.path.isfile(filePath) and os.access(filePath, os.X_OK)


def locateExe(defaultPath, exeName):  # /opt/rocm/bin, hip-clang
    # look in defaultPath first
    if defaultPath:
        exePath = os.path.join(defaultPath, exeName)
        if isExe(exePath):
            return exePath
    # look in PATH second
    for path in os.environ["PATH"].split(os.pathsep):
        exePath = os.path.join(path, exeName)
        if isExe(exePath):
            return exePath

    raise OSError(f"Failed to locate {exeName}")


def ensurePath(path):
    try:
        os.makedirs(path)
    except FileExistsError:
        pass
    except OSError:
        raise OSError('Failed to create directory "%s" ' % (path))
    return path


def roundUp(f):
    return (int)(math.ceil(f))


def elineno():
    """
    Return the file name and line number of the caller.
    """
    frame = getframeinfo(currentframe().f_back)
    return f"{Path(frame.filename).name}:{frame.lineno}"


################################################################################
# Is query version compatible with current version
# a yaml file is compatible with TensileLite if
# TensileLite.major == yaml.major and TensileLite.minor.step > yaml.minor.step
################################################################################
def versionIsCompatible(queryVersionString):
    (qMajor, qMinor, qStep) = queryVersionString.split(".")
    (tMajor, tMinor, tStep) = __version__.split(".")

    # major version must match exactly
    if qMajor != tMajor:
        return False

    # minor.patch version must be >=
    if int(qMinor) > int(tMinor):
        return False
    if qMinor == tMinor:
        if int(qStep) > int(tStep):
            return False
    return True


################################################################################
# Progress Bar Printing
# prints "||||" up to width
################################################################################
class ProgressBar:
    def __init__(self, maxValue, width=80):
        self.char = "|"
        self.maxValue = maxValue
        self.width = width
        self.maxTicks = self.width - 7

        self.priorValue = 0
        self.fraction = 0
        self.numTicks = 0
        self.createTime = time.time()

    def increment(self, value=1):
        self.update(self.priorValue + value)

    def update(self, value):
        currentFraction = 1.0 * value / self.maxValue
        currentNumTicks = int(currentFraction * self.maxTicks)
        if currentNumTicks > self.numTicks:
            self.numTicks = currentNumTicks
            self.fraction = currentFraction
            self.printStatus()
        self.priorValue = value

    def printStatus(self):
        sys.stdout.write("\r")
        sys.stdout.write(
            "[%-*s] %3d%%" % (self.maxTicks, self.char * self.numTicks, self.fraction * 100)
        )
        if self.numTicks == self.maxTicks:
            stopTime = time.time()
            sys.stdout.write(" (%-.1f secs elapsed)\n" % (stopTime - self.createTime))
        sys.stdout.flush()

    def finish(self):
        pass


class DataDirection(Enum):
    NONE = (0,)
    READ = (1,)
    WRITE = 2


class SpinnyThing:
    def __init__(self):
        self.chars = ["|", "/", "-", "\\"]
        self.index = 0

    def increment(self, value=1):
        sys.stdout.write("\b" + self.chars[self.index])  # pragma: no mutate
        sys.stdout.flush()
        self.index = (self.index + value) % len(self.chars)

    def finish(self):
        sys.stdout.write("\b*\n")
        sys.stdout.flush()


def iterate_progress(obj, *args, **kwargs):
    try:
        progress = ProgressBar(len(obj))
    except TypeError:
        progress = SpinnyThing()
    for o in obj:
        yield o
        progress.increment()
    progress.finish()


try:
    from tqdm import tqdm
except ImportError:
    tqdm = iterate_progress


def state(obj):
    if hasattr(obj, "state"):
        return obj.state()

    if hasattr(obj.__class__, "StateKeys"):
        rv = {}
        for key in obj.__class__.StateKeys:
            attr = key
            if isinstance(key, tuple):
                (key, attr) = key
            rv[key] = state(getattr(obj, attr))
        return rv

    if isinstance(obj, dict):
        return {k: state(v) for k, v in obj.items()}

    if isinstance(obj, (str, int, float)):
        return obj

    try:
        return [state(i) for i in obj]
    except TypeError:
        pass

    return obj


def state_key_ordering(cls):
    def tup(obj):
        return tuple([getattr(obj, k) for k in cls.StateKeys])

    def lt(a, b):
        return tup(a) < tup(b)

    def eq(a, b):
        return tup(a) == tup(b)

    cls.__lt__ = lt
    cls.__eq__ = eq

    return functools.total_ordering(cls)


def hash_combine(*objs, **kwargs):
    shift = 1
    if "shift" in kwargs:
        shift = kwargs["shift"]

    if len(objs) == 1:
        objs = objs[0]

    rv = 0
    try:
        it = iter(objs)
        rv = next(it)
        for value in it:
            rv = (rv << shift) ^ value
    except TypeError:
        return objs
    except StopIteration:
        pass
    return rv


def hash_objs(*objs, **kwargs):
    return hash(tuple(objs))


def ClientExecutionLock(lockPath: str):
    if not lockPath:
        return open(os.devnull)

    import filelock

    return filelock.FileLock(lockPath)


def assignParameterWithDefault(destinationDictionary, key, sourceDictionary, defaultDictionary):
    if key in sourceDictionary:
        destinationDictionary[key] = deepcopy(sourceDictionary[key])
    else:
        destinationDictionary[key] = deepcopy(defaultDictionary[key])


def isRhel8() -> bool:
    """
    Check if the current OS is Red Hat Enterprise Linux 8 by reading the /etc/os-release file.

    Returns:
        True if the current OS is RHEL 8, False otherwise
    """
    file = Path("/etc/os-release")
    pattern = r'NAME="Red Hat Enterprise Linux".*VERSION_ID="8\.\d+"'
    if not file.exists():
        return False
    with open(file, "r") as f:
        content = f.read()
    match = re.search(pattern, content, re.DOTALL)
    if match:
        printWarning("Rhel8 environments may not support all tools for system queries such as amd-smi.")
        return True
    return False

########################################
# Math
########################################

def clusterEnabled(clusterDim):
    """True when a workgroup cluster is requested (ClusterDim [x, y] is not [1, 1])."""
    return (clusterDim[0] * clusterDim[1]) != 1

def isPow2(n):
    """True when ``n`` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0

def persistentSpatialCluster(d):
    """Whether persistent workers use spatial M/N cluster geometry.

    DataParallel traverses padded peer tiles; StreamK partitions
    spatial blocks in K, with a separate peer identity for output and fixup.
    """
    return (isStreamKSpatialCluster(d)
            or (isPersistentDataParallel(d) and hasStaticAssignment(d)
                and clusterEnabled(d.get("ClusterDim", [1, 1]))))

def persistentMulticast(d):
    """True when ``persistentSpatialCluster`` also issues TDM-multicast loads.

    Requires ``d["Multicast"]``. Missing key defaults True so pre-derivation
    call sites match ``persistentSpatialCluster``.
    """
    return persistentSpatialCluster(d) and bool(d.get("Multicast", True))

def persistent2DCluster(d):
    """True when the cluster has both axes > 1, i.e. Ck > 1.

    ClusterDim = [Cs, Ck] with BOTH axes > 1: Cs/X peers share B on M-adjacent
    tiles and Ck/Y peers share A on N-adjacent tiles. A 1-D [Cs, 1] cluster is
    the Ck == 1 degenerate of the same shape -- A simply has no peers there.

    ``d`` may be a kernel or a solution ``state`` dict; uses ``.get`` for
    partial-state derivation call sites.
    """
    clusterDim = d.get("ClusterDim", [1, 1])
    return clusterDim[0] > 1 and clusterDim[1] > 1

def log2(x):
    return int(log(x, 2) + 0.5)

def effectiveMatrixInstMN(matrixInstM, matrixInstN, sourceSwap):
    # Effective per-instruction M/N extents for tiling/layout. SourceSwap on a
    # non-square MatrixInstruction transposes the accumulator, so the M/N tiling
    # extents swap; the physical MatrixInstM/N (opcode / accumulator-layout source
    # of truth) are unchanged. Square MI or SS0 return the inputs unchanged.
    if sourceSwap and matrixInstM != matrixInstN:
        return matrixInstN, matrixInstM
    return matrixInstM, matrixInstN

def ceilDivide(numerator, denominator):
    # import pdb
    # pdb.set_trace()
    try:
        if numerator < 0 or denominator < 0:
            raise ValueError
    except ValueError:
        print("ERROR: Can't have a negative register value")  # pragma: no mutate
        return 0
    try:
        div = int((numerator+denominator-1) // denominator)
    except ZeroDivisionError:
        print("ERROR: Divide by 0")  # pragma: no mutate
        return 0
    return div

def roundUpToNearestMultiple(numerator, denominator):
    return ceilDivide(numerator,denominator)*int(denominator)

# Given a divisor, this routine computes the corresponding multiplicative constant
# and required post shifts.
#
# Algorithm based on: https://dl.acm.org/doi/pdf/10.1145/178243.178249
#
# Inputs:
#   d: divisor
#   N: Number of bits integers are represented in
#   p: precision in bits (usually N = P)
#
# Output:
#   mhigh: multiplicative constant
#   shPost: amount to right shift after multiplication
def choose_multiplier(d, N, p):
    l = int(math.ceil(math.log(d, 2)))
    shPost = l
    mlow = 2**(N+l) // d
    mhigh = (2**(N+l) + 2 ** (N + l - p )) // d
    while ((mlow // 2) < (mhigh // 2)) and shPost > 0:
        mlow //= 2
        mhigh //= 2
        shPost -=1
    return mhigh, shPost, l

def deriveWaveParams(mi, num_threads, macrotile, wavefront_size=64):
    """Derives MIWaveGroup and MIWaveTile from matrix-instruction geometry.

    Args:
        mi: MatrixInstruction list, at least [miM, miN, ...].
        num_threads: Total thread count (product of workgroup dimensions).
        macrotile: [MT0, MT1] or [MT0, MT1, depthU].
        wavefront_size: Wavefront width (default 64).

    Returns:
        (wave_group, wave_tile) where each is a two-element list [M, N].
    """
    num_waves = max(1, num_threads // wavefront_size)
    wgM = math.isqrt(num_waves)
    while wgM > 0 and num_waves % wgM != 0:
        wgM -= 1
    wgM = max(1, wgM)
    wgN = num_waves // wgM
    wave_group = [wgM, wgN]
    wave_tile = [max(1, macrotile[0] // (mi[0] * wgM)),
                 max(1, macrotile[1] // (mi[1] * wgN))]
    return wave_group, wave_tile


def wmmaV3InputVgprLayout(wmma: Sequence[int], dtypeBitWidth: Optional[int] = None) -> Tuple[int]:
    # wmmaV3InputVgprLayout: (numReadsUnroll, numVecTile, numVecUnroll, NumElementPerRead)
    wmma = tuple(wmma)
    if wmma == (16, 16, 4, 1):
        return (1, 16, 2, 2)
    elif wmma == (16, 16, 32, 1):
        return (2, 16, 2, 8)
    elif wmma == (16, 16, 64, 1):
        return (2, 16, 2, 16)
    elif wmma == (16, 16, 128, 1) or wmma == (32, 16, 128, 1):
        assert dtypeBitWidth
        if dtypeBitWidth == 8:
            return (4, 16, 2, 16)
        if dtypeBitWidth == 4 or dtypeBitWidth == 6:
            return (2, 16, 2, 32)
        assert False, f"Unsupported datatype bitwidth: {dtypeBitWidth}"
    else:
        assert False, f"Unhandled WMMA: {wmma}"

# The host swizzles 16 free-dim rows per nO tile (the rows of a 16x16 WMMA) on every architecture. A taller
# WMMA (32x16x128 = two stacked 16x16x128) reads several consecutive nO tiles per operand tile.
SWIZZLE_BLOCK_ROWS = 16

# Bytes moved by one buffer_load_dwordx4, the widest global load we issue.
SWIZZLE_LOAD_BYTES = 16

# MUBUF offset12 is a 12-bit unsigned field.  rocisa does not range-check it, so
# an oversized step would be emitted verbatim rather than rejected.
SWIZZLE_DTL_OFFSET12_MAX = 4095


def swizzleTensorMaxDepthU(rowsPerBlock: int, bpe: float) -> int:
    """Largest DepthU the read of a swizzled A or B can encode.

    SwizzleTensor, not the MX scale swizzle: the scale blocks have their own
    layout and their own read, and this ceiling says nothing about them.

    A K step consumes a K-extent on every row of a swizzle block, so the byte
    step is rowsPerBlock times the unit-stride count, and that product rides in
    the DTL immediate.  The ceiling is therefore a property of the element size
    and the matrix instruction, not of a data type: 512 for MXF4's half-byte
    element over 16 rows, 256 for FP8, 128 for BF16.
    """
    return int((SWIZZLE_DTL_OFFSET12_MAX + 1) // rowsPerBlock / bpe)

def swizzleGeometry(solution, tc: str) -> dict:
    """Layout of the pre-swizzled (pre-tiled) tensor `tc` ("A" or "B").

    The tensor is a sequence of swizzle blocks; a block is one wave's global load, of
    MI_{M|N} rows each holding laneSize contiguous unroll elements.

    dupFactor is 2 where the matrix instruction replicates operands across the wave
    (gfx10/gfx11 WMMA), so only half the lanes are distinct; 1 for MFMA and gfx12.
    loadsPerLane is >1 where a lane's operand exceeds one load (gfx11 fp16: 32 bytes);
    the remainder sits in the next block along the unroll dimension.

    `solution` may be a partly derived state; only MIInputPerThread{tc}, MatrixInst{M,N,K},
    WavefrontSize and ProblemType.DataType{tc} are read.
    """
    # Sub-byte types give a fractional bpe (0.5 for F4), which int() truncates to
    # 0 and makes a divisor below. Keep it fractional and fold it into the
    # divisor so the division stays exact.
    bpe       = solution["ProblemType"][f"DataType{tc}"].numBytes()
    miInput   = solution[f"MIInputPerThread{tc}"]
    miMorN    = solution["MatrixInstM"] if tc == "A" else solution["MatrixInstN"]
    # Pack several MI steps into one load when one operand is narrower than a dwordx4.
    packK     = max(1, int(SWIZZLE_LOAD_BYTES // (miInput * bpe)))
    miOperand = miInput * packK
    # Elements the host pre-swizzle vectorises over per lane: half a dwordx4.
    miKv      = max(1, int(SWIZZLE_LOAD_BYTES // 2 // bpe))
    laneSize  = min(miOperand, int(SWIZZLE_LOAD_BYTES // bpe))
    # Elements the wave holds vs. distinct elements the instruction consumes.
    dupFactor = max(1, (solution["WavefrontSize"] * miInput) // (miMorN * solution["MatrixInstK"]))
    lanesUsed = solution["WavefrontSize"] // dupFactor
    return {
        "packK":        packK,
        "laneSize":     laneSize,
        "swizzleK":     max(1, lanesUsed // miMorN) * laneSize,
        # K granularity the host pre-swizzle pads to before reshaping.  It packs
        # SWIZZLE_LOAD_BYTES per lane out of miKv-element vectors, so the step is
        # miInput * SWIZZLE_LOAD_BYTES / (miKv * bpe) elements.  This is the
        # pre-shuffled 16-row block stride and is not swizzleK, which covers a
        # whole wave and is larger; rounding K to swizzleK instead puts every
        # block after the first at the wrong offset.
        "layoutK":      int(miInput * SWIZZLE_LOAD_BYTES // (miKv * bpe)),
        "lanesUsed":    lanesUsed,
        "dupFactor":    dupFactor,
        "loadsPerLane": miOperand // laneSize,
    }

# Compatibility for external callers of the spatial-cluster helpers.
streamKCluster = persistentSpatialCluster
streamKMulticast = persistentMulticast
streamK2DCluster = persistent2DCluster
