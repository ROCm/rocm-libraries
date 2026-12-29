#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx1250 kernels written without the loop model, as a corpus for the token-to-contract
migration.

Each step of the migration must leave the kernels it has not handed over unchanged, and change
nothing but the token stream of those it has. `digest` emits every kernel of `MANIFEST` with the
memory-token dump on and records a sha256 of its canonical assembly and of its token dump, with
its main-loop family, and exits 1 when a kernel failed or does not match its entry; `compare`
names every kernel whose assembly, tokens or family differ between two digests, or that failed to
emit in either, and exits 1 if there is one. `inventory` tallies the token stream by family and by
region: which instructions carry which tokens, and which LDS instructions carry none, which the
frame recorder has to cover although the token code never did. `--logic DIR` runs `digest` or
`inventory` over the logic files under DIR instead of `MANIFEST`, such as hipBLASLt's gfx1250
production logic. That tree is retuned all the time, so it is named on the command line only: no
characterization source builds a path into it. `--config PATH` digests every problem of another
config instead, such as the UseLoopModel ones, for `--arch` (gfx1250 by default), and
`--set KEY=VALUE` overrides a global parameter for every emit, such as a `StinkyTofu*` option.
`owners --config PATH` emits nothing: it counts the kernels of the configs by who orders their LDS
accesses, GIR or memory tokens, and the ones on tokens by what keeps GIR from owning them.
Every emit runs with the GIR frame recorder's storage check on, unless
`TENSILELITE_GIR_FRAME_CHECK` is set to something other than 1.

Digests are compared on one machine, before and after a change. None is committed: another
toolchain emits other assembly.

    cd projects/hipblaslt/tensilelite
    python tensilelite/Tests/unit/characterization/_codegen/legacy_gir_corpus.py digest --out before.json
    (change)
    python tensilelite/Tests/unit/characterization/_codegen/legacy_gir_corpus.py digest --out after.json
    python tensilelite/Tests/unit/characterization/_codegen/legacy_gir_corpus.py compare before.json after.json
"""

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_UNIT = os.path.dirname(os.path.dirname(_HERE))
_TESTS = os.path.dirname(_UNIT)
_PROJECT = os.path.dirname(os.path.dirname(_TESTS))
for _path in (_PROJECT, _TESTS, _UNIT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensilelite.Components.GirFrame import Families, Mode  # noqa: E402
from tensilelite.Components.GirFrame.TokenDump import DUMP_SUFFIX, parseTokenDump  # noqa: E402

FORMAT = "legacy-gir-corpus-digest/1"
ARCH = "gfx1250"

_COMMON = "tensilelite/Tests/common/gemm/gfx12/"
_COMM = "tensilelite/Tests/common/comm/gfx1250/"
_SPARSE = "tensilelite/Tests/common/sparse/gfx1250/"
_STREAMK = "tensilelite/Tests/common/streamk/gfx1250/core/"
_DESIGNED = os.path.join(_HERE, "data", "test_data", "_designed", ARCH)
CORPUS_CONFIG = os.path.join(_DESIGNED, "legacy_gir_corpus.yaml")

Entry = collections.namedtuple("Entry", "config problem limit expect overrides", defaults=(None,))

_NONE, _DP, _SK = Families.NOT_PERSISTENT, Families.DATA_PARALLEL, Families.STREAM_K

#: A legacy kernel keeps TDMPlusLdsBuf's third LDS buffer only when GIR owns or observes it
#: (`Mode.keepsLegacyTripleBuffer`). The designed tdm3 entries emit in Observe, where the recorder
#: describes them; GIR owns tdm3 by default, so the other tdm3 kernels come out owned.
_OBSERVE = {"StinkyTofuGirFrameMode": "observe"}

#: HalfPLR: three copies of the loop body, each of which fills one buffer. The StreamK kernels leave
#: them through the plain exits; the last one also splits the loop by wave for its cluster barrier.
HALF_PLR = (
    Entry(_STREAMK + "sk_halfplr_f8gemm_tdm.yaml", 0, 2,
          {(Families.TDM2_PGR1, _SK), (Families.TDM2_PGR2, _SK)}),
    Entry(_COMMON + "wave_tile_contiguous_gfx1250.yaml", 3, 1, {(Families.TDM2_PGR2, _NONE)}),
)

#: The kernels that prefetch the next persistent tile's first buffer: with a cluster handshake ahead
#: of that fill at PGR1 and at PGR2, and without a cluster at both; with HalfPLR as well.
PAP = (
    Entry(os.path.join(_DESIGNED, "streamk_pap_cluster_multicast.yaml"), 0, 4,
          {(Families.TDM2_PAP, _DP)}),
    Entry("tensilelite/Tests/common/streamk/gfx1250/data_parallel_cluster_aid_mapping.yaml", 0, 8,
          {(Families.TDM2_PGR2, _DP), (Families.TDM2_PAP, _DP)}),
    Entry(CORPUS_CONFIG, 1, 1, {(Families.TDM2_PAP, _SK)}),
    Entry(CORPUS_CONFIG, 16, 1, {(Families.TDM2_EPS, _SK)}),
    Entry(CORPUS_CONFIG, 17, 1, {(Families.TDM2_PAP, _DP)}),
    Entry(_STREAMK + "sk_mxf8gemm_tdm_split_pap.yaml", 0, 8,
          {(Families.TDM2_PAP, _DP), (Families.TDM2_PAP, _SK)}),
    Entry(_STREAMK + "sk_mxf8gemm_tdm_split_pap.yaml", 1, 2, {(Families.TDM2_PAP, _SK)}),
    Entry(_STREAMK + "sk_sgemm_pap.yaml", 1, 4, {(Families.TDM2_PAP, _SK)}),
)

#: Kernels without TDM, whose local writes fill the buffers: with two stores a fill, with
#: ExpandPointerSwap at PGR1 and PGR2, and behind a StreamK tile loop.
LOCAL_WRITE = (
    Entry(CORPUS_CONFIG, 5, 1, {(Families.LOCAL_WRITE, _NONE)}),
    Entry(_STREAMK + "sk_hgemm_quick.yaml", 0, 3, {(Families.LOCAL_WRITE, _SK)}),
    Entry(_STREAMK + "sk_sgemm_pap.yaml", 0, 4, {(Families.LOCAL_WRITE, _SK)}),
    Entry(_COMMON + "zgemm_gfx1250.yaml", 0, 2, {(Families.LOCAL_WRITE, _NONE)}),
    Entry(_COMMON + "tdm_store_gfx1250.yaml", 11, 2, {(Families.LOCAL_WRITE, _SK)}),
)

#: The kernels with one LDS buffer: each trip reads it and fills it again.
ONE_BUFFER = (Entry(CORPUS_CONFIG, 19, 2, {(Families.LOCAL_WRITE, _NONE)}),)

#: Decoupled PGR, where one of A and B has two buffers and the other one: with a TDM descriptor set
#: for each, and with one for both, whose fills lie behind tests of the wave parity.
DCP = (
    Entry(CORPUS_CONFIG, 3, 1, {(Families.DCP, _NONE)}),
    Entry(CORPUS_CONFIG, 20, 1, {(Families.DCP, _NONE)}),
    Entry(CORPUS_CONFIG, 21, 2, {(Families.DCP, _NONE)}),
)

#: A2AGemm at PGR2 and at PGR1, and GemmA2A.
FUSED_A2A = (
    Entry(_COMM + "a2a_gemm.yaml", 0, 3, {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(_COMM + "gemm_a2a.yaml", 0, 1, {(Families.TDM2_PGR2, _NONE)}),
)

#: ReuseAcrossPersistent: two copies of the compute section, neither with a loop. The four kernels are
#: with and without it, each with and without PrefetchAcrossPersistent.
RAP = (
    Entry(_COMMON + "rap_gfx1250.yaml", 12, 8, {(Families.TDM2_PGR2, _DP), (Families.TDM2_PAP, _DP)}),
)

#: The same shape without ReuseAcrossPersistent, at other tile sizes.
RAP_OFF = (
    Entry(_COMMON + "rap_gfx1250.yaml", 0, 8, {(Families.TDM2_PGR2, _DP), (Families.TDM2_PAP, _DP)}),
    Entry(_COMMON + "rap_gfx1250.yaml", 9, 2, {(Families.TDM2_PGR2, _DP)}),
)

#: A sparse operand, whose metadata is one more storage: tdm2_pgr2, tdm2_pgr1 and tdm2_eps with and
#: without HalfPLR for one and four waves, then without TDM.
SPARSE = (
    Entry(_SPARSE + "spmm_tdm_halfplr.yaml", 0, 16,
          {(Families.TDM2_PGR2, _NONE), (Families.TDM2_PGR1, _NONE), (Families.TDM2_EPS, _NONE)}),
    Entry(CORPUS_CONFIG, 18, 1, {(Families.LOCAL_WRITE, _NONE)}),
)

#: `(config, problem index, kernel limit, the (family, persistence) pairs of its kernels, the
#: global overrides it emits with)`. The shipped configs give the common shapes; `CORPUS_CONFIG`
#: adds the production shape, persistent StreamK at PGR2, the families no shipped config reaches in
#: its first fork permutations. tdm2_pgr1 comes with one and four waves and PGR0, tdm2_pgr2 with
#: fp32, tdm3 with MX, and each of the three with LocalSplitU 2; tdm2_pap with both tile loops, PGR1, MX, two
#: waves and PrefetchLocalRead 0 with PrefetchGL2; tdm2_eps with another data type and the StreamK
#: tile loop. One kernel each of tdmpluslds_tdm_gfx1250 and tdm_advanced is a tdm3 kernel GIR owns.
MANIFEST = (
    Entry(_COMMON + "bf16_gfx1250.yaml", 0, 3, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "f8f8s_gfx1250.yaml", 0, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "mxf8_gfx1250.yaml", 0, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "tdm_store_gfx1250.yaml", 0, 4, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "tdm_store_beta_gfx1250.yaml", 0, 2, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "decouple_pgr_tdm_fuse_gfx1250.yaml", 0, 2,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "segment_b_rotate_mx_scale_gfx1250.yaml", 0, 2, {(Families.TDM2_PGR1, _NONE)}),
    Entry(os.path.join(_DESIGNED, "streamk.yaml"), 0, 1, {(Families.TDM2_PGR1, _SK)}),
    Entry(os.path.join(_DESIGNED, "streamk_tdm_prefetchgl2.yaml"), 0, 4, {(Families.TDM2_PAP, _SK)}),
    Entry(CORPUS_CONFIG, 0, 2, {(Families.TDM2_PGR2, _SK)}),
    Entry(CORPUS_CONFIG, 2, 1, {(Families.TDM3, _SK)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 4, 1, {(Families.TDM2_EPS, _NONE)}),
    Entry(_COMMON + "tdmpluslds_tdm_gfx1250.yaml", 0, 8,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM3, _NONE)}),
    Entry(_COMMON + "tdm_advanced.yaml", 3, 2,
          {(Families.TDM2_PGR2, _NONE), (Families.TDM3, _NONE)}),
    Entry(_COMMON + "cgemm_gfx1250.yaml", 0, 4,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(CORPUS_CONFIG, 6, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 7, 1, {(Families.TDM2_PAP, _SK)}),
    Entry(_COMMON + "stinky_sia4_gfx1250-strict.yaml", 1, 2, {(Families.TDM2_EPS, _NONE)}),
    Entry(CORPUS_CONFIG, 8, 1, {(Families.TDM2_EPS, _SK)}),
    Entry(CORPUS_CONFIG, 9, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 10, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 11, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 12, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(CORPUS_CONFIG, 13, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(CORPUS_CONFIG, 14, 1, {(Families.TDM2_PGR1, _NONE)}),
    Entry(CORPUS_CONFIG, 15, 1, {(Families.TDM2_PGR2, _NONE)}),
) + HALF_PLR + PAP + FUSED_A2A + RAP + RAP_OFF + LOCAL_WRITE + ONE_BUFFER + SPARSE + DCP


def entryName(entry):
    return "%s-%d" % (os.path.splitext(os.path.basename(entry.config))[0], entry.problem)


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonicalAsm(text):
    """`text`, an emitted kernel, as the digest hashes it: the harness's cluster-barrier label
    normalization, then its `canonicalize_asm`, in the order the harness requires."""
    from codegen_harness import canonicalize_asm, normalize_cluster_barrier_labels
    return canonicalize_asm(normalize_cluster_barrier_labels(text))


def _overrides(dumpDir, extra=None):
    return {**(extra or {}), "StinkyTofuMemTokenDumpDir": dumpDir or ""}


def configEntries(path, limit=16):
    """One `Entry` per problem of the config at `path`, expecting no particular family."""
    from config_harness import _load_config

    problems = len(_load_config(path)["BenchmarkProblems"])
    return tuple(Entry(path, index, limit, frozenset()) for index in range(problems))


def parseSetting(text):
    """`KEY=VALUE` as a `globalParameters` override: true/false become bools, integers ints."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise ValueError("expected KEY=VALUE, got %r" % text)
    if value.lower() in ("true", "false"):
        return key, value.lower() == "true"
    try:
        return key, int(value)
    except ValueError:
        return key, value


def _kernelRecord(entryId, basename, src, err, kernel, dumpDir):
    record = {"entry": entryId, "kernel": basename, "err": err,
              "family": Families.classify(kernel), "persistence": Families.persistence(kernel),
              "asm": _sha256(canonicalAsm(src or "")), "tokens": None}
    path = os.path.join(dumpDir, basename + DUMP_SUFFIX) if dumpDir else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as dump:
            text = dump.read()
        records = parseTokenDump(text)
        record.update(
            tokens=_sha256(text),
            lds=sum(1 for _module, _cls, isLds, _tokens in records if isLds),
            untokened_lds=sum(1 for _module, _cls, isLds, tokens in records
                              if isLds and tokens is None),
            tokened=sum(1 for _module, _cls, _isLds, tokens in records if tokens is not None))
    return record


def _digest(source, kernels, failures):
    kernels.sort(key=lambda k: (k["entry"], k["kernel"]))
    return {"format": FORMAT, "source": source, "kernels": kernels, "failures": failures}


def _digestEntries(entries, emit, dumpRoot, tokens, source):
    """Digest every kernel `emit(key, dumpDir)` emits for each `(entry id, key)` of `entries`. The
    token dumps go under `dumpRoot`, one directory per entry, emptied first so that no dump of an
    earlier run is hashed, or to a scratch directory; `tokens=False` emits with the dump off. An
    entry that fails to emit is listed under "failures" and the rest go on."""
    kernels, failures = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for entryId, key in entries:
            dumpDir = os.path.join(dumpRoot or scratch, entryId) if tokens else None
            if dumpDir:
                shutil.rmtree(dumpDir, ignore_errors=True)
            try:
                results = emit(key, dumpDir)
            except Exception as exc:  # noqa: BLE001 - one bad entry must not end the digest
                failures.append({"entry": entryId, "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            kernels += [_kernelRecord(entryId, base, src, err, kernel, dumpDir)
                        for base, src, err, kernel in results]
    return _digest(source, kernels, failures)


def digestManifest(manifest=MANIFEST, dumpRoot=None, tokens=True, overrides=None,
                   source="manifest", arch=ARCH):
    """Emit `manifest` for `arch` and digest every kernel (`_digestEntries`). `overrides` sets
    further `globalParameters` entries for every emit, over an entry's own."""
    from config_harness import emit_kernels_from_config

    def emit(entry, dumpDir):
        settings = {**(entry.overrides or {}), **(overrides or {})}
        return emit_kernels_from_config(entry.config, limit=entry.limit, arch=arch,
                                        canonical=False, problem_index=entry.problem,
                                        global_overrides=_overrides(dumpDir, settings),
                                        with_kernels=True)

    return _digestEntries(((entryName(entry), entry) for entry in manifest), emit, dumpRoot,
                          tokens, source)


def digestLogic(directory, perGroup=1, maxFiles=None, dumpRoot=None, tokens=True, overrides=None):
    """Emit, from every logic file under `directory`, the first `perGroup` kernels by name of each
    (family, persistence) pair in it, and digest them (`_digestEntries`)."""
    from codegen_harness import emit_kernels_from_logic
    from tensilelite.SolutionStructs.Naming import getKernelFileBase

    def select(kernels):
        chosen, taken = [], collections.Counter()
        for kernel in sorted(kernels, key=lambda k: getKernelFileBase(False, k)):
            group = (Families.classify(kernel), Families.persistence(kernel))
            if taken[group] < perGroup:
                taken[group] += 1
                chosen.append(kernel)
        return chosen

    def emit(path, dumpDir):
        return emit_kernels_from_logic(path, canonical=False,
                                       global_overrides=_overrides(dumpDir, overrides),
                                       with_kernels=True, select=select)

    paths = sorted(glob.glob(os.path.join(directory, "**", "*.yaml"), recursive=True))[:maxFiles]
    entries = ((os.path.splitext(os.path.relpath(path, directory))[0].replace(os.sep, "--"), path)
               for path in paths)
    return _digestEntries(entries, emit, dumpRoot, tokens, "logic:" + os.path.abspath(directory))


def checkManifest(digest, manifest=MANIFEST, tokens=True):
    """What is wrong with a manifest digest: a kernel that failed to emit, that fell into a pair
    its entry does not expect, that wrote no token dump although `tokens` says the dump was on, or
    an entry with an expected pair and no kernel in it."""
    problems = []
    byEntry = collections.defaultdict(list)
    for kernel in digest["kernels"]:
        byEntry[kernel["entry"]].append(kernel)
    for entry in manifest:
        entryId = entryName(entry)
        found = set()
        for kernel in byEntry.get(entryId, []):
            pair = (kernel["family"], kernel["persistence"])
            found.add(pair)
            if kernel["err"]:
                problems.append("%s %s: emit failed with %s" % (entryId, kernel["kernel"], kernel["err"]))
            if pair not in entry.expect:
                problems.append("%s %s: %s/%s is not expected" % ((entryId, kernel["kernel"]) + pair))
            if tokens and kernel["tokens"] is None:
                problems.append("%s %s: no token dump" % (entryId, kernel["kernel"]))
        for pair in sorted(entry.expect - found):
            problems.append("%s: no %s/%s kernel" % ((entryId,) + pair))
    return problems


def compareDigests(before, after, asmOnly=False):
    """`[(what, entry, kernel)]` for every kernel that differs or did not emit: "failed" for an
    entry that failed as a whole (kernel "-") or a kernel that failed to emit in either digest,
    even the same way twice, "missing" and "new" for a kernel in one digest only, else each of
    "family", "persistence", "asm" and "tokens" that changed. `asmOnly` leaves the tokens out."""
    def index(digest):
        return {(k["entry"], k["kernel"]): k for k in digest["kernels"]}

    a, b = index(before), index(after)
    fields = ("family", "persistence", "asm") + (() if asmOnly else ("tokens",))
    failed = {failure["entry"] for digest in (before, after) for failure in digest.get("failures", ())}
    changes = [("failed", entry, "-") for entry in sorted(failed)]
    changes += [("missing",) + key for key in sorted(a.keys() - b.keys())]
    changes += [("new",) + key for key in sorted(b.keys() - a.keys())]
    for key in sorted(a.keys() & b.keys()):
        if a[key].get("err") or b[key].get("err"):
            changes.append(("failed",) + key)
            continue
        changes += [(field,) + key for field in fields if a[key].get(field) != b[key].get(field)]
    return changes


def _fold(name):
    return re.sub(r"\d+", "#", name)


def region(module):
    """`(outermost, innermost)` named module of a dump's module path, digits folded to #."""
    names = [name for name in module.split("/") if name != "-"]
    return (_fold(names[0]), _fold(names[-1])) if names else ("-", "-")


class Tally:
    """Instructions, of them LDS ones without a token, the kernels they occur in, and the token
    values they carry ("-" for none, "empty" for an empty list)."""

    def __init__(self):
        self.count, self.untokened, self.kernels, self.values = 0, 0, set(), set()

    def add(self, kernel, isLds, tokens):
        self.count += 1
        self.kernels.add(kernel)
        if tokens is None:
            self.untokened += int(isLds)
            self.values.add("-")
        elif tokens:
            self.values.update(str(t) for t in tokens)
        else:
            self.values.add("empty")

    def row(self):
        def order(value):
            return (0, int(value)) if value.isdigit() else (1, value)
        return [self.count, self.untokened, len(self.kernels),
                " ".join(sorted(self.values, key=order))]


def inventory(dumpRoot, digest):
    """Tallies of the dumped instructions under `dumpRoot`. "family" is keyed by (family, is
    LDS), "outer" by (outermost module, is LDS), "detail" by (outermost module, innermost module,
    class, is LDS)."""
    familyOf = {(k["entry"], k["kernel"]): k["family"] for k in digest["kernels"]}
    tallies = {name: collections.defaultdict(Tally) for name in ("family", "outer", "detail")}
    for path in sorted(glob.glob(os.path.join(dumpRoot, "*", "*" + DUMP_SUFFIX))):
        kernel = (os.path.basename(os.path.dirname(path)), os.path.basename(path)[:-len(DUMP_SUFFIX)])
        with open(path, encoding="utf-8") as dump:
            records = parseTokenDump(dump.read())
        for module, cls, isLds, tokens in records:
            outer, inner = region(module)
            for name, key in (("family", (familyOf.get(kernel, "?"), isLds)),
                              ("outer", (outer, isLds)), ("detail", (outer, inner, cls, isLds))):
                tallies[name][key].add(kernel, isLds, tokens)
    return tallies


def renderInventory(tallies):
    header = {"family": ("family",), "outer": ("outer module",),
              "detail": ("outer module", "inner module", "class")}
    lines = []
    for name in ("family", "outer", "detail"):
        columns = header[name] + ("LDS", "instructions", "untokened LDS", "kernels", "token values")
        lines += ["| %s |" % " | ".join(columns),
                  "| %s |" % " | ".join(["---"] * len(header[name]) + ["---", "---:", "---:", "---:", "---"])]
        for key, tally in sorted(tallies[name].items(), key=lambda kv: (-kv[1].count, kv[0])):
            *names, isLds = key
            lines.append("| %s |" % " | ".join(
                [str(n) for n in names] + ["yes" if isLds else "no"] + [str(v) for v in tally.row()]))
        lines.append("")
    return "\n".join(lines)


def renderSummary(digest):
    groups = collections.Counter((k["family"], k["persistence"]) for k in digest["kernels"])
    lines = ["%d kernels from %s" % (len(digest["kernels"]), digest["source"])]
    lines += ["  %-14s %-14s %d" % (family, persistence, count)
              for (family, persistence), count in sorted(groups.items())]
    lines += ["  failed: %s" % failure["entry"] for failure in digest["failures"]]
    return "\n".join(lines)


def tokenReasons(kernel):
    """Why memory tokens order the LDS accesses of `kernel`, empty when GIR does. A kernel GIR could
    own is on tokens because `StinkyTofuGirFrameOwnFamilies` leaves its family out, or because the
    mode is forced."""
    if Mode.girFrameMode(kernel) == Mode.OWN:
        return []
    if kernel.get("UseLoopModel"):
        return ["forced mode"]
    reasons = [reason for reason in Mode.ownershipBlockers(kernel)
               if reason != "family " + Families.OUT_OF_SCOPE]
    if bool(kernel.get("enableTDMA")) != bool(kernel.get("enableTDMB")):
        reasons.append("TDM on one of A and B")
    return reasons or ["family not listed"]


def owners(configs, limit=64, arch=ARCH, overrides=None):
    """The kernels of every problem of `configs`, at most `limit` per problem, with their family and
    `tokenReasons`. No kernel is emitted. A problem that derives no solution is listed under
    "failures"."""
    from config_harness import map_config_kernels

    kernels, failures = [], []
    for path in configs:
        for entry in configEntries(path, limit):
            try:
                found = map_config_kernels(
                    entry.config, lambda k: (Families.classify(k), tokenReasons(k)), limit=limit,
                    arch=arch, problem_index=entry.problem, global_overrides=overrides)
            except Exception as exc:  # noqa: BLE001 - one bad entry must not end the count
                failures.append({"entry": entryName(entry),
                                 "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            kernels += [{"entry": entryName(entry), "kernel": base, "family": family,
                         "tokens": reasons} for base, (family, reasons) in found]
    return {"kernels": kernels, "failures": failures}


def renderOwners(result):
    onTokens = [kernel for kernel in result["kernels"] if kernel["tokens"]]
    byGir = collections.Counter(k["family"] for k in result["kernels"] if not k["tokens"])
    byFamily = collections.Counter(k["family"] for k in onTokens)
    reasons = collections.Counter(reason for k in onTokens for reason in k["tokens"])
    alone = collections.Counter(k["tokens"][0] for k in onTokens if len(k["tokens"]) == 1)
    lines = ["%d kernels: GIR orders %d, tokens order %d"
             % (len(result["kernels"]), sum(byGir.values()), len(onTokens))]
    lines += ["  GIR     %-14s %d" % item for item in sorted(byGir.items())]
    lines += ["  tokens  %-14s %d" % item for item in sorted(byFamily.items())]
    lines += ["why on tokens (a kernel can have several reasons; alone: its only one)"]
    lines += ["  %-32s %6d  alone %d" % (reason, count, alone[reason])
              for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0]))]
    lines += ["  failed: %(entry)s: %(error)s" % failure for failure in result["failures"]]
    return "\n".join(lines)


def _emitFor(args, dumpRoot, tokens=True):
    overrides = dict(parseSetting(text) for text in args.set)
    if args.logic is not None:
        return digestLogic(args.logic, args.per_group, args.max_files, dumpRoot, tokens, overrides)
    if args.config:
        entries = tuple(entry for path in args.config for entry in configEntries(path))
        return digestManifest(entries, dumpRoot, tokens, overrides,
                              source="configs:" + ",".join(os.path.basename(p) for p in args.config),
                              arch=args.arch)
    if args.arch != ARCH:
        raise SystemExit("--arch applies to --config; the manifest is %s" % ARCH)
    return digestManifest(MANIFEST, dumpRoot, tokens, overrides)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("digest", "inventory"):
        command = commands.add_parser(name)
        command.add_argument("--logic", default=None, metavar="DIR",
                             help="sweep the logic files under DIR instead of the manifest")
        command.add_argument("--config", action="append", default=[], metavar="PATH",
                             help="digest every problem of this config instead of the manifest")
        command.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                             help="a globalParameters override for every emit")
        command.add_argument("--arch", default=ARCH,
                             help="the architecture --config kernels are emitted for")
        command.add_argument("--per-group", type=int, default=1,
                             help="kernels per (family, persistence) pair and logic file")
        command.add_argument("--max-files", type=int, default=None, help="logic files to sweep")
        command.add_argument("--dumps", default=None, help="keep the token dumps in this directory")
        command.add_argument("--out", default=None, help="write the digest here")
    commands.choices["digest"].add_argument("--no-tokens", action="store_true",
                                            help="emit with the token dump off")
    count = commands.add_parser("owners")
    count.add_argument("--config", action="append", required=True, metavar="PATH",
                       help="count the kernels of every problem of this config")
    count.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="a globalParameters override for every solution")
    count.add_argument("--arch", default=ARCH, help="the architecture to derive kernels for")
    count.add_argument("--limit", type=int, default=64, help="kernels per problem")
    count.add_argument("--out", default=None, help="write the kernels and their reasons here")
    compare = commands.add_parser("compare")
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument("--asm-only", action="store_true", help="ignore the token dumps")
    args = parser.parse_args(argv)

    if args.command == "compare":
        with open(args.before, encoding="utf-8") as a, open(args.after, encoding="utf-8") as b:
            changes = compareDigests(json.load(a), json.load(b), args.asm_only)
        for change in changes:
            print("%-11s %s %s" % change)
        print("%d kernels differ" % len({change[1:] for change in changes}))
        return 1 if changes else 0

    if args.command == "owners":
        result = owners(args.config, args.limit, args.arch,
                        dict(parseSetting(text) for text in args.set))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as out:
                json.dump(result, out, indent=1, sort_keys=True)
        print(renderOwners(result))
        return 0

    os.environ.setdefault("TENSILELITE_GIR_FRAME_CHECK", "1")
    with tempfile.TemporaryDirectory() as scratch:
        dumpRoot = args.dumps or scratch
        tokens = args.command == "inventory" or not args.no_tokens
        digest = _emitFor(args, dumpRoot, tokens)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as out:
                json.dump(digest, out, indent=1, sort_keys=True)
        print(renderSummary(digest))
        problems = checkManifest(digest, MANIFEST, tokens) \
            if args.logic is None and not args.config else []
        for problem in problems:
            print("error: " + problem)
        if args.command == "inventory":
            print(renderInventory(inventory(dumpRoot, digest)))
        return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
