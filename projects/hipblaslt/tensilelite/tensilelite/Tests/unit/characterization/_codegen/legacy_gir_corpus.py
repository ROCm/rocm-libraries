#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx1250 kernels written without the loop model, as a corpus for the token-to-contract
migration.

Each step of the migration must leave the kernels it has not handed over unchanged, and change
nothing but the token stream of those it has. `digest` emits every kernel of `MANIFEST` with the
memory-token dump on and records a sha256 of its canonical assembly and of its token dump, with
its main-loop family; `compare` names every kernel whose assembly, tokens or family differ between
two digests and exits 1 if there is one. `inventory` tallies the token stream by family and by
region: which instructions carry which tokens, and which LDS instructions carry none, which the
frame recorder has to cover although the token code never did. `--logic DIR` runs `digest` or
`inventory` over the logic files under DIR instead of `MANIFEST`, such as hipBLASLt's gfx1250
production logic. That tree is retuned all the time, so it is named on the command line only: no
characterization source builds a path into it. `--config PATH` digests every problem of another
config instead, such as the UseLoopModel ones, for `--arch` (gfx1250 by default), and
`--set KEY=VALUE` overrides a global parameter for every emit, such as the GIR frame mode. Every
emit runs with the GIR frame recorder's storage check on, unless `TENSILELITE_GIR_FRAME_CHECK`
is set to something other than 1.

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
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_UNIT = os.path.dirname(os.path.dirname(_HERE))
_TESTS = os.path.dirname(_UNIT)
_PROJECT = os.path.dirname(os.path.dirname(_TESTS))
for _path in (_PROJECT, _TESTS, _UNIT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tensilelite.Components.GirFrame import Families  # noqa: E402
from tensilelite.Components.GirFrame.TokenDump import DUMP_SUFFIX, parseTokenDump  # noqa: E402

FORMAT = "legacy-gir-corpus-digest/1"
ARCH = "gfx1250"

_COMMON = "tensilelite/Tests/common/gemm/gfx12/"
_STREAMK = "tensilelite/Tests/common/streamk/gfx1250/core/"
_DESIGNED = os.path.join(_HERE, "data", "test_data", "_designed", ARCH)
CORPUS_CONFIG = os.path.join(_DESIGNED, "legacy_gir_corpus.yaml")

Entry = collections.namedtuple("Entry", "config problem limit expect overrides", defaults=(None,))

_NONE, _DP, _SK = Families.NOT_PERSISTENT, Families.DATA_PARALLEL, Families.STREAM_K

#: A legacy kernel keeps TDMPlusLdsBuf's third LDS buffer only when GIR owns or observes it
#: (`Mode.keepsLegacyTripleBuffer`), so the tdm3 entries emit in Observe.
_OBSERVE = {"StinkyTofuGirFrameMode": "observe"}

#: `(config, problem index, kernel limit, the (family, persistence) pairs of its kernels, the
#: global overrides it emits with)`. The shipped configs give the common shapes; `CORPUS_CONFIG`
#: adds the production shape, persistent StreamK at PGR2, the families no shipped config reaches in
#: its first fork permutations, and a kernel without TDM, whose token writes move to the recorder
#: although it is in no family. tdm2_pgr1 comes with one and four waves and PGR0, tdm2_pgr2 with
#: fp32, and tdm3 with MX; tdm2_pap with both tile loops, PGR1, MX, two waves and
#: PrefetchLocalRead 0 with PrefetchGL2; tdm2_eps with another data type and the StreamK tile loop.
#: Without the loop model TDMPlusLdsBuf -1 resolves to off, so only TDMPlusLdsBuf 1 gives a tdm3
#: kernel.
MANIFEST = (
    Entry(_COMMON + "bf16_gfx1250.yaml", 0, 3, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "f8f8s_gfx1250.yaml", 0, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "mxf8_gfx1250.yaml", 0, 1, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "tdm_store_gfx1250.yaml", 0, 4, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "decouple_pgr_tdm_fuse_gfx1250.yaml", 0, 2,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "segment_b_rotate_mx_scale_gfx1250.yaml", 0, 2, {(Families.TDM2_PGR1, _NONE)}),
    Entry(os.path.join(_DESIGNED, "streamk.yaml"), 0, 1, {(Families.TDM2_PGR1, _SK)}),
    Entry(os.path.join(_DESIGNED, "streamk_pap_cluster_multicast.yaml"), 0, 4,
          {(Families.TDM2_PAP, _DP)}),
    Entry(os.path.join(_DESIGNED, "streamk_tdm_prefetchgl2.yaml"), 0, 4, {(Families.TDM2_PAP, _SK)}),
    Entry(CORPUS_CONFIG, 0, 2, {(Families.TDM2_PGR2, _SK)}),
    Entry(CORPUS_CONFIG, 1, 1, {(Families.TDM2_PAP, _SK)}),
    Entry(CORPUS_CONFIG, 2, 1, {(Families.TDM3, _SK)}, _OBSERVE),
    Entry(CORPUS_CONFIG, 3, 1, {(Families.DCP, _NONE)}),
    Entry(CORPUS_CONFIG, 4, 1, {(Families.TDM2_EPS, _NONE)}),
    Entry(CORPUS_CONFIG, 5, 1, {(Families.OUT_OF_SCOPE, _NONE)}),
    Entry(_COMMON + "tdmpluslds_tdm_gfx1250.yaml", 0, 8,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "tdm_advanced.yaml", 3, 2, {(Families.TDM2_PGR2, _NONE)}),
    Entry(_COMMON + "cgemm_gfx1250.yaml", 0, 4,
          {(Families.TDM2_PGR1, _NONE), (Families.TDM2_PGR2, _NONE)}),
    Entry(CORPUS_CONFIG, 6, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
    Entry(_STREAMK + "sk_mxf8gemm_tdm_split_pap.yaml", 0, 8,
          {(Families.TDM2_PAP, _DP), (Families.TDM2_PAP, _SK)}),
    Entry(_STREAMK + "sk_mxf8gemm_tdm_split_pap.yaml", 1, 2, {(Families.TDM2_PAP, _SK)}),
    Entry(_STREAMK + "sk_sgemm_pap.yaml", 1, 4, {(Families.TDM2_PAP, _SK)}),
    Entry(CORPUS_CONFIG, 7, 1, {(Families.TDM2_PAP, _SK)}),
    Entry(_COMMON + "stinky_sia4_gfx1250-strict.yaml", 1, 2, {(Families.TDM2_EPS, _NONE)}),
    Entry(CORPUS_CONFIG, 8, 1, {(Families.TDM2_EPS, _SK)}),
    Entry(CORPUS_CONFIG, 9, 1, {(Families.TDM3, _NONE)}, _OBSERVE),
)


def entryName(entry):
    return "%s-%d" % (os.path.splitext(os.path.basename(entry.config))[0], entry.problem)


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_LABEL_WORD = re.compile(r"\blabel_\w+")
_LABEL_SEGMENT16 = re.compile(r"(?<=_)[A-Za-z0-9]{16}(?=_|$)")


def canonicalLabels(text):
    """`text` with every 16-character segment of a label name renamed by first appearance.
    StinkyTofu's cluster barrier pass ends the labels it makes with 16 random letters, of both
    cases, and digits."""
    mapping = {}

    def segment(match):
        return mapping.setdefault(match.group(0), "RND%d" % len(mapping))

    return _LABEL_WORD.sub(lambda word: _LABEL_SEGMENT16.sub(segment, word.group(0)), text)


def canonicalAsm(text):
    """`text`, an emitted kernel, as the digest hashes it: `canonicalLabels`, then the harness's
    `canonicalize_asm`. Labels go first: `canonicalize_asm` renames on its own a 16-character
    segment of upper-case letters and digits, which a random one now and then is, and that would
    shift the numbering of every later label."""
    from codegen_harness import canonicalize_asm
    return canonicalize_asm(canonicalLabels(text))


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


def digestManifest(manifest=MANIFEST, dumpRoot=None, tokens=True, overrides=None,
                   source="manifest", arch=ARCH):
    """Emit `manifest` for `arch` and digest every kernel. The token dumps go under `dumpRoot`, one
    directory per entry, or to a scratch directory; `tokens=False` emits with the dump off.
    `overrides` sets further `globalParameters` entries for every emit, over an entry's own. An
    entry that fails to emit is listed under "failures"."""
    from config_harness import emit_kernels_from_config

    kernels, failures = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for entry in manifest:
            entryId = entryName(entry)
            dumpDir = os.path.join(dumpRoot or scratch, entryId) if tokens else None
            try:
                settings = {**(entry.overrides or {}), **(overrides or {})}
                results = emit_kernels_from_config(entry.config, limit=entry.limit, arch=arch,
                                                   canonical=False, problem_index=entry.problem,
                                                   global_overrides=_overrides(dumpDir, settings),
                                                   with_kernels=True)
            except Exception as exc:  # noqa: BLE001 - one bad entry must not end the digest
                failures.append({"entry": entryId, "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            kernels += [_kernelRecord(entryId, base, src, err, kernel, dumpDir)
                        for base, src, err, kernel in results]
    return _digest(source, kernels, failures)


def digestLogic(directory, perGroup=1, maxFiles=None, dumpRoot=None, tokens=True, overrides=None):
    """Emit, from every logic file under `directory`, the first `perGroup` kernels by name of each
    (family, persistence) pair in it, and digest them. A file that fails to emit is listed under
    "failures" and the sweep goes on."""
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

    paths = sorted(glob.glob(os.path.join(directory, "**", "*.yaml"), recursive=True))
    kernels, failures = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for path in paths[:maxFiles]:
            entryId = os.path.splitext(os.path.relpath(path, directory))[0].replace(os.sep, "--")
            dumpDir = os.path.join(dumpRoot or scratch, entryId) if tokens else None
            try:
                results = emit_kernels_from_logic(path, canonical=False,
                                                  global_overrides=_overrides(dumpDir, overrides),
                                                  with_kernels=True, select=select)
            except Exception as exc:  # noqa: BLE001 - one bad file must not end the sweep
                failures.append({"entry": entryId, "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            kernels += [_kernelRecord(entryId, base, src, err, kernel, dumpDir)
                        for base, src, err, kernel in results]
    return _digest("logic:" + os.path.abspath(directory), kernels, failures)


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
    """`[(what, entry, kernel)]` for every kernel that differs: "missing" and "new" for a kernel
    in one digest only, else each of "err", "family", "persistence", "asm" and "tokens" that
    changed. `asmOnly` leaves the tokens out."""
    def index(digest):
        return {(k["entry"], k["kernel"]): k for k in digest["kernels"]}

    a, b = index(before), index(after)
    fields = ("err", "family", "persistence", "asm") + (() if asmOnly else ("tokens",))
    changes = [("missing",) + key for key in sorted(a.keys() - b.keys())]
    changes += [("new",) + key for key in sorted(b.keys() - a.keys())]
    for key in sorted(a.keys() & b.keys()):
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

    os.environ.setdefault("TENSILELITE_GIR_FRAME_CHECK", "1")
    with tempfile.TemporaryDirectory() as scratch:
        dumpRoot = args.dumps or scratch
        tokens = args.command == "inventory" or not args.no_tokens
        digest = _emitFor(args, dumpRoot, tokens)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as out:
                json.dump(digest, out, indent=1, sort_keys=True)
        print(renderSummary(digest))
        if args.logic is None and not args.config:
            for problem in checkManifest(digest, tokens=tokens):
                print("warning: " + problem)
        if args.command == "inventory":
            print(renderInventory(inventory(dumpRoot, digest)))
        return 0


if __name__ == "__main__":
    sys.exit(main())
