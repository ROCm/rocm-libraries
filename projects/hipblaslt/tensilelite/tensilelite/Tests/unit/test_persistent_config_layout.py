# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Layout of the gfx1250 persistent configs under Tests/common/persistent/gfx1250.

Every config there sits under exactly one mode:

    data_parallel/   every persistent problem is DataParallel
    streamk/         every persistent problem is StreamK

so that ``-m data_parallel`` and ``-m streamk`` select by what a config runs. A
config that would fork over both modes is written as two files of the same name
instead, ``data_parallel/<name>.yaml`` and ``streamk/<name>.yaml``: a name that is in
both directories is such a pair, and ``_PAIRS`` lists them, so that deleting or renaming
one half fails here instead of quietly dropping that mode's coverage. The config loader
has no include mechanism, so nothing shares the parameters of a pair; the pair test below
is what keeps the two halves from drifting apart.

``Tests/common/streamk`` is where these configs used to be. It keeps the configs of the
other architectures, and a persistent config there must not run on gfx1250.

What "the same apart from the mode" means for a pair
-----------------------------------------------------
 - Everything outside ``BenchmarkProblems`` is equal.
 - With the ``TileProcessingStrategy`` selector removed, the problem size groups of
   one file are the size groups of the other, in the same order. One file may have
   size groups the other lacks (a StreamK-only fixup case, for example), but the
   file with fewer must not have one the other lacks, and a size group that is in
   both must be equal in both.
 - The same holds for the entries of a ``ForkParameters`` ``Groups`` group: one
   mode may support fewer of the alternatives, but an alternative is never changed.
"""

import json
from pathlib import Path

import pytest
import yaml

from persistent_config_modes import DATA_PARALLEL, STREAMK_STATIC, TESTS_DIR, persistent_strategies, problem_modes

pytestmark = pytest.mark.unit

_ROOT = TESTS_DIR / "common" / "persistent" / "gfx1250"
_MODE_DIRS = {"data_parallel": "DataParallel", "streamk": "StreamK"}
_MODE_KEY = "TileProcessingStrategy"
_FORMER_ROOT = TESTS_DIR / "common" / "streamk"

# The configs that have a DataParallel and a StreamK half.
_PAIRS = (
    "bf16_vector_epilogue.yaml",
    "bgemm_tdm_split_pap.yaml",
    "mxf4gemm_pap_prefetchgl2.yaml",
    "mxf4gemm_tdm_pap.yaml",
    "mxf4gemm_tdm_pap_ext.yaml",
    "mxf6b8gemm_tdm_pap.yaml",
    "mxf8b6gemm_tdm_pap.yaml",
    "mxf8f4gemm_tdm_pap.yaml",
    "mxf8gemm_pap_prefetchgl2.yaml",
    "mxf8gemm_tdm_pap.yaml",
    "mxf8gemm_tdm_split_pap.yaml",
    "paired_lds_pap.yaml",
    "paired_lds_tail.yaml",
    "sgemm_pap.yaml",
)


def _load(path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _relative(path):
    return path.relative_to(TESTS_DIR).as_posix()


def _runs_on_gfx1250(doc):
    """Whether the marks of a config leave it to run on gfx1250 or gfx1250-strict."""
    marks = (doc.get("TestParameters") or {}).get("marks") or []
    return not {"skip-gfx1250", "skip-gfx1250-strict"} <= set(marks)


def _key(value):
    return json.dumps(value, sort_keys=True)


def _embedding(short, long):
    """Indices in ``long`` of the elements of ``short``, in order, or None if it is not a subsequence."""
    indices, start = [], 0
    for item in short:
        try:
            start = long.index(item, start) + 1
        except ValueError:
            return None
        indices.append(start - 1)
    return indices


def _one_contains_the_other(a, b):
    return _embedding(a, b) is not None or _embedding(b, a) is not None


def _neutral_size_group(sizeGroup):
    """A size group without its mode: (everything but Groups alternatives, the alternatives)."""
    neutral, alternatives = {}, []
    for section, items in sizeGroup.items():
        if section not in ("BenchmarkCommonParameters", "ForkParameters") or not items:
            neutral[section] = items
            continue
        kept = []
        for item in items:
            if set(item) == {_MODE_KEY}:
                continue
            if "Groups" in item:
                for group in item["Groups"]:
                    alternatives.append([
                        _key({k: v for k, v in alternative.items() if k != _MODE_KEY})
                        for alternative in group])
                item = {k: (len(v) if k == "Groups" else v) for k, v in item.items()}
            kept.append(item)
        neutral[section] = kept
    return _key(neutral), alternatives


def _neutral_groups(doc):
    """Every size group of a config as (problem type and neutral size group, alternatives)."""
    groups = []
    for problem in doc["BenchmarkProblems"]:
        for sizeGroup in problem[1:]:
            neutral, alternatives = _neutral_size_group(sizeGroup)
            groups.append((_key(problem[0]) + neutral, alternatives))
    return groups


def pair_differences(dp_doc, sk_doc):
    """What differs between the two halves of a pair, other than the mode. Empty when nothing does."""
    differences = []
    for key in sorted((set(dp_doc) | set(sk_doc)) - {"BenchmarkProblems"}):
        if dp_doc.get(key) != sk_doc.get(key):
            differences.append("%s differs" % key)

    dp, sk = _neutral_groups(dp_doc), _neutral_groups(sk_doc)
    dp_keys, sk_keys = [g[0] for g in dp], [g[0] for g in sk]
    short, long = (dp, sk) if len(dp) <= len(sk) else (sk, dp)
    which = "DataParallel" if short is dp else "StreamK"
    embedding = _embedding([g[0] for g in short], [g[0] for g in long])
    if embedding is None:
        missing = [i for i, key in enumerate(g[0] for g in short) if key not in (dp_keys if short is sk else sk_keys)]
        differences.append(
            "size group(s) %s of the %s file (counting across problems, from 0) have no equal "
            "size group in the other file, or are in a different order" % (missing or "?", which))
        return differences
    for i, j in enumerate(embedding):
        for n, (a, b) in enumerate(zip(short[i][1], long[j][1])):
            if not _one_contains_the_other(a, b):
                differences.append(
                    "Groups group %d of size group %d of the %s file has alternatives that the "
                    "other file changes rather than omits" % (n, i, which))
    return differences


def test_every_config_sits_under_one_mode():
    """No config at the top level, and each mode directory holds only its own mode."""
    problems = ["%s: move it to data_parallel/ or streamk/, splitting it if it forks over both modes"
                % _relative(path) for path in sorted(_ROOT.glob("*.yaml"))]
    for directory, mode in _MODE_DIRS.items():
        files = sorted((_ROOT / directory).glob("*.yaml"))
        assert files, directory
        for path in files:
            strategies = persistent_strategies(_load(path))
            if strategies != {mode}:
                problems.append("%s: is under %s/ but generates %s" % (
                    _relative(path), directory, sorted(strategies) or "no persistent kernel"))
    unexpected = sorted(p.name for p in _ROOT.iterdir() if p.is_dir() and p.name not in _MODE_DIRS)
    if unexpected:
        problems.append("unexpected directories under %s: %s" % (_relative(_ROOT), unexpected))
    assert not problems, "\n".join(problems)


def test_no_gfx1250_config_in_the_former_directory():
    """A gfx1250 persistent config added under common/streamk would escape every check in this file."""
    docs = {path: _load(path) for path in sorted(_FORMER_ROOT.rglob("*.yaml"))}
    assert docs, _relative(_FORMER_ROOT)
    misplaced = [_relative(path) for path, doc in docs.items()
                 if _runs_on_gfx1250(doc) and persistent_strategies(doc)]
    assert not misplaced, "move to data_parallel/ or streamk/ under %s, or skip gfx1250: %s" % (
        _relative(_ROOT), misplaced)


def test_pairs_are_the_listed_ones():
    """Both halves of every listed pair exist, and every pair is listed."""
    dp, sk = ({path.name for path in (_ROOT / directory).glob("*.yaml")} for directory in _MODE_DIRS)
    missing = ["%s/%s" % (directory, name) for directory, names in zip(_MODE_DIRS, (dp, sk))
               for name in _PAIRS if name not in names]
    assert not missing, "a pair has lost a half: %s" % missing
    unlisted = sorted((dp & sk) - set(_PAIRS))
    assert not unlisted, "add to _PAIRS: %s" % unlisted


@pytest.mark.parametrize("name", _PAIRS, ids=lambda name: name[:-len(".yaml")])
def test_pair_differs_only_in_mode(name):
    dp_path, sk_path = _ROOT / "data_parallel" / name, _ROOT / "streamk" / name
    differences = pair_differences(_load(dp_path), _load(sk_path))
    assert not differences, (
        "%s and %s must stay the same apart from the mode; make the change in both files:\n  %s"
        % (_relative(dp_path), _relative(sk_path), "\n  ".join(differences)))


def _pair(dp_forks, sk_forks, dp_extra=(), sk_extra=(), **dp_global):
    def doc(mode, forks, extra, glob):
        groups = [{"ForkParameters": [{_MODE_KEY: [mode]}] + list(f)} for f in list(forks) + list(extra)]
        return {"GlobalParameters": dict({"Architecture": "gfx1250"}, **glob),
                "BenchmarkProblems": [[{"OperationType": "GEMM"}] + groups]}
    return doc("DataParallel", dp_forks, dp_extra, dp_global), doc("StreamK", sk_forks, sk_extra, {})


def test_pair_comparison_reports_drift():
    """The comparison accepts what a pair may differ in and reports everything else."""
    base = [[{"DepthU": [64]}], [{"DepthU": [128]}]]
    assert pair_differences(*_pair(base, base)) == []
    # One mode may have a size group the other lacks ...
    assert pair_differences(*_pair(base, base, sk_extra=[[{"StreamKFixupTreeReduction": [1]}]])) == []
    assert pair_differences(*_pair(base, base[:1])) == []
    # ... but a shared size group may not change, in either file,
    assert pair_differences(*_pair(base, [[{"DepthU": [64]}], [{"DepthU": [256]}]]))
    assert pair_differences(*_pair([[{"DepthU": [64]}, {"HalfPLR": [1]}], base[1]], base))
    # nor may the order, nor anything outside BenchmarkProblems.
    assert pair_differences(*_pair(base, base[::-1]))
    assert pair_differences(*_pair(base, base, NumElementsToValidate=0)) == ["GlobalParameters differs"]

    def grouped(mode, alternatives):
        return [[{"Groups": [[dict({_MODE_KEY: mode}, **a) for a in alternatives]]}]]
    a, b, c = {"HalfPLR": 0}, {"HalfPLR": 2}, {"HalfPLR": 3}
    dp_doc, sk_doc = _pair(grouped("DataParallel", [a, b]), grouped("StreamK", [a]))
    assert pair_differences(dp_doc, sk_doc) == []
    dp_doc, sk_doc = _pair(grouped("DataParallel", [a, b]), grouped("StreamK", [a, c]))
    assert pair_differences(dp_doc, sk_doc)


def test_mode_selectors_follow_the_generator():
    """The modes of a problem, for each spelling the configs use."""
    def modes(*parameterSections):
        return problem_modes([{"OperationType": "GEMM"}, *parameterSections])

    assert modes({"ForkParameters": [{"GlobalSplitU": [1]}]}) == {("None", "StaticGrid")}
    assert modes({"ForkParameters": [{"StreamK": [3]}, {"StreamKForceDPOnly": [1]}]}) == {DATA_PARALLEL}
    assert modes({"ForkParameters": [{"StreamK": [0, 3, 4, 5]}]}) == {
        ("None", "StaticGrid"), STREAMK_STATIC,
        ("StreamK", "DynamicWorkQueue"), ("StreamK", "Hybrid")}
    assert modes({"BenchmarkCommonParameters": [{"TileProcessingStrategy": ["StreamK"]}],
                  "ForkParameters": [{"WorkAssignment": ["Hybrid"]}]}) == {("StreamK", "Hybrid")}
    # DataParallel has no DynamicWorkQueue form, so the fork yields three modes, not four.
    assert modes({"ForkParameters": [
        {"TileProcessingStrategy": ["DataParallel", "StreamK"]},
        {"WorkAssignment": ["StaticGrid", "DynamicWorkQueue"]}]}) == {
            DATA_PARALLEL, STREAMK_STATIC, ("StreamK", "DynamicWorkQueue")}
    # The entries of a group are alternatives; the keys of one entry are set together.
    assert modes({"ForkParameters": [{"Groups": [[
        {"GlobalSplitU": [1]},
        {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid"},
        {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"}]]}]}) == {
            ("None", "StaticGrid"), DATA_PARALLEL, ("StreamK", "DynamicWorkQueue")}

    # Each size group of a problem has its own parameters.
    assert modes({"ForkParameters": [{"TileProcessingStrategy": ["StreamK", "DataParallel"]}]},
                 {"ForkParameters": [{"TileProcessingStrategy": ["StreamK"]},
                                     {"WorkAssignment": ["Hybrid"]}]}) == {
                     DATA_PARALLEL, STREAMK_STATIC, ("StreamK", "Hybrid")}

    with pytest.raises(AssertionError, match="extend selector_choices"):
        modes({"BenchmarkJoinParameters": [{"StreamK": [3]}]})
