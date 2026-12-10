################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

"""Pytest-specific test configuration helpers.

For artifact compression/extraction utilities (no pytest dependency),
see artifact_helpers.py.
"""

import math
import os
import re

import pytest
import yaml

from tensilelite.Common.DataType import DataType

_TESTS_ROOT_DIR = os.path.dirname(os.path.dirname(__file__))

# The architectures the functional model stands in for. Both spellings are
# listed rather than derived from one another: a stepping is its own
# architecture here, exactly as it is everywhere else.
FFM_EMULATED_ARCHS = ("gfx1250", "gfx1250-strict")

# Safe either way; bandit's B506 check only recognises the SafeLoader/CSafeLoader spelling,
# so the call sites using this name carry a bare nosec marker. Never spell that marker out
# with its leading hash here, or bandit parses this comment too (SEC-00404).
try:
    DEFAULT_YAML_LOADER = yaml.CSafeLoader
except AttributeError:
    DEFAULT_YAML_LOADER = yaml.SafeLoader

_CONFIG_WEIGHT_CACHE = {}


def estimateConfigWeightFromDoc(doc) -> float:
    """Estimate relative build/run work for a TensileLite config YAML document.

    Sums ``2.0 + sqrt(fork_product)`` across each ``BenchmarkProblems`` group:
    the constant reflects fixed per-group overhead (setup, helper compile, link,
    library write), and ``sqrt`` dampens large fork spaces that prune heavily
    during derivation.
    """
    if not isinstance(doc, dict):
        return 0.0
    bps = doc.get("BenchmarkProblems") or []
    if not isinstance(bps, list):
        return 0.0
    weight = 0.0
    for bp in bps:
        if not isinstance(bp, list) or len(bp) < 2:
            continue
        params = bp[1] if isinstance(bp[1], dict) else {}
        prod = 1
        for sec in ("ForkParameters", "BenchmarkForkParameters"):
            entries = params.get(sec) or []
            if not isinstance(entries, list):
                continue
            for item in entries:
                if isinstance(item, dict):
                    for vals in item.values():
                        if isinstance(vals, list) and len(vals) > 1:
                            prod *= len(vals)
        weight += 2.0 + math.sqrt(prod)
    return weight


def estimateConfigWeight(filepath) -> float:
    """Return cached static work weight for a TensileLite YAML config path."""
    key = os.path.abspath(str(filepath))
    cached = _CONFIG_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with open(key) as f:
            doc = yaml.load(f, DEFAULT_YAML_LOADER)  # nosec B506
    except (OSError, yaml.YAMLError):
        return 0.0
    weight = estimateConfigWeightFromDoc(doc)
    _CONFIG_WEIGHT_CACHE[key] = weight
    return weight


def orderItemsForScheduling(items, weightFn, numWorkers: int, dist: str = "load"):
    """Order collected items Longest-Processing-Time-first for pytest / xdist.

    For ``--dist=worksteal`` with ``numWorkers > 1``, xdist initially cuts the
    collected list into ``numWorkers`` contiguous slices of sizes
    ``remaining // (numWorkers - i)`` and steals from the *back* of busy queues.
    We therefore distribute heaviest items greedily across those exact slice
    capacities with each slice ordered descending (heaviest at front, lightest
    at back where work stealing pulls from). For ``--dist=load`` or single-worker
    runs, plain descending order is returned.
    """
    if len(items) <= 1:
        return list(items)
    weighted = [
        (float(weightFn(item)), getattr(item, "nodeid", str(item)), item)
        for item in items
    ]
    weighted.sort(key=lambda entry: (-entry[0], entry[1]))
    if dist != "worksteal" or numWorkers <= 1:
        return [entry[2] for entry in weighted]

    numBuckets = min(numWorkers, len(weighted))
    rem = len(weighted)
    caps = []
    for i in range(numBuckets):
        cap = rem // (numBuckets - i)
        caps.append(cap)
        rem -= cap

    buckets = [[] for _ in range(numBuckets)]
    loads = [0.0] * numBuckets
    for weight, _, item in weighted:
        idx = min(
            (i for i in range(numBuckets) if len(buckets[i]) < caps[i]),
            key=lambda i: (loads[i], len(buckets[i]), i),
        )
        buckets[idx].append(item)
        loads[idx] += weight

    ordered = []
    for bucket in buckets:
        ordered.extend(bucket)
    return ordered

def get_rocm_version_or_none():
    """Gets the ROCm version from the version file."""
    try:
        rocmpath = os.environ.get("ROCM_PATH", "/opt/rocm")
        version_file_path = os.path.join(rocmpath, ".info/version")

        with open(version_file_path, 'r') as f:
            version_string = f.readline().strip()
            return version_string
    except (FileNotFoundError, IOError):
        return None


def walkDict(root, path=""):
    """
    Recursively walks a structure which may consist of dictionaries, lists,
    and other objects. Yields (object, path) for each object in the
    structure.
    """
    yield root, path
    if isinstance(root, dict):
        for key, value in root.items():
            keypath = key
            if path != "":
                keypath = path + "." + str(keypath)
            yield from walkDict(value, keypath)
    elif isinstance(root, list):
        for i, obj in enumerate(root):
            keypath = str(i)
            if path != "":
                keypath = path + "." + keypath
            yield from walkDict(obj, keypath)


def markNamed(name):
    """
    Gets a mark by a name contained in a variable.
    """
    return getattr(pytest.mark, name)


def configMarks(filepath, rootDir, availableArchs, deviceTags=()):
    """
    Returns a list of marks to add to a particular YAML config path.  Currently gets a mark for:

     - Root directory name.  This separates tests into pre_checkin, nightly, etc.
     - Expected failures. Include 'xfail' in the name of the YAML file.
     - Anything in yaml["TestParameters"]["marks"]
     - Architecture from GlobalParameters.Architecture (e.g. gfx1250)
     - skip-<deviceTag> (e.g. skip-mi300a) when the machine has that device. This is for
       a product that shares its gfx architecture with others, so skip-<arch> would also
       skip the tests where they pass. See gpu_detection.get_available_device_tags.
     - Architecture from filename (e.g. bf16_gfx1250.yaml -> gfx1250)
     - validate / validateAll - whether the test validates (all?) results.
     - Data type(s) used in the YAML
     - Problem type(s) used in the YAML
     - Kernel language(s) used in the YAML
     - world, with every world the YAML's problems use
    """
    relpath = os.path.relpath(filepath, rootDir)
    components = relpath.split(os.path.sep)

    # First part of directory - nightly, pre-checkin, etc.
    # Skip underscore-prefixed path components (e.g. characterization's _codegen
    # fixture dir): pytest rejects marks starting with "_", and such dirs hold
    # library logic YAMLs that are filtered out below by the not-dict guard anyway.
    marks = list([markNamed(c) for c in components[:-1] if not c.startswith("_")])

    if 'xfail' in relpath or 'wip' in relpath:
        marks.append(pytest.mark.xfail)
    if 'disabled' in relpath:
        marks.append(pytest.mark.skip)

    try:
        with open(filepath) as f:
            doc = yaml.load(f, DEFAULT_YAML_LOADER)  # nosec B506
    except yaml.parser.ParserError:
        marks.append(pytest.mark.syntax_error)
        return marks

    # A TensileLite config is a mapping with BenchmarkProblems. Top-level
    # sequences are library logic YAMLs, and mappings with neither
    # BenchmarkProblems nor GlobalParameters are unit-test data; both are
    # skipped. A mapping that has GlobalParameters but no BenchmarkProblems
    # is a config whose key is missing or misspelled, so it must not vanish.
    if not isinstance(doc, dict):
        return None
    if "BenchmarkProblems" not in doc:
        if "GlobalParameters" in doc:
            raise ValueError(
                "%s: mapping has GlobalParameters but no BenchmarkProblems"
                % filepath)
        return None

    _CONFIG_WEIGHT_CACHE[os.path.abspath(filepath)] = estimateConfigWeightFromDoc(doc)

    if "TestParameters" in doc:
        if "marks" in doc["TestParameters"]:
            marks += [markNamed(m) for m in doc["TestParameters"]["marks"]]

    arch_val = doc.get("GlobalParameters", {}).get("Architecture")
    if arch_val and markNamed(arch_val) not in marks:
        marks.append(markNamed(arch_val))

    # The stepping suffix is part of the name it marks: without it
    # ``tdm_gfx1250-strict.yaml`` would mark itself gfx1250 and claim to be a
    # config for the architecture it exists to stay off of.
    arch_in_name = re.search(r'(gfx\d+(?:-strict)?)', components[-1])
    if arch_in_name and markNamed(arch_in_name.group(1)) not in marks:
        marks.append(markNamed(arch_in_name.group(1)))

    # Architecture specific xfail marks
    under_ffm = bool(os.environ.get("HSA_MODEL_MEMFILE"))
    for arch in availableArchs:
        ArchFail = "xfail-%s" % arch
        if markNamed(ArchFail) in marks:
            # xfail-<arch> encodes a real-hardware expectation. Under FFM the config
            # often passes (no CheckASMCodeSize / emulated exec), which xfail_strict
            # would turn into an XPASS failure. Skip the arch-xfail under FFM; a config
            # that ALSO fails under emulation carries ffm_fail (handled below).
            if not under_ffm:
                marks.append(pytest.mark.xfail)
        ArchSkip = "skip-%s" % arch
        if markNamed(ArchSkip) in marks:
            marks.append(pytest.mark.skip)

    # Device-specific skip, for a known bug on one product of an architecture (e.g.
    # skip-mi300a). It is a skip, not an xfail: such a bug can be a hang, which xfail
    # would still run, and xfail_strict would fail the run if it started passing.
    for tag in deviceTags:
        if markNamed("skip-%s" % tag) in marks:
            marks.append(pytest.mark.skip(reason="Known bug on %s; see the ROCM ticket in the YAML" % tag))

    # FFM-specific xfail: a config marked ``ffm_fail`` passes on real HW but
    # fails under FFM emulation only. Turn it into an xfail only when running 
    # under FFM — keyed on the emulator's HSA_MODEL_MEMFILE backing plus the 
    # arches the model stands in for — so it never fires on HW or on other 
    # emulators/arches, where the test must still run.
    if (
        os.environ.get("HSA_MODEL_MEMFILE")
        and any(a in FFM_EMULATED_ARCHS for a in availableArchs)
        and markNamed("ffm_fail") in marks
    ):
        marks.append(pytest.mark.xfail)

    validate = True
    validateAll = False
    try:
        if doc["GlobalParameters"]['NumElementsToValidate'] == 0:
            validate = False
        if doc["GlobalParameters"]['NumElementsToValidate'] == -1:
            validateAll = True
    except KeyError:
        pass

    if validate:
        marks.append(pytest.mark.validate)
    if validateAll:
        marks.append(pytest.mark.validateAll)

    dataTypes = set([problem[0]["DataType"] for problem in doc["BenchmarkProblems"]])
    operationTypes = set([problem[0]["OperationType"] for problem in doc["BenchmarkProblems"]])

    languages = set()
    worlds = set()
    for obj, path in walkDict(doc):
        if "KernelLanguage" in path and isinstance(obj, str):
            languages.add(obj)
        if path.endswith(".world"):
            worlds.add(obj)

    for l in languages:
        marks.append(markNamed(l))

    if worlds:
        marks.append(pytest.mark.world(*sorted(worlds)))

    for dt in dataTypes:
        dataType = DataType(dt)
        marks.append(markNamed(dataType.toName()))

    for operationType in operationTypes:
        marks.append(markNamed(operationType))

    return marks

def findAvailableArchs(gpu_targets=None):
    """Detect available GPU architectures, or use an explicit override.

    Args:
        gpu_targets: Semicolon-separated GPU targets (e.g. "gfx942").
            When provided, skips hardware detection entirely.

    Returns:
        List of architecture strings (e.g. ["gfx942"]).
    """
    if gpu_targets:
        # Names pass through whole. Stripping a trailing `vN` once mapped the
        # retired gfx1250v0 onto gfx1250, the other stepping, inverting every
        # stepping-specific mark; left intact it is rejected as unknown instead.
        return [t.strip() for t in gpu_targets.split(";") if t.strip()]

    from gpu_detection import get_available_archs
    return get_available_archs()


def findDeviceTags():
    """Detect device tags (e.g. ["mi300a"]) for the GPUs on this machine.

    TENSILE_TEST_DEVICE_TAGS (semicolon-separated) replaces detection.
    """
    from gpu_detection import get_available_device_tags
    return get_available_device_tags()


def findConfigs(rootDir=None, availableArchs=None, deviceTags=None, splitWorlds=True):
    """
    Walks rootDir (defaults to trying to find tensilelite/Tests) and returns a
    list of test parameters, one for each YAML file.

    Args:
        rootDir: Directory to walk for YAML configs. Defaults to tensilelite/Tests.
        availableArchs: Pre-resolved list of GPU architectures.
            When None, calls findAvailableArchs() to auto-detect.
        deviceTags: Pre-resolved list of device tags (e.g. ["mi300a"]).
            When None, calls findDeviceTags() to auto-detect.
        splitWorlds: Return one parameter per world for a YAML whose
            problems use several worlds, each marked with that world alone.
    """
    if rootDir is None:
        rootDir = _TESTS_ROOT_DIR
        printRoot = os.path.dirname(os.path.dirname(rootDir))
    else:
        printRoot = rootDir

    if availableArchs is None:
        availableArchs = findAvailableArchs()
    if deviceTags is None:
        deviceTags = findDeviceTags()
    globalParamArchsStr = ';'.join(availableArchs)
    os.environ["PyTestBuildArchNames"] = globalParamArchsStr

    rocm_version = get_rocm_version_or_none()

    params = []
    for (dirpath, dirnames, filenames) in os.walk(rootDir):
        for filename in filenames:
            # Conditionally skip icache_flush.yaml on rocm 7.1 due to ROCm bug.
            if filename == "icache_flush.yaml" and rocm_version and rocm_version.startswith("7.1"):
                print(f"INFO: Skipping '{filename}' on ROCm {rocm_version}.")
                continue

            # Skip build client script
            if filename == "build_client.yaml":
                continue
            # filter out yamls in logic_yaml since they are not meant for run.py
            elif filename.endswith('.yaml') and "logic_yaml" not in dirpath:
                filepath = os.path.join(rootDir, dirpath, filename)
                if not "test_data" in filepath:
                    marks = configMarks(filepath, rootDir, availableArchs, deviceTags)
                    if marks is None:
                        # Not a TensileLite config (e.g. a library logic YAML); skip.
                        continue

                    # Conditionally xfail icache_flush.yaml on rocm 7.1 due to ROCm bug.
                    if filename == "icache_flush.yaml" and rocm_version and rocm_version.startswith("7.1"):
                        reason = "Test is expected to fail on ROCm 7.1 due to a known bug."
                        marks.append(pytest.mark.xfail(reason=reason, strict=True))

                    relpath = os.path.relpath(filepath, printRoot)
                    world = next((m for m in marks if m.name == "world"), None)
                    if world is None or not splitWorlds:
                        params.append(pytest.param(filepath, marks=marks, id=relpath))
                        continue
                    others = [m for m in marks if m is not world]
                    for w in world.args:
                        params.append(pytest.param(filepath,
                                                   marks=others + [pytest.mark.world(w)],
                                                   id=f"{relpath}-world{w}"))
    return params
