# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Index the shipped logic files by problem type, and collect the kernels of one problem type.

Indexing reads only the header of each file. The solutions are read for the files that match a
request. A kernel is a candidate only if the generator checked it when it was tuned, so
handwritten kernels, ``NoReject`` solutions and solutions stored ``Valid: false`` stay out.
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import re
import stat
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from .spec import TYPE_CHARS, TYPE_CODES

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / (
    "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
)
LIBRARY_DIRS = (
    "Equality",
    "GridBased",
    "Origami",
    "Range",
    "FreeSize",
    "StreamK",
    "Experimental",
    "HighDensityMesh",
)
# Bounds on one scan. The shipped tree holds about 3,500 files of at most 60 MB.
MAX_FILES = 50000
MAX_FILE_BYTES = 512 << 20
# The header ends at the first of these markers, where the solutions start.
_DICT_END = re.compile(r"^(?:DefaultSolution|Solutions):", re.M)
_LIST_END = re.compile(r"^- - ", re.M)
_TAIL_TYPE = re.compile(r"(?:^LibraryType:\s*|^- )(\w+)\s*$")
_TOP_KEY = re.compile(r"^([A-Za-z_]\w*):")
_HEADER_KEYS = ("ArchitectureName", "CUCount", "ProblemType", "LibraryType")
_INDEX_LOCK = threading.Lock()
# TensileLite keeps process-wide state (its type-mismatch collector, global parameters) and the
# advisor redirects stdout around it, so every use of the generator takes this lock.
_GENERATOR_LOCK = threading.RLock()
_INDEX = {}
_ROOT_LOCKS = {}


def logic_root(root=None):
    """The logic tree, from the argument, ``KINTSUGI_LOGIC_ROOT`` or the source checkout."""
    path = Path(root or os.environ.get("KINTSUGI_LOGIC_ROOT") or DEFAULT_ROOT)
    if not path.is_dir():
        raise ValueError(
            f"No logic tree at {path}. Pass logic_root, or set KINTSUGI_LOGIC_ROOT to a directory "
            "of TensileLite logic YAML (projects/hipblaslt/library/src/amd_detail/rocblaslt/src/"
            "Tensile/Logic/asm_full in a source checkout)."
        )
    return path.resolve()


def load_yaml(data):
    import yaml

    if hasattr(yaml, "CSafeLoader"):
        return yaml.load(data, Loader=yaml.CSafeLoader)
    return yaml.safe_load(data)


@dataclass(frozen=True)
class LogicEntry:
    """One logic file's header and its place in the tree."""

    path: Path
    arch: str
    device: str
    library_type: str
    layout: str
    compute_units: int | None
    problem_type: dict
    variant: str = ""  # directories below the library folder, e.g. Origami_nta4

    def describe(self, root):
        return {
            "logic_file": (
                str(self.path.relative_to(root))
                if self.path.is_relative_to(root)
                else str(self.path)
            ),
            "arch": self.arch,
            "device": self.device,
            "library_type": self.library_type,
            "compute_units": self.compute_units,
            "problem_type": summary(self.problem_type),
        }


def _header(path):
    """Read the header of one logic file without its solutions.

    The dict layout is read by top-level key in any order. When ``ProblemType`` or
    ``LibraryType`` come after the solutions, the file is streamed line by line to find them.
    Returns ``[arch, CU count, problem type, layout, library type]``, or None.
    """
    with open(path, "rb") as stream:
        head = b""
        while True:
            chunk = stream.read(1 << 15)
            head += chunk
            text = head.decode("utf-8", errors="replace")
            marker = _DICT_END.search(text) or _LIST_END.search(text)
            if marker or not chunk or len(head) > 1 << 21:
                break
        stream.seek(max(0, os.path.getsize(path) - 256))
        tail = stream.read().decode("utf-8", errors="replace").strip().splitlines()
    if not marker:
        return None
    data = load_yaml(text[: marker.start()])
    library_type = None
    if tail:
        found = _TAIL_TYPE.search(tail[-1])
        library_type = found.group(1) if found else None
    if isinstance(data, dict) or (data is None and _DICT_END.match(text[marker.start() :])):
        data = dict(data or {})
        if not isinstance(data.get("ProblemType"), dict) or library_type is None:
            data.update(_top_level(path, [key for key in _HEADER_KEYS if key not in data]))
            library_type = data.get("LibraryType") or library_type
        arch, units, problem_type, layout = (
            data.get("ArchitectureName"),
            data.get("CUCount"),
            data.get("ProblemType"),
            "dict",
        )
    elif isinstance(data, list) and len(data) >= 5:
        device = data[2]
        arch = device.get("Architecture") if isinstance(device, dict) else device
        units = device.get("CUCount") if isinstance(device, dict) else None
        problem_type, layout = data[4], "list"
    else:
        return None
    if not isinstance(arch, str) or not isinstance(problem_type, dict):
        return None
    if not isinstance(library_type, str):
        library_type = None
    return [arch.split(":")[0], units, problem_type, layout, library_type]


def _top_level(path, keys):
    """The named top-level blocks of a dict-layout YAML file, read line by line."""
    wanted, blocks, current = set(keys), {}, None
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            found = _TOP_KEY.match(line)
            if found:
                current = found.group(1) if found.group(1) in wanted else None
                if current is not None:
                    blocks[current] = [line]
                if wanted <= set(blocks) and current is None:
                    break
            elif current is not None:
                blocks[current].append(line)
    result = {}
    for key, lines in blocks.items():
        value = load_yaml("".join(lines))
        if isinstance(value, dict) and key in value:
            result[key] = value[key]
    return result


def _cache_file(root):
    base = os.environ.get("KINTSUGI_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME")
    base = Path(base) if base else Path.home() / ".cache"
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]
    return base / "hipblaslt-kintsugi" / f"logic-index-{digest}.json"


def _load_cache(root):
    try:
        data = json.loads(_cache_file(root).read_text(encoding="utf-8"))
        return {item["path"]: item for item in data["files"]} if data.get("version") == 2 else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _save_cache(root, records):
    path = _cache_file(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False, encoding="utf-8"
        ) as stream:
            json.dump({"version": 2, "files": records}, stream)
        os.replace(stream.name, path)
    except OSError:
        with contextlib.suppress(OSError, NameError):
            os.unlink(stream.name)
        # The index is a cache. Without it the next scan reads the headers again.


def _files(root):
    """Regular YAML files inside the tree, without following links out of it."""
    found = []
    for directory, folders, names in os.walk(root, followlinks=False):
        folders.sort()
        for name in sorted(names):
            if not name.endswith(".yaml"):
                continue
            path = Path(directory) / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue  # symbolic links and special files are not logic
            found.append((path, info))
            if len(found) > MAX_FILES:
                raise ValueError(f"The logic tree {root} holds more than {MAX_FILES} YAML files")
    return found


def device_of(root, path):
    """The device directory of a logic file, which is the path above its library folder.

    ``aquavanjaram/gfx942/Equality/x.yaml`` is in ``aquavanjaram/gfx942``, and
    ``gfx950/Origami/Origami_nta4/x.yaml`` in ``gfx950`` with variant ``Origami_nta4``.
    Returns the device, the library folder and the variant directories below the folder.
    """
    parts = Path(path).relative_to(root).parts[:-1]
    for index in range(len(parts)):
        if parts[index] in LIBRARY_DIRS:
            device = "/".join(parts[:index]) or parts[index]
            return device, parts[index], "/".join(parts[index + 1 :])
    return "/".join(parts) or ".", None, ""


def scan(root=None):
    """Every logic file of the tree with its header.

    Headers are cached in memory and on disk, keyed by each file's size and modification time.
    Files whose header cannot be read are listed by ``scan_failures``.
    """
    root = logic_root(root)
    with _INDEX_LOCK:
        lock = _ROOT_LOCKS.setdefault(root, threading.Lock())
    with lock:
        return _scan(root)


def scan_failures(root=None):
    """Logic files of the last scan of this tree whose header could not be read."""
    root = logic_root(root)
    with _INDEX_LOCK:
        cached = _INDEX.get(root)
    return list(cached[2]) if cached else []


def _scan(root):
    files = _files(root)
    states = {str(path): (info.st_size, info.st_mtime_ns) for path, info in files}
    stamp = hashlib.sha256(repr(sorted(states.items())).encode("utf-8")).hexdigest()
    with _INDEX_LOCK:
        cached = _INDEX.get(root)
        if cached and cached[0] == stamp:
            return cached[1]
    saved = _load_cache(root)
    records, entries, failures = [], [], []
    for path, _ in files:
        size, mtime = states[str(path)]
        record = saved.get(str(path))
        if not record or record.get("size") != size or record.get("mtime") != mtime:
            try:
                header = _header(path) if size <= MAX_FILE_BYTES else None
            except Exception:  # an unreadable or malformed file serves no request
                header = None
            record = dict(path=str(path), size=size, mtime=mtime, header=header)
        records.append(record)
        if record["header"] is None:
            failures.append(str(path.relative_to(root)))
            continue
        arch, units, problem_type, layout, library_type = record["header"]
        device, folder, variant = device_of(root, path)
        if folder == "Origami":
            library_type = library_type or "Prediction"
        entries.append(
            LogicEntry(
                path=path,
                arch=arch,
                device=device,
                library_type=library_type or folder or "unknown",
                layout=layout,
                compute_units=units if type(units) is int else None,
                problem_type=problem_type,
                variant=variant,
            )
        )
    if any(saved.get(record["path"]) is not record for record in records):
        _save_cache(root, records)
    with _INDEX_LOCK:
        _INDEX[root] = (stamp, entries, failures)
    return entries


def char(value):
    """A TensileLite data type as its character, whether stored as a number or a string."""
    if type(value) is int:
        return TYPE_CHARS.get(value, str(value))
    if isinstance(value, str) and value in TYPE_CODES:
        return value
    return None if value is None else str(value)


# A mixed 8-bit DataType names both operands, as TensileLite's normalizeLogicProblemType reads it.
_MIXED = {
    "F8B8": ("F8", "B8"),
    "B8F8": ("B8", "F8"),
    "F8B8N": ("F8N", "B8N"),
    "B8F8N": ("B8N", "F8N"),
}


def _operands(problem_type):
    data_type = char(problem_type.get("DataType"))
    mixed = _MIXED.get(data_type)
    a = char(problem_type.get("DataTypeA")) or (mixed[0] if mixed else data_type)
    b = char(problem_type.get("DataTypeB")) or (mixed[1] if mixed else data_type)
    a = _MIXED.get(a, (a,))[0]
    b = _MIXED.get(b, (None, b))[-1]
    mac_a = char(problem_type.get("MacDataTypeA")) or a
    mac_b = char(problem_type.get("MacDataTypeB")) or b
    return data_type, a, b, mac_a, mac_b


def features(problem_type):
    """The fields of a problem type that decide whether it serves a request."""
    data_type, a, b, mac_a, mac_b = _operands(problem_type)
    scale = problem_type.get("UseScaleAB", "")
    return {
        "a": a,
        "b": b,
        "d": char(problem_type.get("DestDataType", data_type)),
        "compute": char(problem_type.get("ComputeDataType", data_type)),
        "math": None if (mac_a, mac_b) == (a, b) else f"{mac_a}/{mac_b}",
        "trans_a": bool(problem_type.get("TransposeA", False)),
        "trans_b": bool(problem_type.get("TransposeB", False)),
        "bias": bool(problem_type.get("UseBias", 0)),
        "gradient": bool(problem_type.get("Gradient", False)),
        "activation": bool(problem_type.get("Activation", False)),
        "aux": bool(problem_type.get("UseE", False)),
        "scale_ab": bool(scale) and scale not in ("", "None", False),
        "scale_alpha_vector": bool(problem_type.get("UseScaleAlphaVec", 0)),
        "tf32": problem_type.get("F32XdlMathOp") not in (None, 0, "S", "Float"),
        "plain": problem_type.get("OperationType", "GEMM") == "GEMM"
        and problem_type.get("FusedA2A", "Disabled") in (None, "Disabled", False, 0)
        and not problem_type.get("FusedGemmA2A")
        and not problem_type.get("UseGateResidual")
        and not problem_type.get("GroupedGemm")
        and not problem_type.get("Sparse")
        and not problem_type.get("SwizzleTensorA")
        and not problem_type.get("SwizzleTensorB")
        and not problem_type.get("StochasticRounding")
        and not problem_type.get("OutputAmaxD")
        and not problem_type.get("MXBlockA")
        and not problem_type.get("MXBlockB"),
    }


def summary(problem_type):
    found = features(problem_type)
    found.pop("plain")
    return found


EPILOGUE = ("bias", "gradient", "activation", "aux", "scale_ab", "scale_alpha_vector")


@dataclass(frozen=True)
class Match:
    """A logic file compared with a request."""

    entry: LogicEntry
    exact: bool
    extras: tuple  # features the file has that the request did not ask for
    differences: tuple  # requested values the file does not have

    def describe(self, root):
        return dict(
            self.entry.describe(root),
            exact=self.exact,
            extra_features=list(self.extras),
            differences=list(self.differences),
        )


def compare(spec, problem_type):
    """Differences between a resolved request and a problem type, and the unrequested extras."""
    found = features(problem_type)
    differences, extras = [], []
    if not found["plain"]:
        differences.append("fused, grouped, sparse, swizzled or otherwise not a plain GEMM")
    if found["math"] is not None:
        differences.append(f"matrix arithmetic in {found['math']}, not the storage types")
    tf32 = spec.a == "X"
    if found["tf32"] != tf32:
        differences.append("TF32 math" if found["tf32"] else "no TF32 math")
    wanted = dict(
        a="S" if tf32 else spec.a,
        b="S" if tf32 else spec.b,
        d=spec.d,
        compute=spec.compute,
    )
    for name, value in wanted.items():
        if value is not None and found[name] != value:
            differences.append(f"{name}: {found[name]} instead of {value}")
    for name in ("trans_a", "trans_b"):
        value = getattr(spec, name)
        if found[name] != bool(value):
            if value is None:
                extras.append(f"{name}={found[name]}")
            else:
                differences.append(f"{name}: {found[name]} instead of {value}")
    for name in EPILOGUE:
        value = getattr(spec, name)
        if value is None:
            if found[name]:
                extras.append(name)
        elif found[name] != value:
            differences.append(f"{name}: {found[name]} instead of {value}")
    return differences, extras


def match(spec, arch, root=None, *, device=None, compute_units=None):
    """Logic files of one architecture, exact matches first, the plainest first.

    ``spec`` must be resolved. Files of another CU count are dropped when ``compute_units`` is
    given. The order is exact matches, fewer differences, the preferred device (``device``, else
    the directory named like the architecture), fewer unrequested features, CU-agnostic files
    when ``compute_units`` is not given, Equality files, then path.
    """
    root = logic_root(root)
    candidates = []
    for entry in scan(root):
        if entry.arch != arch:
            continue
        if compute_units is not None and entry.compute_units not in (None, compute_units):
            continue
        differences, extras = compare(spec, entry.problem_type)
        candidates.append(Match(entry, not differences, tuple(extras), tuple(differences)))
    devices = {item.entry.device for item in candidates}
    preferred = device or next((name for name in sorted(devices) if Path(name).name == arch), None)

    def order(item):
        return (
            not item.exact,
            len(item.differences),
            item.entry.device != preferred if preferred else False,
            len(item.extras),
            compute_units is None and item.entry.compute_units is not None,
            item.entry.library_type != "Equality",
            str(item.entry.path),
        )

    return sorted(candidates, key=order)


def dispatch_identity(problem_type):
    """What library creation keys a problem type on, so files of one family can share kernels.

    TensileLite's own ``ProblemType`` fills its defaults and derives the index assignments;
    two files whose problem types differ there build different libraries. Without the
    generator, the stored fields are compared as written.
    """
    try:
        with _GENERATOR_LOCK, contextlib.redirect_stdout(io.StringIO()):
            from tensilelite.LibraryIO import normalizeLogicProblemType
            from tensilelite.SolutionStructs.Problem import ProblemType

            state = copy.deepcopy(problem_type)
            normalizeLogicProblemType(state)
            built = ProblemType(state, False, raiseOnTypeMismatch=False)
        return repr(sorted((key, repr(value)) for key, value in built.state.items()))
    except ImportError:
        return repr(sorted((key, repr(value)) for key, value in problem_type.items()))


def problem_families(matches):
    """Families of exact matches, best first.

    A family shares a device directory, a variant and a dispatch identity. Its kernels serve the
    same GEMM, and library creation would put them in one library.
    """
    families, seen = [], {}
    for item in matches:
        if not item.exact:
            continue
        key = (item.entry.device, item.entry.variant, dispatch_identity(item.entry.problem_type))
        if key not in seen:
            seen[key] = []
            families.append(seen[key])
        seen[key].append(item)
    return families


def problem_family(matches):
    """The best family of ``problem_families``, or an empty list."""
    families = problem_families(matches)
    return families[0] if families else []


@dataclass
class Kernel:
    """One stored solution, with every field its file stores for it (file defaults applied)."""

    key: str
    source: Path
    slot: int
    solution: dict
    exact_rows: list  # problems the source file's tuning chose this kernel for
    stream_k: bool = False  # by TensileLite's normalized execution policy

    @property
    def name(self):
        return self.solution.get("SolutionNameMin") or self.key

    def describe(self, root=None):
        source = self.source
        if root is not None and source.is_relative_to(root):
            source = source.relative_to(root)
        values = {
            name: self.solution.get(name)
            for name in (
                "MacroTile0",
                "MacroTile1",
                "DepthU",
                "MatrixInstruction",
                "MIWaveTile",
                "MIWaveGroup",
                "GlobalSplitU",
                "StreamK",
                "WorkGroupMapping",
                "PrefetchGlobalRead",
                "NumThreads",
                "LdsNumBytes",
            )
            if name in self.solution
        }
        return {
            "kernel": self.name,
            "source": str(source),
            "slot": self.slot,
            "solution_uid": self.solution.get("SolutionUID"),
            "config": values,
        }


def read_logic(path):
    """The whole file as a dict-layout mapping, whatever layout it was written in."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path}: not a regular logic file of at most {MAX_FILE_BYTES} bytes")
    data = load_yaml(path.read_bytes())
    if isinstance(data, list):
        device = data[2]
        data = {
            "MinimumRequiredVersion": (data[0] or {}).get("MinimumRequiredVersion"),
            "ScheduleName": data[1],
            "ArchitectureName": device.get("Architecture") if isinstance(device, dict) else device,
            "CUCount": device.get("CUCount") if isinstance(device, dict) else None,
            "DeviceNames": data[3],
            "ProblemType": data[4],
            "Solutions": data[5],
            "IndexOrder": data[6],
            "ExactLogic": data[7],
            "RangeLogic": data[8],
            "PerfMetric": data[10] if len(data) > 10 else None,
            "LibraryType": data[11] if len(data) > 11 else None,
            "DefaultSolution": data[12] if len(data) > 12 and isinstance(data[12], dict) else None,
        }
    if not isinstance(data, dict) or not isinstance(data.get("Solutions"), list):
        raise ValueError(f"{path}: expected TensileLite library logic")
    return data


def unchecked(solution):
    """A kernel the generator did not check, either handwritten or exempt from rejection.

    TensileLite's own classification is used when it is importable. It also recognizes the
    ``CustomKernel: {name: ..., generated: false}`` form.
    """
    if solution.get("NoReject"):
        return True
    try:
        from tensilelite.LibraryLogic import isCustomKernelSolution
    except ImportError:
        custom = solution.get("CustomKernel")
        return bool(solution.get("CustomKernelName")) or (
            isinstance(custom, dict)
            and not custom.get("generated", False)
            and bool(custom.get("name") or custom.get("macrotile"))
        )
    return isCustomKernelSolution(solution)


def stream_k(solution, defaults=None):
    """Whether a stored kernel runs Stream-K, by TensileLite's normalized execution policy.

    ``solution`` is the record as stored, ``defaults`` the file's ``DefaultSolution``.
    """
    try:
        from tensilelite.ExecutionPolicy import isStreamK, normalize_execution_policy_with_defaults
    except ImportError:
        legacy = solution.get("StreamK")
        return (type(legacy) is int and legacy > 0) or solution.get(
            "TileProcessingStrategy"
        ) == "StreamK"
    try:
        return bool(isStreamK(normalize_execution_policy_with_defaults(solution, defaults or {})))
    except (KeyError, TypeError, ValueError):
        legacy = solution.get("StreamK")
        return (type(legacy) is int and legacy > 0) or solution.get(
            "TileProcessingStrategy"
        ) == "StreamK"


def kernel_key(solution):
    """The deduplication key, ``SolutionNameMin`` or, without one, every field but names, index,
    UID and CUs."""
    name = solution.get("SolutionNameMin")
    if name:
        return name
    ignored = {"SolutionIndex", "SolutionUID", "SolutionNameMin", "KernelNameMin", "CUCount"}
    return repr(sorted((key, repr(value)) for key, value in solution.items() if key not in ignored))


def pool(entries, *, limit_files=None):
    """The candidate kernels of a problem type.

    They are the checked, valid kernels of these files, without duplicates, in file and slot
    order. A duplicate adds its exact rows to the first copy. Returns the kernels and, per file,
    a note of how many were left out.
    """
    kernels, seen, notes = [], {}, []
    for entry in entries[:limit_files]:
        data = read_logic(entry.path)
        defaults = data.get("DefaultSolution") or {}
        order = data.get("IndexOrder")
        rows = {}
        if order == [2, 3, 0, 1]:
            for row in data.get("ExactLogic") or []:
                try:
                    (m, n, batch, k, *_), (slot, *_) = row
                except (TypeError, ValueError):
                    continue
                rows.setdefault(slot, []).append(dict(m=m, n=n, k=k, batch=batch))
        skipped = 0
        for slot, stored in enumerate(data["Solutions"]):
            solution = {**defaults, **stored}
            solution.pop("ProblemType", None)
            if unchecked(solution) or solution.get("Valid") is False:
                skipped += 1
                continue
            key = kernel_key(solution)
            if key in seen:
                seen[key].exact_rows.extend(rows.get(slot, []))
                continue
            kernel = Kernel(
                key,
                entry.path,
                slot,
                solution,
                list(rows.get(slot, [])),
                stream_k=stream_k(stored, defaults),
            )
            seen[key] = kernel
            kernels.append(kernel)
        if skipped:
            notes.append(f"{entry.path.name}: {skipped} handwritten or unchecked kernels left out")
    return kernels, notes


def header(entry):
    """The fields a new logic file of the same problem type copies from this one."""
    data = read_logic(entry.path)
    return {
        "MinimumRequiredVersion": data.get("MinimumRequiredVersion") or "5.0.0",
        "ScheduleName": data.get("ScheduleName"),
        "ArchitectureName": data.get("ArchitectureName"),
        "CUCount": data.get("CUCount"),
        "DeviceNames": data.get("DeviceNames"),
        "ProblemType": data["ProblemType"],
        "DefaultSolution": data.get("DefaultSolution"),
        "row_width": _row_width(data),
    }


def _row_width(data):
    for row in data.get("ExactLogic") or []:
        try:
            return len(row[0])
        except TypeError:
            continue
    return None
