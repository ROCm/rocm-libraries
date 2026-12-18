# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A Solution stored as a compressed pickle plus a summary of what the build driver reads.

TensileCreateLibrary parses every logic file in worker processes and ships the
resulting solutions back to one parent, which keeps all of them until the
library files are written. A fully built ``Solution`` contains hundreds of
state entries and a private ``ProblemType``. The parent needs only a small
subset while organizing kernel jobs. The summary and cached names also let
the parent resolve runtime names before handing libraries to writers.

``CompactSolution`` holds the pickled ``Solution`` as a zlib-compressed blob
(a few KB) and a tuple of the values for ``SUMMARY_KEYS``. It implements the
``Mapping`` protocol over that summary plus an overlay for the keys the parent
writes (such as ``codeObjectFile``, ``BaseName``, and ``Kernel``). The
``hydrate()`` method rebuilds the real ``Solution`` with the overlay applied.
Other reads fall back to a transient hydration and increment
``fallbackReads``. Repeated fallback reads promote the object to a cached
hydrated copy.

Hashing and equality between compact records follow ``Solution`` semantics
so the parent's deduplication through ``dict.fromkeys`` is unchanged. Full
and compact representations compare unequal in both directions.
"""

import pickle
import zlib
from collections.abc import Mapping
from contextlib import contextmanager

from .Naming import (
    getKernelFileBase,
    getKernelNameMin,
    getKeyNoInternalArgs,
    getSolutionNameMin,
)
from .Problem import ProblemType
from .Solution import Solution

# Keys TensileCreateLibrary's parent process reads from a kernel/solution
# without hydrating it. Keep in sync with create_library/run.py / Toolchain/Assembly.py.
SUMMARY_KEYS = (
    "KernelLanguage",
    "ISA",
    "WavefrontSize",
    "CustomKernel",
    "CustomKernelName",
    "codeObjectFile",
    "DeviceNames",
    "PrefetchGlobalRead",
    "NonTemporalA",
    "NonTemporalB",
    "NonTemporalD",
    "AdaptiveGemmNTAB",
    "WaveSeparateGlobalReadA",
    "WaveSeparateGlobalReadB",
    "UnrollLoopSwapGlobalReadOrder",
    "DirectToVgprA",
    "DirectToVgprB",
    "StinkyTofuRegisterAllocation",
)
_SUMMARY_INDEX = {k: i for i, k in enumerate(SUMMARY_KEYS)}
# Presence is a bitmask over SUMMARY_KEYS rather than a sentinel value: a
# sentinel object would not survive the pickle round trip from the parse
# worker with its identity intact.

# Attributes of Solution that are shared, process-wide objects. They are kept
# out of the blob (one copy per CompactSolution pickle instead of one per
# solution) and reattached on hydration.
_SHARED_ATTRS = ("assembler", "isaInfoMap")

COMPRESS_LEVEL = 3

# After this many fallback reads on one object it is promoted to a cached
# hydrated Solution: a loop that reads many unknown keys of one solution then
# costs one hydration, not one per key.
PROMOTE_AFTER = 4

fallbackReads = 0


@contextmanager
def _cacheProblemTypeNames(kernel, cache):
    problemType = kernel._state.get("ProblemType")
    if cache is None or not isinstance(problemType, ProblemType):
        yield
        return

    # Naming keys both GroupedGemm variants by identity. Limit their lifetime
    # to this pair of name lookups because a ProblemType can change or be freed.
    ptId = id(problemType)
    keys = ((ptId, False), (ptId, True))
    for key in keys:
        cache.pop(key, None)
    try:
        yield
    finally:
        for key in keys:
            cache.pop(key, None)


class CompactSolution(Mapping):
    __slots__ = (
        "_blob",
        "_summary",
        "_present",
        "_splitGSU",
        "_overlay",
        "_hydrated",
        "_misses",
        "_nameFull",
        "baseName",
        "kernelNameMin",
        "solutionNameMin",
        "_hadCustomSolutionName",
        "_baseDedupeKey",
        "helperNames",
        "assembler",
        "isaInfoMap",
        "__weakref__",
    )

    def __init__(
        self,
        blob,
        summary,
        present,
        splitGSU,
        nameFull,
        baseName,
        kernelNameMin,
        baseDedupeKey,
        helperNames,
        assembler,
        isaInfoMap,
        solutionNameMin=None,
    ):
        self._blob = blob
        self._summary = summary
        self._present = present
        self._splitGSU = splitGSU
        self._overlay = {}
        self._hydrated = None
        self._misses = 0
        self._nameFull = nameFull
        self.baseName = baseName
        self.kernelNameMin = kernelNameMin
        self.solutionNameMin = solutionNameMin
        self._hadCustomSolutionName = False
        if solutionNameMin is not None:
            # The summary exposes a mutable CustomKernel dict. Record how the
            # solution name was derived before callers can edit that dict.
            ck = summary[_SUMMARY_INDEX["CustomKernel"]]
            self._hadCustomSolutionName = bool(
                summary[_SUMMARY_INDEX["CustomKernelName"]]
                or (
                    isinstance(ck, dict)
                    and ck.get("name")
                    and not ck.get("generated", False)
                )
            )
        self._baseDedupeKey = baseDedupeKey
        self.helperNames = helperNames
        self.assembler = assembler
        self.isaInfoMap = isaInfoMap

    # ------------------------------------------------------------------ build
    @classmethod
    def fromSolution(
        cls,
        solution: Solution,
        splitGSU: bool = False,
        helperNameCallables=None,
        *,
        _ptStrCache=None,
    ):
        """Compact ``solution``.

        Cached names use ``splitGSU``.

        ``helperNameCallables`` is ``KernelHelperNaming.kernelObjectNameCallables()``
        (passed in to avoid an import cycle); when given, the helper-kernel
        names each callable derives from the solution are precomputed so the
        parent can deduplicate helper kernels without hydrating.
        """
        if isinstance(solution, CompactSolution):
            solution.checkSplitGSU(splitGSU)
            return solution
        # Same object the kernel list will hold; getKernels() marks it a kernel.
        kernel = solution.getKernels()[0]
        nameFull = str(solution)
        with _cacheProblemTypeNames(kernel, _ptStrCache):
            kernelNameMin = getKernelNameMin(kernel, splitGSU, _ptStrCache=_ptStrCache)
            solutionNameMin = getSolutionNameMin(kernel, splitGSU, _ptStrCache=_ptStrCache)
        baseName = getKernelFileBase(splitGSU, kernel, kernelName=kernelNameMin)
        # getKeyNoInternalArgs ends with codeObjectFile + str(DeviceNames); the
        # parent assigns codeObjectFile later, so keep the part before them and
        # let dedupeKey() append the live values.
        fullKey = getKeyNoInternalArgs(kernel, splitGSU)
        suffix = (solution._state.get("codeObjectFile") or "") + str(
            solution._state.get("DeviceNames", "")
        )
        # None if the key's layout is not the expected one; dedupeKey() then
        # recomputes from the hydrated solution instead of guessing.
        baseDedupeKey = (
            fullKey[: len(fullKey) - len(suffix)] if fullKey.endswith(suffix) else None
        )
        helperNames = None
        if helperNameCallables is not None:
            helperNames = [
                (helperType, callable(solution))
                for helperType, callable in helperNameCallables
            ]
        state = solution._state
        summary = tuple(state.get(k) for k in SUMMARY_KEYS)
        present = 0
        for i, k in enumerate(SUMMARY_KEYS):
            if k in state:
                present |= 1 << i
        payload = dict(solution.__dict__)
        shared = tuple(payload.pop(a, None) for a in _SHARED_ATTRS)
        blob = zlib.compress(
            pickle.dumps((type(solution), payload), pickle.HIGHEST_PROTOCOL),
            COMPRESS_LEVEL,
        )
        return cls(
            blob,
            summary,
            present,
            splitGSU,
            nameFull,
            baseName,
            kernelNameMin,
            baseDedupeKey,
            helperNames,
            *shared,
            solutionNameMin=solutionNameMin,
        )

    # ---------------------------------------------------------------- hydrate
    def hydrate(self) -> Solution:
        """Return the full Solution, with parent-side writes applied.

        A new object every call unless this instance was promoted; callers that
        need the result more than once should keep it.
        """
        if self._hydrated is not None:
            return self._hydrated
        return self._build()

    def _build(self) -> Solution:
        cls, payload = pickle.loads(zlib.decompress(self._blob))
        sol = cls.__new__(cls)
        sol.__dict__.update(payload)
        for attr, value in zip(_SHARED_ATTRS, (self.assembler, self.isaInfoMap)):
            setattr(sol, attr, value)
        if self._overlay:
            sol._state.update(self._overlay)
        return sol

    def _fallback(self):
        if self._hydrated is not None:
            return self._hydrated
        global fallbackReads
        fallbackReads += 1
        self._misses += 1
        if self._misses >= PROMOTE_AFTER:
            self._hydrated = self._build()
            return self._hydrated
        return self._build()

    # ---------------------------------------------------------------- mapping
    def __getitem__(self, key):
        overlay = self._overlay
        if key in overlay:
            return overlay[key]
        i = _SUMMARY_INDEX.get(key)
        if i is not None:
            if not (self._present >> i) & 1:
                raise KeyError(key)
            return self._summary[i]
        if self._hydrated is not None:
            return self._hydrated._state[key]
        return self._fallback()._state[key]

    def __setitem__(self, key, value):
        self._overlay[key] = value
        if self._hydrated is not None:
            self._hydrated._state[key] = value

    def __contains__(self, key):
        try:
            self[key]
        except KeyError:
            return False
        return True

    def __iter__(self):
        return iter(self._fallback()._state)

    def __len__(self):
        return len(self._fallback()._state)

    def keys(self):
        return list(self._fallback()._state.keys())

    # --------------------------------------------------------- Solution look
    def checkSplitGSU(self, splitGSU: bool) -> None:
        """Reject a naming mode that differs from the cached names."""
        if splitGSU != self._splitGSU:
            raise ValueError(
                f"splitGSU={splitGSU} differs from compaction mode {self._splitGSU}"
            )

    def resolveMinNames(self, splitGSU: bool, *, _ptStrCache=None) -> tuple[str, str]:
        """Return the runtime solution name and kernel name for the current state."""
        overlay = self._overlay
        if (
            splitGSU == self._splitGSU
            and self._hydrated is None
            and self.solutionNameMin is not None
            and all(
                key in ("codeObjectFile", "BaseName", "Kernel", "CustomKernel")
                for key in overlay
            )
        ):
            if "CustomKernel" not in overlay:
                return self.solutionNameMin, self.kernelNameMin

            ck = overlay["CustomKernel"]
            if (
                not self._hadCustomSolutionName
                and isinstance(ck, dict)
                and ck.get("name")
            ):
                # Generated kernels keep their parameter-encoded dispatch name.
                kernelName = ck["name"]
                solutionName = (
                    self.solutionNameMin if ck.get("generated", False) else kernelName
                )
                return solutionName, kernelName

        kernel = self.hydrate().getKernels()[0]
        with _cacheProblemTypeNames(kernel, _ptStrCache):
            return (
                getSolutionNameMin(kernel, splitGSU, _ptStrCache=_ptStrCache),
                getKernelNameMin(kernel, splitGSU, _ptStrCache=_ptStrCache),
            )

    def dedupeKey(self) -> str:
        """getKeyNoInternalArgs(self): masked name + codeObjectFile + DeviceNames, with current values."""
        if self._baseDedupeKey is None:
            return getKeyNoInternalArgs(self.hydrate(), self._splitGSU)
        return (
            self._baseDedupeKey
            + (self.get("codeObjectFile") or "")
            + str(self.get("DeviceNames", ""))
        )

    def getKernels(self):
        self["Kernel"] = True
        return [self]

    def __str__(self):
        return self._nameFull

    def __repr__(self):
        return self._nameFull

    def __hash__(self):
        deviceNames = str(self.get("DeviceNames", ""))
        return hash(self._nameFull + (self.get("codeObjectFile") or "") + deviceNames)

    def __eq__(self, other):
        if not isinstance(other, CompactSolution):
            return False
        if str(self) != str(other):
            return False
        return self.get("DeviceNames", None) == other.get("DeviceNames", None)

    def __ne__(self, other):
        return not self.__eq__(other)

    # ----------------------------------------------------------------- pickle
    def __getstate__(self):
        return (
            self._blob,
            self._summary,
            self._present,
            self._splitGSU,
            self._overlay,
            self._nameFull,
            self.baseName,
            self.kernelNameMin,
            self._baseDedupeKey,
            self.helperNames,
            self.solutionNameMin,
            self._hadCustomSolutionName,
            self.assembler,
            self.isaInfoMap,
        )

    def __setstate__(self, state):
        if len(state) == 12:
            # Older pickles have no cached solution name.
            state = (*state[:-2], None, False, *state[-2:])
        (
            self._blob,
            self._summary,
            self._present,
            self._splitGSU,
            self._overlay,
            self._nameFull,
            self.baseName,
            self.kernelNameMin,
            self._baseDedupeKey,
            self.helperNames,
            self.solutionNameMin,
            self._hadCustomSolutionName,
            self.assembler,
            self.isaInfoMap,
        ) = state
        self._hydrated = None
        self._misses = 0


def hydrateSolution(solution):
    """The full Solution for ``solution``, which may already be one."""
    if isinstance(solution, CompactSolution):
        return solution.hydrate()
    return solution


def compactLibrarySolutions(
    library, splitGSU: bool, helperNameCallables, *, _ptStrCache=None
) -> None:
    """Replace every originalSolution under a MasterSolutionLibrary with a CompactSolution."""
    ptStrCache = {} if _ptStrCache is None else _ptStrCache
    for sol in library.solutions.values():
        sol.originalSolution = CompactSolution.fromSolution(
            sol.originalSolution, splitGSU, helperNameCallables, _ptStrCache=ptStrCache
        )
    for lazy in library.lazyLibraries.values():
        compactLibrarySolutions(
            lazy, splitGSU, helperNameCallables, _ptStrCache=ptStrCache
        )
