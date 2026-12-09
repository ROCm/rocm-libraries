################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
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

import copy
from typing import AbstractSet, Any, Dict

from . import Properties
from . import Hardware
from . import Contractions
from .Common import state, IsaInfo
from .Common.Architectures import gfxToIsa, supportsChipIdPredicate
from .SolutionStructs.Naming import getSolutionNameMin, getKernelNameMin
from .SolutionStructs.CompactSolution import hydrateSolution
from .MatchingTable import MatchingTable, NotExactlyRepresentable
from .Common.Utilities import printWarning
from .ExternalSolution import EXTERNAL_TARGETS_SHARD_SUFFIX, externalsState
from .SolutionStructs.Problem import isFusedA2A, splitFusedA2ARow

class SingleSolutionLibrary:
    Tag = "Single"

    def __init__(self, solution):
        self.solution = solution

    @property
    def tag(self):
        return self.__class__.Tag

    def state(self):
        return {"type": self.tag, "index": self.solution.index}

    def remapSolutionIndices(self, indexMap):
        pass

class IndexSolutionLibrary(SingleSolutionLibrary):
    Tag = "Index"

    def state(self):
        return self.solution.index


class PlaceholderLibrary:
    Tag = 'Placeholder'

    def __init__(self, name):
        self.filenamePrefix = name

    @property
    def tag(self):
        return self.__class__.Tag

    def state(self):
        return {'type': self.tag, 'value': self.filenamePrefix}

    def remapSolutionIndices(self, indexMap):
        pass

    def merge(self, other):
        otherName = getattr(other, 'filenamePrefix', None)
        if otherName != self.filenamePrefix:
            raise RuntimeError(
                "[PlaceholderLibrary.merge] COLLISION: two source YAMLs "
                "converge at the same dispatch slot but reference different "
                "per-file libraries; one .dat will be orphaned.\n"
                f"  self:  {self.filenamePrefix}\n"
                f"  other: {otherName!r}\n"
                "  Likely cause: chip-id placeholder-suffix gate is out of "
                "sync with HardwarePredicate.FromHardware, or sibling YAMLs "
                "declare divergent DeviceNames on a chip-id-unaware arch."
            )


class MatchingLibrary:
    Tag = "Matching"
    StateKeys = [("type", "tag"), "properties", "table", "distance", "useKdTree"]

    @classmethod
    def FromOriginalState(cls, d, solutions, problemType=None):
        indices = d["indexOrder"]
        distance = d["distance"]
        origTable = d["table"]

        propertyKeys = {
            2: Properties.Property("FreeSizeA", index=0),
            3: Properties.Property("FreeSizeB", index=0),
            1: Properties.Property("BoundSize", index=0)
        }
        if distance in ("Equality", "GridBased", "MeshBased"):
            propertyKeys[0] = Properties.Property("BatchSize", index=0)

        if distance == "Range":
            propertyKeys = {
                0: Properties.Property("FreeSizeA", index=0),
                1: Properties.Property("FreeSizeA", index=0),
                2: Properties.Property("FreeSizeB", index=0),
                3: Properties.Property("FreeSizeB", index=0),
                4: Properties.Property("BatchSize", index=0),
                5: Properties.Property("BatchSize", index=0),
                6: Properties.Property("BoundSize", index=0),
                7: Properties.Property("BoundSize", index=0)
            }

        fusedA2A = isFusedA2A(problemType)
        if fusedA2A and distance != "Equality":
            raise RuntimeError("fused GEMM+A2A logic supports only the Equality distance; got %s" % distance)

        properties = list([propertyKeys[i] for i in indices if i in propertyKeys])
        keyOrder = [i for i, j in enumerate(indices) if j in propertyKeys]
        if fusedA2A:
            properties += [Properties.Property("World"), Properties.Property("FusedA2AExtent")]

        # Build the columns directly: an int64 key matrix, a float64 speed
        # vector and solution references are a fifth to a sixth of the memory
        # of one dict per row, and the parent keeps every table from logic
        # loading until the libraries are written. The row dicts are built
        # only when the columns cannot hold a value exactly (or NumPy is not
        # installed), in which case the legacy form is kept.
        hasSpeed = distance not in ("GridBased", "MeshBased")
        keys = []
        sols = []
        speeds = [] if hasSpeed else None
        for row in origTable:
            try:
                index = row[1][0]
                solution = solutions[index]
                key = list([row[0][i] for i in keyOrder])
                if fusedA2A:
                    key += splitFusedA2ARow(row[0], problemType)[2]
                if hasSpeed:
                    speed = row[1][1]
            except KeyError:
                continue
            keys.append(key)
            sols.append(solution)
            if hasSpeed:
                speeds.append(speed)
        try:
            table = MatchingTable.fromColumns(keys, sols, speeds)
        except NotExactlyRepresentable as reason:
            # Logic files hold int keys and numeric speeds, so this is rare by
            # construction; say so when it happens, because this table and
            # every table merged with it then stay row dicts in the parent.
            source = next(
                (getattr(s, "srcName", "") for s in sols if getattr(s, "srcName", "")),
                "unknown logic file",
            )
            printWarning(
                f"{distance} matching table from {source} kept as row dicts: {reason}"
            )
            table = None
        if table is None:
            # Rows typically outnumber solutions by orders of magnitude; the
            # wrapper is immutable, so share one per solution.
            wrappers = {}
            table = []
            for i, key in enumerate(keys):
                value = wrappers.get(id(sols[i]))
                if value is None:
                    value = wrappers[id(sols[i])] = IndexSolutionLibrary(sols[i])
                entry = {"key": key, "index": value}
                if hasSpeed:
                    entry["speed"] = speeds[i]
                table.append(entry)
            table.sort(key=lambda r: r["key"])

        return cls(properties, table, distance, d.get("useKdTree", False))

    @property
    def tag(self):
        return self.__class__.Tag

    def merge(self, other):
        assert self.__class__ == other.__class__ \
                and self.properties == other.properties \
                and self.distance == other.distance

        if isinstance(self.table, MatchingTable) and isinstance(other.table, MatchingTable):
            self.table += other.table
        elif len(other.table) == 0:
            pass
        elif len(self.table) == 0:
            # Later merges replace the columns, but mutate the table object.
            self.table = copy.copy(other.table)
        else:
            # Mixed or legacy forms merge as row dicts, as before.
            mine = self.table.toRows() if isinstance(self.table, MatchingTable) else self.table
            theirs = other.table.toRows() if isinstance(other.table, MatchingTable) else other.table
            self.table = mine + theirs

        # useKdTree is a property of the merged table, not of either contributor. OR rather
        # than assert: logic files that share a key are written independently, and requiring
        # them to agree on an index-only flag would make adding the key to one of them a
        # build error rather than an opt-in.
        self.useKdTree = self.useKdTree or other.useKdTree

        self.table.sort(key=lambda r: r["key"])

    def remapSolutionIndices(self, indexMap):
        pass

    def __init__(self, properties, table, distance, useKdTree=False):
        self.properties = properties
        self.table = table
        self.distance = distance
        self.useKdTree = useKdTree

class FreeSizeLibrary:
    Tag = "FreeSize"
    StateKeys = [("type", "tag"), "table"]

    @classmethod
    def FromOriginalState(cls, d, solutions):
        origTable = d["table"]

        table = []

        try:
            indexStart  = origTable[0]
            indexOffset = origTable[1]
            for index in range(indexStart, indexStart + indexOffset):
                value = IndexSolutionLibrary(solutions[index])
                entry = {"index": value}
                table.append(entry)
        except KeyError:
            pass

        return cls(table)

    @property
    def tag(self):
        return self.__class__.Tag

    def merge(self, other):
        assert self.__class__ == other.__class__

        self.table += other.table

    def remapSolutionIndices(self, indexMap):
        pass

    def __init__(self, table):
        self.table = table

class PredictionLibrary:
    Tag = "Prediction"
    StateKeys = [("type", "tag"), "table"]

    @classmethod
    def FromOriginalState(cls, d, solutions):
        origTable = d["table"]

        table = []

        try:
            indexStart  = origTable[0]
            indexOffset = origTable[1]
            for index in range(indexStart, indexStart + indexOffset):
                value = IndexSolutionLibrary(solutions[index])
                table.append(value)
        except KeyError:
            pass

        return cls(table)

    @property
    def tag(self):
        return self.__class__.Tag

    def merge(self, other):
        assert self.__class__ == other.__class__

        self.table += other.table

    def remapSolutionIndices(self, indexMap):
        pass

    def __init__(self, table):
        self.table = table

class MLPClassificationLibrary:
    Tag = "MLPClassification"
    StateKeys = [("type", "tag"), "table", "mlp", "problemFeatures"]

    @classmethod
    def FromOriginalState(cls, d, solutions):
        origTable = d["table"]
        table = []

        try:
            indexStart  = origTable[0]
            indexOffset = origTable[1]
            for index in range(indexStart, indexStart + indexOffset):
                value = IndexSolutionLibrary(solutions[index])
                table.append(value)
        except KeyError:
            pass

        mlp = d["mlp"]
        problem_features = d["problemFeatures"]
        return cls(table, mlp, problem_features)

    @property
    def tag(self):
        return self.__class__.Tag

    def merge(self, other):
        raise RuntimeError(
            "MLPClassificationLibrary does not support merging."
        )

    def remapSolutionIndices(self, indexMap):
        pass

    def __init__(self, table, mlp, problem_features):
        self.table = table
        self.mlp = mlp
        self.problemFeatures = problem_features


class ProblemMapLibrary:
    Tag = "ProblemMap"
    StateKeys = [("type", "tag"), ("property", "mappingProperty"), ("map", "mapping")]

    def __init__(self, mappingProperty=None, mapping=None):
        self.mappingProperty = mappingProperty
        self.mapping = mapping

    @property
    def tag(self):
        return self.__class__.Tag

    def merge(self, other):
        assert self.__class__ == other.__class__ and self.tag == other.tag and self.mappingProperty == other.mappingProperty

        for key, value in list(other.mapping.items()):
            if key in self.mapping:
                self.mapping[key].merge(value)
            else:
                self.mapping[key] = value

    def remapSolutionIndices(self, indexMap):
        for key, value in list(self.mapping.items()):
            value.remapSolutionIndices(indexMap)


class PredicateLibrary:
    StateKeys = [("type", "tag"), "rows"]

    def __init__(self, tag=None, rows=None):
        self.tag = tag
        if rows is None: rows = []
        self.rows = rows

    def merge(self, other):
        assert self.__class__ == other.__class__ and self.tag == other.tag

        rowPreds = [r["predicate"] for r in self.rows]

        for row in other.rows:
            if row["predicate"] in rowPreds:
                myRownum = rowPreds.index(row["predicate"])
                self.rows[myRownum]["library"].merge(row["library"])
            else:
                self.rows.append(row)

        if not self.rows:
            # Both are the empty tree of a file kept only for its stub targets.
            return
        if self.rows[0]["library"].tag == "Placeholder":
            # Sort to ensure pure gemm can be search first
            self.rows.sort(key=lambda x: len(x["library"].filenamePrefix))
        else:
            # Sort to ensure consistent fallback logic.
            self.rows.sort(key=lambda x: x["predicate"])

    def remapSolutionIndices(self, indexMap):
        for row in self.rows:
            row["library"].remapSolutionIndices(indexMap)


class MasterSolutionLibrary:
    StateKeys = ["solutions", "library"]

    @staticmethod
    def hardware(d, library, placeholderName, lazyLibrary, logicFile=None):
        """Build the Hardware-level PredicateLibrary row and update the
        placeholder filename.

        Lifted out of ``FromOriginalState`` so the placeholder-suffix gating
        invariant (the ``_ID<chipid>`` suffix must only be appended when the
        runtime ``HardwarePredicate`` also discriminates on chip-id, see
        ``Hardware.HardwarePredicate.FromHardware`` and
        ``supportsChipIdPredicate``) can be exercised behaviorally rather than
        by source-string inspection.
        """
        devicePart = d["ArchitectureName"]
        cuCount = d["CUCount"]

        pciChipId = d.get("DeviceNames", None)

        newLib = PredicateLibrary(tag="Hardware")
        if devicePart == "fallback":
            pred = Hardware.HardwarePredicate("TruePred")
        else:
            pred = Hardware.HardwarePredicate.FromHardware(
                gfxToIsa(devicePart), cuCount, pciChipId, logicFile=logicFile
            )

        newLib.rows.append({"predicate": pred, "library": library})

        if lazyLibrary:
            if cuCount: placeholderName += "_CU" + str(cuCount)
            # Only append the chip-id suffix on architectures whose runtime
            # HardwarePredicate also includes the chip-id discriminator
            # (see Hardware.HardwarePredicate.FromHardware). Otherwise the
            # filename diverges between sibling YAMLs while their predicates
            # remain equal, producing PredicateLibrary.merge collisions whose
            # PlaceholderLibrary children silently drop one leaf.
            if pciChipId and supportsChipIdPredicate(devicePart):
                # Convert device names list to a sanitized string for filename
                # e.g., ['Device 75a0', 'Device 75b0'] -> 'ID75a0-75b0'
                if isinstance(pciChipId, list):
                    chipIdStr = '-'.join([str(d).replace('Device ', '').strip() for d in pciChipId])
                else:
                    chipIdStr = str(pciChipId).replace('Device ', '').strip()
                placeholderName += "_ID" + chipIdStr
            placeholderName += "_" + str(devicePart)

        return newLib, placeholderName

    @classmethod
    def FixSolutionIndices(cls, solutions):
        # fix missing and duplicate solution indices.
        try:
            maxSolutionIdx = max([s.index for s in solutions if s.index is not None])
        except ValueError:
            maxSolutionIdx = -1

        solutionsSoFar = set()
        for solution in solutions:
            if solution.index is None or solution.index in solutionsSoFar:
                maxSolutionIdx += 1
                solution.index = maxSolutionIdx
            else:
                solutionsSoFar.add(solution.index)

    @classmethod
    def FromOriginalState(cls,
                          origData,
                          origSolutions,
                          splitGSU: bool,
                          printSolutionRejectionReason: bool,
                          printIndexAssignmentInfo: bool,
                          assembler,
                          isaInfoMap: Dict[str, IsaInfo],
                          lazyLibraryLoading: bool,
                          logicFile=None,
                          solutionClass=Contractions.Solution,
                          libraryOrder=None,
                          placeholderName='TensileLibrary',
                          externalRefs=None):

        # functions for creating each "level" of the library
        def hardware(d, problemType, solutions, library, placeholderName):
            return cls.hardware(d, library, placeholderName, lazyLibrary, logicFile=logicFile)

        def operationIdentifier(d, problemType, solutions, library, placeholderName):
            operationID = problemType.operationIdentifier
            prop = Properties.Property("OperationIdentifier")
            mapping = {operationID: library}

            newLib = ProblemMapLibrary(prop, mapping)

            if lazyLibrary:
                placeholderName += "_" + operationID

            return newLib, placeholderName

        def performanceMetric(d, problemType, solutions, library, placeholderName):
            if d.get("PerfMetric", "DeviceEfficiency") != "DeviceEfficiency":
                predicate = Properties.Predicate(tag=d["PerfMetric"])
            else:
                predicate = Properties.Predicate(tag="TruePred")
            newLib = PredicateLibrary(tag="Problem")
            newLib.rows.append({"predicate": predicate, "library": library})

            if lazyLibrary and predicate.tag != "TruePred":
                placeholderName += "_" + predicate.tag

            return newLib, placeholderName

        def predicates(d, problemType, solutions, library, placeholderName):
            predicates = problemType.predicates(includeBatch=True, includeType=True)
            predicate = Contractions.ProblemPredicate.And(predicates)

            newLib = PredicateLibrary(tag="Problem")
            newLib.rows.append({"predicate": predicate, "library": library})

            if lazyLibrary:
                placeholderName += problemType.placeholderStr(includeBatch=True, includeType=True)

            return newLib, placeholderName

        def placeholder(d, problemType, solutions, library, placeholderName):
            newLib = PlaceholderLibrary(placeholderName)
            return newLib, placeholderName

        def selection(d, problemType, solutions, library, placeholderName):
            if d["LibraryType"] == "Matching":
                if externalRefs:
                    # Rows name stubs by SolutionIndex, so the lookup is by
                    # index rather than by position, as it is for other files.
                    # splitExternalStubs has already rejected a missing or
                    # reused index, so index repair changed none of them.
                    solutions = {s.index: s for s in solutions}
                    solutions.update((ref.libraryLogicIndex, ref) for ref in externalRefs)
                if d["Library"]["distance"] == "Equality":
                    predicate = Properties.Predicate(tag="EqualityMatching")
                elif d["Library"]["distance"] == "Range":
                    predicate = Properties.Predicate(tag="RangeMatching")
                elif d["Library"]["distance"] == "MeshBased":
                    # Regions where the mesh is active, or no value when it is active everywhere.
                    regions = tuple(tuple(r) for r in d["Library"].get("meshRegions", ()))
                    predicate = Properties.Predicate(tag="MeshBasedMatching", value=regions or None)
                else:
                    predicate = Properties.Predicate(tag="GridBasedMatching") # to make different from TruePred

                matchingLib = MatchingLibrary.FromOriginalState(d["Library"], solutions, d["ProblemType"])
                library = PredicateLibrary(tag="Problem")
                library.rows.append({"predicate": predicate, "library": matchingLib})
            elif d["LibraryType"] == "FreeSize":
                predicate = Properties.Predicate(tag="FreeSizeMatching")

                freesizeLib = FreeSizeLibrary.FromOriginalState(d["Library"], solutions)
                library = PredicateLibrary(tag="Problem")
                library.rows.append({"predicate": predicate, "library": freesizeLib})
            elif d["LibraryType"] == "Prediction":
                predicate = Properties.Predicate(tag="PredictionMatching") # So that FreeSize / Prediction can co-exist

                predictionLib = PredictionLibrary.FromOriginalState(d["Library"], solutions)
                library = PredicateLibrary(tag="Problem")
                library.rows.append({"predicate": predicate, "library": predictionLib})
            elif d["LibraryType"] == "MLPClassification":
                predicate = Properties.Predicate(tag="TruePred")

                regressionLib = MLPClassificationLibrary.FromOriginalState(d["Library"], solutions)
                library = PredicateLibrary(tag="Problem")
                library.rows.append({"predicate": predicate, "library": regressionLib})
            else:
                assert 0 and "Unrecognized LibraryType."

            if lazyLibraryLoading:
                computeInputTypeStr = str(problemType.computeInputTypeA)
                if problemType.computeInputTypeA != problemType.computeInputTypeB:
                    computeInputTypeStr = str(problemType.computeInputTypeA) + str(problemType.computeInputTypeB)
                placeholderName += '_' + str(problemType.aType) + str(problemType.bType)
                placeholderName += '_' + str(problemType.cType) + computeInputTypeStr
                if problemType.activationType != 'none':
                    if str(problemType.activationType).upper() == 'ALL':
                        placeholderName += "_A"
                    elif str(problemType.activationType).upper() == 'HIPBLASLT_ALL':
                        placeholderName += "_HA"
                    else:
                        placeholderName += "_%s"%str(problemType.activationType).upper()

                # '<free>x' is prefixed only for a 2D scaling tile, keeping every
                # previously generated placeholder name unchanged.
                if problemType.mxBlockA:
                    tile = str(problemType.mxBlockA)
                    if problemType.mxBlockFreeA != 1:
                        tile = str(problemType.mxBlockFreeA) + 'x' + tile
                    placeholderName += ('_MXA' + str(problemType.mxTypeA) + 'B' + tile)
                if problemType.mxBlockB:
                    tile = str(problemType.mxBlockB)
                    if problemType.mxBlockFreeB != 1:
                        tile = str(problemType.mxBlockFreeB) + 'x' + tile
                    placeholderName += ('_MXB' + str(problemType.mxTypeB) + 'B' + tile)

                if problemType.swizzleTensorA:
                    placeholderName += '_STA'

                if problemType.swizzleTensorB:
                    placeholderName += '_STB'

                if problemType.useBias:
                    placeholderName += '_Bias'
                if problemType.useE:
                    placeholderName += '_Grad' if problemType.useGradient else '_Aux'
                if problemType.groupedGemm:
                    placeholderName += "_GG"
                else:
                    placeholderName += "" if problemType.stridedBatched else "_GB" # legacy
                if problemType.useScaleAB == "Scalar":
                    placeholderName += '_SAB'
                elif problemType.useScaleAB == "Vector":
                    placeholderName += '_SABV'
                groups = problemType.scaleBlockSizesA
                if groups:
                    # Runtime-group kernels share one table; fixed-group kernels
                    # and different quantization modes still need separate tables.
                    groupTag = ('G' + 'x'.join(map(str, groups)) if len(groups) > 1
                                else str(groups[0]))
                    placeholderName += ('_SABB' + groupTag
                                        + '_ZP' + str(int(problemType.scaleZeroPointA))
                                        + '_' + problemType.int4EncodingA)
                if problemType.useScaleCD:
                    placeholderName += '_SCD'
                if problemType.useScaleAlphaVec:
                    placeholderName += '_SAV'
                if problemType.sparse:
                    placeholderName += '_SPB' if problemType.sparse == 2 else '_SPA'
                    placeholderName += "ML" + str(problemType.metadataLayout)
                if not problemType.f32XdlMathOp.isSingle() and problemType.computeInputTypeA.isSingle() and problemType.computeInputTypeB.isSingle():
                    placeholderName += '_M' + str(problemType.f32XdlMathOp)
                if problemType.supportDeviceUserArguments:
                    placeholderName += '_UA'
                if getattr(problemType, 'useGateResidual', False):
                    placeholderName += '_GateRes'
            return library, placeholderName

        # end library creation functions

        if libraryOrder is None:
            if lazyLibraryLoading:
                libraryOrder = [
                    hardware, operationIdentifier, performanceMetric, predicates,
                    placeholder, selection
                ]
            else:
                libraryOrder = [
                    hardware, operationIdentifier, performanceMetric, predicates,
                    selection
                ]
        #assert libraryOrder[-1] == selection

        lazyLibrary = None
        if placeholder in libraryOrder:
            placeholderIndex = libraryOrder.index(placeholder) + 1
            lazyLibrary, placeholderName = \
                MasterSolutionLibrary.FromOriginalState(origData,
                                                        origSolutions,
                                                        splitGSU,
                                                        printSolutionRejectionReason,
                                                        printIndexAssignmentInfo,
                                                        assembler,
                                                        isaInfoMap,
                                                        lazyLibraryLoading,
                                                        logicFile,
                                                        solutionClass,
                                                        libraryOrder[placeholderIndex:],
                                                        placeholderName,
                                                        externalRefs)
            libraryOrder = libraryOrder[0:placeholderIndex]
            origSolutions = []
            externalRefs = None

        problemType = Contractions.ProblemType.FromOriginalState(origData["ProblemType"])
        allSolutions = [solutionClass.FromSolutionStruct(
                            s,
                            splitGSU,
                            printSolutionRejectionReason,
                            printIndexAssignmentInfo,
                            assembler,
                            isaInfoMap
                        ) for s in origSolutions]
        cls.FixSolutionIndices(allSolutions)

        # library is constructed in reverse order i.e. bottom-up
        library = None
        placeholderLibrary = None
        for libName in reversed(libraryOrder):
            library, placeholderName = libName(origData, problemType, allSolutions, library,
                                               placeholderName)
            if libName == placeholder:
                placeholderLibrary = library

        solutions = {s.index: s for s in allSolutions}
        rv = cls(solutions, library)
        # Stubs are checked against the ProblemType of their target's logic
        # file, not the one each solution derives from it.
        for s in allSolutions:
            s.libraryProblemType = problemType
        for ref in externalRefs or ():
            ref.problemType = problemType
            rv.externals.append(ref)
        if lazyLibrary and placeholderLibrary:
            rv.lazyLibraries[placeholderName] = lazyLibrary
            placeholderLibrary.filenamePrefix = placeholderName

        return rv, placeholderName

    @classmethod
    def BenchmarkingLibrary(
        cls,
        solutions,
        assembler,
        splitGSU: bool,
        printSolutionRejectionReason: bool,
        printIndexAssignmentInfo: bool,
        isaInfoMap
    ):
        solutionObjs = list([Contractions.Solution.FromOriginalState(
                                 s._state,
                                 splitGSU,
                                 printSolutionRejectionReason,
                                 printIndexAssignmentInfo,
                                 assembler,
                                 isaInfoMap)
                            for s in solutions])
        cls.FixSolutionIndices(solutionObjs)

        predRows = list([{
            "predicate": s.problemPredicate,
            "library": SingleSolutionLibrary(s)
        } for s in solutionObjs])
        library = PredicateLibrary(tag="Problem", rows=predRows)

        solutionMap = {s.index: s for s in solutionObjs}

        return cls(solutionMap, library)

    def __init__(self, solutions, library, version=None):
        self.lazyLibraries = {}
        # ExternalSolution.ExternalSolutionRef of each stub this library's
        # tables name.
        self.externals = []
        # Target index of every stub of the architecture, on its master only;
        # set by ExternalSolution.resolveExternalSolutionRefs.
        self.externalTargets = []
        self.solutions = solutions
        self.library = library
        self.version = version

    def retainOnlySolutionsWithUids(self, uids: AbstractSet[int], architectureName: str) -> None:
        """Keep only the solutions with these SolutionUIDs, and no way to select them.

        For a logic file that the build loads only because a stub of another
        file names its solutions: the stub selects them, and none of the
        file's own rows is dispatched. Each shard is renamed with
        ``EXTERNAL_TARGETS_SHARD_SUFFIX``, so it does not merge into a shard of
        a dispatched file of the same name, and its kernels get their own code
        object. The suffix goes before the name's trailing ``_<arch>``, which
        the per-architecture Mapping keeps entries by.

        Args:
            uids: The SolutionUIDs to keep.
            architectureName: The logic file's ArchitectureName.

        Returns:
            None.

        Raises:
            None.
        """
        def retained(library: "MasterSolutionLibrary") -> Dict[int, Any]:
            """The solutions of *library* to keep.

            Args:
                library: This library or one of its shards.

            Returns:
                Its solutions with a kept SolutionUID, by index.

            Raises:
                None.
            """
            return {k: s for k, s in library.solutions.items() if s.solutionUid in uids}

        self.solutions = retained(self)
        self.library = PredicateLibrary(tag="Hardware")
        self.externals = []
        shards = {}
        for name, shard in self.lazyLibraries.items():
            shard.solutions = retained(shard)
            shard.library = PredicateLibrary(tag="Problem")
            shard.externals = []
            if shard.solutions:
                archSuffix = "_" + architectureName
                if name.endswith(archSuffix):
                    name = name[:-len(archSuffix)] + EXTERNAL_TARGETS_SHARD_SUFFIX + archSuffix
                else:
                    name += EXTERNAL_TARGETS_SHARD_SUFFIX
                shards[name] = shard
        self.lazyLibraries = shards

    def state(self):
        rv = {
            "solutions": state(self.solutions.values()),
            "library": state(self.library)
        }
        externals = getattr(self, "externals", None)
        if externals:
            rv["externals"] = externalsState(externals)
        externalTargets = getattr(self, "externalTargets", None)
        if externalTargets:
            rv["externalTargets"] = list(externalTargets)

        if self.version is not None:
            rv["version"] = self.version
        return rv

    def applyNaming(self, splitGSU: bool):
        for s in list(self.solutions.values()):
            # Hydrated once per solution: naming reads hundreds of state keys,
            # which on a CompactSolution would otherwise each be a fallback.
            kernel = hydrateSolution(s.originalSolution).getKernels()[0]
            s.name = getSolutionNameMin(kernel, splitGSU)
            s.kernelName = getKernelNameMin(kernel, splitGSU)

    def remapSolutionIndicesStartingFrom(self, curIndex):
        reIndexMap = {}
        solutionCopy = self.solutions
        self.solutions = dict()
        for k, s in solutionCopy.items():
            reIndexMap[s.index] = curIndex
            s.index = curIndex
            self.solutions[curIndex] = s
            curIndex += 1

        self.library.remapSolutionIndices(reIndexMap)

    def merge(self, other, startIndex=0):
        assert self.__class__ == other.__class__

        curIndex = max(startIndex, max(self.solutions.keys()) + 1 if self.solutions else 0)
        if self.lazyLibraries:
            # A library of only ExternalUID stubs has no solutions.
            curIndex = max(
                curIndex,
                max((max(lib.solutions.keys()) for lib in self.lazyLibraries.values() if lib.solutions),
                    default=-1) + 1)

        #Merge separate library files
        for name, lib in other.lazyLibraries.items():
            if name in self.lazyLibraries.keys():
                curIndex = self.lazyLibraries[name].merge(lib, curIndex)
            else:
                reIndexMap = {}
                newSolutions = {}

                for k, s in lib.solutions.items():
                    reIndexMap[s.index] = curIndex
                    s.index = curIndex
                    newSolutions[curIndex] = s
                    curIndex += 1

                lib.solutions = newSolutions
                lib.library.remapSolutionIndices(reIndexMap)

                self.lazyLibraries[name] = lib

        reIndexMap = {}
        for k, s in other.solutions.items():
            reIndexMap[s.index] = curIndex
            s.index = curIndex
            self.solutions[curIndex] = s
            curIndex += 1

        other.library.remapSolutionIndices(reIndexMap)

        self.library.merge(other.library)
        self.externals.extend(getattr(other, "externals", ()))

        return curIndex  #Next unused index

    @property
    def cpp_base_class(self):
        return "SolutionLibrary<ContractionProblemGemm, ContractionSolution>"

    @property
    def cpp_class(self):
        return "MasterSolutionLibrary<ContractionProblemGemm, ContractionSolution>"
