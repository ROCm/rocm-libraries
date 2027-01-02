# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TensileLite as the certificate oracle of a zero-shot library. Kernels come from parameters alone.

A kernel is a set of tuning parameters (a genome). The oracle derives it exactly as a
TensileLite benchmark step derives one fork permutation (``BenchmarkProcess`` for the problem
type, then ``_build_and_validate_solution``) against the target's ISA capabilities, probed with
the ROCm compiler. No GPU and no logic file are involved. A genome the generator accepts gets a
certificate, which is its derived state, the generator's verdict and a digest. A refused genome
keeps the generator's own reasons.

The problem type of each label comes from TensileLite's typed-GEMM table (``coverage.fields``),
never from a logic file.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import itertools
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field

from ..corpus import _GENERATOR_LOCK
from . import axes, coverage

# The epilogue of the hipBLASLt API a library serves out of the box, that is a bias vector, the
# fused activations and a per-row alpha vector, with the user-argument (grouped) entry. Each is
# a runtime switch of the kernel; a feature the generator refuses for a type is dropped for it.
EPILOGUE = dict(UseBias=1, Activation=True, ActivationType="hipblaslt_all", UseScaleAlphaVec=1)
# What a helper is sent before a genome it is to assemble, not derive for its certificate, and
# what stands for the assembler's verdict on a kernel where there is none. The latter is a
# constant, made of nothing the failure that left none could break.
ASSEMBLE = "assemble"
UNANSWERED = ("unanswered",)
_NOT_GIVEN = object()  # in a batch of kernels, one that no helper was given


class ToolError(RuntimeError):
    """The toolchain failed without a diagnostic. No verdict on the kernel or the type."""


class ProblemRefused(ValueError):
    """TensileLite's ProblemType refused the problem type (its own words)."""


def answered(verdict):
    """Whether ``verdict`` is the assembler's on a kernel (None if it assembles, else its words)
    and not ``UNANSWERED``."""
    return verdict is None or type(verdict) is str


@functools.lru_cache(maxsize=None)
def toolchain(arch):
    """TensileLite's assembler and ISA capabilities of ``arch``, probed once, for callers that
    derive many problem types (``Oracle(..., toolchain=toolchain(arch))``)."""
    from tensilelite.Kintsugi.logic_loader import _toolchain

    try:
        return _toolchain(arch)
    except ValueError as error:
        raise ToolError(str(error)) from None


def problem_type(label, layout, epilogue=True):
    """The ProblemType mapping of one label and layout (N, T or C per operand; C conjugates)."""
    fields = dict(OperationType="GEMM", UseBeta=True, Batched=True, **coverage.fields(label))
    for side, op in zip("AB", layout):
        fields[f"Transpose{side}"] = op != "N"
        if op == "C":
            fields[f"ComplexConjugate{side}"] = True
    if epilogue:
        # A form keeps the part of the epilogue that leaves its equality classes alone.
        fields.update(
            EPILOGUE if label == coverage.base(label) else axes.epilogue(fields, EPILOGUE)
        )
    return fields


def genome_key(genome):
    return json.dumps(genome, sort_keys=True, separators=(",", ":"))


@dataclass
class Certificate:
    """The generator's verdict on one genome."""

    genome: dict
    legal: bool
    reasons: list = field(default_factory=list)
    state: dict | None = None  # the derived state, serialized as a logic file stores it
    solution: object = None  # the derived TensileLite Solution (only while in memory)
    digest: str = ""


class Oracle:
    """Derive genomes for one (architecture, problem type) with TensileLite, on the CPU."""

    def __init__(self, arch, ptype, toolchain=None):
        self.arch = arch
        self._toolchain = toolchain
        self.requested_type = deepcopy(ptype)
        self.cache = {}
        self.derived = 0
        self.codegens = 0
        self._writer = None
        self._helpers = None
        with self._generator():
            self._setup()

    @contextlib.contextmanager
    def _generator(self):
        from tensilelite.Kintsugi.space.config import _generator_state

        with _GENERATOR_LOCK, contextlib.redirect_stdout(io.StringIO()), _generator_state():
            if getattr(self, "_settings", None) is not None:
                import rocisa
                from tensilelite.Common.GlobalParameters import assignGlobalParameters

                rocisa.rocIsa.getInstance().setData(self._isa_data)
                assignGlobalParameters({}, self.capabilities)
            yield

    def _setup(self):
        import rocisa
        from tensilelite.BenchmarkStructs import BenchmarkProcess
        from tensilelite.Common.GlobalParameters import assignGlobalParameters
        from tensilelite.Common.Types import makeDebugConfig
        from tensilelite.Kintsugi.logic_loader import _toolchain

        try:
            self.assembler, self.capabilities = self._toolchain or _toolchain(self.arch)
        except ValueError as error:
            raise ToolError(str(error)) from None
        assignGlobalParameters({}, self.capabilities)
        self._isa_data = rocisa.rocIsa.getInstance().getData()
        self._settings = {}
        self.debug = makeDebugConfig({})
        self.isa = next(iter(self.capabilities))
        exact = [128, 128, 1, 128]
        if self.requested_type.get("FusedA2A", "Disabled") != "Disabled":
            exact = {"sizes": exact, "world": 2}  # a fused A2A problem names its device count
        size = {
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [{"DepthU": [32]}],
            "BenchmarkFinalParameters": [
                {"ProblemSizes": [{"Exact": exact}]},
                # Client-only arguments a benchmark config must name for these features.
                {"BiasTypeArgs": ["s"]},
                {"ActivationArgs": [[{"Enum": "relu"}]]},
            ],
        }
        try:
            process = BenchmarkProcess(
                deepcopy(self.requested_type),
                size,
                False,
                keyPathPrefix="zero-shot",
                srcFile="zero-shot.yaml",
                gfxName=self.arch,
            )
        except (Exception, SystemExit) as error:  # noqa: BLE001 - TensileLite's own refusal
            raise ProblemRefused(f"TensileLite refused the problem type: {error}"[:600]) from None
        self.problem = process.problemType
        self.problem_name = str(process.problemType)
        self.constants = dict(process[0].constantParams)
        self.constants.pop("DepthU", None)
        caps = self.capabilities[self.isa]
        self.facts = {
            "isa": list(self.isa),
            "wave32": bool(caps.archCaps.get("HasWave32")),
            "wmma": bool(caps.asmCaps.get("HasWMMA") or caps.asmCaps.get("HasWMMA_V1")),
            "mfma": bool(caps.asmCaps.get("HasMFMA")),
            "lds_bytes": int(caps.archCaps.get("DeviceLDS", 65536) or 65536),
        }

    def derive(self, genome):
        """The certificate of ``genome`` (a dict of tuning parameters); cached by content."""
        return self.derive_many([genome])[0]

    def derive_many(self, genomes):
        """Certificates of ``genomes``, derived in one generator session; cached by content."""
        keys = [genome_key(genome) for genome in genomes]
        missing = [(key, genome) for key, genome in zip(keys, genomes) if key not in self.cache]
        if missing and self._helpers is not None:
            self._derive_shared(missing)
        elif missing:
            with self._generator():
                for key, genome in missing:
                    if key not in self.cache:
                        self.cache[key] = self._derive(genome)
        return [self.cache[key] for key in keys]

    def use_helpers(self, pool):
        """Derive the uncached genomes of each later batch with ``pool`` (``helpers.HelperPool``)
        beside this process. Certificates, cache and counters are the same as without it, except
        that a certificate a helper derived carries no ``solution``, so ``assembles`` refuses
        it. A helper assembles its kernel (``assemble_many``), or it is derived again first.

        The helpers take this oracle's toolchain and ISA data, so they do not probe the
        assembler again.
        """
        pool.install(
            "derive",
            _helper,
            type(self),
            self.arch,
            self.requested_type,
            (self.assembler, self.capabilities),
            self._isa_data,
        )
        self._helpers = pool

    def _derive_shared(self, missing):
        """Cache the certificates of ``missing`` (key, genome pairs), each key derived once, by
        a helper or here. Results are placed by request, so the cache does not depend on which
        process derived what or in which order they finished."""
        unique = {}
        for key, genome in missing:
            unique.setdefault(key, genome)
        with self._generator():
            # Shared if helpers may run. One without a CPU slot leaves its genomes here.
            if len(unique) > 1 and self._helpers.grow():
                counters, replayed = (self.derived, self.codegens), []

                def alone():
                    """The batch as this process alone derives it. A derivation that raises
                    leaves the counters, the cache and the error it leaves without helpers."""
                    replayed.append(True)
                    self.derived, self.codegens = counters
                    for key, genome in unique.items():
                        if key not in self.cache:
                            self.cache[key] = self._derive(genome)

                def local(genome):
                    return self._derive(genome)

                local.replay = alone
                try:
                    found = self._helpers.map("derive", list(unique.values()), local=local)
                except Exception:
                    # A helper was lost (it died, or what it sent cannot be read), and nothing is
                    # computed again for it. What this process derived of the batch by then
                    # depends on which calls the helpers took, and is not counted.
                    if not replayed and self._helpers.report()["failed"] is not None:
                        self.derived, self.codegens = counters
                    raise
            else:  # nothing to share, or no helper to share it with, so as without a pool
                for key, genome in unique.items():
                    if key not in self.cache:
                        self.cache[key] = self._derive(genome)
                return
        for (key, genome), result in zip(unique.items(), found):
            if not isinstance(result, Certificate):  # a helper's
                legal, reasons, state, digest, codegens = result
                self.derived += 1
                self.codegens += codegens
                result = Certificate(genome, legal, reasons, state, None, digest)
            self.cache[key] = result

    @staticmethod
    def _load_isa(data):
        """Give this process the ISA table of the process that probed the assembler."""
        import rocisa

        rocisa.rocIsa.getInstance().setData(data)

    def _derive(self, genome):
        from tensilelite.BenchmarkProblems import _build_and_validate_solution
        from tensilelite.Common.TypeValidationErrors import ConfigTypeError
        from tensilelite.Kintsugi.space.config import _rejections

        self.derived += 1
        request = {"ProblemType": deepcopy(self.problem.state), "ISA": self.isa}
        request.update(self.constants)
        request.update(deepcopy(genome))
        outcome = {}
        with _rejections() as reasons:
            try:
                solution = _build_and_validate_solution(
                    request,
                    self.assembler,
                    self.debug,
                    self.capabilities,
                    silent=True,
                    outcome=outcome,
                )
            except ConfigTypeError as error:
                return Certificate(genome, False, [f"type refused: {error}"])
            except SystemExit:
                return Certificate(
                    genome, False, list(dict.fromkeys(reasons))[:3] + ["TensileLite exited"]
                )
        if solution is None:
            found = list(dict.fromkeys(reasons)) or [
                outcome.get("error") or outcome.get("check") or "refused without a reason"
            ]
            return Certificate(genome, False, found[:4])
        failure = self._codegen(solution)
        if failure is not None:
            return Certificate(genome, False, [f"codegen: {failure}"])
        state = solution_state(solution)
        digest = hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()
        return Certificate(genome, True, [], state, solution, digest)

    def _codegen(self, solution):
        """None if TensileLite's kernel writer generates every kernel of ``solution``, else why.

        Deriving a solution checks its parameters, not its code. Register allocation (a kernel
        whose VGPRs overflow) and epilogue support are only known when the assembly is written.
        This runs the hipBLASLt build's own per-kernel step (``processKernelSource`` of
        ``tensilelite create-library``) on the CPU, without assembling.
        """
        import rocisa
        from tensilelite.create_library.run import processKernelSource
        from tensilelite.KernelWriterAssembly import KernelWriterAssembly

        self.codegens += 1
        if self._writer is None:
            self._writer = KernelWriterAssembly(self.assembler, self.debug)
        isa = rocisa.rocIsa.getInstance()
        data, options = isa.getData(), isa.getOutputOptions()
        options.outputNoComment = True
        for kernel in solution.getKernels():
            text = io.StringIO()
            try:
                with contextlib.redirect_stdout(text):
                    result = processKernelSource(self._writer, data, options, False, kernel)
            except SystemExit as error:  # TensileLite's printExit
                lines = [line for line in text.getvalue().splitlines() if line.strip()]
                return f"TensileLite exited ({error}): {lines[-1] if lines else ''}"[:300]
            except Exception as error:  # the writer's own assertion or lookup failures
                return f"{type(error).__name__}: {error}"[:300]
            if result.err:
                lines = [line for line in text.getvalue().splitlines() if line.strip()]
                why = next((line for line in lines if "overflowed" in line), None)
                why = why or next((line for line in lines if "Failed to generate" in line), "")
                return (why.split(": ", 2)[-1] if why else f"error {result.err}")[:300]
        return None

    def assembles(self, certificate):
        """None if the ROCm assembler accepts every kernel of a legal certificate, else its error.

        Code generation does not check that the target has the instructions it writes (a WMMA
        of a type the ISA lacks is still written); the assembler does. A failure without an
        assembler diagnostic (a broken launcher, a missing tool) raises ToolError. CPU only.
        """
        import tempfile

        import rocisa
        from tensilelite.create_library.run import processKernelSource

        if certificate.solution is None:
            raise ValueError("this certificate has no Solution to assemble (a helper derived it)")
        with self._generator(), tempfile.TemporaryDirectory(prefix="kintsugi-asm-") as scratch:
            isa = rocisa.rocIsa.getInstance()
            data, options = isa.getData(), isa.getOutputOptions()
            for index, kernel in enumerate(certificate.solution.getKernels()):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = processKernelSource(self._writer, data, options, False, kernel)
                source = f"{scratch}/{index}.s"
                with open(source, "wb" if isinstance(result.src, bytes) else "w") as handle:
                    handle.write(result.src)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assembler(
                            self.arch, result.wavefrontSize, source, f"{scratch}/{index}.o"
                        )
                except OSError as error:
                    raise ToolError(f"the assembler could not run: {error}"[:400]) from None
                except RuntimeError as error:
                    text = str(error).replace("\\n", "\n")
                    # clang's diagnostics name the source line, as "<file>:<line>:<col>: error: ..."
                    lines = re.findall(r":\d+:\d+: error: (.*)", text)
                    code = next(
                        (line.strip() for line in text.splitlines() if line.startswith("v_")), ""
                    )
                    if not lines:
                        raise ToolError(f"the assembler failed without a diagnostic: {text}"[:400])
                    return f"{lines[0]}: {code}"[:200]
        return None

    def assemble_many(self, certificates):
        """What the helpers say of each of ``certificates``, in their order. That is the
        assembler's verdict on its kernel as ``assembles`` gives it (None, or its words), or
        ``UNANSWERED`` where there is none (``answered`` tells them apart).

        The helpers that may run assemble the kernels side by side, each kernel once
        however often it is listed. A helper derives the genome again to have its Solution,
        which no counter counts. This only fills verdicts ahead of a loop that assembles
        (``Space.probe``'s, ``Synthesis.add``'s). It raises nothing of the tool or the
        generator, changes no counter and no cache, and a helper's failure of any kind is no
        verdict. This process assembles nothing here, and waits for no helper that has no
        CPU slot. Where there is no verdict, the loop makes the library's own attempt at its
        own point, as without helpers.
        """
        certificates = list(certificates)
        keys = [genome_key(certificate.genome) for certificate in certificates]
        unique = dict(zip(keys, certificates))
        verdicts = dict.fromkeys(unique, UNANSWERED)
        waiting = list(unique)  # the kernels no helper was given yet
        # The pool is asked, before each batch, how many helpers the batch has.
        while waiting and self._helpers is not None and self._helpers.grow():
            # A pool computes with its owner what its helpers do not take. This owner answers
            # such a call with nothing. Such a call is the one more than there are kernels (the
            # last, which no helper is given) or one a helper hands back for want of a CPU slot.
            requests = [(ASSEMBLE, unique[key].genome) for key in waiting] + [(ASSEMBLE, None)]
            found = self._helpers.map("derive", requests, local=lambda _request: _NOT_GIVEN)
            given = {key: said for key, said in zip(waiting, found) if said is not _NOT_GIVEN}
            if not given:  # no helper took a kernel, so the rest is the loops'
                break
            verdicts.update(given)
            waiting = [key for key in waiting if key not in given]
        return [verdicts[key] for key in keys]

    def in_order(self, start, genomes):
        """Put the certificates cached after the first ``start`` in the order ``derive_many``
        caches them when it is asked for ``genomes`` one request at a time.

        Requests grouped for the helpers are made in another order than one at a time. What
        was derived is the same; ``cache`` lists it in the order of a process that asks one at
        a time, which is the order its kernels are read in (``Synthesis.derived_kernels``).
        """
        late = set(itertools.islice(self.cache, start, None))
        for key in map(genome_key, genomes):
            if key in late:
                late.remove(key)
                self.cache[key] = self.cache.pop(key)

    def rewind(self, start, counters):
        """Go back to the first ``start`` certificates and to ``counters`` (``derived``,
        ``codegens``), and derive without helpers from here on. A request that failed while it
        was answered in batches is asked again from that point, by this process alone."""
        for key in list(itertools.islice(self.cache, start, None)):
            del self.cache[key]
        self.derived, self.codegens = counters
        self._helpers = None

    def instruction(self, shape, mx_block=0):
        """``(mnemonic, refusal)`` of the matrix instruction ``shape`` emits for these types
        (the scaled one of an MX block of ``mx_block`` elements).

        TensileLite names the instruction; the target's assembler, given the bare mnemonic,
        says "too few operands" when the ISA has it and "invalid instruction" when it does not.
        ``refusal`` is that diagnostic, or None when the instruction exists. CPU only.
        """
        import subprocess

        from tensilelite.Common.DataType import DataType
        from tensilelite.Common.MatrixInstructionNaming import matrixInstructionMnemonic
        from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

        state = self.problem.state
        xdl = bool(state.get("F32XdlMathOp")) and DataType(state["F32XdlMathOp"]).isXFloat32()
        a, b = (DataType("X") if xdl else state[f"MacDataType{side}"] for side in "AB")
        caps = self.capabilities[self.isa].asmCaps
        try:
            mnemonic = matrixInstructionMnemonic(
                self.isa,
                32 if self.facts["wave32"] else 64,
                list(shape),
                a,
                b,
                state["ComputeDataType"],
                hasMFMA=bool(caps.get("HasMFMA")),
                mxBlock=mx_block,
            )
        except Exception as error:  # noqa: BLE001 - no name, no capability fact
            return None, f"unnamed: {error}"[:200]
        try:
            run = subprocess.run(
                [validateToolchain(ToolchainDefaults.CXX_COMPILER), "-x", "assembler"]
                + ["-target", "amdgcn-amd-amdhsa", f"-mcpu={self.arch}", "-c", "-o", "/dev/null"]
                + ["-"],
                input=mnemonic + "\n",
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, ImportError, subprocess.SubprocessError) as error:
            raise ToolError(f"the assembler could not run: {error}") from None
        found = re.findall(r"error: (.*)", run.stderr)
        if not found:
            raise ToolError(f"the assembler gave no diagnostic for a bare {mnemonic}")
        return mnemonic, None if "too few operands" in found[0] else found[0]


def _helper(cls, arch, ptype, toolchain, isa_data):
    """In a helper process, the function that derives one genome for the owner's oracle and
    returns what synthesis reads of a certificate, ``(legal, reasons, state, digest, codegens)``.
    Given ``(ASSEMBLE, genome)`` it derives the genome and returns what ``assembles`` says of
    it, so one oracle and one kernel writer serve both. Whatever fails here on the way is no
    verdict (``UNANSWERED``), never the owner's failure (``Oracle.assemble_many``).

    The oracle is set up from the owner's toolchain and ISA data, and nothing is cached,
    because the owner keeps every answer.
    """
    cls._load_isa(isa_data)
    oracle = cls(arch, ptype, toolchain=toolchain)

    def derive(genome):
        if type(genome) is tuple:
            tag, genome = genome
            if tag != ASSEMBLE:
                raise ValueError(f"a helper of an oracle has no request {tag!r}")
            try:
                with oracle._generator():
                    found = oracle._derive(genome)
                return oracle.assembles(found)
            except (Exception, SystemExit):  # a failed tool, file or generator gives no verdict
                return UNANSWERED  # nothing of the error, because reading it can fail in its turn
        before = oracle.codegens
        with oracle._generator():
            found = oracle._derive(genome)
        return found.legal, found.reasons, found.state, found.digest, oracle.codegens - before

    return derive


def solution_state(solution):
    """A derived Solution as ``createLibraryLogic`` stores it (without its problem type)."""
    state = solution.getAttributes()
    state = {key: value for key, value in state.items() if key != "ProblemType"}
    from tensilelite.Common.Utilities import state as serialize

    plain = {}
    for key, value in state.items():
        if key == "ISA":
            plain[key] = [value[0], value[1], value[2]]
            continue
        try:
            plain[key] = serialize(value)
        except Exception:  # an object the logic file stores by its own name
            plain[key] = str(value)
    return plain


def logic(arch, oracle, certificates, *, library_type="Prediction", taken_uids=()):
    """The logic mapping of ``certificates`` as TensileLite's ``createLibraryLogic`` writes it.

    Solutions store only what differs from TensileLite's ``defaultSolution``, which the file
    carries as ``DefaultSolution``. Each solution gets a fresh SolutionUID.
    """
    from tensilelite.Common.GlobalParameters import defaultSolution
    from tensilelite.LibraryIO import dropKernArgsVersion, reorderSolutionDictForDictMerge

    from ..library import _fresh_uids

    with _GENERATOR_LOCK:
        defaults = dict(sorted(deepcopy(defaultSolution).items()))
        state = deepcopy(oracle.problem.state)
        for name in (
            "DataType",
            "MacDataTypeA",
            "MacDataTypeB",
            "DataTypeA",
            "DataTypeB",
            "DataTypeE",
            "DataTypeAmaxD",
            "DestDataType",
            "ComputeDataType",
            "ActivationComputeDataType",
            "ActivationType",
            "F32XdlMathOp",
        ):
            state[name] = state[name].value
        state["BiasDataTypeList"] = [item.value for item in state["BiasDataTypeList"]]
        if "GateResidualDataTypeList" in state:
            state["GateResidualDataTypeList"] = [
                item.value for item in state["GateResidualDataTypeList"]
            ]
        for name in ("DataTypeMetadata", "DataTypeMXSA", "DataTypeMXSB"):
            if name in state:
                state[name] = state[name].value
        uids = _fresh_uids(len(certificates), taken_uids)
        solutions = []
        for slot, (certificate, uid) in enumerate(zip(certificates, uids)):
            stored = {
                key: value
                for key, value in deepcopy(certificate.state).items()
                if not (key in defaults and value == defaults[key])
            }
            stored["SolutionIndex"] = slot
            if uid is not None:
                stored["SolutionUID"] = uid
            solutions.append(reorderSolutionDictForDictMerge(dropKernArgsVersion(stored)))
    return {
        "MinimumRequiredVersion": _version(),
        "ScheduleName": arch,
        "ArchitectureName": arch,
        "CUCount": None,
        "DeviceNames": device_names(arch),
        "ProblemType": dict(sorted(state.items())),
        "DefaultSolution": defaults,
        "Solutions": solutions,
        "IndexOrder": None,
        "ExactLogic": None,
        "RangeLogic": None,
        "TileSelectionIndices": None,
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": library_type,
    }, uids


def device_names(arch):
    """The header's DeviceNames, which are the arch's chip IDs where TensileLite predicates on
    them, else the placeholder TensileLite's own converter writes (the build's chip-ID check
    refuses an empty list)."""
    from tensilelite.Common.Architectures import GFX_CHIP_IDS, supportsChipIdPredicate

    if supportsChipIdPredicate(arch):
        return [f"Device {chip}" for chip in GFX_CHIP_IDS[arch]]
    return ["Device 0000"]


# What the checker prints for a file or a solution it rejects. A validator's "Error: ..." names
# the file or the solution's index, and "reject: ..." is the generator's reason.
_MARKER = re.compile(r"(?:Error|reject): ")
# A traceback starts at its header or at a frame. Its indented lines quote source, which may
# spell a marker, and the first line that is not indented is the exception's own.
_TRACEBACK = re.compile(r'Traceback \(most recent call last\):|^\s+File ".*", line \d+')
# The checker's own progress line (seconds of a wall clock, which can be set back) and the
# blanks that clear it. Each is drawn after a carriage return, which text mode reads as a
# line end, so one drawn inside a line would split it.
_PROGRESS = re.compile(r"\n(?:Validating library logic\.\.\. -?\d+s elapsed {4}| {50}\n)")
# A solution printed with its reason holds its SolutionUID, which is the time and random bits.
_UID = re.compile(r"""(SolutionUID['"]?: )(?:'[^']*'|"[^"]*"|[^\s,}]+)""")
REJECTIONS_KEPT = 32  # lines
REJECTION_LENGTH = 400  # characters of one line


def rejection_lines(text, path):
    """``(lines, omitted)``, what a logic check's output ``text`` says it rejects, in the
    checker's words and order, and nothing that follows the run. A line starts at the
    checker's own marker, whatever progress output was drawn before it, and the checker's
    progress line inside it is taken out; ``FILE`` stands for ``path``, the checked file, and
    ``UID`` for a SolutionUID. A traceback is not read, neither its frames nor the
    exception's line. The first ``REJECTIONS_KEPT`` lines are kept, each cut at
    ``REJECTION_LENGTH``; ``omitted`` counts the rest."""
    said, inside = [], False
    for line in _PROGRESS.sub("", text).splitlines():
        started = _TRACEBACK.search(line)
        if started:
            inside, line = True, line[: started.start()]  # what its header was drawn after
        elif inside:
            inside = not line.strip() or line[:1].isspace()
            continue
        found = _MARKER.search(line)
        if found:
            kept = _UID.sub(r"\1UID", line[found.start() :].rstrip().replace(str(path), "FILE"))
            said.append(kept[:REJECTION_LENGTH])
    return said[:REJECTIONS_KEPT], max(0, len(said) - REJECTIONS_KEPT)


def logic_check(path, arch):
    """TensileLite's build-time logic check (``tensilelite logic --check-all``) of one file.

    The hipBLASLt build runs this on every logic file before it generates kernels; it adds the
    header's chip-ID validation and the per-solution validators to what the loader checks.
    Returns ``{"status", "keep", "reject", "chip_id_failures", "exit", "tail", "rejections",
    "rejections_omitted"}``. ``tail`` is the end of the output; ``rejections`` are the lines in
    which the checker names what it rejects, and ``rejections_omitted`` how many more of them
    it printed (``rejection_lines``).
    """
    import re
    import subprocess  # nosec B404: runs TensileLite's own checker on a file we wrote
    import sys

    from . import budget as budget_module

    command = [
        sys.executable,
        "-m",
        "tensilelite",
        "logic",
        str(path),
        "--architecture",
        arch,
        "--use-bundled-known-bugs",
        "--check-all",
    ]
    with budget_module.build_check_slot():
        done = subprocess.run(  # nosec B603
            command, capture_output=True, text=True, timeout=900, check=False
        )
    text = done.stdout + done.stderr

    def count(pattern):
        found = re.search(pattern, text)
        return int(found.group(1)) if found else None

    result = {
        "command": "python -m tensilelite logic FILE --architecture "
        f"{arch} --use-bundled-known-bugs --check-all",
        "exit": done.returncode,
        "keep": count(r"Keep\s+(\d+) solutions"),
        "reject": count(r"Reject\s+(\d+) solutions"),
        "chip_id_failures": count(r"Chip-ID failures\s+(\d+) files") or 0,
        "tail": text.strip().splitlines()[-6:],
    }
    result["rejections"], result["rejections_omitted"] = rejection_lines(text, path)
    result["status"] = (
        "accepted"
        if done.returncode == 0
        and result["reject"] == 0
        and not result["chip_id_failures"]
        and result["keep"]
        else "rejected"
    )
    return result


def _version():
    try:
        from tensilelite import __version__

        return __version__
    except ImportError:
        return "5.0.0"


def stored_solution(logic_map, slot):
    """A solution as Origami's scorer and the runtime read it, with file defaults under the record.

    A logic file leaves ``KernArgsVersion`` out of a solution's support parameters
    (``LibraryIO.dropKernArgsVersion``). TensileLite's loader gives each support parameter
    the file lacks its default, and so does this.
    """
    solution = {**logic_map["DefaultSolution"], **logic_map["Solutions"][slot]}
    support = solution.get("InternalSupportParams")
    if isinstance(support, dict):
        from tensilelite.Common.GlobalParameters import defaultInternalSupportParams

        # Only the missing keys, as Solution.__init__ assigns them (SolutionStructs/Solution.py).
        solution["InternalSupportParams"] = {**defaultInternalSupportParams, **support}
    solution["CUCount"] = logic_map.get("CUCount")
    return solution
