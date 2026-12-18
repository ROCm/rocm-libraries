# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build and cache the finalized GIR program for a LoopModel kernel."""

from dataclasses import dataclass

from ...Common.GlobalParameters import globalParameters
from ...LoopModel.checks import validate_loopir
from ...LoopModel.skeleton import decode_theta
from ...LoopModel.loopir import Program as LoopProgram
from ...LoopModel.loopir import render as render_loopir
from ...LoopModel.render import render_geometry
from ...Lowering import gir_text
from ...Lowering.loopir_to_gir import lower_to_gir
from ...Lowering.gir import check_plan
from ...Lowering.gir.analyses import Gl2PrefetchRegions
from ...Lowering.gir.emit_plan import plan_program
from ...Lowering.gir.frame_contract import build_contract
from ...Lowering.gir.frame_contract import install_frame_contract
from ...Lowering.gir.nodes import Program as GirProgram
from ...Lowering.gir.nodes import read_pointer_operands
from ...Lowering.gir.passes import pipeline as gir_pipeline
from ...Lowering.gir.passes import run_pipeline
from ...Lowering.gir.passes.manual_schedule import (
    ManualSchedulePass,
    schedule_cache_tag,
)
from ...Lowering.gir.passes.scaffold_map import (
    early_exit_label, loop_end_exit_label, loop_end_label, peel_entry_end_label,
    peel_entry_label, prefetch_guard_label)

from .Theta import loopModelTheta, namingSolution, writer_facts


def _lookup_gir_cache(writer, key, verify_ir, include_dependencies, schedule_tag):
    """The cached program when the key, the verify flag, and the schedule still match."""
    cache = getattr(writer, "_loopModelGirCache", None)
    if cache is None or cache[0] != key:
        return None
    cached_verified = cache[2] if len(cache) > 2 else True
    cached_dependencies = cache[3] if len(cache) > 3 else True
    cached_schedule = cache[4] if len(cache) > 4 else ""
    if ((not verify_ir or cached_verified)
            and (not include_dependencies or cached_dependencies)
            and cached_schedule == schedule_tag):
        return cache[1]
    return None


def _store_gir_cache(writer, mainloop, gir):
    writer._loopModelMainloopCache = mainloop
    writer._loopModelGirCache = gir


def _raise_ring_refusal(message):
    raise RuntimeError(message)


def _gl2_tensor_chars(kernel) -> tuple:
    """Tensor chars a GL2 prefetch may warm. Membership, not issue order."""
    problem = kernel.get("ProblemType") or {}
    chars = ["A", "B"]
    if int(problem.get("MXBlockA") or 0):
        chars.append("MXSA")
    if int(problem.get("MXBlockB") or 0):
        chars.append("MXSB")
    if kernel.get("enableTDMMetadata"):
        chars.append("Metadata")
    return tuple(chars)


def ring_fit_refusal(reg_caps, valu_alloc, *, force=False):
    """The ring-fit refusal text, or None when the rings fit the file.

    Returns text. Does not raise and does not read a writer.
    """
    if force:
        return None
    cap = int((reg_caps or {}).get("MaxVgpr", 0) or 0)
    per = {name: int(alloc.total) for name, alloc in (valu_alloc or {}).items()}
    ring = sum(per.values())
    if not cap or not ring or ring <= cap:
        return None
    return (
        "UseLoopModel: the register ring does not fit -- %d registers of operand ring over the "
        "%d the file holds, so no GIR was built. Lower VgprAlloc. Per operand: %s"
        % (ring, cap, per))


def _loaded_chunks(prog, member, labels) -> set:
    """The chunks `member` LOADS in these blocks, by the chunk each load names."""
    from ...Lowering.gir.nodes import AbsolutePhase, copy_unit
    out = set()
    for label in labels:
        for inst in prog.blocks[label].body:
            unit, refs = copy_unit(inst)
            if unit is None or member not in tuple(unit):
                continue
            phase = getattr(refs[0], "phase", None)
            if isinstance(phase, AbsolutePhase):
                out.add(int(phase.value))
    return out


def lowerLoopModelProgram(
    source,
    profile=None,
    *,
    include_dependencies=True,
    verify=True,
):
    """Accept decoded/hand-authored LoopIR or an already-authored GIR."""

    if isinstance(source, GirProgram):
        return source
    if not isinstance(source, LoopProgram):
        raise TypeError(
            "LoopModel source must be a LoopIR Program or GIR Program"
        )
    if verify:
        violations = validate_loopir(source, profile)
        if violations:
            raise ValueError(
                "LoopIR validation failed (%d violation(s)):\n  %s"
                % (len(violations), "\n  ".join(violations[:8]))
            )
    return lower_to_gir(
        source,
        profile,
        include_dependencies=include_dependencies,
        verify=False,
    )


def runLoopModelProgram(program, *, passes=None, verify=True):
    """Run the production scaffold/placement pipeline on authored GIR."""

    if not isinstance(program, GirProgram):
        raise TypeError("runLoopModelProgram expects a GIR Program")
    run_pipeline(
        program,
        passes=gir_pipeline() if passes is None else passes,
        verify=verify,
    )
    if verify:
        violations = check_plan(program)
        if violations:
            raise ValueError(
                "GIR plan failed (%d violation(s)):\n  %s"
                % (len(violations), "\n  ".join(violations[:8]))
            )
    return program


def finalizeLoopModelProgram(
    source,
    profile=None,
    *,
    include_dependencies=True,
    verify=True,
    passes=None,
):
    """Public suite injection: LoopIR+profile or GIR through production passes."""

    program = lowerLoopModelProgram(
        source,
        profile,
        include_dependencies=include_dependencies,
        verify=verify,
    )
    return runLoopModelProgram(
        program,
        passes=passes,
        verify=verify,
    )


@dataclass(frozen=True)
class _ProgramExercise:
    program: GirProgram
    contract: object
    emit_plan: dict


def exerciseLoopModelProgram(
    source,
    profile=None,
    *,
    include_dependencies=True,
    verify=True,
    passes=None,
):
    """Run an injected suite case through lowering, scaffold, contract, and L3 planning."""

    program = finalizeLoopModelProgram(
        source,
        profile,
        include_dependencies=include_dependencies,
        verify=verify,
        passes=passes,
    )
    return _ProgramExercise(
        program=program,
        contract=build_contract(program),
        emit_plan=plan_program(program),
    )


def loopModelGirProgram(writer, kernel):
    """Build the finalized GIR program for one kernel.

    KernelWriter stores the cache and raises the ring-fit refusal.
    """
    facts = writer_facts(writer)
    if writer is not None and kernel.get("UseLoopModel"):
        refusal = ring_fit_refusal(
            facts["reg_caps"],
            facts["valu_alloc"],
            force=facts["force_generate"],
        )
        if refusal:
            _raise_ring_refusal(refusal)
    key = facts["kernel_name"] or id(kernel)
    true_sia0 = int(kernel.get("ScheduleIterAlg", 0) or 0) == 0 \
        and int(kernel.get("_StinkyTofuOptLevel", 0) or 0) == 0
    dump_schedule = globalParameters.get("GIRScheduleDumpPath", "") if true_sia0 else ""
    load_schedule = globalParameters.get("GIRScheduleLoadPath", "") if true_sia0 else ""
    schedule_tag = schedule_cache_tag(str(key), dump_schedule, load_schedule)
    # Match the default this key carries in GlobalParameters.
    verify_ir = bool(globalParameters.get("LoopModelIRVerify", False))
    include_dependencies = verify_ir or bool(
        globalParameters.get("OutputLoopIR", False)
    )
    cached = _lookup_gir_cache(
        writer, key, verify_ir, include_dependencies, schedule_tag)
    if cached is not None:
        return cached

    theta, _S = loopModelTheta(writer, kernel)
    with namingSolution(facts["kernel_name"] or "<unnamed solution>", kernel):
        # The explicit checker below is the single verification point. Avoid
        # repeating its structural/profile checks in decode and lowering.
        decoded = decode_theta(theta, verify=False)
        if verify_ir:
            ir_violations = validate_loopir(
                decoded.program,
                decoded.profile,
            )
            if ir_violations:
                raise ValueError(
                    "UseLoopModel: LoopIR validation failed (%d violation(s)) — "
                    "repair the frontend, do not bypass the checker.\n  %s"
                    % (
                        len(ir_violations),
                        "\n  ".join(ir_violations[:8]),
                    )
                )
        prog = lower_to_gir(
            decoded.program,
            decoded.profile,
            include_dependencies=include_dependencies,
            verify=False,
        )
        prog.meta["valu_alloc"] = {
            name: {
                "per_buffer": int(alloc.perBuffer),
                "total": int(alloc.total),
            }
            for name, alloc in (facts["valu_alloc"] or {}).items()
            if int(alloc.total) > 0
        }
        # Which operands SHARE a read address register is the scaffold's layout, not LoopIR:
        # 3+ buffers rebuild every LocalReadAddr from one LDSBufferReadInc, the xor path does not.
        if facts["inc_lds_buf_switch"]:
            prog.meta["read_pointer_groups"] = (read_pointer_operands(prog),)
        # PrefetchGL2 is a target-side GIR placement parameter, not LoopIR.
        prog.params[Gl2PrefetchRegions.PARAM] = kernel["PrefetchGL2"]
        prog.meta["gl2_tensors"] = _gl2_tensor_chars(kernel)
        passes = gir_pipeline()
        if dump_schedule or load_schedule:
            manual = ManualSchedulePass(
                key,
                dump_path=dump_schedule,
                load_path=load_schedule,
            )
            insertion = next(
                (index for index, item in enumerate(passes)
                 if item.__class__.__name__ == "CollectPendingMarksPass"),
                len(passes),
            )
            passes.insert(insertion, manual)
        output_ir = bool(globalParameters.get("OutputLoopIR", False))
        if output_ir:
            # And cache before the PIPELINE, for the same reason one step earlier: a pass that
            # raises never returns the program, and the dump asked to diagnose that raise is
            # exactly the one that needs it.  Overwritten below once the pipeline completes.
            _store_gir_cache(
                writer,
                (key, decoded.program, {}),
                (key, prog, False, include_dependencies, schedule_tag),
            )
        run_pipeline(
            prog,
            passes=passes,
            verify=verify_ir,
        )
        kinds = {}
        if output_ir:
            for block in prog.blocks.values():
                for operation in block.body:
                    for _endpoint, _counter, kind, _scope in (
                        getattr(operation, "deps", ()) or ()
                    ):
                        kinds[kind] = kinds.get(kind, 0) + 1
            # Cache before the semantic check so a failing kernel remains renderable when
            # OutputLoopIR is diagnosing that exact failure. The failed entry is explicitly
            # unverified, so no later verified request can reuse it as successful codegen.
            _store_gir_cache(
                writer,
                (key, decoded.program, kinds),
                (key, prog, False, include_dependencies, schedule_tag),
            )
        if verify_ir:
            violations = check_plan(prog)
            if violations:
                raise ValueError(
                    "UseLoopModel: the GIR plan fails its own semantic check (%d violation(s)) — "
                    "a decoder/lowering defect to repair, do NOT gate it off.\n  %s"
                    % (len(violations), "\n  ".join(violations[:8])))
    # Verification completed (or was not requested); publish the normal reusable cache state.
    _store_gir_cache(
        writer,
        (key, decoded.program, kinds),
        (key, prog, verify_ir, include_dependencies, schedule_tag),
    )
    return prog


def loopModelGirProgramCached(writer):
    """Return the cached program for the current named kernel, if any."""
    cache = getattr(writer, "_loopModelGirCache", None)
    if not cache:
        return None
    # Only the name is verifiable here; ids can be recycled by CPython.
    name = writer_facts(writer)["kernel_name"]
    return cache[1] if (name and cache[0] == name) else None


def _valuAllocation(writer):
    """Each operand's ``ValuAlloc`` as allocation sized it. Empty before that runs."""
    return dict(writer_facts(writer)["valu_alloc"] or {})


def loopModelIrTextCached(writer):
    """Render target geometry and the Program that produced the GIR."""
    name = writer_facts(writer)["kernel_name"]
    theta_cache = getattr(writer, "_loopModelThetaCache", None)
    mainloop_cache = getattr(writer, "_loopModelMainloopCache", None)
    if not (
        name
        and theta_cache
        and mainloop_cache
        and theta_cache[0] == name
        and mainloop_cache[0] == name
    ):
        return "# LoopModel IR unavailable: this kernel has no cached target-aware theta/IR\n"
    try:
        theta, _depths = theta_cache[1]
        program = mainloop_cache[1]
        if len(mainloop_cache) > 2:
            kinds = mainloop_cache[2]
        else:
            kinds = {}
        summary = ", ".join(
            f"{name}={count}"
            for name, count in sorted(kinds.items())
        ) or "none"
        return (
            render_geometry(theta, _valuAllocation(writer))
            + f"\n  derived_dependences: {summary}"
            + "\n\n"
            + render_loopir(program)
            + "\n"
        )
    except Exception as exc:
        return f"# LoopModel IR unavailable (cached render error): {exc}\n"


def loopModelGirTextCached(writer):
    """Render the GIR emitted by the cached program."""
    return gir_text(loopModelGirProgramCached(writer))


def attachFrameContract(writer, stModule, kernel):
    """Attach this kernel's frame contract to the StinkyTofu module."""
    install_frame_contract(loopModelGirProgram(writer, kernel), stModule)
