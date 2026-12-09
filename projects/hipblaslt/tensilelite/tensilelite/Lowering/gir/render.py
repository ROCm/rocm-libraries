# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
render_gir -- a human-readable DEBUG VIEW of a GIR Program (not the IR itself).

This is a RENDERING, not a serialization -- no field here is authoritative, and nothing in the
compiler reads it back.
"""

from __future__ import annotations

from .nodes import (AbsolutePhase, HAZARD_KINDS, Move, Mma, Mark, Goto,
                    CondGoto, CondChain, RelativePhase, Return, BlockRoleKind,
                    frame_contract_basis)
from .analysis import AnalysisManager
from .analyses.frame_map import FrameMap
from .edge_state import (
    Absolute as _Absolute,
    Advance as _Advance,
    Assign as _Assign,
    Identity as _Identity,
    Relative as _Relative,
)


def _coord_str(coord):
    return ",".join(f"{ax}{v}" for ax, v in coord if v is not None)


def _gen_str(ref, relative_basis=0):
    """The buffer this Ref names: a loop-carried Gen IDENTITY, an absolute generation VALUE, or a
    register rotation slot.
    """
    parts = []
    if isinstance(ref.phase, RelativePhase):
        delta = int(ref.phase.delta) + int(relative_basis)
        d = f"+{delta}" if delta else ""
        parts.append(f"gen{ref.phase.gen.id}[v{d}]")
    if isinstance(ref.phase, AbsolutePhase):
        parts.append(f"gen@{ref.phase.value}")
    if ref.group is not None:
        # Partition index shown only when non-zero; every reachable config has one partition.
        ring = getattr(ref, "reg_ring", None)
        buf = f"buf{ref.slot}/{ring}" if ring else f"buf{ref.slot}"
        group = f"group{ref.group}," if ref.group else ""
        parts.append(f"{group}{buf},u{ref.unit_index}")
    return " ".join(parts)


def _gen_name(prog, gen):
    key = next(
        (
            (operand, region)
            for (operand, region), candidate in prog.gens.items()
            if candidate == gen
        ),
        None,
    )
    suffix = "" if key is None else f":{key[0]}/r{key[1]}"
    return f"gen{gen.id}{suffix}"


def _predicate_text(predicate):
    if predicate is None:
        return "-"
    if isinstance(predicate, tuple):
        return " and ".join(_predicate_text(term) for term in predicate)
    render = getattr(predicate, "render", None)
    return render() if callable(render) else repr(predicate)


def _binding_text(binding):
    if isinstance(binding, _Absolute):
        return f"Absolute({binding.expr})"
    if isinstance(binding, _Relative):
        axis = getattr(binding.axis, "name", binding.axis)
        return f"Relative({axis},{binding.delta:+d})"
    return "Identity"


def _transfer_text(transfer):
    if isinstance(transfer, _Assign):
        return f"Assign({transfer.value})"
    if isinstance(transfer, _Advance):
        return f"Advance({transfer.delta:+d})"
    if isinstance(transfer, _Identity):
        return "Identity"
    return repr(transfer)


def _edge_state_lines(prog):
    lines = ["edges:"]
    for edge in sorted(prog.edge_semantics):
        source, target = edge
        meaning = prog.edge_semantics[edge]
        flags = tuple(
            name for name, enabled in (
                ("latch", meaning.latch),
                ("exit", meaning.exit),
            )
            if enabled
        )
        axes = tuple(
            getattr(axis, "name", axis)
            for axis in meaning.carried_axes
        )
        lines.append(
            f"  {source} -> {target}: pred={_predicate_text(meaning.pred)} "
            f"axes={axes or '-'} flags={flags or '-'}"
        )
        attrs = prog.edge_attrs[edge]
        for gen in sorted(prog.gens.values(), key=lambda gen: gen.id):
            binding = meaning.phase_bind.get(gen)
            lines.append(
                f"    {_gen_name(prog, gen)}: "
                f"semantic={_binding_text(binding)} "
                f"transfer={_transfer_text(attrs.get(gen))}"
            )
    return lines


def _contract_lines(prog):
    from .frame_contract import build_contract

    try:
        frame = build_contract(prog)
    except Exception as error:
        return [f"contract: unavailable ({error})"]
    contract = frame.contract
    lines = ["contract:"]
    for generation in sorted(contract.generations.values()):
        lines.append(
            f"  generation gen{generation.id}: ring={generation.ring} "
            f"entry={generation.entry} advance={frame.advances.get(generation.id, 0)}"
        )
    for incoming in sorted(
        contract.incomings,
        key=lambda item: (
            item.dst,
            item.src,
            item.gen,
            item.relative,
            item.value,
        ),
    ):
        operation = "Advance" if incoming.relative else "Assign"
        lines.append(
            f"  incoming dst={incoming.dst} src={incoming.src} "
            f"gen{incoming.gen} {operation}({incoming.value})"
        )
    for need in sorted(
        contract.requires,
        key=lambda item: (item.dst, item.src, item.gen, item.values),
    ):
        lines.append(
            f"  requires dst={need.dst} src={need.src} "
            f"gen{need.gen} values={need.values}"
        )
    for edge in contract.cfgEdges:
        lines.append(f"  edge src={edge.src} dst={edge.dst} back={int(edge.back)}")
    return lines


def _covers_str(ref):
    """The ABSORBED axes: inner axes this ONE reference spans."""
    cov = getattr(ref, "covers", ()) or ()
    return "+".join(f"{ax}x{ext}" for ax, ext in cov)


def _ref_str(ref, hide_coord=False, relative_basis=0):
    """`hide_coord` drops a coord another ref on the same line already states."""
    t = ref.tile
    pos = "" if hide_coord else _coord_str(t.coord)
    tag = _gen_str(ref, relative_basis)
    inner = f"{t.operand}.{t.space}"
    if pos:
        inner += f"{{{pos}}}"
    if tag:
        inner += f"[{tag}]"
    cov = _covers_str(ref)
    if cov:
        inner += f"<spans {cov}>"
    return inner


def _dep_str(inst):
    """The ledger obligations this instruction discharges, WITH their hazard kind."""
    deps = getattr(inst, "deps", ()) or ()
    if not deps:
        return ""
    parts = []
    for dep, counter, kind, scope in deps:
        mark = "" if kind in HAZARD_KINDS else " !UNKNOWN-KIND"
        # `scope` is load-bearing: a "block" dep asserts this edge needs a cross-wave fence, and
        # `verify.check_block_scope_covered` fails the build when no hazard edge backs the claim.
        sc = "" if scope == "wave" else f"/{scope}"
        parts.append(f"{kind}:{dep}@{counter}{sc}{mark}")
    return "  deps[" + ", ".join(parts) + "]"


def _relation_endpoint(endpoint, show_frame=True):
    mode = f"abs={endpoint['gdelta']}" if endpoint["absolute"] \
        else f"gdelta={endpoint['gdelta']}"
    where = endpoint.get("at", f"{endpoint.get('block')}[{endpoint.get('pos')}]")
    frame = endpoint["frame"] or "-"
    token = endpoint["token"]
    if not show_frame and not endpoint["absolute"] and endpoint["space"] == "shared":
        frame = "uniform"
        token = f"(frame+{endpoint['gdelta']})%{endpoint['ring']}"
    return (f"{where}:{endpoint['operand']}.{endpoint['space']} "
            f"frame={frame} {mode}/R{endpoint['ring']}"
            f"=>tok{token} regions={endpoint['regions']}"
            f" advance={endpoint['advance']}")


def _relation_line(relation, show_frame=True):
    return (f"{relation['kind']} {relation.get('counter', 'fence')} rank="
            f"{relation.get('rank', '-')} gap={relation['gap']} scope={relation['scope']}  "
            f"{_relation_endpoint(relation['producer'], show_frame)} -> "
            f"{_relation_endpoint(relation['consumer'], show_frame)}")


def _relation_lines(relations, show_frame=True):
    def endpoint_key(endpoint):
        ignored = {"at", "block", "pos", "identity", "register"}
        if not show_frame:
            ignored |= {"frame", "token"}
        return tuple((key, repr(value)) for key, value in endpoint.items()
                     if key not in ignored)

    grouped = {}
    for relation in relations:
        key = (relation["kind"], relation.get("counter"), relation.get("rank"),
               relation["gap"], relation["scope"],
               endpoint_key(relation["producer"]), endpoint_key(relation["consumer"]))
        grouped.setdefault(key, [relation, 0])[1] += 1
    for relation, count in grouped.values():
        suffix = (f" uniform-equivalent x{count}" if not show_frame and count > 1
                  else f" x{count}" if count > 1 else "")
        yield _relation_line(relation, show_frame) + suffix


def _uniform_access_lines(prog):
    accesses = {}
    for block in prog.blocks.values():
        for node in block.body:
            for relation in getattr(node, "at", {}).get("relations", ()) or ():
                for endpoint in (relation["producer"], relation["consumer"]):
                    key = (endpoint["operand"], endpoint["space"], endpoint["regions"],
                           endpoint["ring"], endpoint["gdelta"], endpoint["absolute"],
                           endpoint["advance"])
                    accesses[key] = endpoint
    for endpoint in accesses.values():
        if endpoint["space"] == "register":
            relation = f"slot={endpoint['token']}/W{endpoint['ring']}"
        else:
            relation = (f"abs={endpoint['gdelta']} -> tok{endpoint['token']}"
                        if endpoint["absolute"] else
                        f"gdelta={endpoint['gdelta']} -> "
                        f"tok=(frame+{endpoint['gdelta']})%{endpoint['ring']}")
        yield (f"# frame access: {endpoint['operand']}.{endpoint['space']} "
               f"regions={endpoint['regions']} {relation} R={endpoint['ring']} "
               f"advance={endpoint['advance']}")


def _move_line(mv, relative_basis=0):
    kind = mv.op or ("tensor_load" if any(d.tile.space == "shared" for d in mv.dsts)
                    else "ds_load")
    srcs = "+".join(_ref_str(r, relative_basis=relative_basis) for r in mv.srcs)
    # A destination repeating the source's coord says nothing; a differing one still shows.
    seen = {r.tile.coord for r in mv.srcs}
    dsts = "+".join(
        _ref_str(
            r,
            hide_coord=r.tile.coord in seen,
            relative_basis=relative_basis,
        )
        for r in mv.dsts
    )
    return f"{kind:11s} {srcs} -> {dsts}{_dep_str(mv)}"


def _mma_line(mm, relative_basis=0):
    srcs = ",".join(_ref_str(r, relative_basis=relative_basis) for r in mm.srcs)
    # The accumulator's coord is what the inputs already state, repeated over the summation axis.
    stated = {pair for r in mm.srcs for pair in r.tile.coord}
    covered = mm.dsts and all(pair in stated for pair in mm.dsts[0].tile.coord)
    dst = (
        _ref_str(
            mm.dsts[0],
            hide_coord=bool(covered),
            relative_basis=relative_basis,
        )
        if mm.dsts
        else "acc"
    )
    return f"{'wmma':11s} {dst} += {srcs}   # {mm.block}{_dep_str(mm)}"


def inst_line(inst, relative_basis=0):
    """One GIR node as a single dump line, quoted by the `.s` comment and the schedule dump."""
    if isinstance(inst, Move):
        text = _move_line(inst, relative_basis)
    elif isinstance(inst, Mma):
        text = _mma_line(inst, relative_basis)
    elif isinstance(inst, Mark):
        text = "mark %s %s" % (inst.kind, inst.at)
    else:
        text = repr(inst)
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _pred_str(p):
    """A terminator predicate WITH its scaffold hint.  `Pred.label` is attached downstream by
    ScaffoldMapPass and is the whole reason a consumer can route an arm to the right scaffold
    region -- a dump that omits it makes every terminator look label-free and unroutable, which is
    indistinguishable from ScaffoldMapPass not having run.
    """
    return f"{p.render()!r}" + (f" [{p.label}]" if p.label else "")


def _term_line(term):
    if isinstance(term, Goto):
        return f"term: Goto({term.target})"
    if isinstance(term, CondGoto):
        return (f"term: CondGoto({_pred_str(term.pred)} -> {term.t_target}, "
                f"else {term.f_target})")
    if isinstance(term, Return):
        return "term: Return"
    if isinstance(term, CondChain):
        arms = ", ".join(f"{_pred_str(p)} -> {t}" for p, t in term.arms)
        return f"term: CondChain({arms}, else {term.default})"
    return "term: <none>"


def render_gir(prog, contract=True) -> str:
    L = [f"Program(entry={prog.entry})"]
    for (operand, region), gen in sorted(
        prog.gens.items(), key=lambda item: item[1].id
    ):
        L.append(
            f"gen gen{gen.id} ring={gen.ring} "
            f"key=({operand},region{region})"
        )
    has_relations = any(getattr(node, "at", {}).get("relations")
                        for block in prog.blocks.values() for node in block.body)
    show_frames = True
    if has_relations:
        frame_map = AnalysisManager().get(FrameMap(), prog)
        divergent = tuple(block for block in prog.blocks
                          if len(frame_map.entrances(block)) > 1)
        show_frames = bool(divergent)
        L.append("# frame token rule: relative token=(frame+gdelta)%ring; "
                 "absolute generations ignore frame")
        L.append("# frame topology: " + (
            "divergent entrances in " + ",".join(divergent)
            if divergent else "uniform rotation only; no divergent entrances"))
        if not divergent:
            L.extend(_uniform_access_lines(prog))
    for blk in prog.walk_rpo():
        relative_basis = frame_contract_basis(prog, blk)
        head = f"\nBlock {blk.phase}"
        block_role = getattr(blk, "block_role", None)
        if block_role is not None and getattr(block_role, "kind", None) is not None:
            kind = block_role.kind
            if kind != BlockRoleKind.OTHER:
                tag = kind.name
                if kind == BlockRoleKind.STEADY_COPY:
                    tag += f"({block_role.index}/{block_role.count})"
                elif kind in (BlockRoleKind.DRAIN, BlockRoleKind.SHORT):
                    tag += f"({block_role.index})"
                head += f"  block_role={tag}"
        if getattr(blk, "model_only", False):
            head += "  MODEL-ONLY (no backend emits this block; its ops are still counted below)"
        L.append(head + ":")
        for phi in blk.phis:
            incoming = ", ".join(
                "%s:%s" % (
                    pred,
                    "forward" if value is None else value,
                )
                for pred, value in phi.incomings
            )
            L.append(
                f"  phi:  {_gen_name(prog, phi.gen)} = "
                f"phi({incoming}) ring={phi.gen.ring}"
            )
        for inst in blk.body:
            if isinstance(inst, Mark):
                relations = tuple(inst.at.get("relations", ()) or ())
                at = {key: value for key, value in inst.at.items() if key != "relations"}
                if relations:
                    at["frame_relations"] = len(relations)
                    at["frame_ranks"] = tuple(sorted({
                        relation["rank"] for relation in relations
                        if relation.get("rank") is not None}))
                L.append(f"  Mark  {inst.kind} {at}")
                if show_frames:
                    L.extend("    frame: " + line
                             for line in _relation_lines(relations, show_frames))
            elif isinstance(inst, Move):
                L.append("  " + _move_line(inst, relative_basis))
            elif isinstance(inst, Mma):
                L.append("  " + _mma_line(inst, relative_basis))
        L.append("  " + _term_line(blk.term))
    L.append("")
    L.extend(_edge_state_lines(prog))
    if contract:
        L.append("")
        L.extend(_contract_lines(prog))
    return "\n".join(L)


def gir_counts(prog) -> dict:
    """Per-block op counts {block: {op: n}} for the op-parity assertion."""
    out = {}
    for blk in prog.blocks.values():
        c = {"ds_load": 0, "tensor_load": 0, "wmma": 0,
             "model_only": bool(getattr(blk, "model_only", False))}
        for inst in blk.body:
            if isinstance(inst, Move):
                if any(d.tile.space == "shared" for d in inst.dsts):
                    c["tensor_load"] += 1
                else:
                    c["ds_load"] += 1
            elif isinstance(inst, Mma):
                c["wmma"] += 1
        out[blk.phase] = c
    return out
