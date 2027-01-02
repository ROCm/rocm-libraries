# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Semantic verification of the EMIT PLAN -- "does this schedule compute the right GEMM?" -- checked on
the plan alone, with no rocisa, no assembler and no GPU.

`verify_gir` checks that the IR is WELL-FORMED (blocks reachable, terminators sane, Refs resolved).
"""

from __future__ import annotations

from .analysis import AnalysisManager
from .analyses.cfg import BackEdges, reset_edges, successors, tile_successors
from .analyses.trip_domains import TripDomains
from .emit_plan import plan_block
from .nodes import (
    AbsolutePhase,
    BlockRoleKind,
    FILL_OPS,
    Mark,
    Mma,
    Move,
    RelativePhase,
    chunk_index,
    first_shared_ref,
    pipeline_entry,
)
from .render import _mma_line, _move_line


def _wmma_inputs(prog):
    """`(in0, in1)` -- the operands of the two matmul GRID axes, from theta, no A/B literal."""
    mi = list(prog.meta.get("mma_inputs", []) or [])
    return (mi[0] if len(mi) > 0 else None, mi[1] if len(mi) > 1 else None)


def _read_fills(at):
    """Every `(tile_flat, k_flat, residency-pass)` one read act delivers."""
    issue = tuple(at.get("issue") or ())
    f = at.get("fills")
    if not f:
        return ((at.get("tile_flat", at["tile"]), at.get("k_flat", at["k"]), issue),)
    return tuple((e[2], e[4], issue) for e in f)


def _event(phase, position, action):
    """One plan event using the existing GIR render format."""
    source = getattr(action, "source", None)
    if isinstance(source, Move):
        text = _move_line(source)
    elif isinstance(source, Mma):
        text = _mma_line(source)
    elif isinstance(source, Mark):
        text = "Mark  %s %s" % (source.kind, source.at)
    else:
        text = "%s %s" % (action.kind, action.at)
    return "%s:%d  %s" % (phase, position, text)


class _RegFile:
    """`name -> (source coordinates, consumed coordinates, defining event)`."""

    def __init__(self, initial=None):
        self.slots = dict(initial or {})

    def clone(self):
        return _RegFile(self.slots)


def _fill_chunk(prog, block, action):
    """Chunk coordinate delivered by a register-fill action when tracking chunks."""
    source = getattr(action, "source", None)
    if isinstance(source, Move):
        shared = first_shared_ref(source.srcs)
        if shared is not None:
            if isinstance(shared.phase, AbsolutePhase):
                return int(shared.phase.value)
            if isinstance(shared.phase, RelativePhase):
                return chunk_index(prog, block) + int(shared.phase.delta)
    return chunk_index(prog, block)


def _walk(prog, phase, regs, viol, acts=None, raise_wrong_source=False, track_chunk=False):
    """Walk one block's plan, updating `regs` and appending violations."""
    block = prog.blocks[phase]
    blk_chunk = chunk_index(prog, block) if track_chunk else None
    for i, act in enumerate(plan_block(prog, phase) if acts is None else acts):
        at = act.at
        if act.kind in FILL_OPS:
            fills = tuple(_read_fills(at))
            if track_chunk:
                fchunk = _fill_chunk(prog, block, act)
                fills = tuple((*entry, fchunk) for entry in fills)
            units = tuple(at.get("unit_indexes") or
                          (at.get("unit_index", at.get("tile_flat", at["tile"])),))
            # A STRADDLING FOLD LANDS ONE INSTRUCTION'S MEMBERS IN DIFFERENT RING SLOTS, so the
            # destination is `reg_bufs` per member; `reg_buf` is only the act's leading slot.
            bufs = tuple(at.get("reg_bufs") or ())
            if len(units) == len(fills):
                by_unit = {}
                for index, (unit, fill) in enumerate(zip(units, fills)):
                    buf = bufs[index] if index < len(bufs) else at["reg_buf"]
                    by_unit.setdefault((buf, unit), set()).add(fill)
                writes = tuple((where, frozenset(sources))
                               for where, sources in by_unit.items())
            else:
                writes = (((at["reg_buf"], units[0]), frozenset(fills)),)
            for (buf, unit), sources in writes:
                name = (at["tc"], at.get("group"), buf, unit)
                prev = regs.slots.get(name)
                unread = frozenset() if prev is None else prev[0] - prev[1]
                if unread and (prev[0] != sources or at.get("advance")):
                    # Same values back into the same unit is a REDUNDANT RELOAD, not a lost
                    # value -- name it separately so it is not read as a wrong answer.
                    viol.append(
                        ("REDUNDANT-RELOAD" if prev[0] == sources else "OVERWRITE-BEFORE-USE")
                        + "\n"
                        "    refill: %s\n"
                        "    prior fill: %s\n"
                        "    register unit %s still has unconsumed value(s) %s and is refilled "
                        "with %s. The refill overwrites the whole unit."
                        % (_event(phase, i, act), prev[2], name, sorted(unread),
                           sorted(sources)))
                regs.slots[name] = (sources, frozenset(), _event(phase, i, act))
        elif act.kind == "wmma":
            # EVERY REGISTER SOURCE, READ OFF THE ACT (`srcs`) -- not reconstructed here.
            # `emit_plan._plan_mma` already DERIVES which operand each source is and which grid
            for op, grp, buf, unit_index, logical_index in at.get("srcs", ()):
                u = at["u"]
                need = (
                    (logical_index, u, tuple(at.get("source_issues", {}).get(op, ())), blk_chunk)
                    if track_chunk
                    else (logical_index, u, tuple(at.get("source_issues", {}).get(op, ())))
                )
                # find the live register of this operand whose slot matches the wmma's buffer
                cand = [n for n in regs.slots
                        if n[0] == op and n[1] == grp and n[2] == buf and n[3] == unit_index]
                if not cand:
                    viol.append(
                        "USE-BEFORE-DEF\n"
                        "    consumer: %s\n"
                        "    wmma(idx0=%s,idx1=%s,u=%s) reads %s buffer X%s unit-index %s, which "
                        "no read in scope has filled."
                        % (_event(phase, i, act), at["idx0"], at["idx1"], at["u"], op, buf,
                           unit_index))
                    continue
                for n in cand:
                    held, consumed, defining_event = regs.slots[n]
                    if need not in held:
                        wrong = (
                            "WRONG SOURCE\n"
                            "    consumer: %s\n"
                            "    last fill: %s\n"
                            "    wmma(idx0=%s,idx1=%s,u=%s) reads %s register %s, which holds "
                            "source(s) %s but needs (tile=%s,k=%s)."
                            % (_event(phase, i, act), defining_event, at["idx0"], at["idx1"],
                               at["u"], op, n, sorted(held), logical_index, u))
                        if raise_wrong_source:
                            raise RuntimeError(
                                wrong + "\n    Either VgprAlloc%s is below the ring this loop "
                                "order needs, or the refill was placed wrongly -- the plan "
                                "cannot tell which." % op)
                        viol.append(wrong)
                    else:
                        consumed = consumed | {need}
                    regs.slots[n] = (held, frozenset(consumed), defining_event)


def _steady_header(prog):
    return next(
        (
            block.label
            for block in prog.blocks.values()
            if block.block_role.kind is BlockRoleKind.STEADY_COPY
            and block.block_role.index == 0
        ),
        None,
    )


def _actions_for_block(prog, phase, acts):
    label = _steady_header(prog) if phase is None else phase
    if label is None:
        return None, []
    return label, (
        plan_block(prog, label) if acts is None else list(acts)
    )


def prologue_blocks(prog, entry=None, loop=None):
    """The prologue REGION in program order: every block from `entry` that reaches `loop`.

    The prologue is not one block -- a peeled prefetch generation gets its own, guarded -- so the
    fill this walk models is spread over all of them.
    """
    entry = pipeline_entry(prog) if entry is None else entry
    loop = _steady_header(prog) if loop is None else loop
    if entry not in prog.blocks or loop not in prog.blocks:
        return [entry] if entry in prog.blocks else []
    succ = tile_successors(prog)

    def reaches(src, want, seen=None):
        seen = set() if seen is None else seen
        for t in succ.get(src, ()):
            if t == want or (t not in seen and (seen.add(t) or reaches(t, want, seen))):
                return True
        return False

    # A later block of a multi-block loop BODY also reaches the header and is reachable from the
    # entry; what separates the peel is that the loop cannot reach back into it.
    return [blk.label for blk in prog.walk_rpo()
            if blk.label != loop and (blk.label == entry or reaches(entry, blk.label))
            and reaches(blk.label, loop) and not reaches(loop, blk.label)]


def loop_chain_blocks(prog, loop=None):
    """The loop body in program order: the header, then the blocks the back edge passes through."""
    loop = _steady_header(prog) if loop is None else loop
    if loop is None:
        return []
    succ = tile_successors(prog)

    def reaches(src, want, seen=None):
        seen = set() if seen is None else seen
        for t in succ.get(src, ()):
            if t == want or (t not in seen and (seen.add(t) or reaches(t, want, seen))):
                return True
        return False

    chain, cur = [loop], loop
    while True:
        nxt = next((t for t in succ.get(cur, ())
                    if t not in chain and t in prog.blocks and reaches(t, loop)), None)
        if nxt is None:
            return chain
        chain.append(nxt)
        cur = nxt


def _walk_acyclic_cfg(prog, start, plans, raise_wrong_source):
    """Walk every feasible acyclic CFG path from ``start`` when there is no inner steady loop.

    Uses ``TripDomains`` to prune infeasible branch combinations (e.g. correlated trip guards)
    and stops on dominance back-edges.  Crossing a ``TILE_CLOSE`` boundary marks prior-tile
    values as consumed so the next tile may freely reload non-resident registers while still
    preserving any register values carried across tiles.
    """
    am = AnalysisManager()
    back_edges = {(be.src, be.header) for be in am.get(BackEdges(), prog)}
    domains = am.get(TripDomains(), prog)
    resets = reset_edges(prog, am)
    universe = domains.universe
    succ = successors(prog)
    get = (lambda ph: None) if plans is None else (lambda ph: plans.get(ph))

    viol = []
    limit = 256 * max(1, len(prog.blocks))
    budget = limit
    # (label, reg_state, lap_visited, back_taken, trips):
    # Each dominance back-edge may be crossed at most once so loop-carried
    # register residency (e.g. reuse -> reuse and reuse -> fill under RAP) is
    # verified across a second lap while acyclic paths still terminate.
    work = [(start, _RegFile(), (), frozenset(), universe)]
    seen = set()
    while work:
        if budget <= 0:
            raise RuntimeError(
                "verify_dataflow: CFG walk exceeded %u states" % limit
            )
        label, state, lap_visited, back_taken, trips = work.pop()
        if label in lap_visited or label not in prog.blocks:
            continue
        key = (label, frozenset(state.slots.items()), back_taken, trips)
        if key in seen:
            continue
        seen.add(key)
        budget -= 1
        n_before = len(viol)
        _walk(prog, label, state, viol, get(label), raise_wrong_source, track_chunk=True)
        if back_taken:
            for j in range(n_before, len(viol)):
                viol[j] = "[loop-carried] " + viol[j]
        for target in succ.get(label, ()):
            if target not in prog.blocks:
                continue
            edge = (label, target)
            if edge in back_edges:
                if edge in back_taken:
                    continue
                next_back = back_taken | {edge}
                next_lap = ()
            else:
                next_back = back_taken
                next_lap = lap_visited + (label,)
            edge_trips = trips & domains.admits(label, target) if universe else trips
            if universe and not edge_trips:
                continue
            if edge in resets:
                # Crossing an outer tile reset marks prior-tile values consumed
                # so non-resident reloads are permitted while resident values
                # remain held and checked on the next tile.
                next_state = _RegFile({
                    name: (held, held, def_ev)
                    for name, (held, _consumed, def_ev) in state.slots.items()
                })
            else:
                next_state = state.clone()
            work.append((target, next_state, next_lap, next_back, edge_trips))
    return viol


def check_register_dataflow(prog, entry=None, loop=None, plans=None,
                            raise_wrong_source=False) -> list:
    """USE-BEFORE-DEF / OVERWRITE-BEFORE-USE / WRONG-SOURCE over the pipelined shape.

    `raise_wrong_source` stops at the first WRONG SOURCE instead of collecting: a wmma reading
    another source is a wrong answer, so the build path refuses rather than reports.
    """
    entry = pipeline_entry(prog) if entry is None else entry
    loop = _steady_header(prog) if loop is None else loop
    if loop not in prog.blocks:
        start = prog.entry if prog.entry in prog.blocks else entry
        if start not in prog.blocks:
            return []
        return _walk_acyclic_cfg(prog, start, plans, raise_wrong_source)
    viol, regs = [], _RegFile()
    blocks = list(prog.blocks)
    get = (lambda ph: None) if plans is None else (lambda ph: plans.get(ph))
    for lab in prologue_blocks(prog, entry, loop):
        _walk(prog, lab, regs, viol, get(lab), raise_wrong_source)
    # THE LOOP BODY IS THE WHOLE CHAIN, not just the header.  Replaying only `steady` models
    # `steady -> steady`, so an unrolled copy's state is read back one copy out of phase -- which
    # for a ring that closes over several copies (HalfPLR's three halves) is every register.
    chain = loop_chain_blocks(prog, loop)
    for lab in chain:
        _walk(prog, lab, regs, viol, get(lab), raise_wrong_source)
    n_after_first = len(viol)
    for lab in chain:
        _walk(prog, lab, regs, viol, get(lab), raise_wrong_source)
    # A violation seen ONLY on the second pass is loop-carried; label it so the reader is not
    # hunting for it in a straight-line reading of the block.
    for j in range(n_after_first, len(viol)):
        viol[j] = "[loop-carried] " + viol[j]

    # The drain is executable code too. Walking only the rolled header let a drain read overwrite a
    # compact physical register before the header value's remaining consumers, even though every
    # steady-trip check passed. Explore each acyclic loop-exit path with an independent register
    # snapshot; joins may be visited more than once, which is harmless for a verifier.
    succ = tile_successors(prog)
    # Every copy can leave the chain, not only the one that closes it, so an exit path has to be
    # explored from each -- a path leaving mid-ring carries a different register state than one
    # leaving at the latch, and walking only the latch's leaves it unchecked.
    work = [(label, regs.clone(), (source,))
            for source in chain
            for label in succ.get(source, ()) if label not in chain]
    # Every path on its own, NOT every block once: a join reached by two exit paths carries a
    # different register state on each, and claiming it for the first one leaves the second
    # unchecked.  `label in path` already bounds the walk to acyclic paths; the budget only
    # catches an exit region that is not the handful of blocks a drain is, and it raises rather
    # than truncating, because a verifier that silently stops is worse than one that is absent.
    budget = 64 * max(1, len(blocks))
    while work:
        if budget <= 0:
            raise RuntimeError(
                "verify_dataflow: the loop-exit region has more acyclic paths than %u walks; "
                "it is meant to be a drain of a few blocks, so this is a CFG shape to look at, "
                "not a limit to raise" % (64 * max(1, len(blocks))))
        budget -= 1
        label, state, path = work.pop()
        if label in path or label not in blocks:
            continue
        _walk(prog, label, state, viol, get(label), raise_wrong_source)
        for target in succ.get(label, ()):
            if target != loop:
                work.append((target, state.clone(), path + (label,)))
    return viol


def check_region_coverage(prog, phase=None, acts=None) -> list:
    """Every storage region of an operand is read, and no region it does not have.

    `operand_regions` is theta's own per-operand count.  Under-coverage means a region is written by
    a copy and never consumed; over-coverage means a read names a region that does not exist, which
    on the address side is a displacement into somebody else's bytes."""
    phase, acts = _actions_for_block(prog, phase, acts)
    if phase is None:
        return []
    viol = []
    have = prog.meta.get("operand_regions", {}) or {}
    seen = {}
    for act in acts:
        if act.kind in FILL_OPS:
            seen.setdefault(act.at["tc"], set()).add(act.at.get("region", 0))
    # AN WAVE-RELATIVE REGION IS COVERED BY THE AGENTS, NOT BY THE COORDINATE.
    agent_rel = set(prog.meta.get("wave_relative_regions", ()) or ())
    for op, regions in sorted(seen.items()):
        want = set(range(max(1, int(have.get(op, 1) or 1))))
        if regions != want and op in agent_rel and regions and not (regions - want):
            continue                     # under-coverage on an wave-chosen region: correct
        if regions != want:
            viol.append(
                "%s: operand %s has %d storage region(s) %s but its reads name %s%s"
                % (phase, op, len(want), sorted(want), sorted(regions),
                   "  (a region the operand does not have)" if regions - want else
                   "  (a region nothing reads)"))
    return viol


def check_source_coverage(prog, phase=None, acts=None) -> list:
    """One steady trip reads each `(operand, tile, k, residency-pass)` EXACTLY ONCE."""
    phase, acts = _actions_for_block(prog, phase, acts)
    if phase is None:
        return []
    viol = []
    in0, in1 = _wmma_inputs(prog)
    want = {}
    for act in acts:
        if act.kind != "wmma":
            continue
        for which, op in ((0, in0), (1, in1)):
            if op is None:
                continue
            idx = act.at["idx0"] if which == 0 else act.at["idx1"]
            issue = tuple(act.at.get("source_issues", {}).get(op, ()))
            want.setdefault(op, set()).add((idx, act.at["u"], issue))
    got = {}
    for act in acts:
        if act.kind in FILL_OPS:
            # EXACTLY ONCE is per COORDINATE, not per act.  A merged read is one act
            # delivering `q` source coordinates, so counting acts would report the `q-1`
            got.setdefault(act.at["tc"], []).extend(_read_fills(act.at))
    for op in sorted(want):
        seq = got.get(op, [])
        dups = sorted({c for c in seq if seq.count(c) > 1})
        missing = sorted(want[op] - set(seq))
        extra = sorted(set(seq) - want[op])
        if dups:
            viol.append("%s: operand %s reads source coordinate(s) %s MORE THAN ONCE per trip"
                        % (phase, op, dups))
        if missing:
            viol.append("%s: operand %s never reads source coordinate(s) %s that its wmma consume"
                        % (phase, op, missing))
        if extra:
            viol.append("%s: operand %s reads source coordinate(s) %s that no wmma consumes"
                        % (phase, op, extra))
    return viol


def check_refill_splits_consumers(prog, phase=None, acts=None) -> list:
    """A HOISTED refill must not split consumers of the SAME logical value.

    A short physical ring legitimately reuses one register for two different logical tiles inside
    a body.  The refill belongs between those consumer sets; only an overlap of the logical values
    consumed on both sides means it split a generation.
    """
    phase, acts = _actions_for_block(prog, phase, acts)
    if phase is None:
        return []
    order = {}
    for i, act in enumerate(acts):
        at = act.at
        if act.kind in FILL_OPS:
            units = tuple(at.get("unit_indexes") or
                          (at.get("unit_index", at.get("tile_flat", at["tile"])),))
            for unit in units:
                slot = (at["tc"], at.get("group"), at["reg_buf"], unit)
                order.setdefault(slot, []).append(
                    (i, "refill" if at.get("advance") else "fill", None, act))
        elif act.kind == "wmma":
            for op, grp, buf, unit_index, _logical_index in at.get("srcs", ()) or ():
                issue = tuple(at.get("source_issues", {}).get(op, ()))
                value = (_logical_index, at.get("u"), issue)
                order.setdefault((op, grp, buf, unit_index), []).append(
                    (i, "use", value, act))
    viol = []
    for slot, seq in sorted(order.items(), key=lambda kv: str(kv[0])):
        seq.sort(key=lambda item: item[0])
        for index, (n, kind, _value, action) in enumerate(seq):
            if kind == "refill":
                before = {value for _m, k, value, _action in seq[:index] if k == "use"}
                after = {value for _m, k, value, _action in seq[index + 1:] if k == "use"}
                split = before & after
                if split:
                    events = "\n".join(
                        "      - %s  [%s%s]"
                        % (_event(phase, position, event), event_kind,
                           " %s" % (value,) if value is not None else "")
                        for position, event_kind, value, event in seq)
                    viol.append(
                        "REFILL-SPLITS-CONSUMERS\n"
                        "    refill: %s\n"
                        "    register %s is consumed, refilled by a hoisted read (advance != 0), "
                        "then consumes the same logical value(s) %s AGAIN -- the second consumer "
                        "reads the next generation.\n"
                        "    event order:\n%s"
                        % (_event(phase, n, action), slot, sorted(split), events))
                    break
    return viol


def _read_slot_pattern(prog, label) -> dict:
    """``{operand/group: {(tile, k, region): slot}}`` for this block's reads."""
    out = {}
    for act in plan_block(prog, label):
        if act.kind in FILL_OPS:
            at = act.at
            key = (at.get("tc"), at.get("group"))
            fills = at.get("fills") or ((
                at.get("tile"),
                at.get("region", 0),
                at.get("tile_flat", at.get("tile")),
                at.get("k"),
                at.get("k_flat", at.get("k")),
            ),)
            for fill in fills:
                # Absolute tile/k identify the logical value; region remains explicit because
                # separately packed regions may project to the same within-region coordinates.
                value = (fill[2], fill[4], fill[1])
                out.setdefault(key, {})[value] = at["reg_buf"]
    return out


def check_ring_rotation(prog, loop=None) -> list:
    """Each copy of the loop body starts its rings one PERIOD further round.

    A ring of `W` buffers whose trip walks `P` positions must send every value from slot `s` in
    one copy to `(s + P) % W` in the next.  A slot naming only within-trip coordinates restarts
    on the same phase instead, which is right only where `W` divides `P` -- so a merged read's
    ring passed every other check while one buffer served two of its coordinates.
    """
    chain = loop_chain_blocks(prog, loop)
    facts = prog.meta.get("ring_rotation") or {}
    if len(chain) < 2 or not facts:
        return []
    patterns = [_read_slot_pattern(prog, label) for label in chain]
    viol = []
    for key in sorted({key for pattern in patterns for key in pattern}, key=str):
        operand, group = key
        known = facts.get(operand)
        if known is None:
            continue                   # an operand with no register ring states nothing
        if group not in known:
            # Loud, because a check that silently skips is a check that never ran: the plan keys
            # a group one way and the model another, and the whole operand drops out unseen.
            viol.append(
                "RING-ROTATION-UNSTATED  %s reads into group %r, which the model's ring facts "
                "%r do not name -- the rotation of that group is unchecked."
                % (operand, group, sorted(known)))
            continue
        depth, period = known[group]
        if depth <= 1:
            continue
        want = period % depth
        for index, (lhs, rhs) in enumerate(zip(patterns, patterns[1:])):
            common = set(lhs.get(key, {})) & set(rhs.get(key, {}))
            got = {(rhs[key][value] - lhs[key][value]) % depth for value in common}
            if not got or got == {want}:
                continue
            viol.append(
                "%s RING-DOES-NOT-ROTATE  %s advances its %d-buffer ring by %s between %s and "
                "%s, but one trip walks %d positions and must advance it by %d.  A value lands "
                "on a buffer another coordinate of the same trip already holds."
                % (chain[index + 1], key, depth, sorted(got), chain[index], chain[index + 1],
                   period, want))
    return viol


def check_drain_continues_rotation(prog, loop=None) -> list:
    """A loop-exit block RESUMES the copy chain; it does not restart it.

    A drain built at copy 0 replays the slots `steady` already wrote and serves a wmma the
    previous generation.  11/11 of the PGR2 kernels that compute wrong answers, 0/66 that do not.
    """
    chain = loop_chain_blocks(prog, loop)
    if len(chain) < 2:
        return []                      # one copy: nothing rotates, nothing to resume
    viol = []
    # EVERY copy can leave the chain, not only the one that closes it: each decrements the trip
    # counter and tests it.  Which copy an exit leaves from is what says where the drain resumes,
    # so the pattern it must match is read off that copy, not off the latch's.
    for index, source in enumerate(chain):
        resume = chain[(index + 2) % len(chain)]
        want = _read_slot_pattern(prog, resume)
        for label in (lab for lab in tile_successors(prog).get(source, ()) if lab not in chain):
            if label not in prog.blocks:
                continue
            got = _read_slot_pattern(prog, label)
            for key in sorted(set(want) & set(got), key=str):
                common = set(want[key]) & set(got[key])
                wrong = {value: (got[key][value], want[key][value])
                         for value in sorted(common, key=str)
                         if got[key][value] != want[key][value]}
                if wrong:
                    viol.append(
                        "%s DRAIN-RESTARTS-ROTATION  %s sends (tile,k,region)->slot %s, but "
                        "resuming the %d-copy chain after %s requires %s -- the drain replays a "
                        "copy the loop already ran."
                        % (label, key, {v: a for v, (a, _b) in wrong.items()}, len(chain), source,
                           {v: b for v, (_a, b) in wrong.items()}))
    return viol


def _read_values(at) -> set:
    """Every (tile, k) a read leaves in its register, absorbed axes included."""
    fills = at.get("fills") or ()
    if fills:
        return {(fill[2], fill[4]) for fill in fills}
    return {(at.get("tile_flat", at["tile"]), at.get("k_flat", at["k"]))}


def check_unit_index_fits_its_buffer(prog) -> list:
    """A slot's registers must hold every unit indexed into it.

    The address is `slot_base + unit * frag`, so a unit span wider than the distance between two
    slot bases runs into the next slot -- and, at the last slot, past the allocation, where the
    fold lands it on slot 0.  Nothing downstream can tell that apart from a legitimate address.
    """
    layout = prog.meta.get("register_layout") or {}
    alloc = prog.meta.get("valu_alloc") or {}
    span, frag = {}, {}
    for act in (a for phase in prog.blocks for a in plan_block(prog, phase)):
        at = act.at
        if act.kind not in FILL_OPS or at["tc"] not in layout:
            continue
        units = tuple(at.get("unit_indexes") or (at.get("unit_index", 0),))
        size = int(at.get("size_regs") or 0)
        if not size:
            continue
        frag[at["tc"]] = size
        span[at["tc"]] = max(span.get(at["tc"], 0), (max(units) + 1) * size)
    viol = []
    for operand, reach in sorted(span.items()):
        bases = sorted(layout[operand]["slots"].values())
        stride = min((b - a for a, b in zip(bases, bases[1:])), default=reach)
        per_buffer = int((alloc.get(operand) or {}).get("per_buffer", stride))
        total = int((alloc.get(operand) or {}).get("total", layout[operand]["total"]))
        if int(layout[operand]["total"]) > total:
            viol.append(
                "%s LAYOUT-EXCEEDS-ALLOCATION  the register layout uses %d registers per slot "
                "and %d total, but the allocation has %d per buffer and %d total."
                % (operand, stride, layout[operand]["total"], per_buffer, total))
        if reach > stride:
            viol.append(
                "%s UNIT-OVERRUNS-BUFFER  slots are %d registers apart but its units reach %d "
                "(%d units of %d) -- every slot above the first addresses into the next one."
                % (operand, stride, reach, reach // frag[operand], frag[operand]))
    return viol


def _walk_values(prog, phases, held, viol=None):
    """Thread register contents through `phases` in order, collecting stale reads into `viol`."""
    for phase in phases:
        for position, act in enumerate(plan_block(prog, phase)):
            at = act.at
            if act.kind in FILL_OPS:
                values = _read_values(at)
                for unit in (at.get("unit_indexes") or (at.get("unit_index", 0),)):
                    held[(at["tc"], at.get("group"), at["reg_buf"], unit)] = (
                        values, _event(phase, position, act))
            elif act.kind == "wmma" and viol is not None:
                for op, group, buf, unit, index in at.get("srcs", ()) or ():
                    record = held.get((op, group, buf, unit))
                    want = (index, at.get("u"))
                    if record is None or want in record[0]:
                        continue
                    have, defining_event = record
                    viol.append(
                        "WMMA-READS-STALE-VALUE\n"
                        "    consumer: %s\n"
                        "    last fill: %s\n"
                        "    %s slot %s unit %s holds %s, but the wmma at C[%s,%s] reads it as "
                        "tile %s k %s -- a read overwrote the value before its last consumer."
                        % (_event(phase, position, act), defining_event, op, buf, unit, sorted(have),
                           at.get("idx0"), at.get("idx1"), index, at.get("u")))
    return held


def check_wmma_reads_its_own_value(prog, loop=None) -> list:
    """A wmma source must still hold the (tile, k) that wmma's coordinate names.

    The loop body is the whole copy chain, walked twice so the second pass sees what the previous
    iteration left: most of a body's consumers read values filled before it, and a ring too short
    for them is only visible across that edge.  `check_refill_splits_consumers` questions one
    block, and only reads carrying an `advance`, so neither case reaches it.
    """
    chain = loop_chain_blocks(prog, loop) or []
    viol = []
    if chain:
        _walk_values(prog, chain, _walk_values(prog, chain, {}))
        _walk_values(prog, chain, _walk_values(prog, chain, {}), viol)
    for phase in prog.blocks:
        if phase not in chain:
            _walk_values(prog, [phase], {}, viol)
    return viol


def check_plan(prog, plans=None) -> list:
    """Every semantic check, as one list of violations.  Empty means the plan computes the GEMM its
    theta describes -- up to the address geometry, which `lds_geometry` owns.

    `check_refill_splits_consumers` BELONGS HERE: it was written, left out of this list, and so
    never ran on the build path.  Two kernels reached hardware computing wrong answers while
    every check in this function reported clean -- the ring was big enough, the refill was just
    scheduled between two consumers of the value it overwrites.  Register DATAFLOW and register
    SCHEDULING are different questions and the first does not imply the second.
    """
    steady_label = _steady_header(prog)
    steady = (
        None
        if plans is None or steady_label is None
        else plans.get(steady_label)
    )
    out = []
    if steady_label is not None:
        out += check_region_coverage(
            prog, phase=steady_label, acts=steady)
        out += check_source_coverage(
            prog, phase=steady_label, acts=steady)
    out += check_register_dataflow(prog, plans=plans)
    if steady_label is not None:
        out += check_refill_splits_consumers(
            prog, phase=steady_label, acts=steady)
    out += check_unit_index_fits_its_buffer(prog)
    out += check_wmma_reads_its_own_value(prog)
    out += check_ring_rotation(prog)
    out += check_drain_continues_rotation(prog)
    return out
